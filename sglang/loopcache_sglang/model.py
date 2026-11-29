from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from loopcache.batching.model import BatchModel
from loopcache.config import MODELS
from loopcache.kernels.ouro import rope_pair


def resolve_model_name(checkpoint):
    path = Path(checkpoint)
    for candidate in (path.name, *reversed(path.parts)):
        normalized = candidate.removeprefix("models--").split("--")[-1].lower()
        for name, config in MODELS.items():
            if normalized in (name, config.repo_id.split("/")[-1].lower()):
                return name
    raise ValueError(
        "Pass --loopcache-model when the checkpoint directory has a custom name"
    )


def _bounds(size, index, parts):
    return size * index // parts, size * (index + 1) // parts


def _head_ranges(q_heads, kv_heads, head_dim, rank, world):
    groups = q_heads // kv_heads
    if q_heads % kv_heads or world > q_heads:
        raise ValueError(
            f"Cannot partition {q_heads} query and {kv_heads} KV heads over {world} ranks"
        )
    if world <= kv_heads:
        k0, k1 = _bounds(kv_heads, rank, world)
        q0, q1 = k0 * groups, k1 * groups
    else:
        if world % kv_heads or groups < world // kv_heads:
            raise ValueError(
                "The tensor-parallel size must divide or evenly replicate the KV heads"
            )
        copies = world // kv_heads
        k0, replica = divmod(rank, copies)
        k1 = k0 + 1
        q0, q1 = _bounds(groups, replica, copies)
        q0, q1 = k0 * groups + q0, k0 * groups + q1
    return slice(q0 * head_dim, q1 * head_dim), slice(k0 * head_dim, k1 * head_dim)


def _parameter(x):
    return nn.Parameter(x.contiguous(), requires_grad=False)


def _packed_rows(pairs):
    weight = torch.cat([linear.weight[span] for linear, span in pairs])
    has_bias = pairs[0][0].bias is not None
    layer = nn.Linear(
        weight.shape[1],
        weight.shape[0],
        bias=has_bias,
        device="meta",
        dtype=weight.dtype,
    )
    layer.weight = _parameter(weight)
    if has_bias:
        layer.bias = _parameter(
            torch.cat([linear.bias[span] for linear, span in pairs])
        )
    return layer


def _shift(span, offset):
    return slice(span.start + offset, span.stop + offset)


class _TorchGroup:
    def __init__(self, group):
        self.group = group
        self.world_size = dist.get_world_size(group)
        self.rank_in_group = dist.get_rank(group)

    def all_reduce(self, value):
        dist.all_reduce(value, group=self.group)
        return value


class _RowParallel(nn.Module):
    def __init__(self, source, span, group):
        super().__init__()
        self.weight = _parameter(source.weight[:, span])
        self.bias = source.bias
        self.group = group

    def forward(self, x):
        result = F.linear(x, self.weight)
        if self.group is not None:
            result = self.group.all_reduce(result)
        return result if self.bias is None else result + self.bias


class _ParallelRMSNorm(nn.Module):
    def __init__(self, norm, span, group):
        super().__init__()
        self.weight = _parameter(norm.weight[span].clone())
        self.total_size = norm.weight.numel()
        self.eps = norm.eps
        self.group = group

    def forward(self, x):
        full = x.float()
        variance = (
            self.group.all_reduce(full.square().sum(-1, keepdim=True)) / self.total_size
        )
        return (full * torch.rsqrt(variance + self.eps)).to(x.dtype) * self.weight


class _GatedMLP(nn.Module):
    def __init__(self, source, span, group):
        super().__init__()
        self.gate_up = _packed_rows(((source.gate_proj, span), (source.up_proj, span)))
        self.down = _RowParallel(source.down_proj, span, group)
        self.act = source.act_fn

    def forward(self, x):
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down(self.act(gate) * up)


class ServingModel(BatchModel):
    reusable_cache = None

    def prepare_request(self, capacity, seed, allow_context_extension=False):
        cache = self.reusable_cache
        if cache is None:
            return super().prepare_request(capacity, seed, allow_context_extension)
        if cache.capacity != capacity:
            raise ValueError("KV frame capacity must match the request batch")
        self.prepare_context(capacity, allow_context_extension)
        cache.position = 0
        cache.lengths.clear()
        return cache

    def partition(self, group):
        self.tp_group = group
        if isinstance(group, dist.ProcessGroup):
            group = _TorchGroup(group)
        world = group.world_size if group is not None else 1
        rank = group.rank_in_group if group is not None else 0
        group = group if world > 1 else None
        qheads, kvheads = (
            self.config.num_attention_heads,
            self.config.num_key_value_heads,
        )
        dim = self.config.head_dim
        q, kv = _head_ranges(qheads, kvheads, dim, rank, world)
        width = self.config.intermediate_size
        per_rank = slice(*_bounds(width, rank, world))
        self.local_q_heads = (q.stop - q.start) // dim
        self.local_kv_heads = (kv.stop - kv.start) // dim
        self.fuse_projections = world > 1
        if world == 1:
            return self
        if self.family == "ouro":
            for block in self.inner.layers:
                attn = block.self_attn
                attn.qkv = _packed_rows(
                    ((attn.q_proj, q), (attn.k_proj, kv), (attn.v_proj, kv))
                )
                del attn.q_proj, attn.k_proj, attn.v_proj
                attn.o_proj = _RowParallel(attn.o_proj, q, group)
                block.mlp = _GatedMLP(block.mlp, per_rank, group)
        else:
            for block in (
                *self.inner.prelude,
                *self.inner.core_block,
                *self.inner.coda,
            ):
                attn = block.attn
                packed = attn.Wqkv
                nq, nk, _ = attn.chunks
                attn.Wqkv = _packed_rows(
                    (
                        (packed, q),
                        (packed, _shift(kv, nq)),
                        (packed, _shift(kv, nq + nk)),
                    )
                )
                attn.chunks = (q.stop - q.start, kv.stop - kv.start, kv.stop - kv.start)
                attn.n_head, attn.n_kv_heads = self.local_q_heads, self.local_kv_heads
                attn.proj = _RowParallel(attn.proj, q, group)
                if self.config.qk_bias:
                    attn.qk_bias = _parameter(
                        attn.qk_bias[:, :, q.start // dim : q.stop // dim].clone()
                    )
                if hasattr(attn, "q_norm"):
                    attn.q_norm = _ParallelRMSNorm(attn.q_norm, q, group)
                    attn.k_norm = _ParallelRMSNorm(attn.k_norm, kv, group)
                mlp = block.mlp
                mlp.fc = _packed_rows(
                    ((mlp.fc, per_rank), (mlp.fc, _shift(per_rank, width)))
                )
                mlp.proj = _RowParallel(mlp.proj, per_rank, group)
        return self

    def _ouro_many(self, layer, x, rope, cache, slots, positions, layout):
        attn = layer.self_attn
        h = layer.input_layernorm(x)
        b, n, _ = h.shape
        dim = attn.head_dim
        qwidth, kvwidth = self.local_q_heads * dim, self.local_kv_heads * dim
        if self.fuse_projections:
            q, k, v = attn.qkv(h).split((qwidth, kvwidth, kvwidth), dim=-1)
        else:
            q, k, v = attn.q_proj(h), attn.k_proj(h), attn.v_proj(h)
        rows = b * n
        q = q.reshape(1, rows, self.local_q_heads, dim).transpose(1, 2)
        k = k.reshape(1, rows, self.local_kv_heads, dim).transpose(1, 2)
        q, k = rope_pair(q, k, *(table.reshape(1, rows, dim) for table in rope))
        q = q.transpose(1, 2).reshape(b, n, self.local_q_heads, dim).transpose(1, 2)
        k = k.transpose(1, 2).reshape(b, n, self.local_kv_heads, dim).transpose(1, 2)
        v = v.reshape(b, n, self.local_kv_heads, dim).transpose(1, 2)
        y = self._attention_many(q, k, v, cache, slots, positions, layout)
        x = x + layer.input_layernorm_2(
            attn.o_proj(y.transpose(1, 2).reshape(b, n, qwidth))
        )
        return x + layer.post_attention_layernorm_2(
            layer.mlp(layer.post_attention_layernorm(x))
        )


def load_model(name, checkpoint, *, device, batch_size, tp_group=None, **model_kwargs):
    model = ServingModel(
        name, checkpoint, devices=[device], batch_size=batch_size, **model_kwargs
    )
    return model.partition(tp_group)
