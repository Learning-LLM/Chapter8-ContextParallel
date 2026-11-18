"""Context parallelism: the zigzag sequence split and the attention collectives.

Every sequence is cut into ``2 * cp`` equal chunks and CP rank ``r`` keeps
chunks ``r`` and ``2 * cp - 1 - r`` — one early chunk and its mirror image at
the end, so that under a causal mask every rank does the same amount of
attention work (Megatron's ``get_batch_on_this_cp_rank``). With ``S = 16``::

    cp = 2:  rank 0 -> positions 0-3, 12-15    rank 1 -> 4-11

The whole network runs on a rank's ``S / cp`` tokens. Only attention needs the
others, and the ``all_gather`` variant here fetches them: every rank gathers
every rank's keys and values, and its own queries attend to all of them under a
causal mask built from the tokens' real positions.
"""

from __future__ import annotations

import torch
import torch.distributed as dist

from . import parallel_state as mpu


def _chunk_len(seq_len: int, cp_size: int) -> int:
    if seq_len % (2 * cp_size) != 0:
        raise ValueError(
            f"sequence length ({seq_len}) must be divisible by 2 * context_parallel_size "
            f"({2 * cp_size})"
        )
    return seq_len // (2 * cp_size)


def zigzag_positions(
    seq_len: int, cp_size: int, cp_rank: int, device: torch.device | None = None
) -> torch.Tensor:
    """Positions, within the full sequence, of the ``seq_len / cp`` tokens CP rank ``cp_rank`` holds."""
    chunk = _chunk_len(seq_len, cp_size)
    late = 2 * cp_size - 1 - cp_rank
    return torch.cat(
        (
            torch.arange(cp_rank * chunk, (cp_rank + 1) * chunk, device=device),
            torch.arange(late * chunk, (late + 1) * chunk, device=device),
        )
    )


def get_batch_on_this_cp_rank(tensor: torch.Tensor, seq_dim: int = 1) -> torch.Tensor:
    """Keep this CP rank's two zigzag chunks of ``tensor`` along ``seq_dim``.

    Applied to ``input_ids`` and ``labels`` alike. The labels were shifted by
    one *before* the split, so slicing both the same way keeps every
    (input, label) pair together.
    """
    cp_size = mpu.get_context_parallel_world_size()
    if cp_size == 1:
        return tensor
    cp_rank = mpu.get_context_parallel_rank()
    chunk = _chunk_len(tensor.size(seq_dim), cp_size)
    late = 2 * cp_size - 1 - cp_rank
    return torch.cat(
        (tensor.narrow(seq_dim, cp_rank * chunk, chunk), tensor.narrow(seq_dim, late * chunk, chunk)),
        dim=seq_dim,
    )


def all_gather_causal_mask(
    seq_len: int, cp_size: int, cp_rank: int, device: torch.device
) -> torch.Tensor:
    """Additive mask between this rank's queries and the keys the all-gather returns.

    The gathered keys come in CP-rank order, each rank's in its own zigzag
    order, so key ``j`` is at position ``key_positions[j]``. Attention does not
    care what order the keys are in, only which ones each query may see: query
    position ``p`` sees key position ``q`` iff ``q <= p``.

    Shape ``(1, 1, seq_len / cp, seq_len)``, broadcast over batch and heads.
    """
    query_positions = zigzag_positions(seq_len, cp_size, cp_rank, device)
    key_positions = torch.cat(
        [zigzag_positions(seq_len, cp_size, r, device) for r in range(cp_size)]
    )
    visible = key_positions.unsqueeze(0) <= query_positions.unsqueeze(1)
    mask = torch.zeros(visible.shape, device=device)
    mask.masked_fill_(~visible, float("-inf"))
    return mask.unsqueeze(0).unsqueeze(0)


class _AllGatherAlongDim(torch.autograd.Function):
    """All-gather along ``dim`` in group-rank order; backward reduce-scatters.

    Each rank's piece of the gathered tensor is used by *every* rank's
    queries, so the gradient for it is the sum of what all ranks computed —
    which is exactly what the reduce-scatter delivers to its owner.
    """

    @staticmethod
    def forward(ctx, input_: torch.Tensor, group: dist.ProcessGroup, dim: int) -> torch.Tensor:
        ctx.group = group
        ctx.dim = dim
        world_size = group.size()
        # NCCL gathers along dim 0; move ``dim`` there and back.
        local = input_.movedim(dim, 0).contiguous()
        output = local.new_empty((local.size(0) * world_size, *local.shape[1:]))
        dist.all_gather_into_tensor(output, local, group=group)
        return output.movedim(0, dim)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        world_size = ctx.group.size()
        full = grad_output.movedim(ctx.dim, 0).contiguous()
        grad_input = full.new_empty((full.size(0) // world_size, *full.shape[1:]))
        dist.reduce_scatter_tensor(grad_input, full, group=ctx.group)
        return grad_input.movedim(0, ctx.dim), None, None


def gather_kv_from_context_parallel_region(
    key: torch.Tensor, value: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Every CP rank's keys and values, ``(B, H, S/cp, D)`` -> ``(B, H, S, D)``.

    Stacked so the two travel in one all-gather (and their gradients in one
    reduce-scatter).
    """
    group = mpu.get_context_parallel_group()
    kv = _AllGatherAlongDim.apply(torch.stack((key, value)), group, 3)
    return kv[0], kv[1]
