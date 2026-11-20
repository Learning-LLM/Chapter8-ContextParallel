"""Context parallelism: the zigzag sequence split and the attention collectives.

Every sequence is cut into ``2 * cp`` equal chunks and CP rank ``r`` keeps
chunks ``r`` and ``2 * cp - 1 - r`` — one early chunk and its mirror image at
the end, so that under a causal mask every rank does the same amount of
attention work (Megatron's ``get_batch_on_this_cp_rank``). With ``S = 16``::

    cp = 2:  rank 0 -> positions 0-3, 12-15    rank 1 -> 4-11

The whole network runs on a rank's ``S / cp`` tokens. Only attention needs the
others, and there are two ways to reach them:

* ``all_gather`` — every rank gathers every rank's keys and values, and its
  own queries attend to all of them under a causal mask built from the
  tokens' real positions. Simple; ``O(S)`` K/V memory per rank.
* ``p2p`` — ring attention (:func:`ring_attention`). Key/value blocks travel
  around the CP ring one hop per step, each step's transfer overlapped with
  the attention over the block already here, and the per-block results are
  merged by their log-sum-exp. ``O(S / cp)`` K/V memory per rank.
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


# --------------------------------------------------------------------------- #
# Ring attention (cp_comm_type = "p2p")
# --------------------------------------------------------------------------- #
#
# At ring step i, rank r holds the K/V block of rank src = (r - i) mod cp.
# With the zigzag split, which part of that block r's queries may see is
# fixed by whether src is r, lower or higher (worked example in the README):
#
#   step 0, src == r:  all queries x all keys, causal on the local tokens
#   src < r:           all queries x src's early chunk, no mask
#   src > r:           r's late queries x all keys, no mask
#
# Every off-diagonal step is half a block, on every rank, which is the load
# balance the zigzag split exists for.

_DIAGONAL, _EARLY_KEYS, _LATE_QUERIES = "diagonal", "early_keys", "late_queries"

_local_causal_masks: dict[tuple[int, torch.device], torch.Tensor] = {}


def _block_kind(step: int, cp_rank: int, cp_size: int) -> str:
    if step == 0:
        return _DIAGONAL
    src = (cp_rank - step) % cp_size
    return _EARLY_KEYS if src < cp_rank else _LATE_QUERIES


def _local_causal_mask(n: int, device: torch.device) -> torch.Tensor:
    """``True`` above the diagonal: a rank's own tokens are in increasing position order."""
    key = (n, device)
    if key not in _local_causal_masks:
        _local_causal_masks[key] = torch.ones(n, n, dtype=torch.bool, device=device).triu(1)
    return _local_causal_masks[key]


def _matmul_fp32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``a @ b`` over ``(B, H, ·, ·)``, returned in fp32 whatever the inputs' dtype.

    A bf16 matmul accumulates in fp32 but rounds its result to bf16. The ring
    adds up ``cp`` partial results per output (block outputs, dQ, and the dK/dV
    that travel the ring), so rounding each one would cost ``cp`` roundings
    where unsplit attention pays one; ``out_dtype`` keeps the fp32 result of
    the same tensor-core kernel instead.
    """
    if a.dtype == torch.float32:
        return torch.matmul(a, b)
    batch = a.shape[:-2]
    out = torch.bmm(
        a.reshape(-1, *a.shape[-2:]), b.reshape(-1, *b.shape[-2:]), out_dtype=torch.float32
    )
    return out.view(*batch, *out.shape[-2:])


def _attention_block(q, k, v, scale, mask=None):
    """One block's ``(output, lse)``, both fp32, normalized within the block."""
    scores = _matmul_fp32(q, k.transpose(-2, -1)) * scale
    if mask is not None:
        scores = scores.masked_fill(mask, float("-inf"))
    lse = torch.logsumexp(scores, dim=-1)
    probs = torch.exp(scores - lse.unsqueeze(-1))
    return _matmul_fp32(probs.to(v.dtype), v), lse


def _merge_into(out, lse, block_out, block_lse) -> None:
    """Online-softmax merge of one block's result into the running ``(out, lse)``, in place."""
    new_lse = torch.logaddexp(lse, block_lse)
    out.mul_(torch.exp(lse - new_lse).unsqueeze(-1))
    out.add_(block_out * torch.exp(block_lse - new_lse).unsqueeze(-1))
    lse.copy_(new_lse)


def _attention_block_grad(q, k, v, grad_out, lse, delta, scale, mask=None):
    """``(dq, dk, dv)`` of one block, in fp32, from the *final* ``lse``.

    ``probs = exp(scores - lse)`` with the final log-sum-exp is this block's
    share of the full softmax, so the per-block gradients simply add up:
    ``dS = P * (dP - delta)`` with ``delta = rowsum(dO * O)`` over the final
    output (the flash-attention backward, one block at a time).
    """
    scores = _matmul_fp32(q, k.transpose(-2, -1)) * scale
    if mask is not None:
        scores = scores.masked_fill(mask, float("-inf"))
    probs = torch.exp(scores - lse.unsqueeze(-1))
    grad_v = _matmul_fp32(probs.to(grad_out.dtype).transpose(-2, -1), grad_out)
    grad_probs = _matmul_fp32(grad_out, v.transpose(-2, -1))
    grad_scores = probs * (grad_probs - delta.unsqueeze(-1)) * scale
    grad_q = _matmul_fp32(grad_scores.to(k.dtype), k)
    grad_k = _matmul_fp32(grad_scores.to(q.dtype).transpose(-2, -1), q)
    return grad_q, grad_k, grad_v


class _Ring:
    """Send to the next CP rank, receive from the previous one."""

    def __init__(self) -> None:
        self.group = mpu.get_context_parallel_group()
        ranks = mpu.get_context_parallel_global_ranks()
        cp_rank = mpu.get_context_parallel_rank()
        self.next = ranks[(cp_rank + 1) % len(ranks)]
        self.prev = ranks[(cp_rank - 1) % len(ranks)]

    def start(self, send: torch.Tensor, recv: torch.Tensor) -> list[dist.Work]:
        """Launch ``send -> next`` and ``prev -> recv``; returns the requests to wait on.

        Launched *before* the step's compute: NCCL runs on its own stream, and
        ``wait()`` only makes the current stream wait, so the host never blocks
        and the transfer overlaps the attention enqueued after it.
        """
        return dist.batch_isend_irecv(
            [
                dist.P2POp(dist.isend, send, self.next, self.group),
                dist.P2POp(dist.irecv, recv, self.prev, self.group),
            ]
        )

    @staticmethod
    def wait(requests: list[dist.Work]) -> None:
        for request in requests:
            request.wait()


class _RingAttention(torch.autograd.Function):
    """Causal attention over the CP ring; ``q, k, v`` are this rank's zigzag tokens."""

    @staticmethod
    def forward(ctx, q, k, v, scale):
        cp_size = mpu.get_context_parallel_world_size()
        cp_rank = mpu.get_context_parallel_rank()
        ring = _Ring()
        half = q.size(2) // 2

        # One buffer for K and V, so each hop is one send and one receive.
        kv = torch.stack((k, v)).contiguous()
        recv = torch.empty_like(kv)
        out = lse = None
        for step in range(cp_size):
            requests = ring.start(kv, recv) if step + 1 < cp_size else []

            kind = _block_kind(step, cp_rank, cp_size)
            if kind == _DIAGONAL:
                out, lse = _attention_block(
                    q, kv[0], kv[1], scale, _local_causal_mask(q.size(2), q.device)
                )
            elif kind == _EARLY_KEYS:
                block = _attention_block(q, kv[0, :, :, :half], kv[1, :, :, :half], scale)
                _merge_into(out, lse, *block)
            else:
                block = _attention_block(q[:, :, half:], kv[0], kv[1], scale)
                _merge_into(out[:, :, half:], lse[:, :, half:], *block)

            ring.wait(requests)
            kv, recv = recv, kv

        # The backward's delta = rowsum(dO * O) is subtracted from dP, which
        # nearly cancels it, so O's rounding error is amplified: keep it fp32.
        ctx.save_for_backward(q, k, v, out, lse)
        ctx.scale = scale
        return out.to(q.dtype)

    @staticmethod
    def backward(ctx, grad_out):
        q, k, v, out, lse = ctx.saved_tensors
        scale = ctx.scale
        cp_size = mpu.get_context_parallel_world_size()
        cp_rank = mpu.get_context_parallel_rank()
        ring = _Ring()
        half = q.size(2) // 2
        grad_out = grad_out.contiguous()
        delta = (grad_out.float() * out).sum(-1)

        grad_q = torch.zeros_like(q, dtype=torch.float32)
        kv = torch.stack((k, v)).contiguous()
        kv_recv = torch.empty_like(kv)
        # The K/V gradient travels with its block: each rank adds its share and
        # passes it on, and one last hop after the final step lands it on the
        # block's owner. fp32, so the cp-way sum is not rounded on every hop.
        grad_kv_recv = grad_kv_requests = None
        for step in range(cp_size):
            kv_requests = ring.start(kv, kv_recv) if step + 1 < cp_size else []

            grad_kv = torch.zeros_like(kv, dtype=torch.float32)
            kind = _block_kind(step, cp_rank, cp_size)
            if kind == _DIAGONAL:
                dq, dk, dv = _attention_block_grad(
                    q, kv[0], kv[1], grad_out, lse, delta, scale,
                    _local_causal_mask(q.size(2), q.device),
                )
                grad_q += dq
                grad_kv[0] += dk
                grad_kv[1] += dv
            elif kind == _EARLY_KEYS:
                dq, dk, dv = _attention_block_grad(
                    q, kv[0, :, :, :half], kv[1, :, :, :half], grad_out, lse, delta, scale
                )
                grad_q += dq
                grad_kv[0, :, :, :half] += dk
                grad_kv[1, :, :, :half] += dv
            else:
                dq, dk, dv = _attention_block_grad(
                    q[:, :, half:], kv[0], kv[1], grad_out[:, :, half:],
                    lse[:, :, half:], delta[:, :, half:], scale,
                )
                grad_q[:, :, half:] += dq
                grad_kv[0] += dk
                grad_kv[1] += dv

            # What the ranks before this one added for the same block.
            if grad_kv_requests is not None:
                ring.wait(grad_kv_requests)
                grad_kv += grad_kv_recv
            grad_kv_recv = torch.empty_like(grad_kv)
            grad_kv_requests = ring.start(grad_kv, grad_kv_recv)

            ring.wait(kv_requests)
            kv, kv_recv = kv_recv, kv

        # After the last hop: the full gradient of this rank's own K/V.
        ring.wait(grad_kv_requests)
        return (
            grad_q.to(q.dtype),
            grad_kv_recv[0].to(k.dtype),
            grad_kv_recv[1].to(v.dtype),
            None,
        )


def ring_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    """``softmax(q kᵀ · scale) v``, causal over the full sequence, via the CP ring.

    ``q``, ``k``, ``v`` are ``(B, H, S/cp, D)``: this rank's zigzag tokens, early
    chunk then late chunk. The mask is implied by the zigzag layout, so none
    is passed. Autocast is turned off inside: the matmuls run in the autocast
    dtype (as autocast would have run them), the softmax statistics and the
    accumulators in fp32.
    """
    device_type = q.device.type
    if torch.is_autocast_enabled(device_type):
        dtype = torch.get_autocast_dtype(device_type)
        q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)
    with torch.autocast(device_type, enabled=False):
        return _RingAttention.apply(q, k, v, scale)
