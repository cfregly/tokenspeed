# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Position-keyed FP32 Gumbel-Max for Ascend."""

import torch
from tokenspeed_kernel_npu._triton import tl, triton


@triton.jit
def _mulhi(x, a: tl.constexpr):
    # Triton-Ascend's umulhi does not reproduce unsigned Philox products.
    # Split the product at 16 bits. Each partial sum fits in uint32.
    # Mask every high half because vector shifts may sign-extend on Ascend.
    lo = x & 0xFFFF
    hi = (x >> 16) & 0xFFFF
    mid = hi * (a & 0xFFFF) + (((lo * (a & 0xFFFF)) >> 16) & 0xFFFF)
    carry = (mid & 0xFFFF) + lo * (a >> 16)
    return hi * (a >> 16) + ((mid >> 16) & 0xFFFF) + ((carry >> 16) & 0xFFFF)


@triton.jit
def _philox_first(k0, k1, c0, c1):
    # Philox4x32-10, first output word. A 64-bit counter occupies c0:c1.
    c2 = c0 * 0
    c3 = c2
    for _ in tl.range(10):
        left = _mulhi(c2, 0xCD9E8D57) ^ c1 ^ k0
        right = _mulhi(c0, 0xD2511F53) ^ c3 ^ k1
        c1 = c2 * 0xCD9E8D57
        c3 = c0 * 0xD2511F53
        c0 = left
        c2 = right
        k0 = k0 + 0x9E3779B9
        k1 = k1 + 0xBB67AE85
    return c0


@triton.jit
def _noise(seed, pos, tokens):
    key = _philox_first(
        seed.to(tl.uint32),
        (seed >> 32).to(tl.uint32),
        pos.to(tl.uint32),
        (pos >> 32).to(tl.uint32),
    )
    bits = _philox_first(key, key * 0, tokens.to(tl.uint32), tokens.to(tl.uint32) * 0)
    signed = bits.to(tl.int32, bitcast=True)
    folded = tl.where(signed < 0, ~signed, signed)
    # Match the FP32 open upper endpoint and lower clamp of Triton Gumbel.
    u = tl.maximum(folded.to(tl.float32) * 4.6566127342e-10, 1.0e-7)
    return -tl.log(-tl.log(u))


@triton.jit
def _block_max(
    scores,
    slots,
    seeds,
    positions,
    ids,
    maxima,
    VOCAB: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    block = tl.program_id(1)
    slot = tl.load(slots + row // WIDTH)
    seed = tl.load(seeds + slot).to(tl.uint64)
    pos = tl.load(positions + slot).to(tl.uint64) + row % WIDTH
    tokens = block * BLOCK + tl.arange(0, BLOCK)
    valid = tokens < VOCAB
    logits = tl.load(scores + row.to(tl.int64) * VOCAB + tokens, valid, -float("inf"))
    score = logits.to(tl.float32) + _noise(seed, pos, tokens)
    best = tl.max(score, 0)
    winner = tl.min(tl.where(valid & (score == best), tokens, VOCAB), 0)
    dst = row.to(tl.int64) * tl.cdiv(VOCAB, BLOCK) + block
    tl.store(ids + dst, winner)
    tl.store(maxima + dst, best)


def gumbel_sample(
    scores: torch.Tensor,
    slots: torch.Tensor,
    seeds: torch.Tensor,
    positions: torch.Tensor,
    *,
    width: int,
) -> torch.Tensor:
    """Draw from scaled and masked row scores using pool seeds and target positions."""
    if slots.ndim != 1 or seeds.ndim != 1 or positions.shape != seeds.shape:
        raise ValueError(
            "Expected flat slot indices and matching seed and position pools"
        )
    if any(t.device != scores.device for t in (slots, seeds, positions)):
        raise ValueError("Gumbel inputs must share a device")
    if seeds.dtype != torch.int64 or positions.dtype != torch.int64:
        raise ValueError("Seeds and positions must use int64")
    if slots.dtype not in (torch.int32, torch.int64):
        raise ValueError("Slot indices must use int32 or int64")
    rows, vocab = scores.shape
    if width <= 0 or rows != slots.numel() * width or vocab == 0:
        raise ValueError(
            "Expected one nonempty vocabulary row per request and position"
        )
    if rows == 0:
        return scores.new_empty((0,), dtype=torch.int32)
    block = 1024
    grid = (rows, triton.cdiv(vocab, block))
    ids = scores.new_empty(grid, dtype=torch.int32)
    maxima = scores.new_empty(grid, dtype=torch.float32)
    _block_max[grid](
        scores.contiguous(),
        slots.contiguous(),
        seeds.contiguous(),
        positions.contiguous(),
        ids,
        maxima,
        vocab,
        width,
        block,
    )
    return ids.gather(1, maxima.argmax(1, keepdim=True)).flatten()
