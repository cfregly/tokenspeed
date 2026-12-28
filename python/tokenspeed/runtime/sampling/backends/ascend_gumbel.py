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

"""Experimental per-request Gumbel-Max target sampling on Ascend."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from tokenspeed_kernel.ops.sampling.ascend import gumbel_sample, verify_chain_greedy

from tokenspeed.runtime.sampling.backends.ascend_full import AscendFullSamplingBackend
from tokenspeed.runtime.sampling.backends.base import (
    CUDA_GRAPH_VARIANT_DEFAULT,
    SamplingBackendConfig,
)
from tokenspeed.runtime.sampling.sampling_params import _TOP_K_DISABLED

if TYPE_CHECKING:
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams


_UNFILTERED = "ascend_gumbel_unfiltered"


class AscendGumbelSamplingBackend(AscendFullSamplingBackend):
    """Use identical target draws for ordinary decoding and chain verification."""

    # The fused CDF verifier owns the deferred NaN audit. Gumbel needs
    # sanitized, materialized scores before it draws any targets.
    @property
    def _use_mega_verify(self) -> bool:
        return False

    def __init__(self, config: SamplingBackendConfig) -> None:
        if config.enable_speculative_sampling:
            raise ValueError("ascend_gumbel requires target-only verification")
        super().__init__(config)
        self._unfiltered = False

    def _prepare_step_hook(self, num_tokens_per_req, bs, request_pool_indices):
        # The counter is derived from the input frontier, no CPU coin refill.
        pass

    def slot_state_rows(self, slot: int) -> list[torch.Tensor]:
        return [
            pool[slot]
            for pool in (
                self._temperature_pool,
                self._top_k_pool,
                self._top_p_pool,
                self._min_p_pool,
                self._seed_pool,
                self._counts,
                self._logit_bias,
                self._has_logit_bias,
                self._rep_pen_pool,
                self._freq_pen_pool,
                self._pres_pen_pool,
            )
        ]

    def prepare_step(
        self,
        admission_ids: Sequence[int],
        request_pool_indices: list[int],
        sampling_params_list: list[SamplingParams],
        num_tokens_per_req: int = 1,
    ) -> None:
        super().prepare_step(
            admission_ids,
            request_pool_indices,
            sampling_params_list,
            num_tokens_per_req,
        )
        self._unfiltered = all(
            sp.top_k == _TOP_K_DISABLED and sp.top_p == 1 and sp.min_p == 0
            for sp in sampling_params_list
        )

    def cuda_graph_capture_variants(self, num_tokens_per_req: int) -> tuple[str, ...]:
        return (CUDA_GRAPH_VARIANT_DEFAULT, _UNFILTERED)

    def prepare_capture_variant(
        self, bs: int, num_tokens_per_req: int, variant: str
    ) -> None:
        if variant not in self.cuda_graph_capture_variants(num_tokens_per_req):
            raise ValueError(f"Unknown Ascend Gumbel variant {variant}")
        self._unfiltered = variant == _UNFILTERED
        self.prepare_capture(bs, num_tokens_per_req)

    def cuda_graph_replay_variant(self, num_tokens_per_req: int) -> str:
        return _UNFILTERED if self._unfiltered else CUDA_GRAPH_VARIANT_DEFAULT

    def _targets(self, logits, sampling_info, slots, candidates):
        width = 1 if candidates is None else candidates.shape[1]
        scores = self._prepare_scores(logits, slots, candidates)
        if not self._unfiltered:
            _, k, p, minimum = self._gather_sampling_scalars(
                slots, num_tokens_per_req=width
            )
            # Keep the scaled logits on the retained support. Unfiltered rows
            # in a mixed batch must get exactly the same scores as when alone.
            probs = self._filter_probs(scores, k, p, minimum)
            filtered = (k != _TOP_K_DISABLED) | (p < 1) | (minimum > 0)
            scores = scores.masked_fill(filtered[:, None] & (probs == 0), -torch.inf)
        # Prepare offsets for the original batch. DP-local slots may be a
        # padded slice of that batch and still address the same request pool.
        offsets = self._prepare_sampling_offsets(sampling_info)
        return gumbel_sample(scores, slots, self._seed_pool, offsets, width=width)

    def _draw(self, logits, sampling_info, sampled) -> None:
        sampled.copy_(
            self._targets(logits, sampling_info, sampling_info.req_pool_indices, None)
        )

    def _verify_rows(
        self,
        logits,
        sampling_info,
        pool_indices_local,
        candidates_i32,
        coins,
        final_coins,
        predict_local,
        accept_index_local,
        accept_length_local,
    ) -> None:
        targets = self._targets(
            logits, sampling_info, pool_indices_local, candidates_i32
        )
        # The native verifier only writes the accepted prefix and bonus.
        # Keep the other IDs valid for logprob gathering and zero-weight counts.
        predict_local.copy_(targets)
        verify_chain_greedy(
            predict_local,
            accept_index_local,
            accept_length_local,
            candidates_i32,
            targets.view_as(candidates_i32),
        )
        accept_length_local.add_(1)
