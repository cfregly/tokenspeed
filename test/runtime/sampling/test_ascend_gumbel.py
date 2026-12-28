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

"""Per-request Ascend target draws against independent Philox4x32-10."""

import numpy as np
import pytest
import torch

pytest.importorskip("torch_npu")
pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="requires NPU")


def _first_word(seed, counter):
    mask = (1 << 32) - 1
    a, b, c, d = counter & mask, counter >> 32, 0, 0
    key, high = seed & mask, (seed >> 32) & mask
    for _ in range(10):
        left = a * 0xD2511F53
        right = c * 0xCD9E8D57
        a, b = (right >> 32) ^ b ^ key, right & mask
        c, d = (left >> 32) ^ d ^ high, left & mask
        key = (key + 0x9E3779B9) & mask
        high = (high + 0xBB67AE85) & mask
    return a


def _reference(seed, position, logits):
    key = _first_word(seed, position)
    words = np.array([_first_word(key, i) for i in range(len(logits))], dtype=np.uint32)
    folded = np.minimum(words, ~words).astype(np.float32)
    u = np.maximum(folded * np.float32(4.6566127342e-10), np.float32(1e-7))
    return int(np.argmax(logits - np.log(-np.log(u))))


def _backend(vocab):
    from tokenspeed.runtime.sampling.backends.ascend_gumbel import (
        AscendGumbelSamplingBackend,
    )
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig

    return AscendGumbelSamplingBackend(
        SamplingBackendConfig(
            max_bs=3,
            max_req_pool_size=4,
            max_draft_tokens_per_req=8,
            vocab_size=vocab,
            synthetic_acceptance_length=None,
            enable_speculative_sampling=False,
            sampling_stream="per-request",
            logprob_order="torch",
            device="npu",
            enable_tp_sync=False,
            enable_packed_verify=False,
            enable_output_logprobs=True,
        )
    )


@torch.inference_mode()
def test_philox_partial_block_and_high_words():
    from tokenspeed_kernel.ops.sampling.ascend import gumbel_sample

    seeds = [3, 3 + (1 << 49), 3]
    positions = [7, 7, 7 + (1 << 35)]
    x = np.linspace(-1, 1, 2061, dtype=np.float32)
    expected = [_reference(s, p, x) for s, p in zip(seeds, positions)]
    sampled = gumbel_sample(
        torch.tensor(x, device="npu").repeat(3, 1),
        torch.arange(3, device="npu"),
        torch.tensor(seeds, device="npu"),
        torch.tensor(positions, device="npu"),
        width=1,
    )
    assert sampled.cpu().tolist() == expected


@torch.inference_mode()
def test_prefill_reorder_filters_and_slot_reuse():
    from tokenspeed.runtime.layers.logits_processor_output import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams

    x = np.linspace(-1, 1, 2048, dtype=np.float32)
    backend = _backend(len(x))
    params = [
        SamplingParams(seed=102, temperature=0.5),
        SamplingParams(seed=77, top_k=1),
        SamplingParams(seed=11, top_k=2, top_p=0.9, min_p=0.1),
    ]
    backend.prepare_step([11, 12, 13], [2, 1, 3], params)
    info = SamplingBatchInfo(
        req_pool_indices=torch.tensor([2, 1, 3], device="npu"),
        valid_cache_lengths=torch.tensor(
            [0, 1, 16, 0, 0], dtype=torch.int32, device="npu"
        ),
        extend_lengths=torch.tensor([24], dtype=torch.int32, device="npu"),
    )
    output = LogitsProcessorOutput(
        next_token_logits=torch.tensor(x, device="npu").repeat(3, 1)
    )
    ids, _ = backend.sample(output, info)
    expected = _reference(102, 40, x * 2)
    assert ids.cpu().tolist()[:2] == [expected, 2047]
    assert ids[2].item() in (2046, 2047)
    info.req_pool_indices = info.req_pool_indices[:1]
    info.extend_lengths = None
    info.valid_cache_lengths[2] = 39
    output.next_token_logits = output.next_token_logits[:1]
    backend.prepare_step([11], [2], params[:1])
    assert backend.sample(output, info)[0].item() == expected
    backend.prepare_step([14], [2], [SamplingParams(seed=17)])
    assert backend.sample(output, info)[0].item() == _reference(17, 40, x)
    assert backend._counts[2].sum().item() == 1


@pytest.mark.parametrize("filtered", [False, True])
@torch.inference_mode()
def test_w8_graph_replay_and_accepted_history(filtered):
    from tokenspeed.runtime.layers.logits_processor_output import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams

    x = np.linspace(-1, 1, 2048, dtype=np.float32)
    backend = _backend(len(x))
    params = [
        SamplingParams(seed=73),
        SamplingParams(seed=11, top_k=1 if filtered else -1),
    ]
    backend.prepare_step([11, 12], [3, 1], params, 8)
    info = SamplingBatchInfo(
        req_pool_indices=torch.tensor([3, 1], device="npu"),
        valid_cache_lengths=torch.tensor(
            [0, 100, 0, 20, 0], device="npu", dtype=torch.int32
        ),
    )
    output = LogitsProcessorOutput(
        next_token_logits=torch.tensor(x, device="npu").bfloat16().repeat(16, 1)
    )
    x = output.next_token_logits[0].cpu().float().numpy()
    candidates = torch.zeros((2, 8), dtype=torch.int32, device="npu")

    def run():
        return backend.verify(output, info, candidates, tree=None)

    run()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        ids, lengths = run()
    for frontier in (20, 64):
        info.valid_cache_lengths[3] = frontier
        expected = [_reference(73, frontier + 1 + i, x) for i in range(8)]
        candidates[0, 1:] = torch.tensor(expected[:-1], device="npu")
        candidates[1, 1] = -1
        backend._counts.zero_()
        graph.replay()
        assert lengths.cpu().tolist() == [8, 1]
        assert ids[:8].cpu().tolist() == expected
        assert ids[8].item() == (
            int(x.argmax()) if filtered else _reference(11, 101, x)
        )
        assert backend._counts.sum(1).cpu().tolist() == [0, 1, 0, 8, 0]
        assert torch.isfinite(output.next_token_logprobs.cpu()).all()
        candidates[0, 4] = -1
        graph.replay()
        assert lengths.cpu().tolist() == [4, 1]
        assert ids[:4].cpu().tolist() == expected[:4]


@torch.inference_mode()
def test_fp32_gumbel_upper_endpoint_and_lower_clamp():
    from tokenspeed_kernel.ops.sampling.ascend import gumbel_sample

    # With seed 777 and position 371 the two noises are 16.636 and -2.593.
    # A uniform rounded to 1 would let token 77744 win both rows.
    # At position 185 the second uniform is 1.58e-8. Clamping it to 1e-7
    # narrows the noise difference from 14.753 to 14.645.
    scores = torch.full((4, 163840), -torch.inf)
    scores[:2, 120763] = 0
    scores[:2, 77744] = torch.tensor([-19.2, -19.5])
    scores[2:, 150654] = 0
    scores[2:, 87878] = torch.tensor([-14.6, -14.7])
    sampled = gumbel_sample(
        scores.npu(),
        torch.arange(4, device="npu"),
        torch.full((4,), 777, dtype=torch.int64, device="npu"),
        torch.tensor([371, 371, 185, 185], device="npu"),
        width=1,
    )
    assert sampled.cpu().tolist() == [77744, 120763, 87878, 150654]


@torch.inference_mode()
def test_slot_restore_moves_seed_and_penalty_history():
    from tokenspeed.runtime.layers.logits_processor_output import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams

    backend = _backend(2048)
    params = SamplingParams(seed=123456789, frequency_penalty=10.0)
    backend.prepare_step([9], [1], [params])
    output = LogitsProcessorOutput(
        next_token_logits=torch.zeros((1, 2048), device="npu")
    )
    info = SamplingBatchInfo(
        req_pool_indices=torch.tensor([1], device="npu"),
        valid_cache_lengths=torch.zeros(5, dtype=torch.int32, device="npu"),
    )
    first = backend.sample(output, info)[0].item()
    image = torch.empty(backend.slot_state_bytes(), dtype=torch.uint8, pin_memory=True)
    backend.export_slot_state(1, image, None, admission_id=9)
    torch.npu.synchronize()
    expected = backend.sample(output, info)[0].item()
    assert first != expected
    backend.import_slot_state(3, image, None, admission_id=9)
    backend.prepare_step([9], [3], [params])
    info.req_pool_indices.fill_(3)
    assert backend.sample(output, info)[0].item() == expected
    assert backend._counts[3, first].item() == 1
