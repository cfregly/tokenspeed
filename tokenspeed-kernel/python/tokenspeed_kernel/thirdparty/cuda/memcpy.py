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

"""CUDA runtime asynchronous DMA wrappers (``cudaMemcpyBatchAsync`` / ``cudaMemcpyAsync``)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import torch

RangeExpander = Callable[[int], tuple[Sequence[int], Sequence[int], Sequence[int]]]


@dataclass(slots=True)
class _CudaMemcpyRuntime:
    """Cached ``cuda.bindings.runtime`` handles and pre-built batch attributes."""

    cudart: object
    cuda_success: object
    invalid_value_err: object
    unsupported_batch_errs: frozenset[object]
    kind_d2h: object
    kind_h2d: object
    memcpy_async: Callable
    batch_memcpy_async: Callable | None
    batch_attrs: list | None
    get_last_error: Callable | None
    batch_supported: bool


_RUNTIME: _CudaMemcpyRuntime | None = None
_RUNTIME_LOAD_TRIED = False


def _build_runtime(cudart) -> _CudaMemcpyRuntime:
    err_enum = cudart.cudaError_t
    unsupported_batch_errs = frozenset(
        code
        for name in ("cudaErrorNotSupported", "cudaErrorCallRequiresNewerDriver")
        if (code := getattr(err_enum, name, None)) is not None
    )
    batch_fn = getattr(cudart, "cudaMemcpyBatchAsync", None)
    attr_cls = getattr(cudart, "cudaMemcpyAttributes", None)
    batch_attrs = None
    if batch_fn is not None and attr_cls is not None:
        attr = attr_cls()
        if hasattr(attr, "srcAccessOrder") and hasattr(
            cudart, "cudaMemcpySrcAccessOrder"
        ):
            attr.srcAccessOrder = (
                cudart.cudaMemcpySrcAccessOrder.cudaMemcpySrcAccessOrderStream
            )
        if hasattr(attr, "flags") and hasattr(cudart, "cudaMemcpyFlags"):
            attr.flags = cudart.cudaMemcpyFlags.cudaMemcpyFlagPreferOverlapWithCompute
        batch_attrs = [attr]
    return _CudaMemcpyRuntime(
        cudart=cudart,
        cuda_success=err_enum.cudaSuccess,
        invalid_value_err=err_enum.cudaErrorInvalidValue,
        unsupported_batch_errs=unsupported_batch_errs,
        kind_d2h=cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost,
        kind_h2d=cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
        memcpy_async=cudart.cudaMemcpyAsync,
        batch_memcpy_async=batch_fn,
        batch_attrs=batch_attrs,
        get_last_error=getattr(cudart, "cudaGetLastError", None),
        batch_supported=batch_fn is not None and batch_attrs is not None,
    )


def _load_cuda_runtime() -> _CudaMemcpyRuntime | None:
    global _RUNTIME, _RUNTIME_LOAD_TRIED
    if not _RUNTIME_LOAD_TRIED:
        _RUNTIME_LOAD_TRIED = True
        try:
            import cuda.bindings.runtime as cudart
        except ImportError:
            _RUNTIME = None
        else:
            _RUNTIME = _build_runtime(cudart)
    return _RUNTIME


def is_cuda_memcpy_available() -> bool:
    """Return whether ``cuda.bindings.runtime`` is importable in this process."""
    return _load_cuda_runtime() is not None


def _clear_last_error(rt: _CudaMemcpyRuntime) -> None:
    if rt.get_last_error is not None:
        rt.get_last_error()


def _cuda_memcpy_one(
    rt: _CudaMemcpyRuntime,
    dst: int,
    src: int,
    size: int,
    kind: object,
    stream_ptr: int,
):
    res = rt.memcpy_async(dst, src, size, kind, stream_ptr)
    return res[0] if isinstance(res, tuple) else res


def cuda_memcpy_batch_async(
    *,
    dst_addrs: Sequence[int],
    src_addrs: Sequence[int],
    sizes: Sequence[int],
    direction: Literal["d2h", "h2d"],
    device: torch.device,
    stream,
    expand_range: RangeExpander | None,
) -> bool:
    """Enqueue asynchronous CUDA DMA via ``cudaMemcpyBatchAsync`` or ``cudaMemcpyAsync``.

    Handles both CUDA 12.8/12.9 ``(err, fail_idx)`` and CUDA 13.0+ ``(err,)``
    batch return signatures and downgrades transparently when the host driver
    does not support batch memcpy. When ``expand_range`` is provided (meaning
    ``sizes`` holds coalesced spans), a ``cudaErrorInvalidValue`` caused by an
    unannounced ``cudaHostRegister`` boundary clears the thread-local CUDA
    error and either returns ``False`` (on batch failure, so the caller retries
    uncoalesced ranges once) or expands only the failing range in place.

    Returns:
        ``True`` if the transfers were submitted through ``cuda.bindings.runtime``,
        or ``False`` if ``cuda.bindings.runtime`` is unavailable or a coalesced
        batch call requires an uncoalesced retry.
    """
    rt = _load_cuda_runtime()
    if rt is None:
        return False

    count = len(sizes)
    if len(dst_addrs) != count or len(src_addrs) != count:
        raise ValueError("dst_addrs, src_addrs, and sizes must have equal length")
    if direction not in ("d2h", "h2d"):
        raise ValueError(f"unknown CUDA memcpy direction {direction!r}")
    if count == 0:
        return True

    with torch.cuda.device(device):
        active_stream = (
            stream if stream is not None else torch.cuda.current_stream(device)
        )
        stream_ptr = int(active_stream.cuda_stream)

        if rt.batch_supported and count > 1 and stream_ptr != 0:
            try:
                res = rt.batch_memcpy_async(
                    dst_addrs,
                    src_addrs,
                    sizes,
                    count,
                    rt.batch_attrs,
                    [0],
                    1,
                    stream_ptr,
                )
            except TypeError:
                rt.batch_supported = False
            else:
                if isinstance(res, tuple):
                    err = res[0]
                    fail_idx = res[1] if len(res) > 1 else None
                else:
                    err = res
                    fail_idx = None
                if err == rt.cuda_success:
                    return True
                if err in rt.unsupported_batch_errs:
                    _clear_last_error(rt)
                    rt.batch_supported = False
                elif expand_range is not None and err == rt.invalid_value_err:
                    _clear_last_error(rt)
                    return False
                else:
                    fail_suffix = (
                        f" (fail_idx={fail_idx})" if fail_idx is not None else ""
                    )
                    raise RuntimeError(
                        f"cudaMemcpyBatchAsync failed: {err}{fail_suffix}"
                    )

        kind = rt.kind_d2h if direction == "d2h" else rt.kind_h2d
        for index, (dst, src, size) in enumerate(
            zip(dst_addrs, src_addrs, sizes, strict=True)
        ):
            err = _cuda_memcpy_one(rt, dst, src, size, kind, stream_ptr)
            if err == rt.cuda_success:
                continue
            if expand_range is not None and err == rt.invalid_value_err:
                _clear_last_error(rt)
                sub_dsts, sub_srcs, sub_sizes = expand_range(index)
                if len(sub_sizes) <= 1 or sum(sub_sizes) != size:
                    raise RuntimeError(f"cudaMemcpyAsync failed: {err}")
                for s_dst, s_src, s_size in zip(
                    sub_dsts, sub_srcs, sub_sizes, strict=True
                ):
                    sub_err = _cuda_memcpy_one(
                        rt, s_dst, s_src, s_size, kind, stream_ptr
                    )
                    if sub_err != rt.cuda_success:
                        raise RuntimeError(f"cudaMemcpyAsync failed: {sub_err}")
                continue
            raise RuntimeError(f"cudaMemcpyAsync failed: {err}")
    return True


__all__ = [
    "cuda_memcpy_batch_async",
    "is_cuda_memcpy_available",
]
