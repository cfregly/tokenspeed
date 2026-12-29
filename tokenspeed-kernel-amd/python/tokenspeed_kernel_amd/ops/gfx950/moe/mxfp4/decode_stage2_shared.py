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


"""Share each 32-row intermediate tile across four W2 output subgroups."""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.attention._common import async_copy_layout
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.decode_common import (
    _cdna4_swizzled_mxfp4_scale_offset,
    _direct_mxfp4_mfma,
    _direct_mxfp4_mfma_layouts,
    _gluon_dot_preshuffled_w_offset,
)


@gluon.constexpr_function
def _activation_layout(dot):
    return gl.amd.cdna4.compute_efficient_padded_shared_layout(
        dot, [32, 256], gl.uint8, is_k_contig=True
    )


@gluon.jit
def _issue_activation(tile, dest, ptr, base, valid):
    gl.amd.cdna4.async_copy.buffer_load_to_shared(
        dest=dest, ptr=ptr, offsets=base + tile * 256, mask=valid
    )
    gl.amd.cdna4.async_copy.commit_group()


@gluon.jit
def _load_operands(
    tile,
    bk,
    bsk,
    weight,
    weight_scale,
    weight_base,
    weight_scale_base,
    ncols,
    scale_cols,
    scale_stride0,
    scale_stride1,
    nphys,
    activation_scale,
    offs,
    valid_scales,
    scale_layout,
):
    # Within each group of eight scales, a word contains bytes for positions
    # i and i+4. Join the pair, then recover the order expected by MFMA.
    pair: gl.constexpr = _direct_mxfp4_mfma_layouts(32, 64, 8, gl.num_warps())[4]
    rows = gl.convert_layout(scale_cols.reshape((64,)), gl.SliceLayout(1, pair))
    cols = gl.arange(0, 8, layout=gl.SliceLayout(0, pair))
    offsets = _cdna4_swizzled_mxfp4_scale_offset(
        weight_scale_base,
        rows[:, None],
        tile * 16 + cols[None, :] + cols[None, :] // 4 * 4,
        scale_stride0,
        scale_stride1,
    ).to(gl.int32)
    words = gl.amd.cdna4.buffer_load(
        ptr=weight_scale.to(gl.pointer_type(gl.uint32), bitcast=True),
        offsets=offsets // 4,
    )
    words = words >> ((offsets % 4) * 8)
    pairs = gl.join(words.to(gl.uint8), (words >> 16).to(gl.uint8))
    scales = gl.permute(pairs.reshape((64, 2, 4, 2)), [0, 1, 3, 2])
    weight_scale_offsets = _cdna4_swizzled_mxfp4_scale_offset(
        weight_scale_base, scale_cols, tile * 16 + bsk, scale_stride0, scale_stride1
    )
    b_scale = gl.convert_layout(
        scales.reshape((64, 16)), weight_scale_offsets.type.layout
    )
    # One K512 tile advances by 16 scales across a 32-row panel.
    activation_offsets = (offs + tile * 512).to(gl.int32)
    activation_words = gl.amd.cdna4.buffer_load(
        ptr=activation_scale.to(gl.pointer_type(gl.uint32), bitcast=True),
        offsets=activation_offsets // 4,
        mask=valid_scales,
        other=0x7F7F7F7F,
    )
    activation_words = activation_words >> ((activation_offsets % 4) * 8)
    activation_pairs = gl.join(
        activation_words.to(gl.uint8), (activation_words >> 16).to(gl.uint8)
    )
    activation_scales = gl.permute(
        activation_pairs.reshape((32, 2, 4, 2)), [0, 1, 3, 2]
    )
    a_scale = gl.convert_layout(
        activation_scales.reshape((32, 16)), scale_layout.type.layout
    )
    weight_offsets = _gluon_dot_preshuffled_w_offset(
        weight_base, tile * 256 + bk, ncols, nphys
    )
    b = gl.amd.cdna4.buffer_load(
        ptr=weight,
        offsets=gl.max_contiguous(
            gl.multiple_of(weight_offsets.to(gl.int32), [16, 1]), [16, 1]
        ),
        cache=".cs",
    )
    return a_scale, b, b_scale


@gluon.jit
def _shared_stage2_k_loop(
    acc,
    bk,
    bsk,
    scale_layout,
    x_ptr,
    x_scale_ptr,
    w_ptr,
    w_scale_ptr,
    x_row_off,
    w_expert_off,
    s_expert_off,
    n_cols,
    n_cols_s,
    x_scale_row,
    stride_xslin,
    stride_xsnb,
    stride_slin,
    stride_snb,
    N_PHYS,
    count,
):
    """Queue the next 512 K elements while the current tile is consumed."""
    dot: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=acc.type.layout, k_width=16
    )
    layout: gl.constexpr = _activation_layout(dot)
    copy: gl.constexpr = async_copy_layout(layout, 16, 4)
    ring = gl.allocate_shared_memory(gl.uint8, [2, 32, 256], layout=layout)
    rows = gl.convert_layout(
        x_row_off.reshape((32,)).to(gl.int32), gl.SliceLayout(1, copy)
    )[:, None]
    base = rows + gl.arange(0, 256, layout=gl.SliceLayout(0, copy))[None, :]
    valid = gl.arange(0, 32, layout=gl.SliceLayout(1, copy))[:, None] < count
    pair: gl.constexpr = _direct_mxfp4_mfma_layouts(32, 64, 8, gl.num_warps())[3]
    sx = gl.convert_layout(x_scale_row.reshape((32,)), gl.SliceLayout(1, pair))[:, None]
    ks = gl.arange(0, 8, layout=gl.SliceLayout(0, pair))[None, :]
    valid_scales = gl.arange(0, 32, layout=gl.SliceLayout(1, pair))[:, None] < count
    scale_offsets = _cdna4_swizzled_mxfp4_scale_offset(
        0, sx, ks + ks // 4 * 4, stride_xslin, stride_xsnb
    )
    args = (
        bk,
        bsk,
        w_ptr,
        w_scale_ptr,
        w_expert_off,
        s_expert_off,
        n_cols,
        n_cols_s,
        stride_slin,
        stride_snb,
        N_PHYS,
        x_scale_ptr,
        scale_offsets,
        valid_scales,
        scale_layout,
    )
    # One committed copy group per tile. Wait for the older group before
    # reading its slot and drain the remaining group on the final tile.
    _issue_activation(0, ring.index(0), x_ptr, base, valid)
    activation_scale, b, bs = _load_operands(0, *args)
    for i in range(7):
        _issue_activation(i + 1, ring.index((i + 1) % 2), x_ptr, base, valid)
        next_scale, next_weight, next_weight_scale = _load_operands(i + 1, *args)
        gl.amd.cdna4.async_copy.wait_group(1)
        a = ring.index(i % 2).load(dot)
        acc = _direct_mxfp4_mfma(acc, a, b, activation_scale, bs)
        activation_scale, b, bs = next_scale, next_weight, next_weight_scale
    gl.amd.cdna4.async_copy.wait_group(0)
    return _direct_mxfp4_mfma(acc, ring.index(1).load(dot), b, activation_scale, bs)
