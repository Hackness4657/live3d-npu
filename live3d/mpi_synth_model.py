"""Pure-NPU Multi-Plane Image (MPI) Stereo Synthesizer for AMD XDNA 2 (BF16).

Every operator in this graph is strictly chosen from Ryzen AI Software 1.9.0's
verified BF16 NPU operator list:
  - Resize, AveragePool, Add, Sub, Mul, Div, Exp, ReduceMax, ReduceSum,
    Max, Min, Pad, Slice, Concat
(Explicitly avoids Clip and Softmax which are not marked BF16=Y in Ryzen AI 1.9.0.)

Pipeline inside a single NPU ONNX graph:
  1. Fast Guided Filter (edge-aware upsampling of low-res disparity guided by RGB luma)
  2. Soft Multi-Plane Decomposition (front-to-back disparity layers)
  3. Static horizontal Pad+Slice plane shifts for Left and Right eyes
  4. Front-to-back Porter-Duff Over compositing (exact foreground occlusion)
  5. Background-priority disocclusion hole fill (no foreground stretching)
  6. Horizontal Concat -> Full-SBS [1, 3, H, 2*W] output directly from NPU
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def bf16_clamp(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    """Clamp using Min/Max (both BF16=Y) instead of Clip."""
    return torch.minimum(torch.maximum(x, torch.tensor(lo, dtype=x.dtype)), torch.tensor(hi, dtype=x.dtype))


def bf16_softmax_dim1(logits: torch.Tensor) -> torch.Tensor:
    """Numerically stable Softmax along dim=1 using ReduceMax/Sub/Exp/ReduceSum/Div (all BF16=Y)."""
    m = torch.amax(logits, dim=1, keepdim=True)
    e = torch.exp(logits - m)
    return e / (torch.sum(e, dim=1, keepdim=True) + 1e-6)


def shift_horizontal(x: torch.Tensor, shift_px: int, width: int) -> torch.Tensor:
    """Static horizontal shift using Pad + Slice (both BF16=Y, zero dynamic indexing).

    Positive shift_px moves content to the RIGHT; negative moves content to the LEFT.
    """
    if shift_px == 0:
        return x
    if shift_px > 0:
        # Pad left with shift_px zeros, slice [0 : width]
        padded = F.pad(x, (shift_px, 0, 0, 0), mode="constant", value=0.0)
        return padded[:, :, :, :width]
    else:
        s = -shift_px
        # Pad right with s zeros, slice [s : s + width]
        padded = F.pad(x, (0, s, 0, 0), mode="constant", value=0.0)
        return padded[:, :, :, s : s + width]


class FastGuidedUpsamplerNPU(nn.Module):
    """Edge-aware guided upsampling using only Resize + AveragePool + elementwise ops."""

    def __init__(self, out_h: int, out_w: int, radius: int = 4, eps: float = 1e-3) -> None:
        super().__init__()
        self.out_h = out_h
        self.out_w = out_w
        k = 2 * radius + 1
        self.box = nn.AvgPool2d(kernel_size=k, stride=1, padding=radius, count_include_pad=False)
        self.eps = eps

    def forward(self, rgb: torch.Tensor, disp_lo: torch.Tensor) -> torch.Tensor:
        # RGB luminance guide: [1, 1, H, W]
        guide = (
            rgb[:, 0:1, :, :] * 0.299
            + rgb[:, 1:2, :, :] * 0.587
            + rgb[:, 2:3, :, :] * 0.114
        )
        p = F.interpolate(disp_lo, size=(self.out_h, self.out_w), mode="bilinear", align_corners=False)

        mean_i = self.box(guide)
        mean_p = self.box(p)
        mean_ip = self.box(guide * p)
        cov_ip = mean_ip - mean_i * mean_p

        mean_ii = self.box(guide * guide)
        var_i = mean_ii - mean_i * mean_i

        a = cov_ip / (var_i + self.eps)
        b = mean_p - a * mean_i

        mean_a = self.box(a)
        mean_b = self.box(b)
        q = mean_a * guide + mean_b
        return bf16_clamp(q, 0.0, 1.0)


class NPUStereoSynthesizer(nn.Module):
    """End-to-End Pure-NPU 2D-to-3D Full-SBS Synthesizer (Depth-Guided MPI Compositing).

    Inputs:
        rgb:     [1, 3, H, W] float32 in [0, 1]
        disp_lo: [1, 1, D_H, D_W] float32 in [0, 1], where:
                   0.5 = zero-disparity screen plane (convergence)
                   1.0 = max foreground pop-out (+max_shift_px)
                   0.0 = max background recess  (-max_shift_px)
    Output:
        sbs_rgb: [1, 3, H, 2*W] float32 in [0, 1] (Left | Right Full-SBS)
    """

    def __init__(
        self,
        out_h: int = 600,
        out_w: int = 960,
        num_planes: int = 13,
        max_shift_px: int = 12,
        sharpness: float = 420.0,
    ) -> None:
        super().__init__()
        self.out_h = out_h
        self.out_w = out_w
        self.num_planes = num_planes
        self.max_shift_px = max_shift_px
        # sharpness=420 with 13 planes achieves clean 2-plane sub-pixel blending at midpoints
        # while suppressing 3rd-plane weight (<0.3%) so Windows desktop UI text never ghosts!
        self.sharpness = sharpness

        self.guided = FastGuidedUpsamplerNPU(out_h=out_h, out_w=out_w, radius=3, eps=1.5e-3)
        # Background low-pass fill for residual disocclusion holes
        self.bg_blur = nn.AvgPool2d(kernel_size=9, stride=1, padding=4, count_include_pad=False)

        # Plane centers evenly spaced from 0.0 (farthest) to 1.0 (closest)
        centers = torch.linspace(0.0, 1.0, num_planes).view(1, num_planes, 1, 1)
        self.register_buffer("plane_centers", centers)

        # Integer pixel shifts per plane for Left Eye:
        # Closer object (center > 0.5) shifts RIGHT (+px) in Left Eye, LEFT (-px) in Right Eye.
        shifts_left = [int(round((float(c) - 0.5) * 2.0 * max_shift_px)) for c in centers.view(-1)]
        self.shifts_left = shifts_left

    def _synthesize_eye(
        self,
        rgb: torch.Tensor,
        weights: torch.Tensor,
        bg_fallback: torch.Tensor,
        eye_sign: int,
    ) -> torch.Tensor:
        """Composite planes front-to-back (m = M-1 down to 0) via Porter-Duff Over.

        eye_sign = +1 for Left Eye, -1 for Right Eye.
        """
        acc_rgb = rgb * 0.0
        acc_alpha = weights[:, 0:1, :, :] * 0.0

        # Front-to-back: closest plane first -> automatic foreground occlusion!
        for m in range(self.num_planes - 1, -1, -1):
            w_m = weights[:, m : m + 1, :, :]
            shift_px = eye_sign * self.shifts_left[m]

            w_shifted = shift_horizontal(w_m, shift_px, self.out_w)
            rgb_shifted = shift_horizontal(rgb * w_m, shift_px, self.out_w)

            transmittance = bf16_clamp(1.0 - acc_alpha, 0.0, 1.0)
            acc_rgb = acc_rgb + transmittance * rgb_shifted
            acc_alpha = acc_alpha + transmittance * w_shifted

        # Any uncovered gap (1 - acc_alpha) is filled from background-weighted fallback
        rem = bf16_clamp(1.0 - acc_alpha, 0.0, 1.0)
        out = acc_rgb + rem * bg_fallback
        return bf16_clamp(out, 0.0, 1.0)

    def forward(self, rgb: torch.Tensor, disp_lo: torch.Tensor) -> torch.Tensor:
        # 1. Edge-aligned high-res disparity on NPU
        disp = self.guided(rgb, disp_lo)  # [1, 1, H, W]

        # 2. Soft assignment to M disparity planes
        diff = disp - self.plane_centers  # [1, M, H, W]
        logits = -(diff * diff) * self.sharpness
        weights = bf16_softmax_dim1(logits)  # [1, M, H, W]

        # 3. Background-priority fallback color for residual disocclusion holes
        # Emphasize farther pixels (1 - disp)^2 so foreground color never bleeds into holes
        bg_w = (1.0 - disp) * (1.0 - disp) + 0.05
        bg_fallback = self.bg_blur(rgb * bg_w) / (self.bg_blur(bg_w) + 1e-5)

        # 4. Synthesize Left Eye (+1) and Right Eye (-1)
        left_eye = self._synthesize_eye(rgb, weights, bg_fallback, eye_sign=1)
        right_eye = self._synthesize_eye(rgb, weights, bg_fallback, eye_sign=-1)

        # 5. Horizontal Full-SBS output [1, 3, H, 2*W]
        return torch.cat([left_eye, right_eye], dim=3)
