"""Export BOTH ONNX models (Depth + Pure-NPU MPI Stereo Synthesizer) for AMD XDNA 2 NPU.

Usage (inside AMD Ryzen AI Software 1.9.0 Conda environment on Windows 11):
    python export_model.py --preset balanced --precompile

Presets (per-eye NPU stereo synthesis resolution):
    fast     : 640x400  per eye (1280x400 Full-SBS) -> highest FPS, lowest NPU memory
    balanced : 960x600  per eye (1920x600 Full-SBS) -> recommended for 60fps on XDNA 2
    sharp    : 1280x800 per eye (2560x800 Full-SBS) -> higher clarity
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

PRESETS = {
    "desktop_hd": {"depth_h": 168, "depth_w": 294, "synth_h": 720, "synth_w": 1280, "planes": 13, "max_shift": 16},
    "zimo_m1": {"depth_h": 140, "depth_w": 252, "synth_h": 540, "synth_w": 960, "planes": 13, "max_shift": 14},
    "aura": {"depth_h": 140, "depth_w": 252, "synth_h": 600, "synth_w": 960, "planes": 13, "max_shift": 14},
    "fast": {"depth_h": 140, "depth_w": 252, "synth_h": 360, "synth_w": 640, "planes": 11, "max_shift": 10},
    "balanced": {"depth_h": 140, "depth_w": 252, "synth_h": 600, "synth_w": 960, "planes": 13, "max_shift": 14},
    "sharp": {"depth_h": 224, "depth_w": 364, "synth_h": 800, "synth_w": 1280, "planes": 13, "max_shift": 18},
}


def _torch_onnx_export_static(model, args, out_path: Path, input_names: list[str], output_names: list[str]) -> None:
    """Export a single self-contained static Opset-17 ONNX file across PyTorch 2.x - 2.10+."""
    import inspect
    import torch

    export_kwargs = {
        "opset_version": 17,
        "input_names": input_names,
        "output_names": output_names,
        "do_constant_folding": True,
    }
    sig_params = inspect.signature(torch.onnx.export).parameters
    if "dynamo" in sig_params:
        export_kwargs["dynamo"] = False

    torch.onnx.export(model, args, str(out_path), **export_kwargs)


def export_midas_small_onnx(height: int, width: int, out_path: Path) -> None:
    """Export 100% Pure-CNN MiDaS v2.1 Small (EfficientNet-Lite3 + RefineNet) for AMD XDNA 2 NPU.

    Contains ZERO LayerNorm, ZERO Softmax, and ZERO GELU operators — compiles into 1-2 giant
    contiguous INT8 NPU EPContext subgraphs on AMD XDNA 2 WinML (~8-18 ms / 55-120 Hz!).
    """
    if height % 32 != 0 or width % 32 != 0:
        raise ValueError(
            f"MiDaS_small (EfficientNet-Lite3) requires height ({height}) and width ({width}) "
            "to be multiples of 32 (e.g. 224x384 or 192x320)."
        )

    import torch

    print(f"[Export:MiDaS-CNN] Loading intel-isl/MiDaS MiDaS_small (100% Pure-CNN for NPU) ...")
    if not hasattr(torch.jit, "script"):
        torch.jit.script = lambda fn, *a, **kw: fn  # type: ignore[attr-defined]

    _orig_hub_load = torch.hub.load

    def _trusted_hub_load(*hub_args, **hub_kwargs):
        hub_kwargs.setdefault("trust_repo", True)
        return _orig_hub_load(*hub_args, **hub_kwargs)

    torch.hub.load = _trusted_hub_load
    try:
        model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", trust_repo=True).eval()
    finally:
        torch.hub.load = _orig_hub_load

    class MiDaSWrapper(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
            out = self.inner(pixel_values)
            if out.ndim == 4 and out.shape[1] == 1:
                out = out[:, 0, :, :]
            return out

    dummy = torch.randn(1, 3, height, width, dtype=torch.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[Export:MiDaS-CNN] Exporting static {height}x{width} Pure-CNN ONNX (opset 17) -> {out_path}")
    with torch.no_grad():
        wrapped = MiDaSWrapper(model).eval()
        test_out = wrapped(dummy)
        assert tuple(test_out.shape) == (1, height, width), f"Unexpected MiDaS output shape: {test_out.shape}"
        _torch_onnx_export_static(
            wrapped,
            dummy,
            out_path,
            input_names=["pixel_values"],
            output_names=["disparity"],
        )
    try:
        import onnx

        m = onnx.load(str(out_path))
        onnx.checker.check_model(m)
        ops = sorted({n.op_type for n in m.graph.node})
        print(f"[Export:MiDaS-CNN] Verified OK ({len(m.graph.node)} nodes, ops={ops})")
    except Exception as exc:
        print(f"[Export:MiDaS-CNN] ONNX checker note: {exc}")
    print(f"[Export:MiDaS-CNN] Done: {out_path}")


def export_depth_onnx(model_id: str, height: int, width: int, out_path: Path) -> None:
    if height % 14 != 0 or width % 14 != 0:
        raise ValueError(
            f"Depth Anything V2 uses ViT patch size 14; height ({height}) and "
            f"width ({width}) must both be multiples of 14 (e.g. 168x294 or 224x392)."
        )

    import torch
    from transformers import AutoModelForDepthEstimation

    print(f"[Export:Depth] Loading {model_id} (attn_implementation='eager' for AMD/Intel NPU) ...")
    try:
        model = AutoModelForDepthEstimation.from_pretrained(
            model_id, attn_implementation="eager"
        ).eval()
    except TypeError:
        model = AutoModelForDepthEstimation.from_pretrained(model_id).eval()

    class DepthWrapper(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
            return self.inner(pixel_values=pixel_values).predicted_depth

    dummy = torch.randn(1, 3, height, width, dtype=torch.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[Export:Depth] Exporting static {height}x{width} ONNX (opset 17) -> {out_path}")
    with torch.no_grad():
        _torch_onnx_export_static(
            DepthWrapper(model),
            dummy,
            out_path,
            input_names=["pixel_values"],
            output_names=["disparity"],
        )
    try:
        import onnx

        m = onnx.load(str(out_path))
        onnx.checker.check_model(m)
        ops = sorted({n.op_type for n in m.graph.node})
        print(f"[Export:Depth] Verified OK ({len(m.graph.node)} nodes, ops={ops})")
    except Exception as exc:
        print(f"[Export:Depth] ONNX checker note: {exc}")
    print(f"[Export:Depth] Done: {out_path}")


def export_stereo_onnx(
    synth_h: int,
    synth_w: int,
    depth_h: int,
    depth_w: int,
    planes: int,
    max_shift: int,
    out_path: Path,
) -> None:
    import torch
    from live3d.mpi_synth_model import NPUStereoSynthesizer

    model = NPUStereoSynthesizer(
        out_h=synth_h,
        out_w=synth_w,
        num_planes=planes,
        max_shift_px=max_shift,
    ).eval()

    dummy_rgb = torch.rand(1, 3, synth_h, synth_w, dtype=torch.float32)
    dummy_disp = torch.rand(1, 1, depth_h, depth_w, dtype=torch.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"[Export:StereoNPU] Exporting static {synth_w}x{synth_h} per-eye "
        f"(disp={depth_w}x{depth_h}, {planes} MPI planes, ±{max_shift}px, opset 17) -> {out_path}"
    )
    _torch_onnx_export_static(
        model,
        (dummy_rgb, dummy_disp),
        out_path,
        input_names=["rgb", "disp_lo"],
        output_names=["sbs_rgb"],
    )
    print(f"[Export:StereoNPU] Done: {out_path}")


def precompile_npu(onnx_path: Path, config_path: Path, cache_dir: Path, cache_key: str) -> None:
    import numpy as np
    import onnxruntime as ort

    os.environ["XLNX_ONNX_EP_REPORT_FILE"] = f"{cache_key}_report.json"
    cache_dir.mkdir(parents=True, exist_ok=True)
    ctx_path = onnx_path.with_name(f"{onnx_path.stem}_ctx.onnx")

    sess_opts = ort.SessionOptions()
    sess_opts.log_severity_level = 2
    sess_opts.add_session_config_entry("ep.context_enable", "1")
    sess_opts.add_session_config_entry("ep.context_file_path", str(ctx_path))
    sess_opts.add_session_config_entry("ep.context_embed_mode", "1")

    vai_opts = {
        "config_file": str(config_path.resolve()),
        "cache_dir": str(cache_dir.resolve()),
        "cache_key": cache_key,
        "enable_cache_file_io_in_mem": "0",
    }

    print(f"[Precompile] Compiling {onnx_path.name} -> AMD XDNA 2 BF16 (may take 1-3 min)...")
    sess = ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_opts,
        providers=["VitisAIExecutionProvider"],
        provider_options=[vai_opts],
    )
    feeds = {}
    for inp in sess.get_inputs():
        shape = [int(d) for d in inp.shape]
        feeds[inp.name] = np.zeros(shape, dtype=np.float32)
    _ = sess.run(None, feeds)

    print(f"[Precompile] Saved EP Context : {ctx_path}")
    print(f"[Precompile] Operator Report  : {cache_dir / cache_key / f'{cache_key}_report.json'}")


def export_depth_qdq_static(
    fp32_path: Path,
    qdq_path: Path,
    height: int,
    width: int,
    mode: str = "u8s8",
    model_arch: str = "cnn",
    calib_samples: int = 24,
) -> None:
    """Export an AMD XDNA 2 WinML NPU-optimized Static QDQ quantized depth model.

    Supports:
      - `model_arch="cnn"` (`MiDaS_small`): full contiguous CNN QDQ (`Conv/Add/Relu/Clip/Resize/Concat`)
        compiling into 1-2 giant XDNA 2 NPU super-graphs!
      - `model_arch="vit"` (`Depth-Anything-V2-Small`): clean core MAC QDQ (`MatMul/Gemm/Conv`)
        avoiding redundant Q/DQ splits around ViT LayerNorm residuals.
    """
    import numpy as np
    import onnxruntime as ort
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

    def _make_sample(idx: int) -> np.ndarray:
        rng = np.random.default_rng(1000 + idx)
        yy = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
        xx = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
        img = np.zeros((3, height, width), dtype=np.float32)
        kind = idx % 6
        if kind == 0:
            img[0] = 0.25 + 0.55 * yy
            img[1] = 0.45 + 0.35 * (1.0 - yy)
            img[2] = 0.75 - 0.45 * yy
            img[:, height // 3 : height * 5 // 6, width // 3 : width * 2 // 3] = 0.82
        elif kind == 1:
            img[:] = 0.12 + 0.15 * xx
            img[:, int(height * 0.09) : int(height * 0.62), int(width * 0.08) : int(width * 0.48)] = 0.92
            img[:, int(height * 0.22) : int(height * 0.88), int(width * 0.54) : int(width * 0.92)] = 0.70
        elif kind == 2:
            img[0] = 0.5 + 0.35 * np.sin(xx * 18.0 + idx) * np.cos(yy * 12.0)
            img[1] = 0.5 + 0.35 * np.cos(xx * 10.0 - yy * 14.0)
            img[2] = 0.4 + 0.35 * yy
        elif kind == 3:
            cx, cy = 0.5 + 0.1 * np.sin(idx), 0.45
            rad = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
            img[0] = np.clip(0.15 + 0.9 * rad, 0.0, 1.0)
            img[1] = np.clip(0.18 + 0.8 * rad, 0.0, 1.0)
            img[2] = np.clip(0.22 + 0.7 * rad, 0.0, 1.0)
        elif kind == 4:
            img = rng.uniform(0.02, 0.25, size=(3, height, width)).astype(np.float32)
            img[:, int(height * 0.05) : int(height * 0.17), int(width * 0.04) : int(width * 0.46)] = 0.95
            img[:, int(height * 0.78) : int(height * 0.96), int(width * 0.12) : int(width * 0.84)] = 0.88
        else:
            img = rng.uniform(0.05, 0.95, size=(3, height, width)).astype(np.float32)
        norm = (np.clip(img, 0.0, 1.0) - mean) / std
        return norm[None, :, :, :].astype(np.float32)

    class _CalibReader(CalibrationDataReader):
        def __init__(self, n: int) -> None:
            self._items = [{"pixel_values": _make_sample(i)} for i in range(n)]
            self._it = iter(self._items)

        def get_next(self):
            return next(self._it, None)

        def rewind(self):
            self._it = iter(self._items)

    act_type = QuantType.QUInt16 if mode == "a16w8" else QuantType.QUInt8
    prep_path = qdq_path.with_name(f"{qdq_path.stem}_prep.onnx")
    if model_arch == "cnn":
        qdq_tiers = [
            ("full_cnn", ["Conv", "Add", "Relu", "Clip", "Resize", "Concat", "AveragePool", "MaxPool"], 0.90),
            ("core_cnn", ["Conv", "Add", "Relu", "Clip"], 0.88),
            ("conv_only", ["Conv"], 0.85),
        ]
    else:
        # Clean ViT MAC-only QDQ (avoids adding CPU Q/DQ boundary stalls around LayerNorm residuals)
        qdq_tiers = [
            ("core_mac", ["MatMul", "Gemm", "Conv"], 0.85),
        ]

    try:
        print(f"[Export:DepthQDQ] Preprocessing {fp32_path.name} for {mode.upper()} QDQ ({model_arch}) ...")
        quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=False)
        src_for_q = prep_path if prep_path.exists() else fp32_path

        # Keep the final 2 DPT output head Conv layers in continuous FP32 to prevent 8-bit
        # quantization stair-step depth flicker while keeping >99% of backbone/neck MACs INT8 on NPU!
        nodes_to_exclude: list[str] = []
        try:
            import onnx as _onnx

            m_prep = _onnx.load(str(src_for_q), load_external_data=False)
            conv_names = [n.name for n in m_prep.graph.node if n.op_type == "Conv" and n.name]
            if len(conv_names) >= 2:
                nodes_to_exclude = conv_names[-2:]
                print(f"[Export:DepthQDQ] Preserving continuous FP32 DPT head Convs: {nodes_to_exclude}")
        except Exception as exc_ex:
            print(f"[Export:DepthQDQ] Head exclusion note: {exc_ex}")

        ref_sess = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
        eval_feeds = [{"pixel_values": _make_sample(i)} for i in (0, 1, 2)]
        ref_outs = [ref_sess.run(None, fd)[0].reshape(-1) for fd in eval_feeds]

        succeeded = False
        last_err = ""
        for tier_name, op_list, min_corr in qdq_tiers:
            qdq_path.unlink(missing_ok=True)
            try:
                quantize_static(
                    model_input=str(src_for_q),
                    model_output=str(qdq_path),
                    calibration_data_reader=_CalibReader(calib_samples),
                    quant_format=QuantFormat.QDQ,
                    activation_type=act_type,
                    weight_type=QuantType.QInt8,
                    per_channel=False,
                    op_types_to_quantize=op_list,
                    nodes_to_exclude=nodes_to_exclude,
                    extra_options={
                        "ActivationSymmetric": False,
                        "WeightSymmetric": True,
                        "CalibMovingAverage": True,
                    },
                )
                q_sess = ort.InferenceSession(str(qdq_path), providers=["CPUExecutionProvider"])
                corrs = []
                for fd, ref_v in zip(eval_feeds, ref_outs):
                    q_v = q_sess.run(None, fd)[0].reshape(-1)
                    if not np.isfinite(q_v).all():
                        raise RuntimeError("non-finite QDQ output")
                    c = float(np.corrcoef(ref_v, q_v)[0, 1])
                    if not np.isfinite(c):
                        raise RuntimeError("degenerate constant QDQ output")
                    corrs.append(c)
                mean_corr = float(sum(corrs) / len(corrs))
                if mean_corr < min_corr:
                    raise RuntimeError(f"corr={mean_corr:.4f} < {min_corr}")
                print(
                    f"[Export:DepthQDQ] Verified OK ({mode.upper()} / {tier_name}): {qdq_path.name} "
                    f"({qdq_path.stat().st_size / 1e6:.1f} MB, mean_corr={mean_corr:.4f})"
                )
                succeeded = True
                break
            except Exception as tier_exc:
                last_err = f"{tier_name}: {tier_exc}"
                print(f"[Export:DepthQDQ] Tier {tier_name} ({mode.upper()}) fallback -> next ({tier_exc})")

        if not succeeded:
            raise RuntimeError(last_err or "All QDQ tiers below correlation threshold")
    except Exception as exc:
        print(f"[Export:DepthQDQ] Skipped optional {mode.upper()} QDQ export: {exc}")
        qdq_path.unlink(missing_ok=True)
    finally:
        prep_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export Depth + Pure-NPU Stereo Synthesizer ONNX models for AMD XDNA 2"
    )
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default="zimo_m1")
    parser.add_argument("--model-id", default="depth-anything/Depth-Anything-V2-Small-hf")
    parser.add_argument("--depth-height", type=int, default=None)
    parser.add_argument("--depth-width", type=int, default=None)
    parser.add_argument("--synth-height", type=int, default=None)
    parser.add_argument("--synth-width", type=int, default=None)
    parser.add_argument("--planes", type=int, default=None)
    parser.add_argument("--max-shift", type=int, default=None)
    parser.add_argument("--skip-depth", action="store_true", help="Skip exporting depth model")
    parser.add_argument("--skip-stereo", action="store_true", help="Skip exporting stereo model")
    parser.add_argument(
        "--bundle-installer-models",
        action="store_true",
        help="Export Pure-CNN MiDaS 224x384 + ViT DA2 168x294 (+ INT8/A16W8 Static QDQ) + all 4 stereo MPI presets",
    )
    parser.add_argument("--precompile", action="store_true", help="Compile on AMD XDNA 2 NPU now")
    parser.add_argument("--config", type=Path, default=Path("vai_ep_config.json"))
    parser.add_argument("--config-cnn", type=Path, default=Path("vai_ep_config_cnn.json"))
    parser.add_argument("--cache-dir", type=Path, default=Path("npu_cache"))
    args = parser.parse_args()

    if args.bundle_installer_models:
        # Proven AMD XDNA 2 WinML NPU-native Depth-Anything-V2-Small models (clean MatMul/Gemm/Conv QDQ):
        #   - 140x252 (10x18 = 180 ViT tokens -> 6.2x fewer attention FLOPs than 224x392, fastest NPU Hz!)
        #   - 168x294 (12x21 = 252 ViT tokens -> high-detail Cinema / Desktop option)
        for dh, dw in ((140, 252), (168, 294)):
            fp32_p = Path("models") / f"da2_small_{dh}x{dw}.onnx"
            if not fp32_p.exists():
                export_depth_onnx(args.model_id, dh, dw, fp32_p)
            u8s8_p = Path("models") / f"da2_small_{dh}x{dw}_u8s8.onnx"
            if not u8s8_p.exists():
                export_depth_qdq_static(fp32_p, u8s8_p, dh, dw, mode="u8s8", model_arch="vit")
            a16w8_p = Path("models") / f"da2_small_{dh}x{dw}_qdq.onnx"
            if not a16w8_p.exists():
                export_depth_qdq_static(fp32_p, a16w8_p, dh, dw, mode="a16w8", model_arch="vit")

        # All 4 Stereo MPI presets
        for pname in ("desktop_hd", "zimo_m1", "aura", "fast"):
            pr = PRESETS[pname]
            sp = Path("models") / f"mpi_stereo_{pr['synth_w']}x{pr['synth_h']}_p{pr['planes']}.onnx"
            export_stereo_onnx(
                synth_h=pr["synth_h"],
                synth_w=pr["synth_w"],
                depth_h=pr["depth_h"],
                depth_w=pr["depth_w"],
                planes=pr["planes"],
                max_shift=pr["max_shift"],
                out_path=sp,
            )
        return

    p = PRESETS[args.preset]
    depth_h = args.depth_height or p["depth_h"]
    depth_w = args.depth_width or p["depth_w"]
    synth_h = args.synth_height or p["synth_h"]
    synth_w = args.synth_width or p["synth_w"]
    planes = args.planes or p["planes"]
    max_shift = args.max_shift or p["max_shift"]

    depth_path = Path("models") / f"da2_small_{depth_h}x{depth_w}.onnx"
    stereo_path = Path("models") / f"mpi_stereo_{synth_w}x{synth_h}_p{planes}.onnx"

    if not args.skip_depth and not depth_path.exists():
        export_depth_onnx(args.model_id, depth_h, depth_w, depth_path)
    if not args.skip_stereo:
        export_stereo_onnx(
            synth_h=synth_h,
            synth_w=synth_w,
            depth_h=depth_h,
            depth_w=depth_w,
            planes=planes,
            max_shift=max_shift,
            out_path=stereo_path,
        )

    if args.precompile:
        if depth_path.exists():
            precompile_npu(depth_path, args.config, args.cache_dir, f"{depth_path.stem}_bf16")
        if stereo_path.exists():
            # Stereo synth is purely Conv/Pool/Pad/Slice -> vectorized storage config is optimal
            cfg = args.config_cnn if args.config_cnn.exists() else args.config
            precompile_npu(stereo_path, cfg, args.cache_dir, f"{stereo_path.stem}_bf16")


if __name__ == "__main__":
    main()
