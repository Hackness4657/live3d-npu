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
    "desktop_hd": {"depth_h": 224, "depth_w": 392, "synth_h": 720, "synth_w": 1280, "planes": 13, "max_shift": 16},
    "zimo_m1": {"depth_h": 224, "depth_w": 392, "synth_h": 540, "synth_w": 960, "planes": 13, "max_shift": 14},
    "aura": {"depth_h": 224, "depth_w": 392, "synth_h": 600, "synth_w": 960, "planes": 13, "max_shift": 14},
    "fast": {"depth_h": 224, "depth_w": 392, "synth_h": 360, "synth_w": 640, "planes": 11, "max_shift": 10},
    "balanced": {"depth_h": 224, "depth_w": 364, "synth_h": 600, "synth_w": 960, "planes": 13, "max_shift": 14},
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


def export_depth_onnx(model_id: str, height: int, width: int, out_path: Path) -> None:
    if height % 14 != 0 or width % 14 != 0:
        raise ValueError(
            f"Depth Anything V2 uses ViT patch size 14; height ({height}) and "
            f"width ({width}) must both be multiples of 14 (e.g. 224x364 or 224x392)."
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
        f"({planes} MPI planes, ±{max_shift}px, opset 17) -> {out_path}"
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
    mode: str = "a16w8",
    calib_samples: int = 24,
) -> None:
    """Export an AMD XDNA 2 WinML NPU-compatible Static QDQ quantized Depth-Anything-V2-Small model.

    Supports:
      - `a16w8`: `QUInt16` activations + symmetric `QInt8` weights (per-tensor, high fidelity)
      - `u8s8` : `QUInt8` activations + symmetric `QInt8` weights (per-tensor, XDNA 2 X2 DPU native)
    Validates finite outputs and Pearson correlation >= 0.85 against FP32 before keeping the file.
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
            # Sky-to-ground perspective gradient + foreground subject
            img[0] = 0.25 + 0.55 * yy
            img[1] = 0.45 + 0.35 * (1.0 - yy)
            img[2] = 0.75 - 0.45 * yy
            img[:, height // 3 : height * 5 // 6, width // 3 : width * 2 // 3] = 0.82
        elif kind == 1:
            # Desktop / game UI panels over scene background
            img[:] = 0.12 + 0.15 * xx
            img[:, 20:140, 30:190] = 0.92
            img[:, 50:200, 210:360] = 0.70
        elif kind == 2:
            # High-frequency spatial textures & edges
            img[0] = 0.5 + 0.35 * np.sin(xx * 18.0 + idx) * np.cos(yy * 12.0)
            img[1] = 0.5 + 0.35 * np.cos(xx * 10.0 - yy * 14.0)
            img[2] = 0.4 + 0.35 * yy
        elif kind == 3:
            # Indoor corridor vanishing-point depth cues
            cx, cy = 0.5 + 0.1 * np.sin(idx), 0.45
            rad = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
            img[0] = np.clip(0.15 + 0.9 * rad, 0.0, 1.0)
            img[1] = np.clip(0.18 + 0.8 * rad, 0.0, 1.0)
            img[2] = np.clip(0.22 + 0.7 * rad, 0.0, 1.0)
        elif kind == 4:
            # Dark cinema / game night scene with bright HUD highlights
            img = rng.uniform(0.02, 0.25, size=(3, height, width)).astype(np.float32)
            img[:, 10:36, 15:180] = 0.95
            img[:, height - 45 : height - 8, 60:330] = 0.88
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
    try:
        print(f"[Export:DepthQDQ] Quantizing {fp32_path.name} -> {mode.upper()} QDQ ({qdq_path.name}) ...")
        quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=False)
        src_for_q = prep_path if prep_path.exists() else fp32_path
        quantize_static(
            model_input=str(src_for_q),
            model_output=str(qdq_path),
            calibration_data_reader=_CalibReader(calib_samples),
            quant_format=QuantFormat.QDQ,
            activation_type=act_type,
            weight_type=QuantType.QInt8,
            per_channel=False,
            op_types_to_quantize=["MatMul", "Gemm", "Conv"],
            extra_options={
                "ActivationSymmetric": False,
                "WeightSymmetric": True,
                "CalibMovingAverage": True,
            },
        )
        # Validate numerical fidelity vs FP32 before bundling
        test_in = {"pixel_values": _make_sample(0)}
        ref_out = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"]).run(None, test_in)[0].reshape(-1)
        q_out = ort.InferenceSession(str(qdq_path), providers=["CPUExecutionProvider"]).run(None, test_in)[0].reshape(-1)
        if not np.isfinite(q_out).all():
            raise RuntimeError(f"{mode.upper()} QDQ depth output contained non-finite values")
        corr = float(np.corrcoef(ref_out, q_out)[0, 1])
        print(
            f"[Export:DepthQDQ] Verified OK ({mode.upper()}): {qdq_path.name} "
            f"({qdq_path.stat().st_size / 1e6:.1f} MB, corr={corr:.4f})"
        )
        if corr < 0.85:
            raise RuntimeError(f"{mode.upper()} QDQ depth correlation too low ({corr:.4f} < 0.85)")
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
        help="Export shared 224x392 Depth ONNX (+ A16W8 & A8W8 Static QDQ for AMD WinML) + all 4 stereo MPI presets",
    )
    parser.add_argument("--precompile", action="store_true", help="Compile on AMD XDNA 2 NPU now")
    parser.add_argument("--config", type=Path, default=Path("vai_ep_config.json"))
    parser.add_argument("--config-cnn", type=Path, default=Path("vai_ep_config_cnn.json"))
    parser.add_argument("--cache-dir", type=Path, default=Path("npu_cache"))
    args = parser.parse_args()

    if args.bundle_installer_models:
        shared_depth = Path("models") / "da2_small_224x392.onnx"
        if not shared_depth.exists():
            export_depth_onnx(args.model_id, 224, 392, shared_depth)
        shared_depth_a16w8 = Path("models") / "da2_small_224x392_qdq.onnx"
        if not shared_depth_a16w8.exists():
            export_depth_qdq_static(shared_depth, shared_depth_a16w8, 224, 392, mode="a16w8")
        shared_depth_u8s8 = Path("models") / "da2_small_224x392_u8s8.onnx"
        if not shared_depth_u8s8.exists():
            export_depth_qdq_static(shared_depth, shared_depth_u8s8, 224, 392, mode="u8s8")
        for pname in ("desktop_hd", "zimo_m1", "aura", "fast"):
            pr = PRESETS[pname]
            sp = Path("models") / f"mpi_stereo_{pr['synth_w']}x{pr['synth_h']}_p{pr['planes']}.onnx"
            export_stereo_onnx(
                synth_h=pr["synth_h"],
                synth_w=pr["synth_w"],
                depth_h=224,
                depth_w=392,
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
