from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from scipy.ndimage import gaussian_filter

from defect_detection.datasets import preprocess_bgr_image
from defect_detection.models.dinomaly import DinomalyModel
from defect_detection.models.patchcore import AnomalyPrediction


class DinomalyExportWrapper(nn.Module):
    def __init__(self, model: DinomalyModel, autocast_dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.model = model
        self.autocast_dtype = autocast_dtype

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.autocast_dtype is not None:
            with torch.amp.autocast("cuda", dtype=self.autocast_dtype):
                return self.model.forward_anomaly_grid(image)
        return self.model.forward_anomaly_grid(image)


def export_dinomaly_onnx(
    model: DinomalyModel,
    output_path: str | Path,
    batch_size: int = 1,
    opset_version: int = 17,
    mixed_fp16: bool = False,
    mixed_bf16: bool = False,
) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    orig_device = model.device_obj
    autocast_dtype: torch.dtype | None = None
    if torch.cuda.is_available():
        if mixed_bf16:
            autocast_dtype = torch.bfloat16
        elif mixed_fp16:
            autocast_dtype = torch.float16
    export_device = torch.device("cuda") if autocast_dtype is not None else torch.device("cpu")
    model.to(export_device).eval()
    wrapper = DinomalyExportWrapper(model, autocast_dtype=autocast_dtype).eval()
    img_size = model.config.image_size
    dummy = torch.zeros(
        (batch_size, 3, img_size, img_size), dtype=torch.float32, device=export_device
    )

    try:
        with torch.no_grad():
            torch.onnx.export(
                wrapper,
                (dummy,),
                str(out),
                export_params=True,
                opset_version=opset_version,
                do_constant_folding=True,
                input_names=["image"],
                output_names=["image_score", "anomaly_grid"],
                dynamo=False,
            )
    finally:
        model.to(orig_device)
    return out


def _should_force_fp32_trt_layer(layer) -> bool:
    import tensorrt as trt

    name = (layer.name or "").lower()
    ltype = layer.type
    if ltype == trt.LayerType.NORMALIZATION:
        return True
    if "layernorm" in name or "norm" in name:
        return True
    if "linearattention" in name or "decoder" in name:
        if ltype in (
            trt.LayerType.MATRIX_MULTIPLY,
            trt.LayerType.REDUCE,
            trt.LayerType.ELEMENTWISE,
            trt.LayerType.UNARY,
        ):
            return True
    if any(tok in name for tok in ("reduce", "div", "pow", "sqrt", "l2norm", "cosine")):
        return True
    return False


def build_tensorrt_engine(
    onnx_path: str | Path,
    engine_path: str | Path,
    workspace_gb: float = 4.0,
    precision: str = "bf16",
) -> tuple[Path, dict[str, int]]:
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flags = (
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        if hasattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH")
        else 0
    )
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)

    onnx_bytes = Path(onnx_path).read_bytes()
    if not parser.parse(onnx_bytes):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("TensorRT ONNX parse failed: " + "; ".join(errors))

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1 << 30)))

    total_layers = network.num_layers
    forced_fp32 = 0
    if precision == "fp16" and hasattr(trt.BuilderFlag, "FP16"):
        config.set_flag(trt.BuilderFlag.FP16)
        if hasattr(trt.BuilderFlag, "OBEY_PRECISION_CONSTRAINTS"):
            config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
        for i in range(total_layers):
            layer = network.get_layer(i)
            if _should_force_fp32_trt_layer(layer):
                layer.precision = trt.DataType.FLOAT
                for out_idx in range(layer.num_outputs):
                    out_tensor = layer.get_output(out_idx)
                    if out_tensor is not None and out_tensor.dtype in (
                        trt.DataType.FLOAT,
                        trt.DataType.HALF,
                    ):
                        layer.set_output_type(out_idx, trt.DataType.FLOAT)
                forced_fp32 += 1
    elif precision == "bf16" and hasattr(trt.BuilderFlag, "BF16"):
        config.set_flag(trt.BuilderFlag.BF16)
        for i in range(total_layers):
            layer = network.get_layer(i)
            out_t = layer.get_output(0) if layer.num_outputs > 0 else None
            if out_t is not None and out_t.dtype == trt.DataType.FLOAT:
                forced_fp32 += 1
    else:
        for i in range(total_layers):
            layer = network.get_layer(i)
            out_t = layer.get_output(0) if layer.num_outputs > 0 else None
            if out_t is not None and out_t.dtype == trt.DataType.FLOAT:
                forced_fp32 += 1

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT engine build returned None")

    out = Path(engine_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(bytes(serialized))
    return out, {"total_layers": total_layers, "forced_fp32_layers": forced_fp32}


def _runner_predict_bgr(
    runner,
    image_bgr: np.ndarray,
    image_size: int = 392,
    gaussian_sigma: float = 4.0,
    compute_map: bool = True,
) -> AnomalyPrediction:
    tensor = preprocess_bgr_image(
        image_bgr,
        resize_size=image_size,
        image_size=image_size,
        center_crop=False,
    )[None, ...]
    scores, grids = runner(tensor)
    if not compute_map:
        return AnomalyPrediction(
            image_score=float(scores[0]),
            anomaly_map=np.zeros((0, 0), dtype=np.float32),
        )
    up = cv2.resize(grids[0], (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    if gaussian_sigma > 0.0:
        up = gaussian_filter(up, sigma=gaussian_sigma).astype(np.float32)
    return AnomalyPrediction(image_score=float(scores[0]), anomaly_map=up)


class OnnxAnomalyRunner:
    def __init__(self, onnx_path: str | Path, providers: list[str] | None = None) -> None:
        import onnxruntime as ort

        avail = ort.get_available_providers()
        if providers is None:
            providers = [p for p in ["CUDAExecutionProvider", "CPUExecutionProvider"] if p in avail]
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(onnx_path), opts, providers=providers)
        self.input_name = self.session.get_inputs()[0].name

    def __call__(self, batch_nchw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.ascontiguousarray(batch_nchw, dtype=np.float32)
        scores, grids = self.session.run(None, {self.input_name: x})
        return np.asarray(scores, dtype=np.float32), np.asarray(grids, dtype=np.float32)

    def predict_bgr(
        self,
        image_bgr: np.ndarray,
        image_size: int = 392,
        gaussian_sigma: float = 4.0,
        compute_map: bool = True,
    ) -> AnomalyPrediction:
        return _runner_predict_bgr(
            self,
            image_bgr,
            image_size=image_size,
            gaussian_sigma=gaussian_sigma,
            compute_map=compute_map,
        )


class TensorRTAnomalyRunner:
    def __init__(self, engine_path: str | Path) -> None:
        import tensorrt as trt

        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(Path(engine_path).read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {engine_path}")
        self.context = self.engine.create_execution_context()
        self.input_name = self.engine.get_tensor_name(0)
        self.score_name = self.engine.get_tensor_name(1)
        self.grid_name = self.engine.get_tensor_name(2)

    def run_cuda_tensor(self, x_cuda: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        expected = tuple(self.engine.get_tensor_shape(self.input_name))
        if tuple(x_cuda.shape) != expected:
            raise ValueError(f"Expected input shape {expected}, got {tuple(x_cuda.shape)}")
        if not x_cuda.is_cuda or x_cuda.dtype != torch.float32 or not x_cuda.is_contiguous():
            x_cuda = x_cuda.to(device="cuda", dtype=torch.float32).contiguous()
        score_shape = tuple(self.engine.get_tensor_shape(self.score_name))
        grid_shape = tuple(self.engine.get_tensor_shape(self.grid_name))
        scores = torch.empty(score_shape, dtype=torch.float32, device="cuda")
        grids = torch.empty(grid_shape, dtype=torch.float32, device="cuda")
        self.context.set_tensor_address(self.input_name, int(x_cuda.data_ptr()))
        self.context.set_tensor_address(self.score_name, int(scores.data_ptr()))
        self.context.set_tensor_address(self.grid_name, int(grids.data_ptr()))
        stream = torch.cuda.current_stream()
        ok = self.context.execute_async_v3(stream_handle=stream.cuda_stream)
        if not ok:
            raise RuntimeError("TensorRT execute_async_v3 failed")
        stream.synchronize()
        return scores, grids

    def __call__(self, batch_nchw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = torch.from_numpy(np.ascontiguousarray(batch_nchw, dtype=np.float32)).cuda()
        scores, grids = self.run_cuda_tensor(x)
        return scores.cpu().numpy(), grids.cpu().numpy()

    def predict_bgr(
        self,
        image_bgr: np.ndarray,
        image_size: int = 392,
        gaussian_sigma: float = 4.0,
        compute_map: bool = True,
    ) -> AnomalyPrediction:
        return _runner_predict_bgr(
            self,
            image_bgr,
            image_size=image_size,
            gaussian_sigma=gaussian_sigma,
            compute_map=compute_map,
        )


@torch.no_grad()
def verify_export_parity(
    model: DinomalyModel,
    runner,
    sample_nchw: np.ndarray,
    max_abs_tol: float = 1e-2,
) -> dict[str, float | bool]:
    model.eval()
    x_torch = torch.from_numpy(np.ascontiguousarray(sample_nchw, dtype=np.float32)).to(
        model.device_obj
    )
    pt_scores, pt_grids = model.forward_anomaly_grid(x_torch)
    pt_s = pt_scores.detach().cpu().numpy().astype(np.float32)
    pt_g = pt_grids.detach().cpu().numpy().astype(np.float32)

    exp_s, exp_g = runner(sample_nchw)
    score_max_diff = float(np.max(np.abs(pt_s - exp_s)))
    grid_max_diff = float(np.max(np.abs(pt_g - exp_g)))
    grid_mse = float(np.mean((pt_g - exp_g) ** 2))
    finite = bool(np.isfinite(exp_s).all() and np.isfinite(exp_g).all())
    passed = finite and score_max_diff <= max_abs_tol and grid_max_diff <= max_abs_tol
    return {
        "passed": passed,
        "finite": finite,
        "score_max_abs_diff": round(score_max_diff, 6),
        "grid_max_abs_diff": round(grid_max_diff, 6),
        "grid_mse": round(grid_mse, 8),
        "tolerance": max_abs_tol,
    }


def benchmark_runner_latency(
    fn,
    sample_nchw: np.ndarray,
    sync_fn=None,
    warmup: int = 10,
    iters: int = 50,
) -> dict[str, float]:
    for _ in range(warmup):
        fn(sample_nchw)
        if sync_fn is not None:
            sync_fn()
    times_ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn(sample_nchw)
        if sync_fn is not None:
            sync_fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    p50 = float(np.percentile(arr, 50))
    batch_size = int(sample_nchw.shape[0])
    return {
        "batch_size": float(batch_size),
        "p50_ms": round(p50, 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "throughput_ips": round((1000.0 * batch_size) / max(p50, 1e-6), 1),
    }


def benchmark_end_to_end_pipeline(
    runner,
    image_bytes: bytes,
    image_size: int = 392,
    gaussian_sigma: float = 4.0,
    warmup: int = 5,
    iters: int = 30,
) -> dict[str, float]:
    buf = np.frombuffer(image_bytes, dtype=np.uint8)
    for _ in range(warmup):
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        tensor = preprocess_bgr_image(
            bgr, resize_size=image_size, image_size=image_size, center_crop=False
        )[None, ...]
        _, grids = runner(tensor)
        up = cv2.resize(grids[0], (image_size, image_size), interpolation=cv2.INTER_LINEAR)
        if gaussian_sigma > 0.0:
            gaussian_filter(up, sigma=gaussian_sigma)

    dec_ms: list[float] = []
    pre_ms: list[float] = []
    inf_ms: list[float] = []
    post_ms: list[float] = []
    tot_ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        t1 = time.perf_counter()
        tensor = preprocess_bgr_image(
            bgr, resize_size=image_size, image_size=image_size, center_crop=False
        )[None, ...]
        t2 = time.perf_counter()
        _, grids = runner(tensor)
        t3 = time.perf_counter()
        up = cv2.resize(grids[0], (image_size, image_size), interpolation=cv2.INTER_LINEAR)
        if gaussian_sigma > 0.0:
            gaussian_filter(up, sigma=gaussian_sigma)
        t4 = time.perf_counter()
        dec_ms.append((t1 - t0) * 1000.0)
        pre_ms.append((t2 - t1) * 1000.0)
        inf_ms.append((t3 - t2) * 1000.0)
        post_ms.append((t4 - t3) * 1000.0)
        tot_ms.append((t4 - t0) * 1000.0)

    tot = np.asarray(tot_ms, dtype=np.float64)
    p50 = float(np.percentile(tot, 50))
    return {
        "decode_p50_ms": round(float(np.percentile(dec_ms, 50)), 2),
        "preprocess_p50_ms": round(float(np.percentile(pre_ms, 50)), 2),
        "infer_p50_ms": round(float(np.percentile(inf_ms, 50)), 2),
        "postprocess_p50_ms": round(float(np.percentile(post_ms, 50)), 2),
        "total_p50_ms": round(p50, 2),
        "total_p95_ms": round(float(np.percentile(tot, 95)), 2),
        "total_p99_ms": round(float(np.percentile(tot, 99)), 2),
        "throughput_ips": round(1000.0 / max(p50, 1e-6), 1),
    }
