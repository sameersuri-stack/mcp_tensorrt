"""ONNX Runtime GPU baseline benchmark.

Runs the original ONNX model with ONNX Runtime's CUDA execution provider so the
result can be compared with the TensorRT engine built by optimizer.py.

Like optimizer.benchmark_engine, it measures GPU execution only: inputs are
placed on the GPU once, outputs stay on the GPU, and there are no host copies
inside the timed loop.

Usage:
    python baseline.py mobilenetv2-12.onnx [iterations]
"""
import sys
import time

import numpy as np
import onnxruntime as ort


def log(msg):
    # MCP stdio servers must never print to stdout, so logs go to stderr
    print(msg, file=sys.stderr, flush=True)


_TYPES = {
    "tensor(float)": np.float32,
    "tensor(float16)": np.float16,
    "tensor(int64)": np.int64,
    "tensor(int32)": np.int32,
}


def benchmark_onnxruntime(onnx_file_path, iterations=100):
    """Benchmark an ONNX model with ONNX Runtime on the GPU (CUDA provider).

    Dynamic dimensions (such as batch size) are set to 1, matching the
    optimization profile used when building the TensorRT engine.
    """
    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls(directory="")
        except Exception as e:
            log(f"[Warn] preload_dlls failed: {e}")

    session = ort.InferenceSession(onnx_file_path, providers=["CUDAExecutionProvider"])

    # ONNX Runtime silently falls back to CPU if CUDA cannot load, so verify
    if "CUDAExecutionProvider" not in session.get_providers():
        raise RuntimeError(
            "CUDAExecutionProvider is not active (fell back to "
            f"{session.get_providers()}). The CUDA/cuDNN libraries probably "
            "could not be loaded."
        )

    binding = session.io_binding()
    keep_alive = []  # keep GPU input buffers referenced during the run
    for inp in session.get_inputs():
        shape = [d if isinstance(d, int) and d > 0 else 1 for d in inp.shape]
        dtype = _TYPES.get(inp.type, np.float32)
        data = np.random.rand(*shape).astype(dtype)
        gpu_input = ort.OrtValue.ortvalue_from_numpy(data, "cuda", 0)
        keep_alive.append(gpu_input)
        binding.bind_ortvalue_input(inp.name, gpu_input)
    for out in session.get_outputs():
        binding.bind_output(out.name, "cuda", 0)

    for _ in range(10):  # warm-up
        session.run_with_iobinding(binding)
    binding.synchronize_outputs()

    start = time.perf_counter()
    for _ in range(iterations):
        session.run_with_iobinding(binding)
    binding.synchronize_outputs()
    total = time.perf_counter() - start

    return {
        "latency_ms": total / iterations * 1000,
        "fps": iterations / total,
        "providers": session.get_providers(),
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python baseline.py <model.onnx> [iterations]")
        sys.exit(1)
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    print(benchmark_onnxruntime(sys.argv[1], n))
