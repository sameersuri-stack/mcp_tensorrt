import os
import sys
import time

import numpy as np
import tensorrt as trt


def log(msg):
    # MCP stdio servers must never print to stdout, so everything goes to stderr
    print(msg, file=sys.stderr, flush=True)


class StderrLogger(trt.ILogger):
    def __init__(self):
        trt.ILogger.__init__(self)

    def log(self, severity, msg):
        if severity <= trt.ILogger.WARNING:
            print(f"[TRT] {msg}", file=sys.stderr, flush=True)


TRT_LOGGER = StderrLogger()

_DTYPES = {
    trt.DataType.FLOAT: np.float32,
    trt.DataType.HALF: np.float16,
    trt.DataType.INT32: np.int32,
    trt.DataType.INT8: np.int8,
    trt.DataType.BOOL: np.bool_,
}
if hasattr(trt.DataType, "INT64"):
    _DTYPES[trt.DataType.INT64] = np.int64


def build_engine(onnx_file_path, engine_file_path, use_fp16=True):
    """Compile an ONNX model into a serialized TensorRT engine file."""
    if not os.path.exists(onnx_file_path):
        log(f"[Error] ONNX file not found: {onnx_file_path}")
        return False

    log(f"[Info] Building engine from: {onnx_file_path}")
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network()
    parser = trt.OnnxParser(network, TRT_LOGGER)
    config = builder.create_builder_config()

    with open(onnx_file_path, "rb") as f:
        if not parser.parse(f.read()):
            log("[Error] Failed to parse the ONNX file.")
            for i in range(parser.num_errors):
                log(str(parser.get_error(i)))
            return False

    try:
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 28)  # 256 MB
    except Exception as e:
        log(f"[Warn] Could not set workspace limit: {e}")
    # Fix dynamic shapes: pin dynamic dimensions (e.g. batch size) to 1
    profile = builder.create_optimization_profile()
    has_dynamic = False
    for i in range(network.num_inputs):
        tensor = network.get_input(i)
        shape = tuple(tensor.shape)
        if any(d < 0 for d in shape):
            fixed = tuple(1 if d < 0 else d for d in shape)
            profile.set_shape(tensor.name, fixed, fixed, fixed)
            has_dynamic = True
            log(f"[Info] Dynamic input '{tensor.name}' {shape} fixed to {fixed}")
    if has_dynamic:
        config.add_optimization_profile(profile)

    if use_fp16:
        try:
            config.set_flag(trt.BuilderFlag.FP16)
            log("[Info] FP16 enabled.")
        except Exception as e:
            log(f"[Warn] FP16 not enabled: {e}")

    start = time.time()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        log("[Error] Engine build failed.")
        return False

    with open(engine_file_path, "wb") as f:
        f.write(serialized)

    log(f"[Success] Engine built in {time.time() - start:.1f}s: {engine_file_path}")
    return True


def benchmark_engine(engine_file_path, dummy_iterations=100):
    """Run an engine repeatedly on random input and report latency and FPS.

    Measures GPU execution only (no host-to-device copies).
    """
    import cupy as cp

    runtime = trt.Runtime(TRT_LOGGER)
    with open(engine_file_path, "rb") as f:
        engine = runtime.deserialize_cuda_engine(f.read())
    if engine is None:
        raise RuntimeError("Could not load the engine file.")
    context = engine.create_execution_context()
    stream = cp.cuda.Stream(non_blocking=True)
    # Resolve dynamic input shapes to 1 before allocating buffers
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            shape = tuple(engine.get_tensor_shape(name))
            if any(d < 0 for d in shape):
                context.set_input_shape(name, tuple(1 if d < 0 else d for d in shape))

    buffers = {}
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        shape = tuple(context.get_tensor_shape(name))
        if any(d < 0 for d in shape):
            raise ValueError(f"Dynamic shape on '{name}' is not supported yet: {shape}")
        dtype = _DTYPES[engine.get_tensor_dtype(name)]
        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            buf = cp.random.rand(*shape).astype(dtype)
        else:
            buf = cp.zeros(shape, dtype=dtype)
        buffers[name] = buf
        context.set_tensor_address(name, buf.data.ptr)

    cp.cuda.Device().synchronize()

    for _ in range(10):  # warm-up
        context.execute_async_v3(stream.ptr)
    stream.synchronize()

    start = time.perf_counter()
    for _ in range(dummy_iterations):
        context.execute_async_v3(stream.ptr)
    stream.synchronize()
    total = time.perf_counter() - start

    gpu_name = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    return {
        "latency_ms": total / dummy_iterations * 1000,
        "fps": dummy_iterations / total,
        "gpu": gpu_name,
    }


if __name__ == "__main__":
    log("optimizer.py loaded OK")