import ast
import os
import subprocess
import sys

from mcp.server.mcpserver import MCPServer

# 1. Initialize the MCP server
# This name is how the server identifying framework registers it
mcp = MCPServer("TensorRT-Optimization-Server")

# Ensure the server can locate the optimizer module in the current directory
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(HERE)
try:
    import optimizer
except ImportError:
    # Fallback placeholder handling in case pathing adjustments occur later
    optimizer = None


def _run_baseline(onnx_path: str, iterations: int) -> dict:
    """Run the ONNX Runtime baseline (baseline.py) in a separate process.

    A separate process keeps ONNX Runtime's CUDA libraries isolated from the
    TensorRT/CuPy libraries loaded in this server, and keeps its output off
    the MCP stdio channel.
    """
    proc = subprocess.run(
        [sys.executable, os.path.join(HERE, "baseline.py"), onnx_path, str(iterations)],
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=300,
    )
    lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
    if proc.returncode != 0 or not lines:
        tail = " | ".join(proc.stderr.strip().splitlines()[-3:])
        raise RuntimeError(f"Baseline run failed: {tail}")
    return ast.literal_eval(lines[-1])


@mcp.tool()
def optimize_model(onnx_path: str, output_engine_path: str = "") -> str:
    """
    Compiles a standard ONNX machine learning model into a highly optimized
    NVIDIA TensorRT .engine file tailored for the local laptop GPU.

    Args:
        onnx_path: The absolute file path to the target .onnx model file.
        output_engine_path: Optional path for the compiled engine. Defaults to renaming the input to .engine.
    """
    if not optimizer:
        return "Error: Core optimizer module could not be initialized."

    if not os.path.exists(onnx_path):
        return f"Error: The targeted ONNX file was not found at path: {onnx_path}"

    # Auto-generate an engine path if none is supplied by the user
    if not output_engine_path:
        output_engine_path = os.path.splitext(onnx_path)[0] + ".engine"

    try:
        success = optimizer.build_engine(onnx_path, output_engine_path)
        if success:
            return f"Success! Model optimized. Compiled TensorRT engine saved to: {output_engine_path}"
        else:
            return "Error: The engine compilation failed. Check system logs for detailed error tracking."
    except Exception as e:
        return f"An exceptional system error occurred during compilation: {str(e)}"


@mcp.tool()
def benchmark_model(engine_path: str, iterations: int = 100) -> str:
    """
    Loads an optimized TensorRT (.engine) file onto the GPU, runs real-time
    inference loops, and measures average latency and throughput frames-per-second (FPS).

    Args:
        engine_path: The absolute file path to the compiled TensorRT .engine file.
        iterations: Total performance test cycles to execute (default: 100).
    """
    if not optimizer:
        return "Error: Core optimizer module could not be initialized."

    if not os.path.exists(engine_path):
        return f"Error: The targeted engine file was not found at path: {engine_path}"

    try:
        # Run the timing profile function from optimizer.py
        results = optimizer.benchmark_engine(engine_path, dummy_iterations=iterations)

        # Format the numbers cleanly into a Markdown table for the AI agent to display
        report = (
            f"### TensorRT Performance Benchmark Report\n"
            f"| Metric | Performance Vector |\n"
            f"| :--- | :--- |\n"
            f"| **Target Engine** | `{os.path.basename(engine_path)}` |\n"
            f"| **Test Cycles** | {iterations} iterations |\n"
            f"| **Average Latency** | {results['latency_ms']:.2f} ms |\n"
            f"| **Throughput Speed** | **{results['fps']:.2f} FPS** |\n\n"
            f"*Tested on {results['gpu']}.*"
        )
        return report
    except Exception as e:
        return f"An operational error occurred during hardware execution loops: {str(e)}"


@mcp.tool()
def compare_performance(onnx_path: str, iterations: int = 1000) -> str:
    """
    Compares the original ONNX model (run with ONNX Runtime on the GPU) against
    its compiled TensorRT engine, and reports latency, throughput and speedup.

    The TensorRT engine must already exist next to the ONNX file (same name,
    .engine extension). Run optimize_model first if it does not.

    Args:
        onnx_path: The absolute file path to the original .onnx model file.
        iterations: Total performance test cycles for each backend (default: 100).
    """
    if not optimizer:
        return "Error: Core optimizer module could not be initialized."

    if not os.path.exists(onnx_path):
        return f"Error: The targeted ONNX file was not found at path: {onnx_path}"

    engine_path = os.path.splitext(onnx_path)[0] + ".engine"
    if not os.path.exists(engine_path):
        return (
            f"Error: No TensorRT engine found at {engine_path}. "
            "Run optimize_model on this ONNX file first."
        )

    try:
        trt_res = optimizer.benchmark_engine(engine_path, dummy_iterations=iterations)
        base_res = _run_baseline(onnx_path, iterations)
    except Exception as e:
        return f"An error occurred during the comparison: {str(e)}"

    speedup = base_res["latency_ms"] / trt_res["latency_ms"]
    report = (
        f"### ONNX Runtime vs TensorRT\n"
        f"| Backend | Avg Latency | Throughput |\n"
        f"| :--- | :--- | :--- |\n"
        f"| ONNX Runtime (CUDA) | {base_res['latency_ms']:.2f} ms | {base_res['fps']:.2f} FPS |\n"
        f"| TensorRT engine | {trt_res['latency_ms']:.2f} ms | {trt_res['fps']:.2f} FPS |\n"
        f"| **Speedup** | **{speedup:.2f}x** | |\n\n"
        f"*Model: `{os.path.basename(onnx_path)}`. {iterations} iterations, batch size 1, "
        f"FP32, GPU execution only. Tested on {trt_res['gpu']}.*"
    )
    return report


if __name__ == "__main__":
    # Start the local server instance utilizing standard input/output (STDIO) transport
    # This allows Claude Desktop to spin up the process and speak directly to it
    mcp.run(transport='stdio')
