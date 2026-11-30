import os
import sys
from mcp.server.mcpserver import MCPServer

# 1. Initialize FastMCP Server
# This name is how the server identifying framework registers it
mcp = MCPServer("TensorRT-Optimization-Server")

# Ensure the server can locate the optimizer module in the current directory
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
try:
    import optimizer
except ImportError:
    # Fallback placeholder handling in case pathing adjustments occur later
    optimizer = None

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

if __name__ == "__main__":
    # Start the local server instance utilizing standard input/output (STDIO) transport
    # This allows Claude Desktop to spin up the process and speak directly to it
    mcp.run(transport='stdio')