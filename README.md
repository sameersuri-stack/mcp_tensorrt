# mcp_tensorrt

A TensorRT model-optimization engine exposed as an [MCP](https://modelcontextprotocol.io) server. It lets an AI assistant such as Claude Desktop use a local NVIDIA GPU to compile an ONNX model into a TensorRT engine and return benchmark results (latency and FPS).

## What it does

1. Claude Desktop calls the **Optimize model** tool exposed by this server.
2. The server builds a TensorRT engine from an ONNX model file.
3. It benchmarks the engine on the local GPU and returns latency, throughput and the GPU name.

## Tested setup

| Component | Version / model |
|---|---|
| OS | Windows 11 |
| GPU | NVIDIA GeForce GTX 1650 (4 GB) |
| Python | 3.12 |
| TensorRT | `tensorrt-cu12` 11.4.0.106 |
| Client | Claude Desktop |

## Project files

| File | Purpose |
|---|---|
| `server.py` | MCP server (stdio transport) that exposes the optimization tool |
| `optimizer.py` | TensorRT engine build and benchmark logic |
| `create_model.py` | Builds a small dummy ONNX model for testing |
| `test_run.py` | Runs the pipeline without Claude Desktop to verify the GPU setup |
| `claude_desktop_config.json` | Example Claude Desktop configuration |
| `requirements.txt` | Python dependencies |

## Setup

1. Install an NVIDIA driver that supports CUDA, and check it with `nvidia-smi`.
2. Install Python 3.12. TensorRT bindings may not be available for newer Python versions.
3. Create a virtual environment and install the dependencies:

```
cd C:\mcp_tensorrt
python -m venv venv312
venv312\Scripts\activate
pip install -r requirements.txt
```

4. Verify the setup:

```
python -c "import tensorrt; print(tensorrt.__version__)"
python test_run.py
```

`test_run.py` builds a dummy ONNX model, compiles a TensorRT engine and prints benchmark results.

## Connect to Claude Desktop

Add the server to `claude_desktop_config.json` (in Claude Desktop: Settings, Developer, Edit Config). Change the paths if your project lives elsewhere. Use double backslashes on Windows.

```json
{
  "mcpServers": {
    "mcp_tensorrt": {
      "command": "C:\\mcp_tensorrt\\venv312\\Scripts\\python.exe",
      "args": ["C:\\mcp_tensorrt\\server.py"]
    }
  }
}
```

Fully quit Claude Desktop from the system tray and reopen it. The server should appear under Plugins in the chat box menu.

## Usage

In a new chat, ask:

> Use the mcp_tensorrt tool to optimize C:\mcp_tensorrt\dummy_model.onnx and give me the benchmark.

Approve the tool permission prompt when it appears.

## Example result

Dummy model, 100 iterations, NVIDIA GeForce GTX 1650:

| Metric | Result |
|---|---|
| Average latency | 0.69 ms |
| Throughput | 1457.90 FPS |

This benchmark covers the optimized engine only. There is no baseline comparison against the original ONNX model yet.

## Known limitations

- FP16 is skipped: `BuilderFlag.FP16` does not exist in TensorRT 11, so engines are built without it.
- CuPy may print a "CUDA path could not be detected" warning. It is harmless if the benchmark runs. If CuPy fails to load, set the `CUDA_PATH` environment variable.
- The GTX 1650 has 4 GB of VRAM, which limits the size of models you can optimize.

## Ideas for future work

- Add an ONNX Runtime baseline to report a speedup figure
- Enable reduced precision using the TensorRT 11 API
- Benchmark real computer-vision models such as ResNet or MobileNet
