# mcp\_tensorrt

A TensorRT model-optimization and benchmarking engine exposed as an [MCP](https://modelcontextprotocol.io) server. It lets an AI assistant such as Claude Desktop use a local NVIDIA GPU to compile an ONNX model into a TensorRT engine, benchmark it, and compare it against an ONNX Runtime baseline.

## What it does

Claude Desktop can call three tools exposed by this server:

|Tool|Purpose|
|-|-|
|`optimize\_model`|Compiles an ONNX model into a TensorRT `.engine` file for the local GPU|
|`benchmark\_model`|Loads an engine and reports average latency and throughput (FPS)|
|`compare\_performance`|Benchmarks the original ONNX model (ONNX Runtime, CUDA) against its TensorRT engine and reports the speedup|

## Results

NVIDIA GeForce GTX 1650 (4 GB), 1000 iterations, batch size 1, FP32, GPU execution only:

|Model|ONNX Runtime (CUDA)|TensorRT|Speedup|
|-|-|-|-|
|MobileNetV2|2.17 ms / 461.55 FPS|1.13 ms / 886.65 FPS|**1.92x**|
|ResNet-50|7.28 ms / 137.33 FPS|4.23 ms / 236.54 FPS|**1.72x**|

### Methodology

* Both backends run the same ONNX model on the same GPU, with random input held in GPU memory and outputs kept on the GPU, so no host-to-device copies are timed.
* Each benchmark does 10 warm-up runs before timing.
* Dynamic dimensions (batch size) are pinned to 1.
* ONNX Runtime uses its CUDA execution provider with IO binding. The comparison script checks that the CUDA provider is actually active, because ONNX Runtime can silently fall back to the CPU.
* Results vary slightly between runs on a laptop GPU. ResNet-50 measured 1.71x and 1.72x in two separate 1000-iteration runs. Runs with only 100 iterations were noticeably noisier, so 1000 iterations is recommended.

## Tested setup

|Component|Version / model|c
|-|-|
|OS|Windows 11|
|GPU|NVIDIA GeForce GTX 1650 (4 GB)|
|Python|3.12|
|TensorRT|`tensorrt-cu12` 11.4.0.106|
|ONNX Runtime|`onnxruntime-gpu` 1.32.0|
|Client|Claude Desktop|

## Project files

|File|Purpose|
|-|-|
|`server.py`|MCP server (stdio transport) exposing the three tools|
|`optimizer.py`|TensorRT engine build and benchmark logic|
|`baseline.py`|ONNX Runtime GPU baseline benchmark (run as a separate process by the server)|
|`create\_model.py`|Builds a small dummy ONNX model for testing|
|`test\_run.py`|Runs the pipeline without Claude Desktop to verify the GPU setup|
|`claude\_desktop\_config.json`|Example Claude Desktop configuration|
|`requirements.txt`|Python dependencies|

## Setup

1. Install an NVIDIA driver that supports CUDA, and check it with `nvidia-smi`.
2. Install Python 3.12. TensorRT bindings may not be available for newer Python versions.
3. Create a virtual environment and install the dependencies:

```
cd C:\\mcp\_tensorrt
python -m venv venv312
venv312\\Scripts\\activate
pip install -r requirements.txt
```

4. The ONNX Runtime baseline needs the CUDA and cuDNN libraries. If `baseline.py` reports that the CUDA provider is not active, install them with pip:

```
pip install "onnxruntime-gpu\[cuda,cudnn]"
```

5. Verify the setup:

```
python -c "import tensorrt; print(tensorrt.\_\_version\_\_)"
python test\_run.py
```

`test\_run.py` builds a dummy ONNX model, compiles a TensorRT engine and prints benchmark results.

## Get a real model

Models are not stored in this repository. Download them from the ONNX Model Zoo:

```
curl -L -o mobilenetv2-12.onnx https://github.com/onnx/models/raw/main/validated/vision/classification/mobilenet/model/mobilenetv2-12.onnx
curl -L -o resnet50-v1-12.onnx https://github.com/onnx/models/raw/main/validated/vision/classification/resnet/model/resnet50-v1-12.onnx
```

Then build an engine and compare without Claude Desktop:

```
python -c "import optimizer; print(optimizer.build\_engine('resnet50-v1-12.onnx', 'resnet50-v1-12.engine'))"
python -c "import server; print(server.compare\_performance('resnet50-v1-12.onnx', 1000))"
```

## Connect to Claude Desktop

Add the server to `claude\_desktop\_config.json` (in Claude Desktop: Settings, Developer, Edit Config). Change the paths if your project lives elsewhere. Use double backslashes on Windows.

```json
{
  "mcpServers": {
    "mcp\_tensorrt": {
      "command": "C:\\\\mcp\_tensorrt\\\\venv312\\\\Scripts\\\\python.exe",
      "args": \["C:\\\\mcp\_tensorrt\\\\server.py"]
    }
  }
}
```

Fully quit Claude Desktop from the system tray and reopen it. The server should appear under Plugins in the chat box menu.

## Usage

In a new chat, ask:

> Use the mcp\_tensorrt optimize\_model tool on C:\\mcp\_tensorrt\\resnet50-v1-12.onnx

Then:

> Use the mcp\_tensorrt compare\_performance tool on C:\\mcp\_tensorrt\\resnet50-v1-12.onnx

Approve the tool permission prompts when they appear. `compare\_performance` expects the engine to already exist next to the ONNX file, so run `optimize\_model` first.

![Claude Desktop running compare_performance](docs/claude_desktop_demo.png)

## Known limitations

* FP16 is not enabled yet: `BuilderFlag.FP16` does not exist in TensorRT 11, so engines are built in FP32.
* Only batch size 1 is benchmarked. Dynamic dimensions are pinned to 1.
* CuPy may print a "CUDA path could not be detected" warning. It is harmless if the benchmark runs. If CuPy fails to load, set the `CUDA\_PATH` environment variable.
* The GTX 1650 has 4 GB of VRAM, which limits the size of models you can optimize.
* Benchmarks use random input and measure GPU execution only, not an end-to-end pipeline with preprocessing and data transfer.

## Ideas for future work

* Enable reduced precision (FP16) through the TensorRT 11 API and add it to the results table
* Benchmark larger batch sizes and more models
* Report accuracy checks alongside speed

