import os

import optimizer
from create_model import create_dummy_onnx

here = os.path.dirname(os.path.abspath(__file__))
onnx_path = create_dummy_onnx(os.path.join(here, "dummy_model.onnx"))
engine_path = os.path.join(here, "dummy_model.engine")

if optimizer.build_engine(onnx_path, engine_path):
    results = optimizer.benchmark_engine(engine_path, 100)
    print("Benchmark results:", results)
else:
    print("Engine build failed, see messages above.")