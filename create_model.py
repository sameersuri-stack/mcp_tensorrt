import os

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def create_dummy_onnx(output_path="dummy_model.onnx"):
    """Create a tiny valid ONNX model (Conv + ReLU) for testing TensorRT."""
    w = numpy_helper.from_array(
        np.random.randn(16, 3, 3, 3).astype(np.float32), "conv_w"
    )
    b = numpy_helper.from_array(np.zeros(16, np.float32), "conv_b")

    nodes = [
        helper.make_node(
            "Conv", ["input", "conv_w", "conv_b"], ["conv_out"], pads=[1, 1, 1, 1]
        ),
        helper.make_node("Relu", ["conv_out"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes,
        "dummy",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 224, 224])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 16, 224, 224])],
        initializer=[w, b],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)

    path = os.path.abspath(output_path)
    onnx.save(model, path)
    print(f"[Success] Dummy model saved: {path}")
    return path


if __name__ == "__main__":
    create_dummy_onnx()