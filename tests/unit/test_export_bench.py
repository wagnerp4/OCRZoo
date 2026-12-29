import numpy as np
import pytest
import torch

from ocrzoo.cli.export_bench import export_onnx, msr_shapes

ort = pytest.importorskip("onnxruntime")


def test_msr_shapes_cover_every_ratio():
    shapes = msr_shapes(12)
    assert len(shapes) == 12
    assert (64, 64) in shapes and (32, 128) in shapes and (32, 384) in shapes


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 8, 3, stride=(32, 4), padding=1)
        self.fc = torch.nn.Linear(8, 5)

    def forward(self, x):
        return self.fc(self.conv(x).flatten(2).transpose(1, 2))


@pytest.mark.parametrize("shape", [None, (32, 128)])
def test_onnx_export_matches_torch(tmp_path, shape):
    model = Tiny().eval()
    path = tmp_path / "m.onnx"
    export_onnx(model, path, shape=shape)
    x = torch.randn(1, 3, 32, 128)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    out = sess.run(None, {"input": x.numpy()})[0]
    np.testing.assert_allclose(out, model(x).detach().numpy(), atol=1e-5)
    if shape is None:  # dynamic width
        assert sess.run(None, {"input": torch.randn(1, 3, 32, 256).numpy()})[0].shape[1] == 64


def test_fp16_graph_keeps_float32_io(tmp_path):
    pytest.importorskip("onnxconverter_common")
    from ocrzoo.cli.export_bench import to_fp16
    model = Tiny().eval()
    export_onnx(model, tmp_path / "m.onnx", shape=(32, 128))
    to_fp16(tmp_path / "m.onnx", tmp_path / "m16.onnx")
    x = torch.randn(1, 3, 32, 128)
    out = ort.InferenceSession(str(tmp_path / "m16.onnx"), providers=["CPUExecutionProvider"]).run(None, {"input": x.numpy()})[0]
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, model(x).detach().numpy(), atol=1e-2)
