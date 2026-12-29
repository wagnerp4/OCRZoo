from PIL import Image

from ocrzoo.models.openocr_adapter import msr_shape, msr_tensor


def test_msr_shapes_match_openocr():
    assert msr_shape(30, 32) == (64, 64)  # ratio 1
    assert msr_shape(100, 32) == (112, 40)  # ratio 3
    assert msr_shape(200, 32) == (192, 32)  # ratio 6 -> 32 * 6
    assert msr_shape(2000, 32) == (384, 32)  # clipped at max_ratio 12
    x = msr_tensor(Image.new("RGB", (200, 32), "white"))
    assert tuple(x.shape) == (3, 32, 192) and float(x.max()) == 1.0
