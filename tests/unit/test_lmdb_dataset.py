import io

import pytest
from PIL import Image

from ocrzoo.data.datasets.lmdb_dataset import ImageListDataset, LmdbTextDataset, openocr_label

lmdb = pytest.importorskip("lmdb")


def _png(w=40, h=10):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), "white").save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def lmdb_dir(tmp_path):
    labels = ["Hello", "café", "x" * 30, "a b", "€"]
    env = lmdb.open(str(tmp_path), map_size=1 << 22)
    with env.begin(write=True) as txn:
        for i, lab in enumerate(labels, 1):
            txn.put(b"image-%09d" % i, _png())
            txn.put(b"label-%09d" % i, lab.encode())
        txn.put(b"num-samples", str(len(labels)).encode())
    env.close()
    return tmp_path


def test_openocr_label_protocol():
    assert openocr_label("café") == "cafe"
    assert openocr_label("a b") == "ab"
    assert openocr_label("x" * 26) is None
    assert openocr_label("x" * 26, max_len=None) == "x" * 26
    assert openocr_label("™") == "TM"
    assert openocr_label("€") is None


def test_lmdb_dataset_filters_like_openocr(lmdb_dir):
    ds = LmdbTextDataset(lmdb_dir)
    assert ds.num_raw == 5
    assert [lab for _, lab in ds.items] == ["Hello", "cafe", "ab"]
    img, lab = ds[0]
    assert img.size == (40, 10) and lab == "Hello"
    raw = LmdbTextDataset(lmdb_dir, protocol=None)
    assert len(raw) == 5


def test_image_list_dataset(tmp_path):
    (tmp_path / "img").mkdir()
    Image.new("RGB", (300, 20)).save(tmp_path / "img/a.png")
    (tmp_path / "list.txt").write_text("img/a.png\ta long label with spaces\n")
    ds = ImageListDataset(tmp_path / "list.txt")
    img, lab = ds[0]
    assert img.size == (300, 20) and lab == "a long label with spaces"
