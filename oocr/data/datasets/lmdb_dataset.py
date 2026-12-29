"""Readers for the standard text-recognition test and training sets.

* :class:`LmdbTextDataset` reads the LMDB layout used by OpenOCR-Data,
  deep-text-recognition-benchmark and PARSeq (keys ``num-samples``,
  ``image-%09d``, ``label-%09d``, 1-indexed).
* :class:`ParquetLineDataset` reads the Teklia HTR mirrors on Hugging Face
  (parquet files with ``image`` and ``text`` columns).

Both return ``(PIL.Image, label)`` pairs; resizing and normalisation are left
to the model adapter, so one dataset can feed models with different input rules.
"""

import io
import re
import unicodedata
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

#: The 94 printable ASCII characters used by OpenOCR and PARSeq for training.
CHARSET_94 = "".join(chr(c) for c in range(33, 127))


def openocr_label(label, max_len=25, charset=CHARSET_94):
    """Apply the OpenOCR/PARSeq test-label protocol.

    Remove whitespace, fold to ASCII (NFKD), drop labels longer than ``max_len``
    and remove characters outside ``charset``. Returns ``None`` for dropped labels.
    """
    label = "".join(label.split())
    label = unicodedata.normalize("NFKD", label).encode("ascii", "ignore").decode()
    if max_len is not None and len(label) > max_len:
        return None
    label = re.sub(f"[^{re.escape(charset)}]", "", label)
    return label or None


_ENVS = {}


def _open_env(root):
    """One read-only LMDB handle per directory and process (LMDB forbids opening twice)."""
    import lmdb

    key = str(root)
    if key not in _ENVS:
        _ENVS[key] = lmdb.open(key, readonly=True, lock=False, readahead=False, meminit=False)
    return _ENVS[key]


class LmdbTextDataset(Dataset):
    """Cropped word or line images stored in one LMDB directory.

    Args:
        root: directory containing ``data.mdb``.
        protocol: ``"openocr"`` applies :func:`openocr_label` and skips dropped
            samples (the protocol behind the SVTRv2 tables); ``None`` keeps raw labels.
        max_len: label length limit for the ``"openocr"`` protocol; ``None`` disables it (LTB).
        limit: read at most this many samples (for smoke tests).
    """

    def __init__(self, root, protocol="openocr", max_len=25, limit=None):
        self.root = Path(root).expanduser().resolve()
        self.name = self.root.name
        self.env = _open_env(self.root)
        self.items = []  # (lmdb index, label)
        with self.env.begin() as txn:
            n = int(txn.get(b"num-samples"))
            for i in range(1, n + 1):
                raw = txn.get(b"label-%09d" % i)
                if raw is None:
                    continue
                label = raw.decode("utf-8")
                if protocol == "openocr":
                    label = openocr_label(label, max_len=max_len)
                    if label is None:
                        continue
                self.items.append((i, label))
                if limit and len(self.items) >= limit:
                    break
        self.num_raw = n

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        i, label = self.items[idx]
        with self.env.begin() as txn:
            buf = txn.get(b"image-%09d" % i)
        return Image.open(io.BytesIO(buf)).convert("RGB"), label


class ParquetLineDataset(Dataset):
    """Handwritten text lines from a Teklia-style parquet file (``image``, ``text``)."""

    def __init__(self, path, limit=None):
        import pyarrow.parquet as pq

        self.path = Path(path).expanduser()
        self.name = f"{self.path.parent.parent.name}/{self.path.stem}"
        table = pq.read_table(self.path)
        if limit:
            table = table.slice(0, limit)
        self.texts = table.column("text").to_pylist()
        self.images = table.column("image").to_pylist()

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        img = self.images[idx]
        data = img["bytes"] if isinstance(img, dict) else img
        return Image.open(io.BytesIO(data)).convert("RGB"), self.texts[idx]


class ImageListDataset(Dataset):
    """``<relative image path>\\t<label>`` list files, e.g. OpenOCR's LTB length buckets."""

    def __init__(self, list_file, root=None, limit=None):
        self.list_file = Path(list_file).expanduser()
        self.root = Path(root).expanduser() if root else self.list_file.parent
        self.name = self.list_file.stem
        self.items = []
        for line in self.list_file.read_text(encoding="utf-8").splitlines():
            if "\t" in line:
                path, label = line.split("\t", 1)
                self.items.append((path, label))
            if limit and len(self.items) >= limit:
                break

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        return Image.open(self.root / path).convert("RGB"), label
