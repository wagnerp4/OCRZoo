"""Run OpenOCR recognisers (SVTRv2, SMTR, ...) from an OpenOCR checkout.

OpenOCR is not a pip dependency: point ``openocr_root`` (or ``$OPENOCR_ROOT``)
at a clone of https://github.com/Topdu/OpenOCR. The adapter reproduces
OpenOCR's test-time multi-size resize (MSR, ``padding=False``) in the variant the
model's config asks for: bicubic RGB (``RatioDataSetTVResize``: SVTRv2, MDiff4STR)
or OpenCV bilinear BGR (``RatioDataSet``: IGTR, SMTR), so numbers are comparable.
"""

import copy
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as F
import yaml

# MSR target shapes (W, H) for rounded aspect ratios 1-4; ratio r > 4 maps to (32 r, 32).
_BASE_SHAPES = [(64, 64), (96, 48), (112, 40), (128, 32)]


def msr_shape(w, h, max_ratio=12):
    r = min(max(round(w / h), 1), max_ratio)
    return _BASE_SHAPES[r - 1] if r <= 4 else (32 * r, 32)


def msr_tensor(img, max_ratio=12):
    """PIL RGB image -> normalised tensor at its MSR shape (no padding, bicubic)."""
    w, h = msr_shape(*img.size, max_ratio=max_ratio)
    img = F.resize(img, (h, w), interpolation=F.InterpolationMode.BICUBIC)
    return F.normalize(F.to_tensor(img), [0.5], [0.5])


def msr_tensor_cv2(img, max_ratio=12):
    """Same shapes as :func:`msr_tensor`, but resized like OpenOCR's ``RatioDataSet`` (OpenCV bilinear, BGR)."""
    import cv2

    size = msr_shape(*img.size, max_ratio=max_ratio)
    bgr = cv2.resize(np.asarray(img)[:, :, ::-1], size, interpolation=cv2.INTER_LINEAR)
    return torch.from_numpy(bgr.transpose(2, 0, 1).astype(np.float32) / 255 - 0.5) / 0.5


class OpenOCRRecognizer:
    """Wrap an OpenOCR rec config + checkpoint as ``predict(list[PIL]) -> list[str]``.

    Args:
        config: OpenOCR yaml (the ``config.yml`` shipped with a checkpoint).
        checkpoint: ``best.pth``.
        head: ``"ctc"`` uses the CTC branch only (the deployable model); ``"gtc"``
            uses the guidance decoder (e.g. SMTR) when the config trained one.
        max_ratio: aspect-ratio cap; ``None`` takes the value from the config.
        decoder_opts: overrides for the config's decoder, e.g. ``{"ar": True}`` for IGTR-AR.
    """

    def __init__(self, config, checkpoint, openocr_root=None, device="cpu", head="ctc", max_ratio=12,
                 decoder_opts=None):
        root = Path(openocr_root or os.environ.get("OPENOCR_ROOT", "")).expanduser().resolve()
        if not (root / "openrec").is_dir():
            raise FileNotFoundError(f"OpenOCR checkout not found at {root!s}; set OPENOCR_ROOT")
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from openrec.modeling import build_model
        from openrec.postprocess import build_post_process

        cfg = yaml.safe_load(Path(config).read_text())
        for section in (cfg["Global"], cfg["PostProcess"]):
            if section.get("character_dict_path"):
                section["character_dict_path"] = str(root / "tools/utils" / Path(section["character_dict_path"]).name)
        decoder = cfg["Architecture"]["Decoder"]
        decoder.update(decoder_opts or {})
        self.has_gtc = decoder.get("name", "").startswith("GTCDecoder")
        if self.has_gtc:
            decoder["infer_gtc"] = True  # build both heads so the checkpoint loads strictly
        elif head == "gtc":
            raise ValueError("config has no guidance decoder; use head='ctc'")
        self.post = build_post_process(copy.deepcopy(cfg["PostProcess"]), cfg["Global"])
        decoder["out_channels"] = self.post.get_character_num()
        self.model = build_model(cfg["Architecture"])
        state = torch.load(checkpoint, map_location="cpu")
        self.model.load_state_dict(state.get("state_dict", state), strict=True)
        if self.has_gtc and head == "ctc":
            self.model.decoder.infer_gtc = False  # skip the guidance decoder entirely
        self.model.eval().to(device)
        evaluation = cfg.get("Eval", {})
        self.max_ratio = max_ratio or evaluation.get("loader", {}).get("max_ratio", 12)
        dataset = evaluation.get("dataset", {})
        self.to_tensor = msr_tensor
        if dataset.get("name") == "RatioDataSet" and not dataset.get("padding", True):
            self.to_tensor = msr_tensor_cv2
        self.device, self.head = device, head
        self.num_params = sum(p.numel() for n, p in self.model.named_parameters() if "gtc_decoder" not in n)

    @torch.no_grad()
    def predict(self, images, batch_size=128):
        """Recognise PIL images; images are grouped by MSR shape so each batch is one size."""
        out = [None] * len(images)
        groups = {}
        for i, img in enumerate(images):
            groups.setdefault(msr_shape(*img.size, max_ratio=self.max_ratio), []).append(i)
        for idx in groups.values():
            for s in range(0, len(idx), batch_size):
                chunk = idx[s:s + batch_size]
                x = torch.stack([self.to_tensor(images[i], self.max_ratio) for i in chunk]).to(self.device)
                preds = self.model(x)
                if self.has_gtc and self.head == "gtc":
                    texts = self.post(preds)[0]
                elif self.has_gtc:
                    texts = self.post.ctc_label_decode(preds)
                else:
                    texts = self.post(preds)
                for i, (text, _conf) in zip(chunk, texts):
                    out[i] = text
        return out
