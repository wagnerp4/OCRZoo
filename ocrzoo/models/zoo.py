"""Pretrained recognisers from other projects behind one interface: ``predict(list[PIL]) -> list[str]``.

    from ocrzoo.models.zoo import load
    model = load("parseq", device="cuda")
    model.predict([image])

Every model keeps its own input size, normalisation and decoding, so results are those of the released model.
Weights are downloaded on first use. Extra packages, not all of which fit in one environment:

* PARSeq release: ``pytorch-lightning timm nltk``
* PaddleOCR: ``rapidocr onnxruntime onnx`` (or ``onnxruntime-gpu``; PaddleOCR's models as ONNX); docTR: ``python-doctr``
* OpenOCRv2, PaddleOCR-VL, GOT-OCR2: ``transformers>=5``
"""

import math

import numpy as np
import torch


def _count(*modules):
    return sum(p.numel() for m in modules for p in m.parameters())


def _fast_dtype(device):
    """float16 on GPUs that gain from it (Volta and newer); older ones run it slower than float32."""
    if str(device).startswith("cuda") and torch.cuda.get_device_capability(device)[0] >= 7:
        return torch.float16
    return torch.float32


class StrhubRecognizer:
    """Models released with PARSeq (https://github.com/baudm/parseq), trained on real data."""

    def __init__(self, name, device="cpu"):
        import torchvision.transforms as T

        self.model = torch.hub.load("baudm/parseq", name, pretrained=True, trust_repo=True).eval().to(device)
        self.transform = T.Compose([T.Resize(tuple(self.model.hparams.img_size), T.InterpolationMode.BICUBIC),
                                    T.ToTensor(), T.Normalize(0.5, 0.5)])
        self.device, self.num_params = device, _count(self.model)

    @torch.no_grad()
    def predict(self, images, batch_size=128):
        out = []
        for s in range(0, len(images), batch_size):
            x = torch.stack([self.transform(im) for im in images[s:s + batch_size]]).to(self.device)
            out += self.model.tokenizer.decode(self.model(x).softmax(-1))[0]
        return out


class TrOCRRecognizer:
    """TrOCR checkpoints from Hugging Face, greedy decoding."""

    def __init__(self, name, device="cpu", max_new_tokens=32):
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        self.dtype = _fast_dtype(device)
        self.processor = TrOCRProcessor.from_pretrained(name)
        self.model = VisionEncoderDecoderModel.from_pretrained(name, torch_dtype=self.dtype).eval().to(device)
        self.device, self.max_new_tokens, self.num_params = device, max_new_tokens, _count(self.model)

    @torch.no_grad()
    def predict(self, images, batch_size=32):
        out = []
        for s in range(0, len(images), batch_size):
            x = self.processor(images=list(images[s:s + batch_size]), return_tensors="pt").pixel_values
            ids = self.model.generate(x.to(self.device, self.dtype), num_beams=1, do_sample=False,
                                      max_new_tokens=self.max_new_tokens)
            out += self.processor.batch_decode(ids, skip_special_tokens=True)
        return out


class EasyOCRRecognizer:
    """EasyOCR's recogniser on whole crops, without its text detector. Runs one image at a time."""

    def __init__(self, lang="en", device="cpu"):
        import easyocr

        self.reader = easyocr.Reader([lang], gpu=False if str(device) == "cpu" else str(device), detector=False,
                                     verbose=False)
        self.num_params = _count(self.reader.recognizer)

    def predict(self, images, batch_size=1):
        return [" ".join(self.reader.recognize(np.array(im.convert("L")), detail=0)) for im in images]


class PaddleRecognizer:
    """PaddleOCR recognisers converted to ONNX by RapidOCR; recognition only."""

    def __init__(self, version, size, lang="ch", device="cpu"):
        import onnx
        import onnxruntime
        from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR

        cuda = str(device).startswith("cuda")
        if cuda:
            onnxruntime.preload_dlls()  # use the CUDA libraries that come with PyTorch
        engine = RapidOCR(params={"EngineConfig.onnxruntime.use_cuda": cuda,
                                  # the default (exhaustive) search reruns for every new input width
                                  "EngineConfig.onnxruntime.cuda_ep_cfg.cudnn_conv_algo_search": "DEFAULT",
                                  "Rec.ocr_version": OCRVersion(version), "Rec.model_type": ModelType(size),
                                  "Rec.lang_type": LangRec(lang), "Global.log_level": "error"})
        self.rec = engine._load_rec_model()
        if cuda and "CUDAExecutionProvider" not in self.rec.session.session.get_providers():
            raise RuntimeError("ONNX Runtime has no CUDA support here; install onnxruntime-gpu or use --device cpu")
        graph = onnx.load(self.rec.session.session._model_path).graph
        weights = [*graph.initializer, *(a.t for n in graph.node if n.op_type == "Constant" for a in n.attribute)]
        self.num_params = sum(math.prod(t.dims) for t in weights if t.data_type in (1, 10))  # float32, float16

    def predict(self, images, batch_size=None):
        from rapidocr.ch_ppocr_rec.typings import TextRecInput

        return list(self.rec(TextRecInput(img=[np.array(im)[:, :, ::-1] for im in images])).txts)


class DoctrRecognizer:
    """docTR recognition models (https://github.com/mindee/doctr)."""

    def __init__(self, arch, device="cpu"):
        from doctr.models import recognition_predictor

        self.model = recognition_predictor(arch, pretrained=True, batch_size=64).to(device)
        self.num_params = _count(self.model.model)

    def predict(self, images, batch_size=64):
        return [text for text, _ in self.model([np.array(im) for im in images])]


class OpenOCRv2Recognizer:
    """OpenOCRv2 multilingual recognisers; ``kind`` is ``"ctc"`` or ``"ar"``. Runs code from the model repository."""

    def __init__(self, kind, device="cpu"):
        from transformers import AutoModel

        self.model = AutoModel.from_pretrained("Yesianrohn/OpenOCRv2", subfolder=f"rec_{kind}",
                                               revision="e315659c76f611c02b1062e11cc95d4d71aab605",
                                               trust_remote_code=True).to(device).eval()
        self.num_params = _count(self.model)

    def predict(self, images, batch_size=32):
        # batch_size stays 32: it sets the padding, and the published accuracy uses 32
        res = self.model.recognize([np.array(im)[:, :, ::-1].copy() for im in images], batch_size=32)
        if any(math.isnan(score) for _, score in res):  # recognize() hides errors such as out-of-memory
            raise RuntimeError("OpenOCRv2 failed on part of the batch")
        return [text for text, _ in res]


class VLMRecognizer:
    """Vision-language OCR models from Hugging Face, greedy decoding. ``prompt=None``: the model needs no prompt."""

    def __init__(self, name, prompt=None, device="cpu", max_new_tokens=32, dtype=None):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.dtype = dtype or _fast_dtype(device)
        self.processor = AutoProcessor.from_pretrained(name)
        self.processor.tokenizer.padding_side = "left"
        self.model = AutoModelForImageTextToText.from_pretrained(name, dtype=self.dtype).eval().to(device)
        self.device, self.prompt, self.max_new_tokens = device, prompt, max_new_tokens
        self.num_params = _count(self.model)

    @torch.no_grad()
    def predict(self, images, batch_size=4):
        out = []
        for s in range(0, len(images), batch_size):
            batch = list(images[s:s + batch_size])
            if self.prompt is None:
                x = self.processor(batch, return_tensors="pt")
            else:
                chats = [[{"role": "user", "content": [{"type": "image", "image": im},
                                                       {"type": "text", "text": self.prompt}]}] for im in batch]
                x = self.processor.apply_chat_template(chats, add_generation_prompt=True, tokenize=True,
                                                       return_dict=True, return_tensors="pt",
                                                       processor_kwargs={"padding": True})
            x = x.to(self.device, self.dtype)
            stop = {"stop_strings": "<|im_end|>", "tokenizer": self.processor.tokenizer} if self.prompt is None else {}
            ids = self.model.generate(**x, do_sample=False, max_new_tokens=self.max_new_tokens,
                                      use_cache=True, **stop)  # some released configs switch the cache off
            out += self.processor.batch_decode(ids[:, x["input_ids"].shape[1]:], skip_special_tokens=True)
        return out


#: training data of the PARSeq release; its sources overlap with those of Union14M
REAL = "real (COCO-Text, TextOCR, OpenVINO, ArT, ...)"

#: name -> (family, training data, loader)
ZOO = {
    **{name: (family, REAL, lambda device, name=name: StrhubRecognizer(name, device))
       for name, family in [("crnn", "CTC"), ("trba", "attention"), ("vitstr", "transformer"),
                            ("abinet", "transformer"), ("parseq_tiny", "transformer"), ("parseq", "transformer")]},
    "trocr-base-str": ("transformer", "synthetic + STR benchmark training sets",
                       lambda device: TrOCRRecognizer("microsoft/trocr-base-str", device)),
    "easyocr-en": ("package", "not published", lambda device: EasyOCRRecognizer("en", device)),
    "ppocrv5-mobile-en": ("package", "not published",
                          lambda device: PaddleRecognizer("PP-OCRv5", "mobile", "en", device=device)),
    "ppocrv5-server": ("package", "not published", lambda device: PaddleRecognizer("PP-OCRv5", "server", device=device)),
    "ppocrv6-medium": ("package", "not published", lambda device: PaddleRecognizer("PP-OCRv6", "medium", device=device)),
    **{f"doctr-{arch}": ("package", "not published", lambda device, arch=arch: DoctrRecognizer(arch, device))
       for arch in ["crnn_vgg16_bn", "vitstr_small", "parseq", "viptr_tiny"]},
    "openocrv2-ctc": ("CTC", "multilingual, 229 languages", lambda device: OpenOCRv2Recognizer("ctc", device)),
    "openocrv2-ar": ("transformer", "multilingual, 229 languages", lambda device: OpenOCRv2Recognizer("ar", device)),
    "paddleocr-vl-1.5": ("VLM", "multilingual documents",
                         lambda device: VLMRecognizer("PaddlePaddle/PaddleOCR-VL-1.5", "OCR:", device)),
    "got-ocr2": ("VLM", "documents and scene text",
                 lambda device: VLMRecognizer("stepfun-ai/GOT-OCR-2.0-hf", None, device,  # float32 needs more than 6 GB
                                              dtype=torch.float16 if str(device).startswith("cuda") else None)),
}


def load(name, device="cpu"):
    if name not in ZOO:
        raise ValueError(f"unknown model {name!r}; choose from {', '.join(ZOO)}")
    return ZOO[name][2](device)
