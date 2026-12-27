import torch

from oocr.utils.util import get_device


def test_override_wins(monkeypatch):
    monkeypatch.setenv("OOCR_DEVICE", "cpu")
    assert get_device() == torch.device("cpu")


def test_prefers_mps_without_cuda(monkeypatch):
    monkeypatch.delenv("OOCR_DEVICE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert get_device() == torch.device("mps")


def test_falls_back_to_cpu(monkeypatch):
    monkeypatch.delenv("OOCR_DEVICE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert get_device() == torch.device("cpu")


def test_mps_fallback_enabled():
    import os

    import oocr  # noqa: F401

    assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1"
