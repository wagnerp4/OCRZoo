import torch

from ocrzoo.utils.util import get_device


def test_override_wins(monkeypatch):
    monkeypatch.setenv("OCRZOO_DEVICE", "cpu")
    assert get_device() == torch.device("cpu")


def test_old_override_name_still_works(monkeypatch):
    monkeypatch.delenv("OCRZOO_DEVICE", raising=False)
    monkeypatch.setenv("OOCR_DEVICE", "cpu")
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert get_device() == torch.device("cpu")


def test_prefers_mps_without_cuda(monkeypatch):
    monkeypatch.delenv("OCRZOO_DEVICE", raising=False)
    monkeypatch.delenv("OOCR_DEVICE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert get_device() == torch.device("mps")


def test_falls_back_to_cpu(monkeypatch):
    monkeypatch.delenv("OCRZOO_DEVICE", raising=False)
    monkeypatch.delenv("OOCR_DEVICE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert get_device() == torch.device("cpu")


def test_mps_fallback_enabled():
    import os

    import ocrzoo  # noqa: F401

    assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1"
