"""OCRZoo: open-source OCR training toolkit."""

import os

# Let ops that Apple's MPS backend lacks fall back to the CPU. PyTorch reads
# this when it is imported, so it must be set before any submodule imports it.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
