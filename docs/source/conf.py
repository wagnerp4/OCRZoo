import os
import sys

# Repo root, so autodoc can import the ocrzoo package (and data/ for the generator).
sys.path.insert(0, os.path.abspath("../.."))

# Project information
project = "OCRZoo"
copyright = "2024, Philipp Wagner"
author = "Philipp Wagner"
release = "0.1.0"

# Extensions
extensions = [
    "sphinx.ext.autodoc",  # API documentation
    "sphinx.ext.napoleon",  # Support for Google/NumPy docstrings
    "sphinx.ext.viewcode",  # Add links to source code
    "sphinx.ext.githubpages",  # GitHub pages support
    "sphinx.ext.intersphinx",  # Link to other projects' documentation
]

# Theme settings
html_theme = "alabaster"  # Use Read the Docs theme

# Napoleon settings
napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = True
napoleon_include_private_with_doc = False

# Autodoc settings
# The docs workflow installs only Sphinx, so mock the heavy runtime
# dependencies; autodoc only needs the modules to import.
autodoc_mock_imports = [
    "albumentations",
    "cv2",
    "easyocr",
    "evaluate",
    "fontTools",
    "matplotlib",
    "numpy",
    "pandas",
    "pdfplumber",
    "PIL",
    "sklearn",
    "torch",
    "torchvision",
    "tqdm",
    "transformers",
    "yaml",
]
autodoc_member_order = "bysource"
autodoc_typehints = "description"
