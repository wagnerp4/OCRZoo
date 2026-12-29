"""Text-recognition metrics with explicit normalisation.

Scene-text benchmarks report *word accuracy* after the 36-character protocol
(lowercase, letters and digits only); handwriting benchmarks report corpus-level
CER and WER. Keeping the normaliser explicit makes it part of every result.
"""

import string

from rapidfuzz.distance import Levenshtein

_ALNUM = set(string.digits + string.ascii_letters)


def normalize_str36(text):
    """OpenOCR/PARSeq 36-char protocol: keep [0-9a-zA-Z], then lowercase."""
    return "".join(c for c in text if c in _ALNUM).lower()


def identity(text):
    return text


NORMALIZERS = {"str36": normalize_str36, "none": identity}


def word_accuracy(preds, labels, normalize=normalize_str36):
    """Percentage of exact matches after ``normalize``."""
    if not labels:
        return 0.0
    hits = sum(normalize(p) == normalize(t) for p, t in zip(preds, labels, strict=True))
    return 100.0 * hits / len(labels)


def mean_ned(preds, labels, normalize=normalize_str36):
    """Mean normalised edit distance (0 = perfect), as reported alongside STR accuracy."""
    if not labels:
        return 0.0
    total = 0.0
    for p, t in zip(preds, labels, strict=True):
        p, t = normalize(p), normalize(t)
        total += Levenshtein.distance(p, t) / max(len(p), len(t), 1)
    return total / len(labels)


def cer(preds, labels, normalize=identity):
    """Corpus-level character error rate in percent: total edits / total reference chars."""
    edits = refs = 0
    for p, t in zip(preds, labels, strict=True):
        p, t = normalize(p), normalize(t)
        edits += Levenshtein.distance(p, t)
        refs += len(t)
    return 100.0 * edits / max(refs, 1)


def wer(preds, labels):
    """Corpus-level word error rate in percent (whitespace tokenisation)."""
    edits = refs = 0
    for p, t in zip(preds, labels, strict=True):
        pw, tw = p.split(), t.split()
        edits += Levenshtein.distance(pw, tw)
        refs += len(tw)
    return 100.0 * edits / max(refs, 1)
