import pytest

from ocrzoo.metrics.text_metrics import cer, mean_ned, normalize_str36, wer, word_accuracy


def test_str_metrics():
    assert normalize_str36("Hello, World!") == "helloworld"
    assert word_accuracy(["HELLO", "wrld"], ["hello!", "world"]) == 50.0
    assert mean_ned(["abc"], ["abd"]) == pytest.approx(1 / 3)


def test_cer_wer_are_corpus_level():
    assert cer(["abc", ""], ["abd", "xy"]) == pytest.approx(100 * 3 / 5)
    assert wer(["the cat sat"], ["the cat sat down"]) == pytest.approx(25.0)
