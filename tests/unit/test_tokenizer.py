import logging
from types import SimpleNamespace

from ocrzoo.utils.util import update_tokenizer


def test_update_tokenizer_without_special_chars():
    # --special_chars defaults to None; this used to raise TypeError
    tokenizer = SimpleNamespace(get_vocab=lambda: {"a": 0})
    processor = SimpleNamespace(tokenizer=tokenizer)
    maps = update_tokenizer(processor, None, None, logging.getLogger("test"))
    assert maps == ({}, {})
