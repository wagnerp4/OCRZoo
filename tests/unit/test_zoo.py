import pytest
from PIL import Image

from ocrzoo.cli import eval_str
from ocrzoo.models import zoo


def test_unknown_model_lists_the_choices():
    with pytest.raises(ValueError, match="parseq"):
        zoo.load("nope")


@pytest.mark.parametrize("args", [[], ["--config", "c.yml"],
                                  ["--model", "parseq", "--config", "c.yml"]])
def test_eval_needs_exactly_one_model_source(args):
    with pytest.raises(SystemExit):
        eval_str.main(["--data-root", ".", *args])


def test_eval_runs_a_zoo_model(monkeypatch, tmp_path):
    class Fake:
        num_params = 2_000_000

        def predict(self, images, batch_size=1):
            return ["Hello!"] * len(images)

    monkeypatch.setitem(zoo.ZOO, "parseq", ("transformer", "synthetic", lambda device: Fake()))
    crop = Image.new("RGB", (40, 10))
    monkeypatch.setattr(eval_str, "load_set", lambda *a: [(crop, "hello"), (crop, "other")])
    res = eval_str.main(["--data-root", str(tmp_path), "--model", "parseq", "--suites", "ost", "--device", "cpu"])
    assert res["model"] == "parseq" and res["family"] == "transformer" and res["params_m"] == 2.0
    assert res["suites"] == {"ost": 50.0}
