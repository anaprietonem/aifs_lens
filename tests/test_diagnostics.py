"""The diagnostics runner, step selection and report, with small fake steps — no model, no GPU."""

import json

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("scipy")
pytest.importorskip("torch_geometric")

from aifs_jlens.diagnostics import pipeline, report, runner  # noqa: E402
from aifs_jlens.diagnostics.encoder import head_groups  # noqa: E402


def test_all_steps_register():
    steps = pipeline.all_steps()
    assert len(steps) == 37                # the mapper steps of the blog
    keys = [s.key for s in steps]
    assert len(set(keys)) == len(keys)
    order = {s.key: s.order for s in steps}
    for s in steps:
        assert all(order[k] < s.order for k in s.requires), s.key
    assert [s.stage for s in steps] == sorted((s.stage for s in steps), key=pipeline.STAGE_MODULES.index)


def test_selecting_a_stage_adds_what_it_needs():
    steps = pipeline.all_steps()
    chosen = {s.key for s in pipeline.select(steps, stages=["processor"])}
    assert "decoder.decoder_dirichlet" in chosen  # three_blocks uses the decoder ratio
    assert not any(k.startswith("forecast.") for k in chosen)
    only = {s.key for s in pipeline.select(steps, names=["encoder.head_measures"])}
    assert only == {"capture.model", "capture.graph", "capture.inputs", "capture.encoder_attention",
                    "encoder.head_measures"}
    with pytest.raises(ValueError):
        pipeline.select(steps, names=["no_such_step"])


def test_step_signature_is_checked():
    with pytest.raises(TypeError):
        @pipeline.step("encoder", "bad_signature", needs=("capture.graph",))
        def bad(out, wrong_name):
            pass
    with pytest.raises(ValueError):
        @pipeline.step("encoder", "bad_need", needs=("not_registered",))
        def bad2(out, not_registered):
            pass


@pytest.mark.parametrize("text, expected", [
    ("2026-10-07T00", "20261007T00"), ("2026-10-07 06", "20261007T06"),
    ("20261007T12", "20261007T12"), ("2026100718", "20261007T18"), ("2026-10-07", "20261007T00"),
])
def test_parse_date(text, expected):
    assert runner.run_id(runner.parse_date(text)) == expected


def test_parse_date_refuses_off_hours():
    with pytest.raises(ValueError):
        runner.parse_date("2026-10-07T03")


def test_head_groups():
    sim = np.eye(5)
    sim[0, 3] = sim[3, 0] = sim[3, 4] = sim[4, 3] = 0.9
    assert head_groups(sim, 0.8) == [[0, 3, 4], [1], [2]]


def _fake_steps():
    import matplotlib.pyplot as plt

    def setup(out, run):
        """Set up."""
        out.check("capture.fake", edges=10, err=1.5e-7)
        return 3

    def table(out, setup):
        """Make a table and a figure."""
        print("value", setup * 2)
        out.table({"a": [1.0, 2.0]}, "tbl", index_name="head")
        fig = plt.figure(); plt.plot([0, 1])
        out.savefig(fig, "fig.png")
        return setup * 2

    def broken(out, table):
        """Fails."""
        raise RuntimeError("this step fails")

    def after_broken(out, broken):
        """Needs the broken step."""

    def independent(out, setup):
        """Needs only setup."""
        print(setup)

    S = pipeline.Step
    return [S("capture", "setup", setup, ("run",), 0, 1, "Set up."),
            S("encoder", "table", table, ("capture.setup",), 1, 2, "Make a table and a figure."),
            S("encoder", "broken", broken, ("encoder.table",), 2, 3, "Fails."),
            S("decoder", "after_broken", after_broken, ("encoder.broken",), 3, 4, "Needs the broken step."),
            S("decoder", "independent", independent, ("capture.setup",), 4, 5, "Needs only setup.")]


def test_run_and_report(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "all_steps", _fake_steps)
    run_dir = runner.run_date(runner.parse_date("2026-10-07T00"), tmp_path / "runs", cache_dir=tmp_path / "cache")
    m = json.loads((run_dir / "manifest.json").read_text())
    status = {s["key"]: s["status"] for s in m["steps"]}
    assert status == {"capture.setup": "ok", "encoder.table": "ok", "encoder.broken": "failed",
                      "decoder.after_broken": "skipped", "decoder.independent": "ok"}
    table = next(s for s in m["steps"] if s["key"] == "encoder.table")
    assert table["files"] == ["results/encoder/fig.png", "results/encoder/tbl.csv"]
    assert m["checks"]["capture.fake"] == {"edges": 10, "err": 1.5e-7}

    html = report.write_run_report(run_dir).read_text(encoding="utf-8")
    assert "AIFS attention diagnostics — 20261007T00" in html
    assert 'id="encoder-table"' in html and "data:image/png;base64," in html
    assert "table tbl.csv" in html and "this step fails" in html and "Skipped: needs encoder.broken" in html
    linked = report.write_run_report(run_dir, embed=False, filename="linked.html").read_text()
    assert 'src="results/encoder/fig.png"' in linked
    index = report.write_index(tmp_path / "runs").read_text(encoding="utf-8")
    assert "20261007T00/index_standalone.html#encoder-broken" in index
