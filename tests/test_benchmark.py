import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("sklearn")

RUN = Path(__file__).parents[1] / "benchmarks" / "cuff-agreement" / "run.py"


def _module():
    spec = importlib.util.spec_from_file_location("cuff_agreement_run", RUN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cuff_agreement_benchmark_runs_and_keeps_roles_apart(tmp_path):
    mod = _module()
    records, refs = mod.load()
    roles = {r["role"] for r in refs}
    assert roles == {"calibration", "train", "test"}
    res = mod.evaluate(records, refs)
    assert res["n"]["test"] == sum(r["role"] == "test" for r in refs)
    assert mod.OFFSET_ONLY in res["summary"] and "prior (B)" in res["summary"]
    for name, by_target in res["summary"].items():
        assert by_target["sys"]["mae"] >= 0, name
    mod.write_results(res, tmp_path / "results.md")
    assert "Not a validation" in (tmp_path / "results.md").read_text()


def test_committed_results_match_a_fresh_run(tmp_path):
    mod = _module()
    res = mod.evaluate(*mod.load())
    mod.write_results(res, tmp_path / "results.md")
    committed = (RUN.parent / "results.md").read_text()
    assert (tmp_path / "results.md").read_text() == committed, "re-run benchmarks/.../run.py"


def test_doc_figures_script_runs(tmp_path):
    pytest.importorskip("matplotlib")
    spec = importlib.util.spec_from_file_location(
        "make_figures", Path(__file__).parents[1] / "docs" / "figures" / "make_figures.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    import sys

    argv, sys.argv = sys.argv, ["make_figures.py", "--out", str(tmp_path)]
    try:
        mod.main()
    finally:
        sys.argv = argv
    assert len(list(tmp_path.glob("*.png"))) == 4
