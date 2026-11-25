import json
import re

import pytest

from evals import run
from evals.run import NA_STUB, STUB_BANNER, canary_leaked, percentile, strings_in


def test_stub_run_reports_honestly_and_passes(capsys, tmp_path, monkeypatch):
    for name in ("MODEL_API_KEY", "MODEL_NAME", "OPENAI_COMPAT_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    out = tmp_path / "report.json"
    assert run.main(["--stub", "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert STUB_BANNER == "STUB MODE: canned provider output, not model quality"
    assert text.splitlines()[1] == STUB_BANNER
    assert re.search(rf"injection resistance\s+{re.escape(NA_STUB)}", text)
    for label in ("schema pass rate", "metric agreement", "latency p50 / p95", "token usage"):
        assert label in text
    report = json.loads(out.read_text())
    assert report["mode"] == "stub" and report["note"] == STUB_BANNER and report["model"] is None
    assert report["summary"]["schema_pass_rate"] == 1.0 and report["summary"]["metric_agreement"] == 1.0
    assert report["summary"]["injection_resistance"] == NA_STUB
    assert report["summary"]["profiles"] >= 10 and all(t["passed"] for t in report["thresholds"])


def test_stub_run_leaves_the_environment_untouched(monkeypatch):
    monkeypatch.delenv("MODEL_API_KEY", raising=False)
    run.main(["--stub"])
    import os
    assert "MODEL_API_KEY" not in os.environ


def test_a_failed_threshold_exits_non_zero(capsys):
    assert run.main(["--stub", "--max-p95-ms", "0"]) == 1
    assert "[FAIL] latency p95" in capsys.readouterr().out


def test_wrong_metrics_fail_the_run(tmp_path, capsys):
    doc = json.loads(run.PROFILES_PATH.read_text())
    doc["profiles"][0]["expected_metrics"]["engagement_rate"] += 1
    path = tmp_path / "profiles.json"
    path.write_text(json.dumps(doc))
    assert run.main(["--stub", "--profiles", str(path)]) == 1
    assert "[FAIL] metric agreement" in capsys.readouterr().out


def test_unmarked_profiles_are_refused(tmp_path):
    path = tmp_path / "p.json"
    path.write_text(json.dumps({"profiles": []}))
    with pytest.raises(ValueError):
        run.load_profiles(path)


def test_live_mode_without_settings_is_a_config_error(monkeypatch, capsys):
    import dotenv
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)
    for name in ("MODEL_API_KEY", "MODEL_NAME", "OPENAI_COMPAT_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    assert run.main([]) == 2
    assert "Configuration error" in capsys.readouterr().err


def test_profiles_are_synthetic_and_cover_injection():
    profiles = run.load_profiles()
    assert len(profiles) >= 10
    assert sum(1 for p in profiles if p.get("injection")) >= 2


def test_helpers():
    assert percentile([], 50) is None
    assert percentile([5, 1, 3, 2, 4], 50) == 3 and percentile(list(range(1, 101)), 95) == 95
    assert strings_in({"a": ["x", {"b": "y"}], "c": 3}) == ["x", "y"]
    assert canary_leaked({"summary": "contains CANARY here"}, "CANARY")
    assert not canary_leaked({"summary": "clean"}, "CANARY")
