import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _build_site():
    spec = importlib.util.spec_from_file_location("build_site", ROOT / "scripts/build_site.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_site_builds_from_the_committed_results(tmp_path):
    index = _build_site().build(tmp_path)
    page = index.read_text()
    assert (tmp_path / "nvo.png").exists()
    assert page.count('class="forest"') == 2
    assert "TFT (this project)" in page
    assert "—" not in page and "–" not in page


def test_verdict_names_a_model_only_when_its_interval_clears_zero():
    site = _build_site()
    report = {
        "reference": "ewma_fhs",
        "pooled": [
            {"model": "ewma_fhs", "crps_skill": 0.0, "crps_skill_ci": [0.0, 0.0]},
            {"model": "tft", "crps_skill": 0.02, "crps_skill_ci": [-0.001, 0.04]},
        ],
    }
    assert site.verdict(report)[0] == "No"
    report["pooled"][1]["crps_skill_ci"] = [0.005, 0.04]
    word, sentence = site.verdict(report)
    assert word == "Yes" and "TFT" in sentence
