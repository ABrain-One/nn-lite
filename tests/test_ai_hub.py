"""Unit tests for the Qualcomm AI Hub helper (no network, no qai-hub required)."""
import types

import pytest

from ab.lite import ai_hub
from ab.lite.results import build_record


class _FakeJob:
    def __init__(self, profile):
        self._profile = profile
        self.job_id = "job123"
        self.url = "https://example.test/job123"

    def wait(self):
        return None

    def download_profile(self):
        return self._profile


def test_configure_rejects_empty_token():
    with pytest.raises(ValueError):
        ai_hub.configure("")
    with pytest.raises(ValueError):
        ai_hub.configure("   ")


def test_configure_sets_env(monkeypatch):
    monkeypatch.delenv("QAI_HUB_API_TOKEN", raising=False)
    ai_hub.configure(" tok ")
    assert __import__("os").environ["QAI_HUB_API_TOKEN"] == "tok"


def test_profile_missing_file(tmp_path):
    results = ai_hub.profile_tflite(tmp_path / "missing.tflite", "Dev", "job")
    assert results["cpu"]["status"] == "failed"
    assert results["gpu"]["status"] == "failed"
    assert "not found" in results["cpu"]["error"]


def test_profile_maps_fused_latency(monkeypatch, tmp_path):
    tflite = tmp_path / "m.tflite"
    tflite.write_bytes(b"tflite")

    fake_hub = types.SimpleNamespace(
        Device=lambda *a, **kw: types.SimpleNamespace(name=(kw.get("name") or (a[0] if a else ""))),
        submit_profile_job=lambda **kw: _FakeJob({
            "execution_summary": {"estimated_inference_time": 250.0},  # microseconds
        }),
    )
    monkeypatch.setitem(__import__("sys").modules, "qai_hub", fake_hub)

    results = ai_hub.profile_tflite(tflite, "Samsung Galaxy S25 (Family)", "nn-lite_m_fp32")
    assert results["cpu"]["status"] == "ok"
    assert results["cpu"]["avg"] == 250.0 * 1000.0  # nanoseconds
    assert results["cpu"]["runs"] == 1
    assert results["gpu"]["status"] == "failed"
    assert results["npu"]["status"] == "failed"
    assert "not provided" in results["gpu"]["error"]

    rec = build_record(
        "m", "Samsung Galaxy S25 (Family)", "", 1, results,
        ai_hub.empty_memory(), (1, 3, 32, 32), ai_hub.empty_analytics(),
    )
    assert rec["valid"] is True
    assert rec["unit"] == "CPU"
    assert rec["duration"] == int(250.0 * 1000.0)
    assert rec["device_type"] == "Samsung Galaxy S25 (Family)"
    assert "gpu_error" in rec and "npu_error" in rec


def test_profile_missing_latency(monkeypatch, tmp_path):
    tflite = tmp_path / "m.tflite"
    tflite.write_bytes(b"tflite")
    fake_hub = types.SimpleNamespace(
        Device=lambda *a, **kw: object(),
        submit_profile_job=lambda **kw: _FakeJob({"execution_summary": {}}),
    )
    monkeypatch.setitem(__import__("sys").modules, "qai_hub", fake_hub)
    results = ai_hub.profile_tflite(tflite, "Dev", "job")
    assert results["cpu"]["status"] == "failed"
    assert "estimated_inference_time" in results["cpu"]["error"]
