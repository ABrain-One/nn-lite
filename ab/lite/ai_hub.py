"""Qualcomm AI Hub profiling for nn-lite-bench.

Uses only the basic ``qai-hub`` profile API (submit, wait, download profile) and
maps the single fused inference time into the same per-backend result dicts that
``build_record`` expects. Separate CPU/GPU/NPU timings are not invented: only
the fused estimate that AI Hub returns is stored as one successful backend.
"""
from __future__ import annotations

import os
from pathlib import Path

try:
    from ab.lite.results import failed_result
except ImportError:  # plain-script execution
    from results import failed_result

# AI Hub ``estimated_inference_time`` is in microseconds; NN-Lite records use nanoseconds
# (see ``parse_benchmark_output``).
_US_TO_NS = 1000.0

# Fused ``--compute_unit all`` profile: one number, not three backends.
_UNAVAILABLE = "separate backend timing not provided by AI Hub profile"


def configure(api_token: str) -> None:
    """Make ``qai-hub`` use ``api_token`` for this process.

    Sets ``QAI_HUB_API_TOKEN`` so the standard module-level API
    (``qai_hub.submit_profile_job``) authenticates without rewriting
    ``~/.qai_hub/client.ini``.
    """
    if not api_token or not str(api_token).strip():
        raise ValueError("AI Hub API token is empty")
    os.environ["QAI_HUB_API_TOKEN"] = str(api_token).strip()


def _device(hub, name: str):
    try:
        return hub.Device(name=name)
    except TypeError:
        return hub.Device(name)


def _latency_us_from_profile(prof) -> float | None:
    """Pull ``estimated_inference_time`` (microseconds) from a downloaded profile."""
    if not isinstance(prof, dict):
        return None
    summary = prof.get("execution_summary") or {}
    if not isinstance(summary, dict):
        return None
    lat = summary.get("estimated_inference_time")
    if lat is None:
        return None
    return float(lat)


def _ok_from_us(latency_us: float) -> dict:
    ns = float(latency_us) * _US_TO_NS
    return {"avg": ns, "min": ns, "max": ns, "std": 0.0, "runs": 1, "status": "ok"}


def profile_tflite(tflite_path, device_name: str, job_name: str,
                   options: str = "--compute_unit all") -> dict:
    """Profile one ``.tflite`` on AI Hub; return ``{cpu,gpu,npu}`` for ``build_record``.

    On success the fused latency is stored under ``cpu`` only; ``gpu`` and ``npu``
    are ``failed_result`` explaining that AI Hub did not return separate backends.
    On failure all three backends are failed with the same error message.
    """
    path = Path(tflite_path)
    if not path.is_file():
        err = failed_result(f"TFLite file not found: {path}")
        return {"cpu": err, "gpu": err, "npu": err}

    try:
        import qai_hub as hub
    except ImportError as e:
        err = failed_result(f"qai-hub is not installed: {e}")
        return {"cpu": err, "gpu": err, "npu": err}

    try:
        device = _device(hub, device_name)
        job = hub.submit_profile_job(
            model=str(path),
            device=device,
            name=(job_name or path.stem)[:100],
            options=options,
        )
        if isinstance(job, list):
            job = job[0]
        job.wait()
        prof = job.download_profile()
        latency_us = _latency_us_from_profile(prof)
        if latency_us is None:
            err = failed_result("AI Hub profile had no estimated_inference_time")
            return {"cpu": err, "gpu": err, "npu": err}
        unavailable = failed_result(_UNAVAILABLE)
        return {
            "cpu": _ok_from_us(latency_us),
            "gpu": unavailable,
            "npu": unavailable,
        }
    except Exception as e:
        err = failed_result(f"AI Hub profile failed: {e}")
        return {"cpu": err, "gpu": err, "npu": err}


def empty_memory() -> dict:
    """RAM fields are not available from the basic AI Hub profile API."""
    return {}


def empty_analytics() -> dict:
    """Minimal ``device_analytics`` stub matching the local-phone shape, without extras."""
    import time
    return {
        "timestamp": time.time(),
        "cpu_info": {
            "cpu_cores": 0,
            "processors": [],
            "arm_architecture": {
                "hardware": "",
                "features": "",
                "cpu_implementer": "",
                "cpu_architecture": "",
                "cpu_variant": "",
                "cpu_part": "",
                "cpu_revision": "",
            },
        },
    }
