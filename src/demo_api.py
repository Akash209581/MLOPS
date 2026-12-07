"""Live FastAPI client demonstration script (Task 4: no Swagger UI)."""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx

from src.config import ARTIFACTS_DIR


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def run_api_demo(output_path: Path = ARTIFACTS_DIR / "api_demo.json") -> dict:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"

    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "src.api:app", "--host", "127.0.0.1", "--port", str(port)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        client = httpx.Client(trust_env=False, timeout=5.0)
        # Wait for server startup
        for _ in range(40):
            try:
                r = client.get(f"{base_url}/health", timeout=1.0)
                if r.status_code == 200:
                    break
            except httpx.HTTPError:
                time.sleep(0.25)
        else:
            raise RuntimeError("FastAPI server did not become healthy in time.")

        health_res = client.get(f"{base_url}/health")

        valid_1 = {
            "record_id": "LIVE_VALID_01",
            "inlet_turbidity": 10.5,
            "differential_pressure": 0.30,
            "flow_rate": 50.0,
            "hours_since_backwash": 8,
            "filter_media_age": 5,
            "water_temperature": 21.0,
            "chemical_dose_efficiency": 92.0,
            "heavy_rain_alert": 0,
        }
        valid_2 = {
            "record_id": "LIVE_VALID_02",
            "inlet_turbidity": 90.0,
            "differential_pressure": 1.80,
            "flow_rate": 138.0,
            "hours_since_backwash": 62,
            "filter_media_age": 30,
            "water_temperature": 32.0,
            "chemical_dose_efficiency": 48.0,
            "heavy_rain_alert": 1,
        }
        invalid_1 = {
            "record_id": "LIVE_INVALID_NEG_TURB",
            "inlet_turbidity": -5.0,
            "differential_pressure": 0.80,
            "flow_rate": 80.0,
            "hours_since_backwash": 24,
            "filter_media_age": 12,
            "water_temperature": 24.0,
            "chemical_dose_efficiency": 85.0,
            "heavy_rain_alert": 0,
        }
        invalid_2 = {
            "record_id": "LIVE_INVALID_CHEM_OVER_100",
            "inlet_turbidity": 25.0,
            "differential_pressure": 0.80,
            "flow_rate": 80.0,
            "hours_since_backwash": 24,
            "filter_media_age": 12,
            "water_temperature": 24.0,
            "chemical_dose_efficiency": 105.0,
            "heavy_rain_alert": 0,
        }

        r_v1 = client.post(f"{base_url}/predict", json=valid_1)
        r_v2 = client.post(f"{base_url}/predict", json=valid_2)
        r_i1 = client.post(f"{base_url}/predict", json=invalid_1)
        r_i2 = client.post(f"{base_url}/predict", json=invalid_2)
        client.close()

        results = {
            "base_url": base_url,
            "health": {"status_code": health_res.status_code, "body": health_res.json()},
            "valid_request_1": {
                "input": valid_1,
                "status_code": r_v1.status_code,
                "response": r_v1.json(),
            },
            "valid_request_2": {
                "input": valid_2,
                "status_code": r_v2.status_code,
                "response": r_v2.json(),
            },
            "invalid_request_negative_turbidity": {
                "input": invalid_1,
                "status_code": r_i1.status_code,
                "response": r_i1.json(),
            },
            "invalid_request_chem_efficiency_gt_100": {
                "input": invalid_2,
                "status_code": r_i2.status_code,
                "response": r_i2.json(),
            },
        }
        with open(output_path, "w", encoding="utf-8") as fp:
            json.dump(results, fp, indent=2)
        return results
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    out = run_api_demo()
    print(json.dumps(out, indent=2))
