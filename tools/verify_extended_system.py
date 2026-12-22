"""Bounded real-component stress/soak/restart checks on an isolated loopback port."""

import base64
import ctypes
import io
import json
import subprocess
import time
import urllib.error
import urllib.request
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/verification"
PORT = 8767
BASE = f"http://127.0.0.1:{PORT}"


def resource_usage(pid):
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (key, ctypes.c_size_t)
            for key in (
                "peak",
                "working",
                "peak_paged",
                "paged",
                "peak_nonpaged",
                "nonpaged",
                "pagefile",
                "peak_pagefile",
                "private",
            )
        ]

    kernel = ctypes.windll.kernel32
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.GetProcessHandleCount.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    usage = Counters()
    usage.cb = ctypes.sizeof(usage)
    handle = kernel.OpenProcess(0x410, False, pid)
    if not handle:
        raise OSError("Process counters unavailable")
    try:
        count = wintypes.DWORD()
        ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(Counters),
            wintypes.DWORD,
        ]
        if not ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(usage), usage.cb):
            raise OSError("Memory counters unavailable")
        kernel.GetProcessHandleCount(handle, ctypes.byref(count))
        return {
            "working_mib": round(usage.working / 1024**2, 2),
            "private_mib": round(usage.private / 1024**2, 2),
            "handles": count.value,
        }
    finally:
        kernel.CloseHandle(handle)


def main(out=OUT, soak_seconds=90):
    if not 90 <= soak_seconds <= 1800:
        raise ValueError("Soak duration must be 90–1800 seconds")
    out.mkdir(parents=True, exist_ok=True)
    try:
        urllib.request.urlopen(BASE + "/health", timeout=0.5)
    except OSError:
        pass
    else:
        raise RuntimeError("Isolated test port already in use; will not disturb it")
    _, jpeg = cv2.imencode(".jpg", np.zeros((360, 480, 3), np.uint8))
    frame = base64.b64encode(jpeg).decode()
    results = {
        "passed": False,
        "physical_camera_opened": False,
        "audio_played": False,
        "camera_accuracy_measured": False,
        "target": BASE,
        "cycles": [],
    }
    (out / "extended_system.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    for cycle in range(3):
        with (out / f"native-server-{cycle}.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                [
                    str(ROOT / ".venv/Scripts/python.exe"),
                    "-u",
                    "-X",
                    "utf8",
                    "-m",
                    "isaret_koprusu.web_bootstrap",
                    "--port",
                    str(PORT),
                    "--no-browser",
                ],
                cwd=ROOT,
                stdout=log,
                stderr=log,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            token = ""
            record = {"cycle": cycle + 1}

            def call(path, payload=None, headers=None, expected=200):
                request = urllib.request.Request(
                    BASE + path,
                    data=json.dumps(payload).encode() if payload is not None else None,
                    headers={
                        "X-Local-Token": token,
                        "Content-Type": "application/json",
                        **(headers or {}),
                    },
                )
                started = time.perf_counter()
                try:
                    with urllib.request.urlopen(request, timeout=60) as response:
                        body, status = response.read(), response.status
                except urllib.error.HTTPError as exc:
                    body, status = exc.read(), exc.code
                assert status == expected, (path, status, expected)
                return body, (time.perf_counter() - started) * 1000

            try:
                deadline = time.monotonic() + 120
                while time.monotonic() < deadline:
                    if process.poll() is not None:
                        raise RuntimeError("Test server stopped during initialization")
                    try:
                        token = json.loads(call("/api/bootstrap")[0])["token"]
                        status = json.loads(call("/api/status")[0])
                        if all(
                            status.get(key) == "ready"
                            for key in ("sign", "speech", "transcription")
                        ):
                            break
                        assert "error" not in status.values(), status
                    except OSError:
                        pass
                    time.sleep(0.3)
                else:
                    raise RuntimeError("Server initialization timed out")
                record = {"cycle": cycle + 1, "status": status}
                owner = subprocess.run(
                    [
                        "powershell.exe",
                        "-NoProfile",
                        "-Command",
                        f"(Get-NetTCPConnection -LocalPort {PORT} -State Listen).OwningProcess",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
                owner.check_returncode()
                server_pid = int(owner.stdout.strip())
                record["launcher_pid"] = process.pid
                record["server_pid"] = server_pid
                print(f"NATIVE_CYCLE_{cycle + 1}_READY", flush=True)
                empty = json.loads(call("/api/recognize", {"frames": [frame] * 32})[0])
                assert empty["word"] is None and empty["candidate_id"] is None
                recording = call("/api/speak", {"text": "Ben"})[0]
                with wave.open(io.BytesIO(recording)) as sound:
                    rate = sound.getframerate()
                    samples = np.frombuffer(sound.readframes(sound.getnframes()), dtype="<i2")
                assert samples.size and np.any(samples)
                pcm = np.interp(
                    np.arange(int(len(samples) * 16000 / rate)) * rate / 16000,
                    np.arange(len(samples)),
                    samples,
                ).astype("<i2")
                text = json.loads(
                    call(
                        "/api/transcribe",
                        {"pcm": base64.b64encode(pcm).decode(), "sample_rate": 16000},
                    )[0]
                )
                assert text["text"], "Local TTS-to-ASR returned empty text"
                assert text["needs_confirmation"] is True
                record["synthetic_tts_to_asr"] = text
                for _ in range(8):
                    call("/api/track", {"frame": frame})
                record["resources_warm"] = resource_usage(server_pid)
                if cycle == 0:
                    for path, payload, code in (
                        ("/api/track", {"frame": "bad!"}, 422),
                        ("/api/confirm", {"candidate_id": "missing"}, 422),
                        ("/api/transcribe", {"pcm": "bad!", "sample_rate": 16000}, 422),
                        ("/api/speak", {"text": ""}, 422),
                    ):
                        call(path, payload, expected=code)
                    for extra in (
                        {"Origin": "https://outside.invalid"},
                        {"Host": "outside.invalid"},
                        {"X-Local-Token": "wrong"},
                    ):
                        call("/api/status", headers=extra, expected=403)
                    for path in (
                        "/assets/../../models/research/bundle.json",
                        "/assets/%2e%2e/%2e%2e/models/research/bundle.json",
                        "/openapi.json",
                    ):
                        call(path, expected=404)
                    print("FAULT_AND_LOCAL_BOUNDARY_CHECKS_PASSED", flush=True)

                    def parallel(index):
                        if index % 10 == 0:
                            body, elapsed = call("/api/recognize", {"frames": [frame] * 8})
                            assert json.loads(body)["word"] is None
                            return "clip", elapsed
                        if index % 3 == 0:
                            _, elapsed = call("/api/status")
                            return "status", elapsed
                        body, elapsed = call("/api/track", {"frame": frame})
                        assert json.loads(body)["hands"] == []
                        return "tracking", elapsed

                    with ThreadPoolExecutor(8) as pool:
                        burst = list(pool.map(parallel, range(120)))
                    record["concurrent_requests"] = {
                        "workers": 8,
                        "requests": 120,
                        "all_completed": True,
                        "latency_ms": {
                            kind: {
                                "median": float(np.median([v for k, v in burst if k == kind])),
                                "p95": float(np.percentile([v for k, v in burst if k == kind], 95)),
                            }
                            for kind in ("clip", "status", "tracking")
                        },
                    }
                    print("CONCURRENT_120_REQUESTS_PASSED", flush=True)
                    record["resources_after_first_burst"] = resource_usage(server_pid)
                    with ThreadPoolExecutor(8) as pool:
                        repeated = list(pool.map(parallel, range(120)))
                    record["resources_after_second_burst"] = resource_usage(server_pid)
                    record["repeated_burst_requests"] = len(repeated)
                    record["resource_series"] = [
                        record["resources_after_first_burst"],
                        record["resources_after_second_burst"],
                    ]
                    soak_start = time.monotonic()
                    count = 0
                    latencies = []
                    while time.monotonic() - soak_start < soak_seconds:
                        begin = time.monotonic()
                        body, elapsed = call("/api/track", {"frame": frame})
                        assert json.loads(body)["hands"] == []
                        latencies.append(elapsed)
                        count += 1
                        if count % 100 == 0:
                            call("/api/status")
                            usage = resource_usage(server_pid)
                            record["resource_series"].append(usage)
                            print(f"SOAK_{count}_REQUESTS_HANDLES_{usage['handles']}", flush=True)
                        time.sleep(max(0, 0.1 - (time.monotonic() - begin)))
                    record["soak"] = {
                        "seconds": time.monotonic() - soak_start,
                        "requests": count,
                        "p95_ms": float(np.percentile(latencies, 95)),
                        "resources_after": resource_usage(server_pid),
                    }
                    record["resource_growth"] = {
                        key: record["soak"]["resources_after"][key] - record["resources_warm"][key]
                        for key in ("working_mib", "private_mib", "handles")
                    }
                    record["steady_state_growth"] = {
                        key: record["soak"]["resources_after"][key]
                        - record["resources_after_first_burst"][key]
                        for key in ("working_mib", "private_mib", "handles")
                    }
                    # Thread-pool/native resources can be allocated or recycled after the burst.
                    # Retain the initial growth and assess a separate final ~50-second window.
                    window = record["resource_series"][-5:] + [record["soak"]["resources_after"]]
                    record["late_window_span"] = {
                        key: max(v[key] for v in window) - min(v[key] for v in window)
                        for key in ("working_mib", "private_mib", "handles")
                    }
                    record["initial_handle_growth_exceeds_64"] = (
                        record["steady_state_growth"]["handles"] >= 64
                    )
                    assert record["late_window_span"]["private_mib"] < 32, record
                    assert record["late_window_span"]["handles"] < 32, record
                call("/api/shutdown", {})
                process.wait(timeout=20)
                assert process.returncode == 0, process.returncode
                record["graceful_shutdown"] = True
                results["cycles"].append(record)
                (out / "extended_system.json").write_text(
                    json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                print(f"NATIVE_CYCLE_{cycle + 1}_CLOSED", flush=True)
            except Exception as exc:
                results["failed_cycle"] = record
                results["error"] = str(exc)
                (out / "extended_system.json").write_text(
                    json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                raise
            finally:
                if process.poll() is None:
                    try:
                        call("/api/shutdown", {})
                        process.wait(timeout=10)
                    except Exception:
                        process.terminate()
                        process.wait(timeout=10)
    results["passed"] = True
    results["limits"] = [
        f"{soak_seconds}-second soak is bounded, not an hours-long endurance certification",
        "No physical user or sign-language correctness validation",
        "ASR fixture is synthesized locally, not human speech",
    ]
    (out / "extended_system.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("EXTENDED_NATIVE_SYSTEM_CHECKS_PASSED", flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--soak-seconds", type=int, default=90)
    args = parser.parse_args()
    main(args.output, args.soak_seconds)
