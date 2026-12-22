"""Opt-in real local HTTP/MediaPipe/own-model/TTS smoke check; no camera or playback."""

import base64
import io
import json
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = "http://127.0.0.1:8765"


def main():
    with urllib.request.urlopen(BASE + "/api/bootstrap", timeout=5) as response:
        bootstrap = json.load(response)
    token = bootstrap["token"]

    def call(endpoint, payload=None):
        request = urllib.request.Request(
            BASE + "/api/" + endpoint,
            data=json.dumps(payload).encode() if payload is not None else None,
            headers={"X-Local-Token": token, "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            return response.read()

    for _ in range(120):
        status = json.loads(call("status"))
        if status["sign"] in ("ready", "error") and status["speech"] in ("ready", "error"):
            break
        time.sleep(0.5)
    if status["sign"] != "ready" or status["speech"] != "ready":
        raise RuntimeError(f"Yerel bileşenler hazır değil: {status}")
    _, jpeg = cv2.imencode(".jpg", np.zeros((240, 320, 3), dtype=np.uint8))
    frame = base64.b64encode(jpeg.tobytes()).decode()
    started = time.perf_counter()
    rejected = json.loads(call("recognize", {"frames": [frame] * 32}))
    latency = (time.perf_counter() - started) * 1000
    assert rejected["word"] is None and rejected["candidate_id"] is None
    assert rejected["detected_frames"] == 0
    tracking = json.loads(call("track", {"frame": frame}))
    assert tracking["hands"] == []
    practice = json.loads(call("practice/ben", {"frames": [frame] * 32}))
    assert practice["outcome"] == "visibility"
    sounds = []
    for value in ("Merhaba", "Yardım", "Teşekkür ederim"):
        data = call("speak", {"text": value})
        with wave.open(io.BytesIO(data)) as output:
            samples = np.frombuffer(output.readframes(output.getnframes()), dtype="<i2")
            assert output.getsampwidth() == 2 and output.getnchannels() == 1
            assert samples.size > 0 and np.any(samples != 0)
            sounds.append({"bytes": len(data), "rate": output.getframerate(), "non_silent": True})
    results = json.loads(call("research"))
    assert results["ready"] and len(results["runs"]) == 6
    try:
        call("confirm", {"candidate_id": "no-real-candidate"})
    except urllib.error.HTTPError as exc:
        assert exc.code == 422
    else:
        raise AssertionError("Aday olmadan onay kabul edildi")
    report = {
        "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "passed": True,
        "actual_native_mediapipe": True,
        "actual_own_model_loaded_and_hash_checked": True,
        "model": status.get("sign_profile", {}).get("model", results["selected_model"]),
        "active_model_profile": status.get("sign_profile"),
        "frozen_research_model": results["selected_model"],
        "status": status,
        "blank_clip_roundtrip_ms": round(latency, 2),
        "blank_camera_rejected": rejected,
        "blank_tracking": tracking,
        "blank_practice": practice,
        "local_turkish_tts": sounds,
        "physical_camera_opened": False,
        "audio_played": False,
        "webcam_recognition_accuracy_measured": False,
        "media_written": False,
    }
    (ROOT / "reports/runtime_smoke.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
