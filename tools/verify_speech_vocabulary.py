"""Local synthetic TTS→ASR→avatar coverage for all50 words, without recording/playback."""

import base64
import io
import json
import time
import urllib.request
import wave
from pathlib import Path

import numpy as np

from isaret_koprusu.domain.vocabulary import WORDS
from isaret_koprusu.training.research_data import write_json


def main():
    root = Path(__file__).resolve().parents[1]
    base = "http://127.0.0.1:8765"
    with urllib.request.urlopen(base + "/api/bootstrap", timeout=5) as response:
        token = json.load(response)["token"]

    def call(path, payload):
        request = urllib.request.Request(
            base + "/api/" + path,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8")
            if payload is not None
            else None,
            headers={"Content-Type": "application/json", "X-Local-Token": token},
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            return response.read()

    rows = []
    for _ in range(120):
        status = json.loads(call("status", None))
        if status.get("speech") == "ready" and status.get("transcription") == "ready":
            break
        if "error" in (status.get("speech"), status.get("transcription")):
            raise RuntimeError("Yerel ses bileşenleri başlatılamadı.")
        time.sleep(0.5)
    else:
        raise TimeoutError("Yerel ses bileşenleri zamanında hazır olmadı.")
    for identifier, word in WORDS.items():
        sound = call("speak", {"text": word})
        with wave.open(io.BytesIO(sound)) as stream:
            assert stream.getsampwidth() == 2 and stream.getnchannels() == 1
            rate = stream.getframerate()
            values = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")
        assert len(values) and np.any(values)
        converted = np.interp(
            np.arange(int(len(values) * 16000 / rate)) * rate / 16000,
            np.arange(len(values)),
            values,
        ).astype("<i2")
        pcm = np.pad(converted, (1600, 4000)).astype("<i2").tobytes()
        result = json.loads(
            call("transcribe", {"pcm": base64.b64encode(pcm).decode(), "sample_rate": 16000})
        )
        phrase = result.get("phrase")
        rows.append(
            {
                "id": identifier,
                "expected": word,
                "recognized_text": result["text"],
                "matched_id": phrase["id"] if phrase else None,
                "matched": bool(phrase and phrase["id"] == identifier),
                "needs_confirmation": result.get("needs_confirmation"),
            }
        )
        print("SYNTHETIC_SPEECH", word, result["text"], rows[-1]["matched"], flush=True)
    directory = root / "reports/release"
    directory.mkdir(exist_ok=True)
    write_json(
        directory / "speech_vocabulary.json",
        {
            "completed_requests": len(rows),
            "matched": sum(row["matched"] for row in rows),
            "all_proposals_need_confirmation": all(
                row["needs_confirmation"] is True for row in rows
            ),
            "words": rows,
            "physical_microphone_opened": False,
            "physical_camera_opened": False,
            "audio_played": False,
            "media_saved": False,
            "synthetic_padding_seconds": [0.1, 0.25],
            "human_speech_accuracy_measured": False,
            "scope": "one local synthesized voice,50 vocabulary items, actual local HTTP/TTS/Vosk/phrase matching; not human speech accuracy",
        },
    )


if __name__ == "__main__":
    main()
