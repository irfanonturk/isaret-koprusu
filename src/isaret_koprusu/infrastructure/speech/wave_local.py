"""Render local Turkish System.Speech into RAM, for browser playback."""

import base64
import subprocess
import threading

from .windows import speech_engine

WAVE_SCRIPT = r"""
$ErrorActionPreference='Stop'
[Console]::InputEncoding=New-Object System.Text.UTF8Encoding
Add-Type -AssemblyName System.Speech
$speaker=New-Object System.Speech.Synthesis.SpeechSynthesizer
$stream=New-Object System.IO.MemoryStream
try {
  $voice=$speaker.GetInstalledVoices() | Where-Object { $_.Enabled -and $_.VoiceInfo.Culture.Name -like 'tr-*' } | Select-Object -First 1
  if (-not $voice) { throw 'Turkce ses bulunamadi.' }
  $speaker.SelectVoice($voice.VoiceInfo.Name)
  $speaker.SetOutputToWaveStream($stream)
  $speaker.Speak([Console]::In.ReadToEnd())
  $speaker.SetOutputToNull()
  [Console]::Out.Write([Convert]::ToBase64String($stream.ToArray()))
} finally { $speaker.Dispose(); $stream.Dispose() }
"""


class WindowsWaveSynthesizer:
    def __init__(self):
        self.lock = threading.Lock()

    def probe(self):
        script = r"""$ErrorActionPreference='Stop'; Add-Type -AssemblyName System.Speech; $s=New-Object System.Speech.Synthesis.SpeechSynthesizer; try { $v=$s.GetInstalledVoices() | Where-Object { $_.Enabled -and $_.VoiceInfo.Culture.Name -like 'tr-*' }; if (-not $v) { throw 'Turkce ses bulunamadi.' } } finally { $s.Dispose() }"""
        result = subprocess.run(
            [speech_engine(), "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True,
            timeout=30,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        if result.returncode:
            raise RuntimeError("Yerel Türkçe ses bulunamadı. Tanıma ve metin kullanılabilir.")
        return self

    def synthesize(self, text: str) -> bytes:
        with self.lock:
            result = subprocess.run(
                [speech_engine(), "-NoProfile", "-NonInteractive", "-Command", WAVE_SCRIPT],
                input=text,
                encoding="utf-8",
                capture_output=True,
                timeout=120,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            if result.returncode:
                raise RuntimeError(
                    "Yerel Türkçe ses üretilemedi. Windows Türkçe sesini kontrol et."
                )
            wave = base64.b64decode(result.stdout, validate=True)
            if not wave.startswith(b"RIFF"):
                raise RuntimeError("Ses çıktısı geçersiz.")
            return wave
