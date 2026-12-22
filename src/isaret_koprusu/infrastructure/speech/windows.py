"""Windows SAPI: no network and no temporary text/audio files."""

import shutil
import subprocess
import threading
from pathlib import Path


def speech_engine():
    # Prefer PowerShell 7, whose System.Speech can see the Turkish voice here.
    # The bundled runtime is local software; no OpenAI API is used.
    bundled = (
        Path.home()
        / ".cache/codex-runtimes/codex-primary-runtime/dependencies/native/powershell/pwsh.exe"
    )
    return shutil.which("pwsh.exe") or (str(bundled) if bundled.is_file() else "powershell.exe")


SCRIPT = r"""
$ErrorActionPreference='Stop'
[Console]::InputEncoding = New-Object System.Text.UTF8Encoding
Add-Type -AssemblyName System.Speech
$speaker = New-Object System.Speech.Synthesis.SpeechSynthesizer
$voice = $speaker.GetInstalledVoices() | Where-Object { $_.Enabled -and $_.VoiceInfo.Culture.Name -like 'tr-*' } | Select-Object -First 1
if (-not $voice) { [Console]::Error.WriteLine('Turkce Windows sesi kurulu degil.'); exit 2 }
$speaker.SelectVoice($voice.VoiceInfo.Name)
$text = [Console]::In.ReadToEnd()
$speaker.Speak($text)
$speaker.Dispose()
"""


class WindowsSpeechOutput:
    def __init__(self):
        self.lock = threading.Lock()

    def speak(self, text, callback):
        def work():
            if not self.lock.acquire(blocking=False):
                callback("Seslendirme zaten sürüyor.")
                return
            try:
                result = subprocess.run(
                    [speech_engine(), "-NoProfile", "-NonInteractive", "-Command", SCRIPT],
                    input=text,
                    encoding="utf-8",
                    capture_output=True,
                    timeout=120,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
                callback(
                    "Seslendirildi."
                    if result.returncode == 0
                    else "Türkçe Windows sesi bulunamadı veya ses aygıtı kullanılamıyor."
                )
            except (OSError, subprocess.TimeoutExpired):
                callback("Yerel seslendirme tamamlanamadı.")
            finally:
                self.lock.release()

        threading.Thread(target=work, daemon=True).start()
