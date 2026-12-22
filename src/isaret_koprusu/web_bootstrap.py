"""Local web composition root and single-instance launcher."""

import argparse
import json
import os
import sys
import threading
import time
import urllib.request
import webbrowser

from .application.communication import CommunicationService
from .application.runtime import LocalRuntime
from .config import AppPaths


def build_web_app(port=8765):
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    from .domain.vocabulary import SPEECH_VOCABULARY
    from .infrastructure.avatar.motions import LocalAvatarMotions
    from .infrastructure.recognition.bundle import active_model_directory
    from .infrastructure.recognition.camera_model import CameraModel
    from .infrastructure.recognition.research import ResearchModel, ResearchRecognizer
    from .infrastructure.recognition.robust_model import RobustCameraModel
    from .infrastructure.speech.vosk_local import VoskTurkish
    from .infrastructure.speech.wave_local import WindowsWaveSynthesizer
    from .infrastructure.vision.research_pose import ResearchPoseExtractor
    from .presentation.web.api import create_app

    paths = AppPaths.default()
    voice = WindowsWaveSynthesizer()

    def own_recognizer():
        directory = active_model_directory(paths.root)
        model = (
            RobustCameraModel(directory)
            if directory.name in ("camera_final", "camera_v3")
            else CameraModel(directory)
            if directory.name == "camera_v2"
            else ResearchModel(directory)
        )
        extractor = ResearchPoseExtractor(paths.models)
        return ResearchRecognizer(model, extractor)

    runtime = LocalRuntime(
        own_recognizer,
        voice.probe,
        lambda: VoskTurkish(paths.models / "vosk-model-small-tr-0.3", SPEECH_VOCABULARY),
    )
    service = CommunicationService(runtime, runtime, voice, runtime)
    return create_app(
        service,
        runtime,
        paths.root / "frontend/dist",
        port,
        reference=paths.root / "references/meb_tid_2015.pdf",
        research=paths.root / "reports/research",
        avatar_motions=LocalAvatarMotions(paths.root / "references/avatar_motions.json"),
    )


def main():
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    if sys.stdout is None or sys.stderr is None:
        directory = AppPaths.default().root / "work"
        directory.mkdir(exist_ok=True)
        stream = (directory / "runtime.log").open("a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stderr = stream
    p = argparse.ArgumentParser(description="İşaret Köprüsü — yalnızca yerel web uygulaması")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args()
    if not 1024 <= args.port <= 65535:
        p.error("Port 1024–65535 aralığında olmalı.")
    url = f"http://127.0.0.1:{args.port}"
    try:
        with urllib.request.urlopen(url + "/health", timeout=1) as response:
            if json.load(response).get("app") == "isaret-koprusu":
                if not args.no_browser:
                    webbrowser.open(url)
                return
    except (OSError, ValueError):
        pass
    from .infrastructure.installation import installation_issues

    issues = installation_issues(AppPaths.default().root)
    if issues:
        message = (
            "Kurulum kontrolü tamamlanamadı:\n\n"
            + "\n".join(issues)
            + "\n\nREADME.md kurulum adımlarını ve work/runtime.log dosyasını kontrol edin."
        )
        if sys.platform == "win32" and not args.no_browser:
            import ctypes

            ctypes.windll.user32.MessageBoxW(None, message, "İşaret Köprüsü", 0x10)
        raise RuntimeError(message)
    app = build_web_app(args.port)
    import uvicorn

    if not args.no_browser:

        def open_when_ready():
            for _ in range(100):
                try:
                    with urllib.request.urlopen(url + "/health", timeout=1):
                        webbrowser.open(url)
                        return
                except OSError:
                    time.sleep(0.2)

        threading.Thread(target=open_when_ready, daemon=True).start()
    print(f"İşaret Köprüsü: {url} • yalnızca bu bilgisayar", flush=True)
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host="127.0.0.1",
            port=args.port,
            access_log=False,
            log_level="warning",
            use_colors=False,
        )
    )
    app.state.request_shutdown = lambda: setattr(server, "should_exit", True)
    server.run()


if __name__ == "__main__":
    main()
