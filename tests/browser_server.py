"""Hardware-free E2E composition root; never imported by the product launcher."""

from pathlib import Path

import uvicorn
from test_research import FakeExtractor, FakeModel
from test_research_integration import MemoryVoice

from isaret_koprusu.application.communication import CommunicationService
from isaret_koprusu.application.runtime import LocalRuntime
from isaret_koprusu.infrastructure.avatar.motions import LocalAvatarMotions
from isaret_koprusu.infrastructure.recognition.research import ResearchRecognizer
from isaret_koprusu.presentation.web.api import create_app


class FixtureTranscriber:
    def transcribe(self, pcm, sample_rate):
        return "ben"

    def close(self):
        pass


def main():
    root = Path(__file__).resolve().parents[1]
    voice = MemoryVoice()
    runtime = LocalRuntime(
        lambda: ResearchRecognizer(FakeModel(), FakeExtractor()), voice.probe, FixtureTranscriber
    )
    app = create_app(
        CommunicationService(runtime, runtime, voice, runtime),
        runtime,
        root / "frontend/dist",
        port=8766,
        reference=root / "references/meb_tid_2015.pdf",
        research=root / "reports/research",
        avatar_motions=LocalAvatarMotions(root / "references/avatar_motions.json"),
    )
    uvicorn.run(app, host="127.0.0.1", port=8766, access_log=False, log_level="warning")


if __name__ == "__main__":
    main()
