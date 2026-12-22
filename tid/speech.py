"""Compatibility imports for the Windows speech adapter."""

from isaret_koprusu.infrastructure.speech.windows import SCRIPT, speech_engine
from isaret_koprusu.infrastructure.speech.windows import WindowsSpeechOutput as Speaker

__all__ = ["SCRIPT", "Speaker", "speech_engine"]
