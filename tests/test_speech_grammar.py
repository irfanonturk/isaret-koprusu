"""Bounded ASR proposals remain editable and never silently drop unknown words."""

import json
import threading
import unittest
from types import SimpleNamespace

from isaret_koprusu.domain.vocabulary import SPEECH_VOCABULARY, WORDS, find_phrase
from isaret_koprusu.infrastructure.speech.vosk_local import VoskTurkish


class SpeechGrammarTests(unittest.TestCase):
    def decoder(self, alternatives):
        service = object.__new__(VoskTurkish)
        service.model = object()
        service.lock = threading.Lock()
        service.phrases = frozenset(SPEECH_VOCABULARY)
        service.grammar = json.dumps([*SPEECH_VOCABULARY, "[unk]"])
        calls = []

        class Recognizer:
            def __init__(self, model, rate, grammar):
                calls.append((model, rate, json.loads(grammar)))

            def SetMaxAlternatives(self, value):
                calls.append(value)

            def AcceptWaveform(self, pcm):
                calls.append(pcm)

            def FinalResult(self):
                return json.dumps({"alternatives": [{"text": t} for t in alternatives]})

        service.vosk = SimpleNamespace(KaldiRecognizer=Recognizer)
        return service, calls

    def test_second_complete_candidate_is_only_a_proposal(self):
        service, calls = self.decoder(["", "çay", "sen"])
        self.assertEqual(service.transcribe(b"pcm", 16000), "çay")
        self.assertIn("[unk]", calls[0][2])
        self.assertEqual(calls[1:], [3, b"pcm"])

    def test_unknown_or_composed_text_is_not_truncated_to_a_known_word(self):
        for text in ("[unk]", "ben [unk]", "[unk] sen", "ben sen", "silmek"):
            with self.subTest(text=text):
                service, _ = self.decoder([text])
                self.assertEqual(service.transcribe(b"pcm", 16000), "")

    def test_first_complete_allowed_proposal_is_preserved(self):
        service, _ = self.decoder(["ev", "evet"])
        self.assertEqual(service.transcribe(b"pcm", 16000), "ev")
        service.close()
        with self.assertRaisesRegex(RuntimeError, "kapalı"):
            service.transcribe(b"pcm", 16000)

    def test_acoustic_vocabulary_preserves_turkish_without_misheard_aliases(self):
        for text in ("çay", "çalışmak", "teşekkür", "teşekkür ederim", "yardım edin"):
            self.assertIn(text, SPEECH_VOCABULARY)
            self.assertIsNotNone(find_phrase(text))
        for identifier, word in WORDS.items():
            self.assertEqual(find_phrase(word).id, identifier)
        for text in ("silmek", "acıtmak", "zinciri", "ne dedi"):
            self.assertIsNone(find_phrase(text))
