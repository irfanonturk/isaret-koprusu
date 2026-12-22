import unittest

from isaret_koprusu.application.learning import PracticeService
from isaret_koprusu.domain.communication import ClipResult
from isaret_koprusu.domain.learning import LESSONS, get_lesson
from isaret_koprusu.domain.vocabulary import WORDS


class Recognizer:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def recognize(self, frames):
        self.calls.append(frames)
        return self.result


class LearningTests(unittest.TestCase):
    def test_fifty_unique_source_referenced_words_without_certification(self):
        self.assertEqual(len(LESSONS), 50)
        self.assertEqual({lesson.id for lesson in LESSONS}, set(WORDS))
        self.assertEqual(len({lesson.word for lesson in LESSONS}), 50)
        self.assertTrue(all(not lesson.expert_verified for lesson in LESSONS))
        self.assertTrue(all(16 <= lesson.pdf_page <= 699 for lesson in LESSONS))
        self.assertTrue(all(lesson.printed_page == lesson.pdf_page - 15 for lesson in LESSONS))
        with self.assertRaises(ValueError):
            get_lesson("not-a-sign")

    def evaluate(self, word, detected=16):
        adapter = Recognizer(ClipResult(word, 0.85, "", detected_frames=detected))
        return PracticeService(adapter).evaluate("ben", ["frame"] * 16), adapter

    def test_target_is_never_passed_to_recognizer_or_forced_on_result(self):
        feedback, adapter = self.evaluate("Sen")
        self.assertEqual(feedback.outcome, "different")
        self.assertEqual(feedback.recognition.word, "Sen")
        self.assertEqual(adapter.calls, [["frame"] * 16])
        self.assertIn("karşılaştır", feedback.message)

    def test_match_is_only_model_agreement_not_language_certification(self):
        feedback, _ = self.evaluate("Ben")
        self.assertEqual(feedback.outcome, "matched")
        self.assertIn("doğruluk onayı değildir", feedback.message)

    def test_visibility_and_uncertainty_have_distinct_feedback(self):
        self.assertEqual(self.evaluate(None, 0)[0].outcome, "visibility")
        self.assertEqual(self.evaluate(None, 16)[0].outcome, "uncertain")


if __name__ == "__main__":
    unittest.main()
