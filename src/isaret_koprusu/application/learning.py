"""Practice feedback never forces the requested class or certifies correctness."""

from dataclasses import dataclass

from ..domain.communication import ClipResult
from ..domain.learning import get_lesson


@dataclass(frozen=True)
class PracticeFeedback:
    target: str
    outcome: str
    message: str
    recognition: ClipResult


class PracticeService:
    def __init__(self, communication):
        self.communication = communication

    def evaluate(self, lesson_id, frames):
        lesson = get_lesson(lesson_id)
        result = self.communication.recognize(frames)
        if result.rejection_reason in ("pose", "hand_visibility"):
            outcome = "visibility"
            message = result.message
        elif result.detected_frames < 10:
            outcome = "visibility"
            message = "Eller yeterince görünmedi. Kadrajı ve ışığı kontrol edip yeniden dene."
        elif result.word is None:
            outcome = "uncertain"
            message = (
                result.message
                or "Model emin olamadı. Kaynaktaki hareketi inceleyip yeniden deneyebilirsin."
            )
        elif result.word == lesson.word:
            outcome = "matched"
            message = "Model hedef kelimeyle eşleşti. Bu sonuç dilsel doğruluk onayı değildir."
        else:
            outcome = "different"
            message = (
                f"Model {result.word} tahmin etti. Bu tek başına yanlış yaptığın anlamına gelmez; "
                "kaynak örneğiyle el biçimini, yönünü ve hareketin tamamını karşılaştırabilirsin."
            )
        return PracticeFeedback(lesson.word, outcome, message, result)
