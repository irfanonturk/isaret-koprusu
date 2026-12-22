"""OpenCV adapters. Importing this module does not import OpenCV or open a camera."""

from ...config import CaptureSettings


class OpenCVCamera:
    def __init__(self, settings: CaptureSettings):
        self._settings = settings
        self._capture = None

    def open(self):
        import cv2

        self._capture = cv2.VideoCapture(self._settings.camera_index, cv2.CAP_DSHOW)
        if not self._capture.isOpened():
            self.close()
            raise RuntimeError("Kamera açılamadı. Kamera iznini ve diğer uygulamaları kontrol et.")
        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, self._settings.width)
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self._settings.height)

    def read(self):
        if self._capture is None:
            raise RuntimeError("Kamera açık değil.")
        ok, frame = self._capture.read()
        if not ok:
            raise RuntimeError("Kameradan görüntü alınamadı.")
        return frame

    def close(self):
        if self._capture is not None:
            self._capture.release()
            self._capture = None


class OpenCVPreviewRenderer:
    def render(self, frame, points):
        import cv2

        preview = frame.copy()
        for x, y, kind in points:
            color = (195, 224, 92) if kind == "hand" else (255, 180, 100)
            cv2.circle(
                preview, (int(x * preview.shape[1]), int(y * preview.shape[0])), 3, color, -1
            )
        return cv2.cvtColor(cv2.flip(preview, 1), cv2.COLOR_BGR2RGB)
