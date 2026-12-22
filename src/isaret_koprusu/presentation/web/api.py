"""Loopback-only HTTP adapter; no runtime downloads, uploads or persistence."""

import asyncio
import base64
import binascii
import hashlib
import json
import mimetypes
import secrets
from contextlib import asynccontextmanager, suppress
from dataclasses import asdict
from typing import Annotated

from fastapi import BackgroundTasks, FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ...application.confirmation import CandidateConfirmation
from ...application.learning import PracticeService
from ...application.tracking_frames import TrackingFrames
from ...domain.communication import TrackedFrame
from ...domain.learning import LESSONS, REFERENCE
from ...domain.vocabulary import PHRASES, WORDS
from .loop_errors import handle_client_disconnects


class ClipPayload(BaseModel):
    frames: list[str] = Field(min_length=8, max_length=80)
    tracking_ids: list[Annotated[str, Field(min_length=16, max_length=64)]] | None = Field(
        default=None, min_length=8, max_length=80
    )


class ConfirmationPayload(BaseModel):
    candidate_id: str = Field(min_length=1, max_length=100)


class FramePayload(BaseModel):
    frame: str = Field(min_length=1, max_length=200000)


class AudioPayload(BaseModel):
    pcm: str = Field(max_length=1_100_000)
    sample_rate: int = 16000


class TextPayload(BaseModel):
    text: str = Field(min_length=1, max_length=600)


class TooLarge(Exception):
    pass


class LocalBoundary:
    def __init__(self, app, token, port):
        self.app = app
        self.token = token
        self.allowed = {f"127.0.0.1:{port}", f"localhost:{port}"}
        self.origins = {f"http://{host}" for host in self.allowed}

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = dict(scope.get("headers", []))
        host = headers.get(b"host", b"").decode("ascii", errors="replace")
        origin = headers.get(b"origin", b"").decode("ascii", errors="replace")
        if host not in self.allowed or (origin and origin not in self.origins):
            return await JSONResponse(
                {"detail": "Yalnızca bu cihazdaki uygulama erişebilir."}, status_code=403
            )(scope, receive, send)
        path = scope["path"]
        if path.startswith("/api/") and path != "/api/bootstrap":
            provided = headers.get(b"x-local-token", b"")
            if not secrets.compare_digest(provided, self.token.encode("ascii")):
                return await JSONResponse(
                    {"detail": "Yerel oturum doğrulanamadı. Sayfayı yenile."}, status_code=403
                )(scope, receive, send)
        try:
            content_length = int(headers.get(b"content-length", b"0"))
        except ValueError:
            return await JSONResponse({"detail": "Geçersiz istek boyutu."}, status_code=400)(
                scope, receive, send
            )
        if content_length > 5_000_000:
            return await JSONResponse({"detail": "İstek çok büyük."}, status_code=413)(
                scope, receive, send
            )
        count = 0

        async def bounded_receive():
            nonlocal count
            message = await receive()
            count += len(message.get("body", b""))
            if count > 5_000_000:
                raise TooLarge()
            return message

        async def secured_send(message):
            if message["type"] == "http.response.start":
                message.setdefault("headers", []).extend(
                    [
                        (b"cache-control", b"no-store"),
                        (b"x-content-type-options", b"nosniff"),
                        (b"referrer-policy", b"no-referrer"),
                        (b"permissions-policy", b"camera=(self), microphone=(self)"),
                        (
                            b"content-security-policy",
                            b"default-src 'self'; script-src 'self'; worker-src 'self'; style-src 'self' 'unsafe-inline'; connect-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; font-src 'self' blob: data:; frame-ancestors 'none'; object-src 'none'; base-uri 'self'",
                        ),
                    ]
                )
            await send(message)

        try:
            await self.app(scope, bounded_receive, secured_send)
        except TooLarge:
            await JSONResponse({"detail": "İstek çok büyük."}, status_code=413)(
                scope, receive, secured_send
            )


def decode_frame(encoded):
    import cv2
    import numpy as np

    if len(encoded) > 200000:
        raise ValueError("Kare boyutu sınırı aşıldı.")
    try:
        data = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error):
        raise ValueError("Kamera karesi çözülemedi.") from None
    frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None or frame.shape[0] > 720 or frame.shape[1] > 960:
        raise ValueError("Kamera karesi geçersiz veya çok büyük.")
    return frame


def create_app(
    service, runtime, frontend, port=8765, reference=None, research=None, avatar_motions=None
):
    # Windows registry may map .mjs to text/plain; module workers require JavaScript MIME.
    mimetypes.add_type("text/javascript", ".mjs")
    token = secrets.token_urlsafe(32)
    practice = PracticeService(service)
    confirmation = CandidateConfirmation()
    tracking_frames = TrackingFrames()
    crops = {}
    entries = {}
    crop_file = reference.with_name("lesson_crops.json") if reference else None
    if crop_file is not None and crop_file.is_file() and reference.is_file():
        crop_data = json.loads(crop_file.read_text(encoding="utf-8"))
        if crop_data.get("source_sha256") == hashlib.sha256(reference.read_bytes()).hexdigest():
            crops = crop_data.get("lessons", {})
            entry_file = reference.with_name("lesson_entries.json")
            if entry_file.is_file():
                entry_data = json.loads(entry_file.read_text(encoding="utf-8"))
                if entry_data.get("source_sha256") == crop_data["source_sha256"]:
                    entries = entry_data.get("lessons", {})

    @asynccontextmanager
    async def lifespan(app):
        runtime.start()

        async def expire_tracking():
            while True:
                await asyncio.sleep(2)
                tracking_frames.prune()

        expiry = asyncio.create_task(expire_tracking())
        with handle_client_disconnects(asyncio.get_running_loop()):
            try:
                yield
            finally:
                expiry.cancel()
                with suppress(asyncio.CancelledError):
                    await expiry
                confirmation.clear()
                tracking_frames.clear()
                runtime.close()

    app = FastAPI(
        title="İşaret Köprüsü", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan
    )
    app.add_middleware(LocalBoundary, token=token, port=port)

    @app.exception_handler(ValueError)
    async def invalid(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=422)

    @app.exception_handler(RequestValidationError)
    async def invalid_payload(request, exc):
        return JSONResponse(
            {"detail": "Girdi biçimi veya boyutu geçersiz. Lütfen tekrar dene."}, status_code=422
        )

    @app.exception_handler(RuntimeError)
    async def unavailable(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=503)

    @app.get("/health")
    def health():
        return {"app": "isaret-koprusu", "version": "1.0.0"}

    @app.get("/api/bootstrap")
    def bootstrap():
        return {
            "token": token,
            "status": runtime.status(),
            "words": list(WORDS.values()),
            "phrases": [] if research else [asdict(phrase) for phrase in PHRASES],
            "research_mode": research is not None,
            "privacy": {"local_only": True, "records_camera": False, "records_audio": False},
            "avatar_verified": False,
            "lessons": [
                {**asdict(lesson), "crop": crops.get(lesson.id), "entry": entries.get(lesson.id)}
                for lesson in LESSONS
            ],
            "reference": {**REFERENCE, "available": bool(reference and reference.is_file())},
        }

    @app.get("/api/status")
    def status():
        return runtime.status()

    @app.get("/api/diagnostics/recognition")
    def recognition_diagnostics():
        inspect = getattr(runtime, "recognition_diagnostics", None)
        return inspect() if inspect else {"available": False}

    @app.get("/api/experimental/phrases")
    def experimental_phrases():
        return {
            "phrases": [asdict(phrase) for phrase in PHRASES],
            "verified": False,
            "included_in_research_evaluation": False,
        }

    @app.get("/api/experimental/motions/{identifier}")
    def avatar_motion(identifier: str):
        if avatar_motions is None:
            raise RuntimeError("Yerel avatar hareketleri bu kurulumda bulunamadı.")
        return avatar_motions.get(identifier)

    @app.get("/api/references/motions/{identifier}")
    def teaching_motion(identifier: str):
        if avatar_motions is None:
            raise RuntimeError("Eğitim kaynağına ait yerel hareket kaydı bulunamadı.")
        return avatar_motions.get(identifier)

    @app.post("/api/recognize")
    async def recognize(payload: ClipPayload):
        generation = confirmation.clear()
        frames = clip_frames(payload)
        result = await asyncio.to_thread(service.recognize, frames)
        return {**asdict(result), "candidate_id": confirmation.offer(result.word, generation)}

    @app.post("/api/confirm")
    def confirm(payload: ConfirmationPayload):
        return {"word": confirmation.confirm(payload.candidate_id)}

    @app.post("/api/cancel")
    def cancel():
        confirmation.clear()
        tracking_frames.clear()
        return {"cancelled": True}

    @app.get("/api/research")
    def research_results():
        path = research / "public_summary.json" if research is not None else None
        if path is None or not path.is_file():
            return {"ready": False, "message": "Karşılaştırmalı deney kayıtları henüz hazır değil."}
        return {"ready": True, **json.loads(path.read_text(encoding="utf-8"))}

    @app.post("/api/track")
    async def track(payload: FramePayload):
        frame = decode_frame(payload.frame)
        result = await asyncio.to_thread(service.track, frame)
        packet_id = tracking_frames.offer(payload.frame, result.hands)
        return {**asdict(result), "packet_id": packet_id}

    @app.post("/api/practice/{lesson_id}")
    async def evaluate(lesson_id: str, payload: ClipPayload):
        frames = clip_frames(payload)
        return asdict(await asyncio.to_thread(practice.evaluate, lesson_id, frames))

    def clip_frames(payload):
        frames = [decode_frame(encoded) for encoded in payload.frames]
        if payload.tracking_ids is not None:
            observations = tracking_frames.consume(payload.frames, payload.tracking_ids)
            frames = [TrackedFrame(image, hands) for image, hands in zip(frames, observations)]
        return frames

    @app.get("/reference/dictionary.pdf")
    def dictionary():
        if reference is None or not reference.is_file():
            raise RuntimeError("Yerel başvuru sözlüğü bulunamadı. Kurulum aracını çalıştır.")
        return FileResponse(reference, media_type="application/pdf")

    @app.post("/api/transcribe")
    async def transcribe(payload: AudioPayload):
        try:
            pcm = base64.b64decode(payload.pcm, validate=True)
        except (ValueError, binascii.Error):
            raise ValueError("Mikrofon verisi çözülemedi.") from None
        text = await asyncio.to_thread(service.transcribe, pcm, payload.sample_rate)
        return {
            "text": text,
            "phrase": asdict(service.phrase(text)) if service.phrase(text) else None,
            "needs_confirmation": True,
        }

    @app.post("/api/phrase")
    def phrase(payload: TextPayload):
        result = service.phrase(payload.text)
        return {"phrase": asdict(result) if result else None}

    @app.post("/api/speak")
    async def speak(payload: TextPayload):
        wave = await asyncio.to_thread(service.speak, payload.text)
        return Response(wave, media_type="audio/wav")

    @app.post("/api/shutdown")
    def shutdown(background: BackgroundTasks):
        callback = getattr(app.state, "request_shutdown", None)
        if callback is None:
            raise RuntimeError("Bu oturumda kapatma kullanılamıyor.")
        background.add_task(callback)
        return {"stopping": True}

    if (frontend / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=frontend / "assets"), name="assets")

    @app.get("/favicon.svg")
    def favicon():
        return FileResponse(frontend / "favicon.svg", media_type="image/svg+xml")

    @app.get("/pcm-processor.js")
    def pcm_processor():
        return FileResponse(frontend / "pcm-processor.js", media_type="text/javascript")

    @app.get("/")
    def index():
        return FileResponse(frontend / "index.html", media_type="text/html")

    return app
