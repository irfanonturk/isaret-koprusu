import { useEffect, useRef, useState } from "react";
import { request } from "./api";
import { captureFrame, drawTracking } from "./cameraDrawing";
import { HandOverlay, MAX_OVERLAY_AGE_MS } from "./handOverlay";
import { StartGesture, REMOTE_MAX_FRAME_AGE_MS } from "./startGesture";
import type { PracticeFeedback, Recognition, Tracking } from "./types";
export function useCamera(
  options: { lessonId?: string; ready?: boolean } = {},
) {
  const lessonId = options.lessonId;
  const video = useRef<HTMLVideoElement>(null),
    overlay = useRef<HTMLCanvasElement>(null),
    preview = useRef<HTMLCanvasElement>(null),
    stream = useRef<MediaStream | null>(null),
    frames = useRef<string[]>([]),
    trackingIds = useRef<string[]>([]),
    capturing = useRef(false),
    recordStarted = useRef(0),
    lastCaptured = useRef(0),
    timer = useRef<ReturnType<typeof setInterval> | null>(null),
    controller = useRef<AbortController | null>(null),
    generation = useRef(0),
    busyRef = useRef(false);
  const [isOn, setOn] = useState(false),
    [opening, setOpening] = useState(false),
    [collecting, setCollecting] = useState(false),
    [countdown, setCountdown] = useState(0),
    [captureSeconds, setCaptureSeconds] = useState<3 | 5>(3),
    [busy, setBusy] = useState(false),
    [duration, setDuration] = useState(0),
    [result, setResult] = useState<Recognition | null>(null),
    [practice, setPractice] = useState<PracticeFeedback | null>(null),
    [error, setError] = useState(""),
    [tracking, setTracking] = useState<Tracking | null>(null),
    [trackingError, setTrackingError] = useState(""),
    [trackingFps, setTrackingFps] = useState(0),
    [showPoints, setShowPoints] = useState(true),
    [showTrail, setShowTrail] = useState(false),
    [remoteStart, setRemoteStart] = useState(false),
    [remoteArmed, setRemoteArmed] = useState(false);
  const display = useRef({
    showPoints,
    showTrail,
    remoteStart,
    ready: options.ready,
  });
  display.current = {
    showPoints,
    showTrail,
    remoteStart,
    ready: options.ready,
  };
  const startAction = useRef<() => void>(() => {});
  function clearTimer() {
    if (timer.current) clearInterval(timer.current);
    timer.current = null;
  }
  function stop() {
    if (stream.current || frames.current.length || result)
      void request("cancel", {}).catch(() => {});
    generation.current++;
    clearTimer();
    controller.current?.abort();
    controller.current = null;
    stream.current?.getTracks().forEach((t) => t.stop());
    stream.current = null;
    frames.current = [];
    trackingIds.current = [];
    capturing.current = false;
    if (video.current) video.current.srcObject = null;
    setOn(false);
    setOpening(false);
    setCollecting(false);
    setCountdown(0);
    setBusy(false);
    busyRef.current = false;
    setDuration(0);
    setTracking(null);
    setTrackingFps(0);
    setTrackingError("");
    setResult(null);
    setPractice(null);
    setRemoteArmed(false);
    const canvas = overlay.current;
    if (canvas) canvas.dataset.hands = "0";
    canvas?.getContext("2d")?.clearRect(0, 0, canvas.width, canvas.height);
    const image = preview.current;
    image?.getContext("2d")?.clearRect(0, 0, image.width, image.height);
  }
  async function open() {
    if (stream.current || opening) return;
    const run = ++generation.current;
    setOpening(true);
    setError("");
    try {
      const source = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 640 },
          height: { ideal: 480 },
          facingMode: "user",
          frameRate: { ideal: 30, max: 30 },
        },
        audio: false,
      });
      if (run !== generation.current) {
        source.getTracks().forEach((t) => t.stop());
        return;
      }
      stream.current = source;
      if (video.current) {
        video.current.srcObject = source;
        await video.current.play();
      }
      if (run === generation.current) setOn(true);
    } catch (e) {
      if (run === generation.current) {
        stop();
        setError(
          e instanceof DOMException && e.name === "NotAllowedError"
            ? "Kamera izni verilmedi. Tarayıcının kamera iznini kontrol et."
            : "Kamera açılamadı. Başka bir uygulama kullanıyor olabilir.",
        );
      }
    } finally {
      if (run === generation.current) setOpening(false);
    }
  }
  async function finish() {
    if (busyRef.current) return;
    clearTimer();
    setCollecting(false);
    capturing.current = false;
    const batch = frames.current;
    const paired = trackingIds.current;
    frames.current = [];
    trackingIds.current = [];
    if (batch.length < 8) {
      setError(
        "El takibiyle eşleşen yeterli kare alınamadı. İşareti birkaç saniye gösterip yeniden deneyin.",
      );
      return;
    }
    busyRef.current = true;
    setBusy(true);
    setError("");
    const run = generation.current;
    controller.current = new AbortController();
    try {
      if (lessonId) {
        const feedback = await request<PracticeFeedback>(
          "practice/" + encodeURIComponent(lessonId),
          { frames: batch, tracking_ids: paired },
          controller.current.signal,
        );
        if (run === generation.current) {
          setResult(feedback.recognition);
          setPractice(feedback);
        }
      } else {
        const prediction = await request<Recognition>(
          "recognize",
          { frames: batch, tracking_ids: paired },
          controller.current.signal,
        );
        if (run === generation.current) setResult(prediction);
      }
    } catch (e) {
      if (
        run === generation.current &&
        !(e instanceof DOMException && e.name === "AbortError")
      )
        setError(e instanceof Error ? e.message : "Tanıma tamamlanamadı.");
    } finally {
      if (run === generation.current) {
        setBusy(false);
        busyRef.current = false;
      }
    }
  }
  function begin() {
    if (
      !stream.current ||
      busyRef.current ||
      timer.current ||
      options.ready === false
    )
      return;
    setResult(null);
    setPractice(null);
    setError("");
    frames.current = [];
    trackingIds.current = [];
    setDuration(0);
    const run = generation.current;
    let remaining = 2;
    setCountdown(remaining);
    timer.current = setInterval(() => {
      if (run !== generation.current || !stream.current) {
        clearTimer();
        setCountdown(0);
        return;
      }
      remaining--;
      setCountdown(remaining);
      if (remaining > 0) return;
      clearTimer();
      setCollecting(true);
      const started = performance.now();
      recordStarted.current = started;
      lastCaptured.current = started - 125;
      capturing.current = true;
      timer.current = setInterval(() => {
        const elapsed = (performance.now() - started) / 1000;
        setDuration(elapsed);
        if (elapsed >= captureSeconds || frames.current.length >= 80)
          void finish();
      }, 125);
    }, 1000);
  }
  startAction.current = begin;
  useEffect(() => {
    if (!isOn) return;
    let cancelled = false;
    let next: ReturnType<typeof setTimeout>;
    let animation = 0;
    let receivedAt = 0;
    let publishedAt = 0;
    let fpsPublishedAt = 0;
    let lastPaint = 0;
    let lastSides = "";
    const handOverlay = new HandOverlay();
    const startGesture = new StartGesture();
    const packets: number[] = [];
    const abort = new AbortController();
    const canvas = document.createElement("canvas");
    const fullFrame = document.createElement("canvas");
    const processedFrame = document.createElement("canvas");
    let capturedAt = -Infinity;
    const history = new Map<string, [number, number][]>();
    async function tick() {
      const started = performance.now();
      let failed = false;
      try {
        if (
          !cancelled &&
          !busyRef.current &&
          !document.hidden &&
          video.current
        ) {
          const frame = captureFrame(video.current, canvas, fullFrame);
          if (frame) {
            const data = await request<Tracking>(
              "track",
              { frame },
              abort.signal,
            );
            if (cancelled) return;
            if (processedFrame.width !== fullFrame.width)
              processedFrame.width = fullFrame.width;
            if (processedFrame.height !== fullFrame.height)
              processedFrame.height = fullFrame.height;
            processedFrame.getContext("2d")!.drawImage(fullFrame, 0, 0);
            capturedAt = started;
            if (
              capturing.current &&
              frames.current.length < 80 &&
              started >= recordStarted.current &&
              started - lastCaptured.current >= 125 &&
              data.packet_id
            ) {
              frames.current.push(frame);
              trackingIds.current.push(data.packet_id);
              lastCaptured.current = started;
            }
            const observed = handOverlay.update(data, started);
            receivedAt = performance.now();
            const blocked =
              !display.current.remoteStart ||
              display.current.ready === false ||
              !!timer.current ||
              busyRef.current ||
              document.hidden ||
              receivedAt - started > REMOTE_MAX_FRAME_AGE_MS;
            if (startGesture.update(observed, receivedAt, blocked))
              startAction.current();
            setRemoteArmed(startGesture.armed);
            packets.push(receivedAt);
            while (packets.length && packets[0] < receivedAt - 1200)
              packets.shift();
            const sides = data.hands
              .map((hand) => hand.side)
              .sort()
              .join(",");
            if (receivedAt - publishedAt >= 250 || sides !== lastSides) {
              setTracking(
                receivedAt - started <= MAX_OVERLAY_AGE_MS ? data : null,
              );
              publishedAt = receivedAt;
              lastSides = sides;
            }
            if (receivedAt - fpsPublishedAt >= 500 && packets.length > 1) {
              setTrackingFps(
                Math.round(
                  ((packets.length - 1) * 1000) / (receivedAt - packets[0]),
                ),
              );
              fpsPublishedAt = receivedAt;
            }
            setTrackingError(
              receivedAt - started <= MAX_OVERLAY_AGE_MS
                ? ""
                : "El takibi gecikiyor. Eski noktalar gizlendi.",
            );
          }
        }
      } catch (e) {
        if (!cancelled) {
          failed = true;
          handOverlay.clear();
          startGesture.reset(performance.now());
          setRemoteArmed(false);
          setTracking(null);
          setTrackingFps(0);
          setTrackingError(
            e instanceof Error ? e.message : "El takibi bekleniyor.",
          );
          const output = overlay.current;
          output
            ?.getContext("2d")
            ?.clearRect(0, 0, output.width, output.height);
        }
      } finally {
        if (!cancelled)
          next = setTimeout(
            () => void tick(),
            failed || document.hidden
              ? 500
              : Math.max(8, 1000 / 24 - (performance.now() - started)),
          );
      }
    }
    function paint(now: number) {
      if (cancelled) return;
      animation = requestAnimationFrame(paint);
      if (now - lastPaint < 1000 / 30) return;
      lastPaint = now;
      const output = overlay.current;
      const image = preview.current;
      const source = video.current;
      if (!output || !source?.videoWidth || !source.videoHeight) return;
      if (output.width !== source.videoWidth) output.width = source.videoWidth;
      if (output.height !== source.videoHeight)
        output.height = source.videoHeight;
      if (busyRef.current || document.hidden) handOverlay.clear();
      const painted = handOverlay.sample(now);
      if (image) {
        if (image.width !== source.videoWidth) image.width = source.videoWidth;
        if (image.height !== source.videoHeight)
          image.height = source.videoHeight;
        const fresh =
          !busyRef.current &&
          !document.hidden &&
          now - capturedAt <= MAX_OVERLAY_AGE_MS;
        image
          .getContext("2d")
          ?.drawImage(
            fresh ? processedFrame : source,
            0,
            0,
            image.width,
            image.height,
          );
        image.dataset.synchronized = String(fresh);
      }
      output.dataset.hands = String(painted.hands.length);
      drawTracking(
        output,
        painted,
        display.current.showPoints,
        display.current.showTrail,
        history,
      );
    }
    void tick();
    animation = requestAnimationFrame(paint);
    return () => {
      cancelled = true;
      abort.abort();
      clearTimeout(next);
      cancelAnimationFrame(animation);
      const output = overlay.current;
      if (output) output.dataset.hands = "0";
      output?.getContext("2d")?.clearRect(0, 0, output.width, output.height);
    };
  }, [isOn]);
  function cancelCapture() {
    generation.current++;
    clearTimer();
    controller.current?.abort();
    frames.current = [];
    trackingIds.current = [];
    capturing.current = false;
    busyRef.current = false;
    setCollecting(false);
    setCountdown(0);
    setBusy(false);
    setDuration(0);
    setResult(null);
    setPractice(null);
    setError("");
    void request("cancel", {}).catch(() => {});
  }
  useEffect(() => {
    stop();
    setResult(null);
    setPractice(null);
  }, [lessonId]);
  useEffect(
    () => () => {
      generation.current++;
      capturing.current = false;
      clearTimer();
      controller.current?.abort();
      stream.current?.getTracks().forEach((t) => t.stop());
    },
    [],
  );
  return {
    video,
    overlay,
    preview,
    isOn,
    opening,
    collecting,
    countdown,
    captureSeconds,
    setCaptureSeconds,
    busy,
    duration,
    result,
    practice,
    error,
    tracking,
    trackingError,
    trackingFps,
    showPoints,
    setShowPoints,
    showTrail,
    setShowTrail,
    remoteStart,
    setRemoteStart,
    remoteArmed,
    open,
    stop,
    begin,
    finish,
    cancelCapture,
    clearResult: () => {
      setResult(null);
      setPractice(null);
    },
  };
}
export type CameraSession = ReturnType<typeof useCamera>;
