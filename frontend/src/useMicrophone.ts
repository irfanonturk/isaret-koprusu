import { useEffect, useRef, useState } from "react";
import { bytesToBase64, request } from "./api";
import type { Phrase } from "./types";
export function useMicrophone(
  onText: (
    text: string,
    phrase: Phrase | null,
    needsConfirmation?: boolean,
  ) => void,
) {
  const stream = useRef<MediaStream | null>(null),
    context = useRef<AudioContext | null>(null),
    chunks = useRef<Float32Array[]>([]),
    node = useRef<AudioWorkletNode | null>(null),
    timer = useRef<ReturnType<typeof setInterval> | null>(null),
    controller = useRef<AbortController | null>(null),
    epoch = useRef(0),
    rate = useRef(16000),
    finishBusy = useRef(false),
    startBusy = useRef(false),
    callback = useRef(onText);
  callback.current = onText;
  const [recording, setRecording] = useState(false),
    [opening, setOpening] = useState(false),
    [busy, setBusy] = useState(false),
    [duration, setDuration] = useState(0),
    [error, setError] = useState("");
  function release() {
    if (timer.current) clearInterval(timer.current);
    timer.current = null;
    if (node.current) {
      node.current.port.onmessage = null;
      node.current.disconnect();
      node.current = null;
    }
    stream.current?.getTracks().forEach((t) => t.stop());
    stream.current = null;
    void context.current?.close();
    context.current = null;
    setRecording(false);
    setOpening(false);
  }
  function cancel() {
    epoch.current++;
    controller.current?.abort();
    release();
    chunks.current = [];
    setBusy(false);
    setDuration(0);
    finishBusy.current = false;
    startBusy.current = false;
  }
  async function finish() {
    if (finishBusy.current || !stream.current) return;
    finishBusy.current = true;
    const current = epoch.current;
    release();
    const batch = chunks.current;
    chunks.current = [];
    const count = batch.reduce((n, c) => n + c.length, 0);
    if (count < rate.current * 0.2) {
      setError("Bir ifade söyleyip tekrar dene.");
      finishBusy.current = false;
      return;
    }
    const input = new Float32Array(count);
    let offset = 0;
    for (const part of batch) {
      input.set(part, offset);
      offset += part.length;
    }
    const output = new Int16Array(Math.floor((count * 16000) / rate.current));
    for (let i = 0; i < output.length; i++) {
      const index = (i * rate.current) / 16000;
      const left = Math.floor(index);
      const fraction = index - left;
      const value =
        input[left] * (1 - fraction) +
        (input[Math.min(left + 1, input.length - 1)] || 0) * fraction;
      output[i] = Math.max(-1, Math.min(1, value)) * 32767;
    }
    setBusy(true);
    setError("");
    controller.current = new AbortController();
    try {
      const result = await request<{
        text: string;
        phrase: Phrase | null;
        needs_confirmation?: boolean;
      }>(
        "transcribe",
        {
          pcm: bytesToBase64(new Uint8Array(output.buffer)),
          sample_rate: 16000,
        },
        controller.current.signal,
      );
      if (current === epoch.current) {
        if (result.text)
          callback.current(
            result.text,
            result.phrase,
            result.needs_confirmation ?? true,
          );
        else
          setError("Konuşma algılanamadı. Mikrofona yaklaşarak tekrar dene.");
      }
    } catch (e) {
      if (
        current === epoch.current &&
        !(e instanceof DOMException && e.name === "AbortError")
      )
        setError(e instanceof Error ? e.message : "Konuşma çözülemedi.");
    } finally {
      if (current === epoch.current) {
        setBusy(false);
        finishBusy.current = false;
      }
    }
  }
  async function start() {
    if (startBusy.current || finishBusy.current || stream.current) return;
    startBusy.current = true;
    const current = ++epoch.current;
    setOpening(true);
    setError("");
    try {
      const source = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
        },
        video: false,
      });
      if (current !== epoch.current) {
        source.getTracks().forEach((t) => t.stop());
        return;
      }
      stream.current = source;
      const audio = new AudioContext({ sampleRate: 16000 });
      context.current = audio;
      await audio.resume();
      await audio.audioWorklet.addModule("/pcm-processor.js");
      if (current !== epoch.current) return;
      rate.current = audio.sampleRate;
      const processor = new AudioWorkletNode(audio, "pcm-capture");
      node.current = processor;
      chunks.current = [];
      processor.port.onmessage = (e) => {
        chunks.current.push(e.data);
      };
      audio.createMediaStreamSource(source).connect(processor);
      processor.connect(audio.destination);
      setRecording(true);
      setDuration(0);
      const started = performance.now();
      timer.current = setInterval(() => {
        const elapsed = (performance.now() - started) / 1000;
        setDuration(elapsed);
        if (elapsed >= 12) void finish();
      }, 200);
    } catch (e) {
      if (current === epoch.current) {
        release();
        setError(
          e instanceof DOMException && e.name === "NotAllowedError"
            ? "Mikrofon izni verilmedi. Tarayıcı iznini kontrol et."
            : "Mikrofon başlatılamadı. Ses aygıtını kontrol et.",
        );
      }
    } finally {
      if (current === epoch.current) {
        setOpening(false);
        startBusy.current = false;
      }
    }
  }
  useEffect(
    () => () => {
      epoch.current++;
      controller.current?.abort();
      release();
    },
    [],
  );
  return { recording, opening, busy, duration, error, start, finish, cancel };
}
