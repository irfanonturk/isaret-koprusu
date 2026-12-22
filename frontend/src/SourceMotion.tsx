import { useEffect, useMemo, useRef, useState } from "react";
import { Play, Square } from "lucide-react";
import { request } from "./api";
import { previewPhase } from "./avatarMotion";
import type { MotionClip } from "./types";

const fingers = Array.from({ length: 5 }, (_, f) => [
  0,
  1 + f * 4,
  2 + f * 4,
  3 + f * 4,
  4 + f * 4,
]);

export function SourceMotion({
  id,
  word,
  supplied,
}: {
  id: string;
  word: string;
  supplied?: MotionClip;
}) {
  const [clip, setClip] = useState<MotionClip>();
  const [error, setError] = useState("");
  const [phase, setPhase] = useState(0.5);
  const [playing, setPlaying] = useState(false);
  const [playId, setPlayId] = useState(0);
  const [speed, setSpeed] = useState(0.75);
  const phaseRef = useRef(0.5);
  const cache = useRef(new Map<string, MotionClip>());
  useEffect(() => {
    setPlaying(false);
    setPhase(0.5);
    phaseRef.current = 0.5;
    setClip(undefined);
    setError("");
    if (supplied?.id === id) {
      setClip(supplied);
      phaseRef.current = previewPhase(supplied);
      setPhase(phaseRef.current);
      return;
    }
    const saved = cache.current.get(id);
    if (saved) {
      setClip(saved);
      phaseRef.current = previewPhase(saved);
      setPhase(phaseRef.current);
      return;
    }
    const controller = new AbortController();
    request<MotionClip>(
      `references/motions/${encodeURIComponent(id)}`,
      undefined,
      controller.signal,
    )
      .then((value) => {
        if (value.id !== id)
          throw new Error("Kaynak hareketi seçilen kelimeyle eşleşmiyor.");
        if (!controller.signal.aborted) {
          cache.current.set(id, value);
          setClip(value);
          phaseRef.current = previewPhase(value);
          setPhase(phaseRef.current);
        }
      })
      .catch((e) => {
        if (!controller.signal.aborted)
          setError(
            e instanceof Error ? e.message : "Kaynak hareketi açılamadı.",
          );
      });
    return () => controller.abort();
  }, [id, supplied]);
  useEffect(() => {
    if (!playing || !clip) return;
    let handle = 0,
      last = 0;
    const start = performance.now();
    const initial = phaseRef.current;
    const tick = (now: number) => {
      const current = Math.min(
        1,
        initial + ((now - start) * speed) / clip.duration_ms,
      );
      if (now - last >= 40 || current === 1) {
        setPhase(current);
        phaseRef.current = current;
        last = now;
      }
      if (current === 1) setPlaying(false);
      else handle = requestAnimationFrame(tick);
    };
    handle = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(handle);
  }, [playing, playId, clip, speed]);
  const active = clip?.id === id ? clip : undefined;
  const box = useMemo(() => {
    const points = active?.points.flat() || [
      [-0.7, -1.2],
      [0.7, 1.5],
    ];
    const xs = points.map((p) => p[0]),
      ys = points.map((p) => p[1]);
    const left = Math.min(-0.8, ...xs) - 0.22,
      top = Math.min(-1.2, ...ys) - 0.25;
    return [
      left,
      top,
      Math.max(0.8, ...xs) + 0.22 - left,
      Math.max(1.5, ...ys) + 0.2 - top,
    ].join(" ");
  }, [active]);
  const at =
    active?.points[
      Math.min(
        active.points.length - 1,
        Math.round(phase * (active.points.length - 1)),
      )
    ];
  return (
    <div className="source-motion" data-source-word={active?.id || ""}>
      {error ? (
        <p role="alert" className="inline-error">
          {error}
        </p>
      ) : !at || !active ? (
        <p role="status">Kaynak hareketi hazırlanıyor…</p>
      ) : (
        <>
          <svg
            className="source-motion-canvas"
            data-phase={phase.toFixed(4)}
            viewBox={box}
            role="img"
            aria-label={`${word}: eğitim kaynağındaki iki boyutlu el ve kol hareketi`}
          >
            <ellipse
              cx="0"
              cy={-active.nose_height}
              rx=".18"
              ry=".23"
              fill="#e8e5f0"
              stroke="#9c98ac"
              strokeWidth=".012"
            />
            <path
              d="M -.5 0 Q 0 -.18 .5 0 L .4 1.45 Q 0 1.6 -.4 1.45 Z"
              fill="#efedf6"
              stroke="#b9b4c9"
              strokeWidth=".012"
            />
            {(
              [
                [0, 2, 4, 0, 0.5],
                [1, 3, 25, 1, -0.5],
              ] as const
            ).map(([elbow, wrist, start, hand, shoulder]) => {
              const color = hand === 0 ? "#267c85" : "#7055b8";
              const points = at.slice(start, start + 21);
              const line = (values: number[][]) =>
                values.map((p) => p.join(",")).join(" ");
              return (
                <g key={hand}>
                  <polyline
                    points={line([[shoulder, 0], at[elbow], at[wrist]])}
                    stroke={color}
                    strokeWidth=".035"
                    fill="none"
                    strokeLinecap="round"
                  />
                  {active.has_hands[hand] && (
                    <>
                      <polygon
                        points={line([
                          points[0],
                          points[5],
                          points[9],
                          points[13],
                          points[17],
                        ])}
                        fill={`${color}20`}
                      />
                      {fingers.map((indices, index) => (
                        <polyline
                          key={index}
                          points={line(indices.map((i) => points[i]))}
                          stroke={color}
                          strokeWidth=".016"
                          fill="none"
                          strokeLinecap="round"
                          strokeLinejoin="round"
                        />
                      ))}
                      {points.map((p, i) => (
                        <circle
                          key={i}
                          cx={p[0]}
                          cy={p[1]}
                          r=".015"
                          fill="#fff"
                          stroke={color}
                          strokeWidth=".009"
                        />
                      ))}
                    </>
                  )}
                </g>
              );
            })}
          </svg>
          <div className="source-motion-controls">
            <button
              className="button primary"
              onClick={() => {
                setPhase(0);
                phaseRef.current = 0;
                setPlayId((n) => n + 1);
                setPlaying(true);
              }}
            >
              <Play size={16} />
              Hareketi izle
            </button>
            <button
              className="button outlined"
              disabled={!playing}
              onClick={() => setPlaying(false)}
            >
              <Square size={15} />
              Duraklat
            </button>
            <label>
              Hız{" "}
              <select
                aria-label="Kaynak hareketi oynatma hızı"
                value={speed}
                onChange={(e) => setSpeed(Number(e.target.value))}
              >
                <option value={0.5}>0.5×</option>
                <option value={0.75}>0.75×</option>
                <option value={1}>1×</option>
              </select>
            </label>
          </div>
          <label className="source-motion-seek">
            Hareket adımı
            <input
              type="range"
              aria-label="Kaynak hareket adımı"
              min="0"
              max="100"
              value={Math.round(phase * 100)}
              onChange={(event) => {
                const value = Number(event.target.value) / 100;
                setPlaying(false);
                phaseRef.current = value;
                setPhase(value);
              }}
            />
          </label>
          <p className="source-motion-credit">
            AUTSL / OpenHands · Eğitim kaynağındaki el ve kol noktaları. Baş ve
            gövde şematiktir.
          </p>
        </>
      )}
    </div>
  );
}
