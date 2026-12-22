import { useEffect, useRef, useState } from "react";
import { Hand, Mic, Play, RotateCcw, Search, Square, X } from "lucide-react";
import { Avatar } from "./Avatar";
import { previewPhase } from "./avatarMotion";
import { SourceMotion } from "./SourceMotion";
import { request } from "./api";
import type { MotionClip, Phrase } from "./types";
import { useMicrophone } from "./useMicrophone";
import { normalizeSearch } from "./text";

export function AvatarPage({
  phrases: initial,
  speechState,
  speechError,
}: {
  phrases: Phrase[];
  speechState?: string;
  speechError?: string;
}) {
  const [phrases, setPhrases] = useState(initial);
  const [phrasesLoading, setPhrasesLoading] = useState(!initial.length);
  const [selected, setSelected] = useState("ben");
  const [query, setQuery] = useState("");
  const [clip, setClip] = useState<MotionClip>();
  const [motionLoading, setMotionLoading] = useState(false);
  const [motionError, setMotionError] = useState("");
  const [motionAttempt, setMotionAttempt] = useState(0);
  const clips = useRef(new Map<string, MotionClip>());
  const [playing, setPlaying] = useState(false);
  const [playId, setPlayId] = useState(0);
  const [speed, setSpeed] = useState(0.75);
  const [seek, setSeek] = useState<number | undefined>(0.5);
  const [position, setPosition] = useState(0.5);
  const [view, setView] = useState<"upper" | "hands">("upper");
  const [joints, setJoints] = useState(false);
  const [angle, setAngle] = useState<"auto" | "front" | "side">("auto");
  const [error, setError] = useState("");
  const [spoken, setSpoken] = useState("");
  const [matchMessage, setMatchMessage] = useState("");
  const matchGeneration = useRef(0);
  useEffect(
    () => () => {
      matchGeneration.current++;
    },
    [],
  );
  function receiveText(
    text: string,
    matched: Phrase | null,
    needsConfirmation = false,
  ) {
    matchGeneration.current++;
    setSpoken(text);
    setPlaying(false);
    if (needsConfirmation) {
      setSelected("");
      setMatchMessage(
        "Duyulan ifadeyi kontrol edip Hareketi göster ile devam edin.",
      );
      return;
    }
    if (matched) {
      setSelected(matched.id);
      setPlayId((n) => n + 1);
      setPlaying(true);
      setMatchMessage("İfade bulundu. Hareket gösteriliyor.");
    } else {
      setSelected("");
      setMatchMessage(
        "Bu ifade için hareket bulunmuyor. Aşağıdaki ifadelerden birini seçin.",
      );
    }
  }
  const microphone = useMicrophone(receiveText);
  async function matchText() {
    const generation = ++matchGeneration.current;
    setPlaying(false);
    try {
      const result = await request<{ phrase: Phrase | null }>("phrase", {
        text: spoken,
      });
      if (generation === matchGeneration.current)
        receiveText(spoken, result.phrase);
    } catch (e) {
      if (generation === matchGeneration.current)
        setError(e instanceof Error ? e.message : "İfade eşleştirilemedi.");
    }
  }
  useEffect(() => {
    if (initial.length) return;
    let active = true;
    request<{ phrases: Phrase[] }>("experimental/phrases")
      .then((data) => {
        if (active) {
          setPhrases(data.phrases);
          setPhrasesLoading(false);
        }
      })
      .catch((e) => {
        if (active) {
          setError(e.message);
          setPhrasesLoading(false);
        }
      });
    return () => {
      active = false;
    };
  }, [initial]);
  const phrase = phrases.find((p) => p.id === selected);
  useEffect(() => {
    const identifier = phrase?.motion.startsWith("tid_") ? phrase.id : "";
    setMotionError("");
    setClip(undefined);
    setSeek(0.5);
    setPosition(0.5);
    if (!identifier) {
      setMotionLoading(false);
      return;
    }
    const cached = clips.current.get(identifier);
    if (cached) {
      setClip(cached);
      setSeek(previewPhase(cached));
      setPosition(previewPhase(cached));
      setMotionLoading(false);
      return;
    }
    const controller = new AbortController();
    setMotionLoading(true);
    request<MotionClip>(
      `experimental/motions/${identifier}`,
      undefined,
      controller.signal,
    )
      .then((motion) => {
        if (controller.signal.aborted) return;
        clips.current.set(identifier, motion);
        setClip(motion);
        setSeek(previewPhase(motion));
        setPosition(previewPhase(motion));
        setMotionLoading(false);
      })
      .catch((e) => {
        if (controller.signal.aborted) return;
        setMotionError(e instanceof Error ? e.message : "Hareket yüklenemedi.");
        setMotionLoading(false);
        setPlaying(false);
      });
    return () => controller.abort();
  }, [phrase?.id, phrase?.motion, motionAttempt]);
  const sourceReady =
    !phrase?.motion.startsWith("tid_") || clip?.id === phrase.id;
  const filtered = phrases.filter((p) =>
    normalizeSearch([p.text, ...p.aliases].join(" ")).includes(
      normalizeSearch(query),
    ),
  );
  function play() {
    if (!phrase) return;
    setSeek(undefined);
    setPosition(0);
    setPlayId((n) => n + 1);
    setPlaying(true);
  }
  return (
    <div className="avatar-lab">
      <section className="card speech-input-panel">
        <div>
          <h2>Söyleyin veya yazın</h2>
          <p>Konuşmanız cihazınızda metne dönüştürülür.</p>
        </div>
        <div className="speech-input-actions">
          {!microphone.recording ? (
            <button
              className="button primary"
              disabled={
                speechState !== "ready" || microphone.opening || microphone.busy
              }
              onClick={() => void microphone.start()}
            >
              <Mic size={17} />
              {microphone.opening
                ? "Mikrofon açılıyor…"
                : microphone.busy
                  ? "Konuşma çözümleniyor…"
                  : "Mikrofonu aç"}
            </button>
          ) : (
            <button
              className="button primary"
              onClick={() => void microphone.finish()}
            >
              <Square size={16} />
              Bitir ve çözümle · {microphone.duration.toFixed(1)} sn
            </button>
          )}
          {(microphone.recording || microphone.opening || microphone.busy) && (
            <button className="button outlined" onClick={microphone.cancel}>
              <X size={16} />
              İptal et
            </button>
          )}
        </div>
        <label htmlFor="avatar-spoken-text">Söylediğiniz ifade</label>
        <div className="speech-text-entry">
          <input
            id="avatar-spoken-text"
            value={spoken}
            maxLength={600}
            placeholder="Örneğin: Ben, Sen, İyi"
            onChange={(e) => {
              matchGeneration.current++;
              microphone.cancel();
              setSpoken(e.target.value);
              setSelected("");
              setPlaying(false);
              setMatchMessage("");
            }}
          />
          <button
            className="button outlined"
            disabled={!spoken.trim()}
            onClick={() => void matchText()}
          >
            Hareketi göster
          </button>
        </div>
        {(microphone.error || speechState === "error") && (
          <p className="inline-error" role="alert">
            {microphone.error ||
              speechError ||
              "Konuşma tanıma kullanılamıyor. İfadeyi yazarak devam edebilirsiniz."}
          </p>
        )}
        {matchMessage && <p role="status">{matchMessage}</p>}
      </section>
      {error && <p className="inline-error">{error}</p>}
      <div className="avatar-lab-grid">
        <section className="card avatar-phrase-list">
          <span className="eyebrow">KELİMELER VE İFADELER</span>
          <h2>Bir ifade seçin</h2>
          <p>50 kelime ve 4 ek ifade</p>
          <label className="avatar-word-search">
            <Search size={16} />
            <input
              aria-label="Avatar ifadesi ara"
              placeholder="Kelime ara…"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
          </label>
          <div className="avatar-phrase-options">
            {filtered.map((item) => (
              <button
                key={item.id}
                className={
                  selected === item.id
                    ? "avatar-phrase selected"
                    : "avatar-phrase"
                }
                onClick={() => {
                  matchGeneration.current++;
                  microphone.cancel();
                  setPlaying(false);
                  setSelected(item.id);
                }}
              >
                <Hand size={18} />
                <span>{item.text}</span>
                <Play size={14} />
              </button>
            ))}
            {!filtered.length && (
              <p className="lesson-empty" role="status">
                {phrasesLoading
                  ? "İfadeler yükleniyor…"
                  : error
                    ? "İfadeler açılamadı."
                    : "Bu aramada ifade bulunamadı."}
              </p>
            )}
          </div>
        </section>
        <section className="card avatar-lab-view">
          <div className="card-heading">
            <div>
              <span className="eyebrow">HAREKET GÖSTERİMİ</span>
              <h2>{phrase?.text || "Hareket seçin"}</h2>
            </div>
            <span className="draft-tag">Önizleme</span>
          </div>
          <div
            className="avatar-view-switch"
            aria-label="Avatar kamera görünümü"
          >
            <button
              className={view === "upper" ? "selected" : ""}
              onClick={() => setView("upper")}
            >
              Üst gövde
            </button>
            <button
              className={view === "hands" ? "selected" : ""}
              onClick={() => setView("hands")}
            >
              El yakın görünüm
            </button>
          </div>
          <div className="avatar-stage avatar-improved-stage">
            <Avatar
              playing={playing}
              motion={phrase?.motion || ""}
              playId={playId}
              speed={speed}
              view={view}
              showJoints={joints}
              angle={angle}
              onDone={() => {
                setPlaying(false);
                const value = clip ? previewPhase(clip) : 0.5;
                setSeek(value);
                setPosition(value);
              }}
              clip={clip?.id === phrase?.id ? clip : undefined}
              seek={seek}
              onProgress={setPosition}
            />
            {motionLoading && (
              <span className="avatar-motion-loading" role="status">
                Hareket hazırlanıyor…
              </span>
            )}
            <span className="avatar-caption">
              {view === "hands"
                ? "El ve parmak ayrıntısı"
                : "Kaynak hareketinin 3B uyarlaması"}
            </span>
          </div>
          {phrase && clip?.id === phrase.id && (
            <div className="motion-inspection">
              <label>
                Hareket adımı
                <input
                  type="range"
                  aria-label="Avatar hareket adımı"
                  min="0"
                  max="100"
                  value={Math.round(position * 100)}
                  onChange={(event) => {
                    setPlaying(false);
                    const value = Number(event.target.value) / 100;
                    setSeek(value);
                    setPosition(value);
                  }}
                />
              </label>
              <details>
                <summary>Kaynak hareketiyle karşılaştır</summary>
                <SourceMotion
                  id={phrase.id}
                  word={phrase.text}
                  supplied={clip}
                />
              </details>
            </div>
          )}
          {motionError && (
            <div className="inline-error" role="alert">
              {motionError}{" "}
              <button
                className="button outlined"
                onClick={() => setMotionAttempt((n) => n + 1)}
              >
                Yeniden yükle
              </button>
            </div>
          )}
          <div
            className="avatar-view-switch angle-switch"
            role="group"
            aria-label="Bakış açısı"
          >
            {(
              [
                ["auto", "Önerilen açı"],
                ["front", "Önden"],
                ["side", "Yandan"],
              ] as const
            ).map(([value, label]) => (
              <button
                key={value}
                className={angle === value ? "selected" : ""}
                aria-pressed={angle === value}
                onClick={() => setAngle(value)}
              >
                {label}
              </button>
            ))}
          </div>
          <div className="avatar-controls">
            <button
              className="button primary"
              disabled={
                !phrase || !sourceReady || motionLoading || !!motionError
              }
              onClick={play}
            >
              {playing ? <RotateCcw size={18} /> : <Play size={18} />}{" "}
              {playing ? "Yeniden oynat" : "Hareketi oynat"}
            </button>
            <button
              className="button outlined"
              disabled={!playing}
              onClick={() => {
                setSeek(position);
                setPlaying(false);
              }}
            >
              <Square size={15} />
              Durdur
            </button>
            <label>
              Hız
              <select
                aria-label="Avatar oynatma hızı"
                value={speed}
                onChange={(e) => setSpeed(Number(e.target.value))}
              >
                <option value={0.4}>0.4×</option>
                <option value={0.6}>0.6×</option>
                <option value={0.75}>0.75×</option>
                <option value={1}>1×</option>
              </select>
            </label>
            <label>
              <input
                type="checkbox"
                checked={joints}
                onChange={(e) => setJoints(e.target.checked)}
              />
              Eklem noktaları
            </label>
          </div>
        </section>
      </div>
    </div>
  );
}
