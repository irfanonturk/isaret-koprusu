import { lazy, Suspense, useEffect, useRef, useState } from "react";
import {
  ArrowRight,
  Check,
  Copy,
  GraduationCap,
  Hand,
  Info,
  LoaderCircle,
  ShieldCheck,
  Square,
  Trash2,
  Volume2,
  PersonStanding,
} from "lucide-react";
import { request, setToken, speak } from "./api";
import { CameraPanel } from "./CameraPanel";
import { useCamera } from "./useCamera";
import { recognitionMessage } from "./text";
import type { Bootstrap, RuntimeStatus } from "./types";

const LearnPage = lazy(() =>
  import("./LearnPage").then((m) => ({ default: m.LearnPage })),
);
const AvatarPage = lazy(() =>
  import("./AvatarPage").then((m) => ({ default: m.AvatarPage })),
);
type Page = "communication" | "learning" | "avatar";
const titles: Record<Page, string> = {
  communication: "İşaretlerinize ses verin.",
  learning: "Kaynaktan inceleyin, kamerada deneyin.",
  avatar: "Konuşmanızı avatara aktarın.",
};

export default function App() {
  const [config, setConfig] = useState<Bootstrap | null>(null);
  const [status, setStatus] = useState<RuntimeStatus | null>(null);
  const [page, setPage] = useState<Page>("communication");
  const [text, setText] = useState("");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [accepted, setAccepted] = useState(false);
  const [confirming, setConfirming] = useState(false);
  const [speaking, setSpeaking] = useState(false);
  const [autoSpeak, setAutoSpeak] = useState(true);
  const confirmationBusy = useRef(false);
  const audio = useRef<HTMLAudioElement | null>(null);
  const audioUrl = useRef("");
  const voiceEpoch = useRef(0);
  const camera = useCamera({ ready: status?.sign === "ready" });
  const currentCandidate = useRef<string | null>(null);
  currentCandidate.current = camera.result?.candidate_id ?? null;
  const ready = status?.sign === "ready";
  const voiceReady = status?.speech === "ready";
  const modelError =
    status?.sign === "error"
      ? "İşaret tanıma başlatılamadı. Uygulamayı kapatıp yeniden açın."
      : undefined;
  useEffect(() => {
    let alive = true;
    let timer: ReturnType<typeof setInterval> | undefined;
    request<Bootstrap>("bootstrap")
      .then((data) => {
        if (!alive) return;
        setToken(data.token);
        setConfig(data);
        setStatus(data.status);
        timer = setInterval(
          () =>
            void request<RuntimeStatus>("status")
              .then((value) => {
                if (alive) {
                  setStatus(value);
                  setError("");
                }
              })
              .catch(() => {
                if (alive)
                  setError(
                    "Yerel hizmete ulaşılamadı. Uygulamayı yeniden açabilirsiniz.",
                  );
              }),
          2000,
        );
      })
      .catch((e) => setError(e.message));
    return () => {
      alive = false;
      if (timer) clearInterval(timer);
      voiceEpoch.current++;
      audio.current?.pause();
      if (audioUrl.current) URL.revokeObjectURL(audioUrl.current);
    };
  }, []);
  useEffect(() => setAccepted(false), [camera.result]);
  useEffect(() => {
    if (!notice) return;
    const timer = setTimeout(() => setNotice(""), 5000);
    return () => clearTimeout(timer);
  }, [notice]);
  function stopVoice() {
    voiceEpoch.current++;
    audio.current?.pause();
    setSpeaking(false);
  }
  function navigate(next: Page) {
    currentCandidate.current = null;
    camera.stop();
    stopVoice();
    setPage(next);
    setNotice("");
  }
  async function readText(value: string) {
    if (!value.trim()) return;
    const epoch = ++voiceEpoch.current;
    audio.current?.pause();
    setSpeaking(true);
    try {
      const wave = await speak(value);
      if (epoch !== voiceEpoch.current) return;
      if (audioUrl.current) URL.revokeObjectURL(audioUrl.current);
      audioUrl.current = URL.createObjectURL(wave);
      const player = new Audio(audioUrl.current);
      audio.current = player;
      player.onended = () => setSpeaking(false);
      player.onerror = () => {
        setSpeaking(false);
        setNotice("Ses aygıtından oynatılamadı. Metniniz korunuyor.");
      };
      await player.play();
    } catch (e) {
      if (epoch === voiceEpoch.current) {
        setSpeaking(false);
        setNotice(
          e instanceof Error
            ? e.message
            : "Ses üretilemedi. Metin kullanılabilir.",
        );
      }
    }
  }
  function appendWord(word: string) {
    const next = (text.trimEnd() + " " + word).trim();
    if (next.length > 600) {
      setNotice("Metin 600 karakter sınırına ulaştı.");
      return false;
    }
    setText(next);
    return true;
  }
  async function confirm() {
    const result = camera.result;
    if (
      !result?.word ||
      !result.candidate_id ||
      accepted ||
      confirmationBusy.current
    )
      return;
    if ((text.trimEnd() + " " + result.word).trim().length > 600) {
      setNotice("Önce metni kısaltın; aday henüz onaylanmadı.");
      return;
    }
    confirmationBusy.current = true;
    setConfirming(true);
    try {
      const confirmed = await request<{ word: string }>("confirm", {
        candidate_id: result.candidate_id,
      });
      if (currentCandidate.current !== result.candidate_id) return;
      if (appendWord(confirmed.word)) {
        setAccepted(true);
        setNotice("Onaylanan kelime metne eklendi.");
        if (autoSpeak && voiceReady) void readText(confirmed.word);
      }
    } catch (e) {
      setNotice(e instanceof Error ? e.message : "Aday onaylanamadı.");
    } finally {
      confirmationBusy.current = false;
      setConfirming(false);
    }
  }
  async function copy() {
    try {
      await navigator.clipboard.writeText(text);
      setNotice("Metin kopyalandı.");
    } catch {
      setNotice("Metni seçip Ctrl+C ile kopyalayabilirsiniz.");
    }
  }
  const navigation: { id: Page; label: string; icon: typeof Hand }[] = [
    { id: "communication", label: "İşaretten sese", icon: Hand },
    { id: "avatar", label: "Konuşmadan avatara", icon: PersonStanding },
    { id: "learning", label: "Öğren ve dene", icon: GraduationCap },
  ];
  return (
    <div className="app-shell">
      <a className="skip-link" href="#main-content">
        İçeriğe geç
      </a>
      <header className="appbar">
        <div className="appbar-inner">
          <div className="brand">
            <span className="brand-icon">
              <img src="/favicon.svg" alt="" width={40} height={40} />
            </span>
            <span>
              işaret<span className="brand-light">köprüsü</span>
              <small>İLETİŞİMİN ORTAK DİLİ</small>
            </span>
          </div>
          <nav aria-label="Ana menü">
            {navigation.map(({ id, label, icon: Icon }) => (
              <button
                key={id}
                className={page === id ? "nav-item active" : "nav-item"}
                onClick={() => navigate(id)}
                aria-label={label}
                title={label}
                aria-current={page === id ? "page" : undefined}
              >
                <Icon size={19} />
                {label}
              </button>
            ))}
          </nav>
        </div>
      </header>
      <main className="main-content" id="main-content" tabIndex={-1}>
        <div className="page-content">
          <section className="page-heading">
            <div>
              <div className="eyebrow">
                TÜRK İŞARET DİLİ · KELİME DÜZEYİNDE İLETİŞİM
              </div>
              <h1>{titles[page]}</h1>
              <p>
                {page === "communication"
                  ? "Bir kelime işaretini gösterin, tahmini kontrol edin ve onaylayın."
                  : page === "learning"
                    ? "Kelimeyi bulun, kaynaktaki işareti inceleyin ve kamerada deneyin."
                    : "Hareket taslaklarını yavaşlatıp yakından inceleyin."}
              </p>
            </div>
          </section>
          {error && (
            <div className="error-banner" role="alert">
              {error}
              <button onClick={() => location.reload()}>Yeniden bağlan</button>
            </div>
          )}
          {notice && (
            <div className="research-notice" role="status">
              {notice}
              <button
                aria-label="Bildirimi kapat"
                onClick={() => setNotice("")}
              >
                ×
              </button>
            </div>
          )}
          {page === "communication" && (
            <>
              <div className="workspace-grid">
                <section className="card camera-card">
                  <div className="card-heading">
                    <div className="section-title">
                      <span className="step-number">01</span>
                      <div>
                        <h2>İşareti gösterin</h2>
                        <p>Elleriniz ve omuzlarınız kadrajda olsun.</p>
                      </div>
                    </div>
                    <span className={"status-label " + (ready ? "live" : "")}>
                      <i />
                      {ready
                        ? "Model hazır"
                        : modelError
                          ? "Tanıma kullanılamıyor"
                          : "Model hazırlanıyor"}
                    </span>
                  </div>
                  <CameraPanel
                    camera={camera}
                    ready={ready}
                    modelError={modelError}
                  />
                  <details className="scope-details">
                    <summary>Kapsamdaki 50 kelimeyi göster</summary>
                    <p>
                      Bu sürüm yalnızca aşağıdaki kelimeler için eğitildi.
                      Selam/merhaba kapsamda değil. Listede bulunmak, her
                      çekimin doğru tanınacağını garanti etmez.
                    </p>
                    <ul>
                      {config?.words.map((word) => (
                        <li key={word}>{word}</li>
                      ))}
                    </ul>
                  </details>
                </section>
                <section className="card research-text-card">
                  <div className="card-heading">
                    <div className="section-title">
                      <span className="step-number">02</span>
                      <div>
                        <h2>Kontrol edin ve onaylayın</h2>
                        <p>Tahminler kendiliğinden metne eklenmez.</p>
                      </div>
                    </div>
                  </div>
                  <div
                    className={
                      "research-candidate " +
                      (camera.result?.word ? "has-word" : "")
                    }
                    role="status"
                  >
                    <span className="tiny-label">
                      {camera.result ? "ÇEKİM SONUCU" : "ADAY KELİME"}
                    </span>
                    <h2>
                      {camera.busy
                        ? "İşaret çözümleniyor…"
                        : camera.result?.word ||
                          (camera.result
                            ? "Belirsiz / reddedildi"
                            : "İşaretinizi bekliyoruz.")}
                    </h2>
                    <p>
                      {recognitionMessage(camera.result) ||
                        "Kamerayı açıp bir kelime işaretini başlatın ve bitirin."}
                    </p>
                    <button
                      className="button primary"
                      onClick={() => void confirm()}
                      disabled={
                        !camera.result?.word ||
                        !camera.result.candidate_id ||
                        accepted ||
                        confirming
                      }
                    >
                      {confirming ? (
                        <LoaderCircle size={17} className="spin" />
                      ) : (
                        <Check size={17} />
                      )}{" "}
                      {accepted ? "Metne eklendi" : "Onayla ve metne ekle"}
                    </button>
                  </div>
                  <div className="text-editor">
                    <label className="tiny-label" htmlFor="communication-text">
                      METNİNİZ
                    </label>
                    <textarea
                      id="communication-text"
                      aria-label="Onaylanan iletişim metni"
                      value={text}
                      onChange={(e) => {
                        stopVoice();
                        setText(e.target.value);
                      }}
                      maxLength={600}
                      placeholder="Onayladığınız kelimeler burada birikir. Metni düzenleyebilirsiniz."
                    />
                    <div className="editor-footer">
                      <span>
                        <i />
                        Yalnızca bu oturumda
                      </span>
                      <span>{text.length}/600</span>
                    </div>
                  </div>
                  <div className="editor-tools">
                    <button onClick={() => void copy()} disabled={!text}>
                      <Copy size={16} />
                      Kopyala
                    </button>
                    <button
                      onClick={() => {
                        stopVoice();
                        setText("");
                      }}
                      disabled={!text}
                    >
                      <Trash2 size={16} />
                      Temizle
                    </button>
                  </div>
                  <div className="research-voice-actions">
                    <button
                      className="button primary"
                      disabled={!text.trim() || !voiceReady || speaking}
                      onClick={() => void readText(text)}
                    >
                      <Volume2 size={18} />
                      Metni seslendir
                    </button>
                    {speaking && (
                      <button className="button outlined" onClick={stopVoice}>
                        <Square size={15} />
                        Sesi durdur
                      </button>
                    )}
                    <label>
                      <input
                        type="checkbox"
                        checked={autoSpeak}
                        onChange={(e) => setAutoSpeak(e.target.checked)}
                      />
                      Onaylanan kelimeyi seslendir
                    </label>
                  </div>
                  {!voiceReady && (
                    <p className="inline-error" role="status">
                      {status?.speech_error ||
                        "Yerel Türkçe ses hazırlanıyor. Metin ve tanıma kullanılabilir."}
                    </p>
                  )}
                </section>
              </div>
              <button
                className="learn-entry card"
                onClick={() => navigate("learning")}
              >
                <GraduationCap size={27} />
                <span>
                  <strong>İşaret dili bilmiyor musunuz?</strong>
                  <small>
                    Kelimeleri MEB sözlük referansından inceleyin, kamerada
                    deneyin.
                  </small>
                </span>
                <ArrowRight size={20} />
              </button>
              <div className="bottom-tip">
                <Info size={17} />
                <p>
                  Bu sistem seçilmiş 50 kelimeyle çalışır. Kelimeleri metinde
                  biriktirmek, işaret dilinin dil bilgisini veya kesintisiz
                  cümleleri çevirmek değildir.
                </p>
              </div>
            </>
          )}
          {page === "learning" && config && (
            <Suspense fallback={<p>Öğrenme alanı hazırlanıyor…</p>}>
              <LearnPage
                config={config}
                ready={ready}
                initialLesson="ben"
                modelError={modelError}
              />
            </Suspense>
          )}
          {page === "avatar" && config && (
            <Suspense fallback={<p>3B görünüm hazırlanıyor…</p>}>
              <AvatarPage
                phrases={config.phrases}
                speechState={status?.transcription}
                speechError={status?.transcription_error}
              />
            </Suspense>
          )}
          <footer className="page-footer">
            <span>
              <ShieldCheck size={15} />
              Bu cihazda çalışır · Görüntü kaydedilmez
            </span>
            <span>50 kelime · Kaynak referanslı alıştırma</span>
          </footer>
        </div>
      </main>
    </div>
  );
}
