import { lazy, Suspense, useEffect, useRef, useState } from "react";
import {
  ArrowLeft,
  ArrowRight,
  BookOpen,
  Camera,
  Check,
  ChevronRight,
  GraduationCap,
  Info,
  Search,
  ShieldCheck,
} from "lucide-react";
import type { Bootstrap } from "./types";
import { useCamera } from "./useCamera";
import { CameraPanel } from "./CameraPanel";
import { SourceMotion } from "./SourceMotion";
import { normalizeSearch, recognitionMessage } from "./text";
const ReferenceReader = lazy(() =>
  import("./ReferenceReader").then((module) => ({
    default: module.ReferenceReader,
  })),
);
type Progress = { attempts: number; matches: number };
export function LearnPage({
  config,
  ready,
  initialLesson,
  modelError,
}: {
  config: Bootstrap;
  ready: boolean;
  initialLesson: string;
  modelError?: string;
}) {
  const [selected, setSelected] = useState(initialLesson),
    [query, setQuery] = useState(""),
    [category, setCategory] = useState("Tümü"),
    [progress, setProgress] = useState<Record<string, Progress>>({}),
    [reviewed, setReviewed] = useState<Set<string>>(new Set()),
    [referencePage, setReferencePage] = useState<number | null>(null),
    [tips, setTips] = useState(true),
    [referenceKind, setReferenceKind] = useState<"training" | "meb">(
      "training",
    );
  const lesson =
    config.lessons.find((l) => l.id === selected) || config.lessons[0];
  const camera = useCamera({ lessonId: lesson.id, ready });
  const practicePanel = useRef<HTMLElement>(null);
  const sourcePanel = useRef<HTMLElement>(null);
  function guide(page: number) {
    setReferenceKind("meb");
    setReferencePage(page);
    sourcePanel.current?.scrollIntoView({ behavior: "smooth", block: "start" });
  }
  useEffect(() => {
    if (!camera.practice) return;
    setProgress((old) => {
      const last = old[lesson.id] || { attempts: 0, matches: 0 };
      return {
        ...old,
        [lesson.id]: {
          attempts: last.attempts + 1,
          matches:
            last.matches + (camera.practice!.outcome === "matched" ? 1 : 0),
        },
      };
    });
  }, [camera.practice]);
  function select(id: string) {
    setSelected(id);
    setReferencePage(null);
  }
  const categories = [
    "Tümü",
    ...new Set(config.lessons.map((l) => l.category)),
  ];
  const filtered = config.lessons.filter(
    (l) =>
      (category === "Tümü" || l.category === category) &&
      normalizeSearch(l.word).includes(normalizeSearch(query)),
  );
  const index = config.lessons.findIndex((l) => l.id === lesson.id),
    current = progress[lesson.id];
  return (
    <div className="learning-page">
      <section className="learn-welcome card">
        <div className="learn-welcome-icon">
          <GraduationCap size={30} />
        </div>
        <div>
          <span className="eyebrow">İLK İŞARETİNİZDEN BAŞLAYIN</span>
          <h2>İncele. Dene. Tekrar et.</h2>
          <p>
            50 kelime, resmî sözlük referansları ve cihazınızda kamera
            alıştırması.
          </p>
        </div>
        <div className="study-count">
          <strong>
            {reviewed.size}
            <small> / {config.lessons.length}</small>
          </strong>
          <span>kelime incelendi</span>
        </div>
      </section>
      {tips && (
        <section className="study-intro card">
          <button className="intro-dismiss" onClick={() => setTips(false)}>
            Bilgiyi gizle
          </button>
          <h3>İşaret dili bilmiyorsanız buradan başlayın</h3>
          <ol>
            <li>
              <strong>Kaynağı inceleyin.</strong> Model örneğinde hareketi
              izleyin. MEB sözlüğünde fotoğrafları ve açıklamaları ayrıca
              inceleyebilirsiniz; kaynaklar farklı işaret biçimleri içerebilir.
            </li>
            <li>
              <strong>Hareketi yavaşça deneyin.</strong> Fotoğrafı aynalamaya
              çalışmayın; kaynakta anlatılan kişinin sağı ve solu esas alınır.
              Kameradaki ayna önizlemesi kaynağı değiştirmez.
            </li>
            <li>
              <strong>Kamerada alıştırma yapın.</strong> Ellerinizi kadraja
              alın, başlatın, işareti gösterin ve bitirin. Modelin geri
              bildirimini kaynakla birlikte değerlendirin.
            </li>
          </ol>
          <div className="intro-links">
            <button onClick={() => guide(11)}>Hareket oklarını öğren</button>
            <button onClick={() => guide(12)}>El biçimlerini incele</button>
          </div>
        </section>
      )}
      <div className="learn-layout">
        <aside className="lesson-browser card">
          <div className="lesson-search">
            <Search size={17} />
            <input
              aria-label="Öğrenilecek kelime ara"
              placeholder="Kelime ara…"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
          </div>
          <label className="category-filter">
            Konu
            <select
              value={category}
              onChange={(e) => setCategory(e.target.value)}
            >
              {categories.map((c) => (
                <option key={c}>{c}</option>
              ))}
            </select>
          </label>
          <div className="lesson-list" aria-label="Öğrenme kelimeleri">
            {filtered.map((l) => (
              <button
                key={l.id}
                className={
                  lesson.id === l.id
                    ? "lesson-choice selected"
                    : "lesson-choice"
                }
                aria-current={lesson.id === l.id ? "true" : undefined}
                onClick={() => select(l.id)}
              >
                <span
                  className={
                    reviewed.has(l.id) ? "lesson-dot reviewed" : "lesson-dot"
                  }
                >
                  {reviewed.has(l.id) ? (
                    <Check size={12} />
                  ) : (
                    <BookOpen size={13} />
                  )}
                </span>
                <span>
                  {l.word}
                  <small>{l.category}</small>
                </span>
                <ChevronRight size={14} />
              </button>
            ))}
            {!filtered.length && (
              <p className="lesson-empty">Bu aramada kelime bulunamadı.</p>
            )}
          </div>
          <p className="session-note">
            İlerleme yalnızca bu ekran oturumunda tutulur. Kamera görüntüsü
            kaydedilmez.
          </p>
        </aside>
        <div className="lesson-content">
          <div className="lesson-heading">
            <div>
              <span className="eyebrow">
                {lesson.category} · {index + 1} / {config.lessons.length}
              </span>
              <h2>{lesson.word}</h2>
            </div>
            <span className="source-tag">
              <ShieldCheck size={14} />
              {referenceKind === "training"
                ? "Modelin eğitim kaynağı"
                : "MEB sözlük referansı"}
            </span>
          </div>
          <div className="study-grid">
            <section className="card source-study" ref={sourcePanel}>
              <div className="card-heading">
                <div className="section-title">
                  <span className="step-number">01</span>
                  <div>
                    <h3>Önce kaynaktan inceleyin</h3>
                    <p>
                      {referenceKind === "training"
                        ? "AUTSL / OpenHands eğitim örneği"
                        : referencePage
                          ? "Başlangıç rehberi"
                          : `Kitap sayfası ${lesson.printed_page} · PDF sayfası ${lesson.pdf_page}`}
                    </p>
                  </div>
                </div>
              </div>
              <div
                className="reference-source-switch"
                role="group"
                aria-label="Öğrenme kaynağı"
              >
                <button
                  aria-pressed={referenceKind === "training"}
                  onClick={() => {
                    setReferenceKind("training");
                    setReferencePage(null);
                  }}
                >
                  Model örneği
                </button>
                <button
                  aria-pressed={referenceKind === "meb"}
                  onClick={() => setReferenceKind("meb")}
                >
                  MEB sözlüğü
                </button>
              </div>
              <div className="source-target">
                <BookOpen size={16} />
                <span>
                  {referencePage ? (
                    "Hareket okları / el biçimleri"
                  ) : (
                    <>
                      <strong>{lesson.word}</strong> işaretini inceleyin.
                    </>
                  )}
                </span>
                {referencePage && (
                  <button onClick={() => setReferencePage(null)}>
                    Kelimeye dön
                  </button>
                )}
              </div>
              {referenceKind === "training" ? (
                <SourceMotion id={lesson.id} word={lesson.word} />
              ) : config.reference.available ? (
                <Suspense
                  fallback={
                    <p className="reference-loading">
                      Yerel okuyucu hazırlanıyor…
                    </p>
                  }
                >
                  <ReferenceReader
                    entry={
                      referencePage ? undefined : (lesson.entry ?? undefined)
                    }
                    page={referencePage || lesson.pdf_page}
                    heading={
                      referencePage
                        ? "Başlangıç rehberi"
                        : lesson.reference_heading
                    }
                    url={config.reference.pdf_url}
                    crop={
                      referencePage ? undefined : (lesson.crop ?? undefined)
                    }
                  />
                </Suspense>
              ) : (
                <div className="inline-error">
                  Başvuru sözlüğü yerel kurulumda bulunamadı. Kurulum
                  yönergelerini kontrol edin.
                </div>
              )}
              {referencePage && (
                <div className="guide-navigation">
                  <button
                    className="button outlined"
                    disabled={referencePage <= 11}
                    onClick={() =>
                      setReferencePage((page) => Math.max(11, (page || 11) - 1))
                    }
                  >
                    <ArrowLeft size={14} />
                    Önceki rehber
                  </button>
                  <span>{referencePage - 10} / 4</span>
                  <button
                    className="button outlined"
                    disabled={referencePage >= 14}
                    onClick={() =>
                      setReferencePage((page) => Math.min(14, (page || 11) + 1))
                    }
                  >
                    Sonraki rehber
                    <ArrowRight size={14} />
                  </button>
                </div>
              )}
              <div className="reference-attribution">
                <strong>
                  {referenceKind === "training"
                    ? "AUTSL / OpenHands"
                    : config.reference.title}
                </strong>
                <p>
                  {referenceKind === "training"
                    ? "Modelin eğitim bölümünden seçilen bir hareket örneği. MEB sözlüğünde farklı işaret biçimleri bulunabilir."
                    : "Kaynak MEB'e aittir. Belge yalnızca bu cihazdan okunur; model eğitimine katılmadı."}
                </p>
              </div>
              <div className="study-actions">
                <label>
                  <input
                    type="checkbox"
                    checked={reviewed.has(lesson.id)}
                    onChange={(e) =>
                      setReviewed((old) => {
                        const next = new Set(old);
                        if (e.target.checked) next.add(lesson.id);
                        else next.delete(lesson.id);
                        return next;
                      })
                    }
                  />
                  Bu kelimeyi inceledim
                </label>
                <button
                  className="button soft"
                  onClick={() =>
                    practicePanel.current?.scrollIntoView({
                      behavior: "smooth",
                      block: "start",
                    })
                  }
                >
                  <Camera size={16} />
                  Kamerada dene
                </button>
              </div>
            </section>
            <section className="card practice-study" ref={practicePanel}>
              <div className="card-heading">
                <div className="section-title">
                  <span className="step-number">02</span>
                  <div>
                    <h3>Şimdi kamerada deneyin</h3>
                    <p>
                      Hedef kelime: <strong>{lesson.word}</strong>
                    </p>
                  </div>
                </div>
              </div>
              <CameraPanel
                camera={camera}
                ready={ready}
                modelError={modelError}
                practice
              />
              <div
                className={
                  "practice-feedback " + (camera.practice?.outcome || "waiting")
                }
                role="status"
              >
                <span className="tiny-label">ALIŞTIRMA GERİ BİLDİRİMİ</span>
                <h3>
                  {camera.practice?.outcome === "matched"
                    ? "Hedef kelimeyle eşleşti"
                    : camera.practice?.outcome === "different"
                      ? "Farklı bir tahmin geldi"
                      : camera.practice?.outcome === "visibility"
                        ? "Kadrajı düzenleyelim"
                        : camera.practice
                          ? "Bir kez daha deneyelim"
                          : "Hazır olduğunuzda başlayın."}
                </h3>
                <p>
                  {recognitionMessage(
                    camera.practice?.recognition,
                    camera.practice?.message,
                  ) ||
                    "Kaynağı inceledikten sonra kamerayı açın. Bu alıştırma bir yeterlilik sınavı değildir."}
                </p>
                {camera.result && (
                  <div className="practice-metrics">
                    <span>
                      Tahmin:{" "}
                      <strong>{camera.result.word || "Belirsiz"}</strong>
                    </span>
                  </div>
                )}
              </div>
              <div className="practice-session">
                <span>
                  Bu kelimede <strong>{current?.attempts || 0}</strong> deneme
                </span>
                <span>
                  <strong>{current?.matches || 0}</strong> model eşleşmesi
                </span>
              </div>
              <div className="learning-boundary">
                <Info size={17} />
                <p>
                  Model sonucu, işareti doğru öğrendiğinizi kanıtlamaz. Sözlük
                  ile model farklı işaret varyantları kullanabilir. Uzman
                  değerlendirmesi yapılmadı.
                </p>
              </div>
            </section>
          </div>
          <div className="lesson-navigation">
            <button
              className="button outlined"
              disabled={index === 0}
              onClick={() => select(config.lessons[index - 1].id)}
            >
              <ArrowLeft size={16} />
              Önceki kelime
            </button>
            <span>
              {index + 1} / {config.lessons.length}
            </span>
            <button
              className="button primary"
              disabled={index === config.lessons.length - 1}
              onClick={() => select(config.lessons[index + 1].id)}
            >
              Sonraki kelime
              <ArrowRight size={16} />
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
