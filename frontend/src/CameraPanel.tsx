import {
  Camera,
  Hand,
  LoaderCircle,
  LockKeyhole,
  Square,
  X,
} from "lucide-react";
import type { CameraSession } from "./useCamera";
export function CameraPanel({
  camera,
  ready,
  practice = false,
  modelError,
}: {
  camera: CameraSession;
  ready: boolean;
  practice?: boolean;
  modelError?: string;
}) {
  const hands = camera.tracking?.hands.length || 0;
  const result = camera.result;
  const quality = result?.quality;
  const score = (value: number) =>
    value.toLocaleString("tr-TR", { maximumFractionDigits: 3 });
  return (
    <>
      <div className={"camera-stage " + (camera.isOn ? "on" : "")}>
        <video
          ref={camera.video}
          playsInline
          muted
          aria-hidden={!camera.isOn}
          className="camera-video"
          aria-label="Yerel kamera önizlemesi"
        />
        <canvas
          ref={camera.preview}
          className="camera-preview"
          aria-hidden="true"
        />
        <canvas
          ref={camera.overlay}
          className="camera-landmarks"
          aria-hidden="true"
        />
        {!camera.isOn && (
          <div className="camera-empty">
            <div className="camera-glyph">
              <Camera size={34} strokeWidth={1.4} />
            </div>
            <h3>
              {practice ? "Şimdi sıra sizde." : "İşaretlerinize kulak verelim."}
            </h3>
            <p>
              {practice
                ? "Kaynakta incelediğiniz işareti deneyin."
                : "Kamerayı açın, bir kelime işaretini yapın."}
              <br />
              Görüntünüz cihazınızda kalır.
            </p>
            <button
              className="button primary"
              onClick={() => void camera.open()}
              disabled={camera.opening}
            >
              {camera.opening ? (
                <LoaderCircle size={17} className="spin" />
              ) : (
                <Camera size={17} />
              )}{" "}
              {camera.opening ? "Kamera açılıyor" : "Kamerayı aç"}
            </button>
          </div>
        )}
        <div className="frame-corner tl" />
        <div className="frame-corner tr" />
        <div className="frame-corner bl" />
        <div className="frame-corner br" />
        {camera.isOn && (
          <>
            <span className="preview-chip">
              <i />
              {camera.countdown > 0
                ? "Hazırlanın"
                : camera.collecting
                  ? "Örnek toplanıyor"
                  : camera.busy
                    ? "İşleniyor"
                    : "Canlı önizleme"}
            </span>
            <button
              className="camera-close"
              onClick={camera.stop}
              aria-label="Kamerayı kapat"
            >
              <X size={18} />
            </button>
            {camera.collecting && (
              <div className="capture-progress">
                <span
                  style={{
                    width: `${Math.min((camera.duration / camera.captureSeconds) * 100, 100)}%`,
                  }}
                />
              </div>
            )}
            {camera.countdown > 0 && (
              <div className="camera-countdown" role="status">
                <strong>{camera.countdown}</strong>
                <span>Ellerinizi yerleştirin</span>
              </div>
            )}
          </>
        )}
      </div>
      {camera.isOn && (
        <div
          className={"tracking-status " + (hands ? "detected" : "")}
          role="status"
        >
          <i />
          <strong>
            {camera.busy
              ? "İşaret çözümleniyor"
              : camera.trackingError
                ? camera.trackingError.startsWith("El takibi gecikiyor")
                  ? "El takibi gecikiyor · Noktalar yenileniyor"
                  : "El takibi bekleniyor"
                : camera.tracking
                  ? hands
                    ? `${hands} el algılandı · Takip aktif`
                    : "El algılanmadı · Ellerinizi kadraja alın"
                  : "El takibi başlatılıyor…"}
          </strong>
          {!camera.busy && !camera.trackingError && camera.trackingFps > 0 && (
            <span className="tracking-fps" aria-label="El takibi hızı">
              Takip · {camera.trackingFps} FPS
            </span>
          )}
        </div>
      )}
      <div className="tracking-options">
        <label>
          <input
            type="checkbox"
            checked={camera.showPoints}
            onChange={(e) => camera.setShowPoints(e.target.checked)}
          />
          Eklem noktaları
        </label>
        <label>
          <input
            type="checkbox"
            checked={camera.showTrail}
            onChange={(e) => camera.setShowTrail(e.target.checked)}
          />
          Hareket izi
        </label>
        <label>
          <input
            type="checkbox"
            checked={camera.remoteStart}
            onChange={(e) => camera.setRemoteStart(e.target.checked)}
            disabled={!ready}
          />
          El hareketiyle başlat
        </label>
        <span>
          {camera.remoteStart
            ? camera.remoteArmed
              ? "Avuç algılandı · Şimdi yumruk yapın"
              : "Avucunuzu açık tutun; bildirim gelince yumruk yapın"
            : "El takibi, kelime tanıma değildir."}
        </span>
      </div>
      <div className="capture-actions">
        {!camera.collecting ? (
          <button
            className="button primary"
            disabled={
              !camera.isOn || !ready || camera.busy || camera.countdown > 0
            }
            onClick={camera.begin}
          >
            {camera.busy || camera.countdown > 0 ? (
              <LoaderCircle size={18} className="spin" />
            ) : (
              <Hand size={18} />
            )}{" "}
            {camera.countdown > 0
              ? `Hazırlanın · ${camera.countdown}`
              : camera.busy
                ? "İşaret çözümleniyor"
                : practice
                  ? "Alıştırmayı başlat"
                  : "İşareti başlat"}
          </button>
        ) : (
          <button
            className="button primary recording-button"
            onClick={() => void camera.finish()}
          >
            <Square size={16} />
            Bitir ve tanı <span>{camera.duration.toFixed(1)} sn</span>
          </button>
        )}
        <label className="capture-duration">
          Çekim süresi
          <select
            aria-label="Çekim süresi"
            value={camera.captureSeconds}
            disabled={camera.countdown > 0 || camera.collecting || camera.busy}
            onChange={(e) =>
              camera.setCaptureSeconds(e.target.value === "5" ? 5 : 3)
            }
          >
            <option value="3">3 saniye</option>
            <option value="5">5 saniye</option>
          </select>
        </label>
        <p>
          <LockKeyhole size={14} />
          {!ready
            ? modelError
              ? "İşaret tanıma kullanılamıyor"
              : "İşaret modeli hazırlanıyor"
            : camera.collecting
              ? "İşareti bir kez gösterin; çekim otomatik bitecek."
              : `2 sn hazırlık + ${camera.captureSeconds} sn çekim`}
        </p>
      </div>
      {(camera.countdown > 0 || camera.collecting || camera.busy) && (
        <button className="button outlined" onClick={camera.cancelCapture}>
          <X size={16} /> Çekimi iptal et
        </button>
      )}
      {quality && result && !camera.collecting && !camera.busy && (
        <details className="capture-quality">
          <summary>Tanıma ayrıntıları</summary>
          <p>
            Çekim {quality.sampled_steps} zaman örneğine dönüştürülür. Bu sayı
            saniye veya FPS değildir.
          </p>
          <dl>
            <div>
              <dt>Omuz görünürlüğü</dt>
              <dd>
                {quality.shoulders_visible_steps}/{quality.sampled_steps} adım
              </dd>
            </div>
            <div>
              <dt>Sol / sağ el</dt>
              <dd>
                {quality.left_hand_steps}/{quality.sampled_steps} ·{" "}
                {quality.right_hand_steps}/{quality.sampled_steps}
              </dd>
            </div>
            <div>
              <dt>En az bir el</dt>
              <dd>
                {result.detected_frames}/{quality.sampled_steps} · gereken{" "}
                {quality.minimum_hand_steps}
              </dd>
            </div>
            {quality.model_evaluated ? (
              <>
                {quality.supported_score != null &&
                  quality.minimum_supported_score != null && (
                    <div>
                      <dt>Kelime kümesiyle eşleşme skoru</dt>
                      <dd>
                        {score(quality.supported_score)} · eşik{" "}
                        {score(quality.minimum_supported_score)}
                      </dd>
                    </div>
                  )}
                <div>
                  <dt>Model skoru</dt>
                  <dd>
                    {score(result.score)} · eşik {score(quality.minimum_score)}
                  </dd>
                </div>
                <div>
                  <dt>İki adayın skor farkı</dt>
                  <dd>
                    {score(
                      (result.candidates[0]?.score ?? 0) -
                        (result.candidates[1]?.score ?? 0),
                    )}{" "}
                    · eşik {score(quality.minimum_margin)}
                  </dd>
                </div>
                {result.candidates.length > 0 && (
                  <div>
                    <dt>En yakın model adayı</dt>
                    <dd>
                      {result.candidates[0].word}
                      {!result.word && " (onaylanmadı)"}
                    </dd>
                  </div>
                )}
              </>
            ) : (
              <div>
                <dt>Kelime modeli</dt>
                <dd>Giriş uygun olmadığı için çalıştırılmadı.</dd>
              </div>
            )}
          </dl>
          <p>Model skoru doğruluk yüzdesi değildir.</p>
        </details>
      )}
      {camera.error && (
        <div className="inline-error" role="alert">
          {camera.error}
        </div>
      )}
      {modelError && (
        <p className="inline-error" role="alert">
          {modelError}
        </p>
      )}
      {camera.trackingError && camera.isOn && !camera.busy && (
        <p className="tracking-detail">{camera.trackingError}</p>
      )}
    </>
  );
}
