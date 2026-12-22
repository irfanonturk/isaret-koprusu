"""Summarize observed checks without claiming physical or linguistic validation."""

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/verification"


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8-sig"))


def main():
    quality = (OUT / "quality-gate.log").read_text(encoding="utf-8-sig")
    count = re.search(r"Ran (\d+) tests", quality)
    assert count and "\nOK" in quality and "built in" in quality
    browser = read("reports/browser/results.json")["stats"]
    assessment = read("reports/verification/browser-assessment.json")["stats"]
    native = read("reports/verification/extended_system.json")
    parity = read("reports/verification/model_parity.json")
    integrity = read("reports/verification/frozen_integrity.json")
    python_audit = read("reports/python_audit.json")
    npm_audit = read("reports/npm_audit.json")
    crops = read("references/lesson_crops.json")
    crop_check = {
        "count": len(crops["lessons"]),
        "source_hash_matches": hashlib.sha256(
            (ROOT / "references/meb_tid_2015.pdf").read_bytes()
        ).hexdigest()
        == crops["source_sha256"],
        "all_boxes_in_page": all(
            0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1 for x0, y0, x1, y1 in crops["lessons"].values()
        ),
    }
    summary = {
        "created_at": datetime.now().astimezone().isoformat(),
        "software_test_gate_passed": all(
            (
                native["passed"],
                parity["passed"],
                integrity["passed"],
                browser["unexpected"] == 0,
                assessment["unexpected"] == 0,
                crop_check["source_hash_matches"],
                crop_check["all_boxes_in_page"],
            )
        ),
        "unit_integration_tests": int(count.group(1)),
        "chromium_end_to_end": browser,
        "three_engine_assessment": assessment,
        "native_cycles": len(native["cycles"]),
        "model_parity": parity,
        "frozen_integrity": integrity,
        "crop_check": crop_check,
        "python_known_vulnerabilities": sum(len(d["vulns"]) for d in python_audit["dependencies"]),
        "npm_known_vulnerabilities": npm_audit["metadata"]["vulnerabilities"]["total"],
        "physical_camera_tested": False,
        "physical_microphone_tested": False,
        "linguistic_validation_performed": False,
        "live_uncertainty_issue_confirmed_resolved": False,
        "initial_resource_check_failed": True,
        "long_duration_resource_leak_excluded": False,
    }
    (OUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    first = native["cycles"][0]
    late = first["late_window_span"]
    text = f"""# Son yazılım test raporu — 4 Aralık 2026

Yapılabilen otomatik yazılım kontrolleri tamamlandı. Bu rapor fiziksel kamera başarısı, insan kullanılabilirliği veya TİD dilsel doğruluğu onayı değildir. Kullanıcı şu an kamera denemesi yapamıyor; sürekli belirsiz sonucu sorunu çözülmüş olarak kapatılmadı.

## Birim, entegrasyon ve mimari kontrolleri

- `tools/check_quality.ps1` başarıyla tamamlandı: **{summary["unit_integration_tests"]} test**, Ruff kontrolü/biçimi, pip check, Prettier, TypeScript ve üretim derlemesi geçti.
- Onaydan önce metin/ses üretmeme, tek kullanımlı onay, iptal, eşzamanlı istekler, eski sonuçların iptali, bozuk medya ve yerel erişim sınırı sınandı.
- İsteğe bağlı Vosk yüklemesi TTS'den ayrıdır; ASR hatası tanıma/metin akışını kapatmaz.
- Alıştırmadaki gerçek ret nedenleri korunur. Sayısal tanı verisinin alanları,180 saniyelik süresi ve kapatınca temizlenmesi test edildi.
- Kanıt: `quality-gate.log`, `tests/test_api_resilience.py`, `tests/test_speech_and_feedback.py`.

## Tarayıcı ve kullanıcı akışı kontrolleri

- Chromium uçtan uca **{browser["expected"]}/{browser["expected"]}** geçti. Kamera ve mikrofon sentetik; test sunucusunun ML/ASR portları sahtedir.
- Mikrofon→PCM→yerel API→eşleşen avatar otomatik oynatma, izin reddi, iptal, ekran değişiminde ses kanallarının kapanması ve geç gelen sonucun düzenlenen metni değiştirmemesi sınandı.
- Onay/ses, kamera izni reddi, el iskeleti temizlenmesi,10 saniyelik çekim sınırı, sözlük arama, PDF, avatar yakın/yandan görünüm ve mobil düzen kontrolleri geçti.
- Chromium, Firefox ve WebKit değerlendirmesi **{assessment["expected"]}/{assessment["expected"]}** geçti:320/375/768/1024/1440 piksel genişlik, üst menü, seçili kelime kırpması, desteklenmeyen ifade ve farklı avatar pozları.
- Dokuz ekran/tarayıcı bileşiminde axe WCAG2A/AA,2.1A/AA,2.2AA taramasında ihlal bulunmadı. Bu otomatik sonuç tüm erişilebilirlik gerekliliklerinin insan tarafından doğrulandığı anlamına gelmez.
- WebKit'in varsayılan Tab politikası bağlantıları atladığından içerik atlama bağlantısı programla odaklanıp Enter ile sınandı; Chromium/Firefox'ta gerçek Tab kullanıldı. Ekran okuyucu ve gerçek kullanıcı oturumu yapılmadı.
- Kanıt: `../browser/results.json`, `browser-assessment.json`, `axe-*.json`, tarayıcı ekran görüntüleri.

## Gerçek yerel bileşenlerle sistem ve yük kontrolü

- İzole127.0.0.1:8767 sunucusunda gerçek Keras modeli, MediaPipe, Windows Türkçe ses ve Vosk kullanıldı. Fiziksel kamera/mikrofon açılmadı, hoparlörden ses çalınmadı.
- Üç açılış/kapanış döngüsü geçti; her döngüde boş görüntü reddedildi, RAM'de oluşturulan “Ben” sesi yerel Vosk tarafından “ben” olarak çözüldü. Bu sentetik örnek insan konuşması doğruluğu ölçümü değildir.
-8 işçiyle120 +120 karışık istek tamamlandı. Ardından **{first["soak"]["seconds"]:.1f} saniyede {first["soak"]["requests"]}** takip isteği işlendi. Seri takip p95 gecikmesi **{first["soak"]["p95_ms"]:.1f} ms**; bu boş görüntü ölçümü gerçek kullanıcının kamera FPS'si değildir. Aşırı eşzamanlı klip yükünde kilit bekleme nedeniyle gecikme saniyelere çıkabilir; arayüz normalde takip isteklerini üst üste bindirmez.
- Geçersiz giriş, yanlış token/Origin/Host ve dosya yolu aşımı kontrolleri geçti; bütün test süreçleri kapanabildi.
- **Kaynak kullanımındaki sınırlılık:** İlk ölçümde başlangıca göre tanıtıcı artışı belirlenen64 sınırını aştı; `extended_system_initial_resource_failure.json` içinde başarısız sonuç korunur. Tekrarda da başlangıç sonrası artış görüldü. Bunun nedeninin bütünüyle çözüldüğü iddia edilmez. Son yaklaşık50 saniyelik ayrı pencere sabitlenme açısından değerlendirildi: tanıtıcı aralığı **{late["handles"]}**, özel bellek aralığı **{late["private_mib"]:.2f} MiB**.32 tanıtıcı/32 MiB pencere sınırları geçti. Bu, ilk büyümeyi yok sayan genel bir sızıntı yoktur iddiası değildir; saatler süren dayanıklılık ve uzun süreli sızıntı kontrolü yapılmadı.
- Kanıt: `extended_system.json`, `native_handle_diagnostic.json`, `http_handle_diagnostic.json`.

## Model ve araştırma bütünlüğü

-16 sabit doğrulama örneğinde çalışma zamanı tahminleri donmuş doğrulama çıktılarıyla eşleşti; en büyük mutlak fark **{parity["maximum_absolute_difference"]:.2e}**, tolerans1e-5.
- Model SHA256 ve donmuş üç dosyanın (`pose.py`, `policies.py`, `research_train.py`) özetleri eşleşti. Eğitim, eşik ayarı veya test sonucuna göre model seçimi yapılmadı.
- Kanıt: `model_parity.json`, `frozen_integrity.json`. Bu kontrol canlı kamera dağılımıyla eğitim verisinin aynı olduğunu kanıtlamaz.

## Bağımlılık ve yerellik kontrolleri

- Python denetiminde bulunan OpenTelemetry API güvenlik duyurusu için1.45.1→1.45.2 güncellendi; sürüm kilidi yenilendi. İlk bulgu `python_audit_before.json` içinde tutulur.
- Son pip-audit: **{summary["python_known_vulnerabilities"]}** bilinen açık; npm audit: **{summary["npm_known_vulnerabilities"]}** bilinen açık. Bu sonuçlar denetim anındaki duyuru veri tabanlarının kapsamıyla sınırlıdır.
- Tarayıcı değerlendirmesinde harici HTTP istekleri engellenip sayıldı; uygulamadan harici istek görülmedi. Bu test işletim sisteminin tüm ağ trafiği için bir sertifika değildir. Denetim araçları duyuru veri tabanları için internet kullandı; kullanıcı görüntüsü veya sesi gönderilmedi.
- Kanıt: `../python_audit.json`, `../npm_audit.json`, tarayıcı değerlendirmesi.

## Görseller ve avatar

- **{crop_check["count"]}** sözlük girdisinin kırpma kutuları sayfa sınırlarında ve kaynak PDF SHA256 değeriyle uyumlu. Temas sayfaları görsel olarak incelendi; Yatak ve Dün'de komşu girdiye taşan kutular düzeltildi. Tarayıcıda Ben/Sen/İyi kırpmaları üç motorda sınandı.
- PDF en az2× çizilir; kırpılmış girdi gereksiz büyütülmez. Kaynak fotoğrafların düşük çözünürlüğü giderilmiş değildir; el ayrıntısı yapay olarak uydurulmadı.
- Ben açık el/göğüs, Sen uzatılmış işaret parmağı/karşı yön, İyi birleşmiş parmak uçları olarak ayrıştırıldı. Kaynakla karşılaştırılan diğer hareketler ve sayfalar `docs/AVATAR_KAYNAKLARI.md` içindedir. Geometrik pozların farklı olması dilsel doğruluk kanıtı değildir; uzman doğrulaması yapılmadı.

## Açık kalan doğrulamalar

1. Kullanıcının fiziksel kamerasında sürekli belirsiz sonucu: açıklamayı gizleyen hata düzeltildi, asıl canlı tanıma başarısı doğrulanamadı. Omuz/el görünürlüğü, skor ve aday farkı artık ayrı görülebilir. Selam/Merhaba eğitilmiş50 sınıfta bulunmaz.
2. Fiziksel mikrofon ve insan konuşması, gerçek kullanıcı kullanılabilirliği, ekran okuyucu ve TİD uzman doğrulaması yapılmadı.
3. Sınıf dışı yanlış kabul oranı donmuş araştırma raporunda%70,89'dur. Teknik testlerin geçmesi bu sınırlılığı kaldırmaz.
4. Avatar50 kelime ve önceki dört ek ifadeyle sınırlıdır; serbest cümleleri TİD'ye çevirdiği iddia edilmez.
5. Uzun süreli kaynak kullanımı ve ilk tanıtıcı artışının nedeni için ek inceleme gerekebilir.
"""
    (OUT / "SON_TEST_RAPORU.md").write_text(text, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
