"""Build a local evidence report; preserve failures/retests and validation limits."""

import html
import json
import re
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

from isaret_koprusu.infrastructure.recognition.bundle import (
    active_model_directory,
    read_model_bundle,
)
from isaret_koprusu.training.research_data import file_hash, write_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/release"


def read(path):
    target = ROOT / path
    return json.loads(target.read_text(encoding="utf-8-sig")) if target.is_file() else {}


def browser_cases(report):
    cases = {}

    def visit(suites):
        for suite in suites:
            for spec in suite.get("specs", []):
                for test in spec["tests"]:
                    key = (spec["file"], spec["title"], test["projectName"])
                    results = test.get("results", [])
                    cases[key] = {
                        "passed": test["status"] == "expected"
                        and bool(results)
                        and results[-1]["status"] == "passed",
                        "status": test["status"],
                    }
            visit(suite.get("suites", []))

    visit(report.get("suites", []))
    return cases


def browser_evidence():
    base = browser_cases(read("reports/release/browser_full_initial.json"))
    history = []
    for filename in (
        "browser_targeted_retry.json",
        "browser_clearance_math.json",
        "browser_clearance_views_initial.json",
        "browser_clearance_retry_failed.json",
        "browser_clearance_retry.json",
        "handfit-initial.json",
        "browser_handfit_final.json",
        "browser_overlay_final.json",
        "browser_remote_final.json",
    ):
        for key, result in browser_cases(read(f"reports/release/{filename}")).items():
            if key not in base and filename not in (
                "handfit-initial.json",
                "browser_handfit_final.json",
                "browser_overlay_final.json",
                "browser_remote_final.json",
            ):
                raise ValueError("Tekrar testi ilk tarayıcı testinde bulunmuyor.")
            history.append(
                {
                    "file": key[0],
                    "title": key[1],
                    "engine": key[2],
                    "before": base.get(key),
                    "retry": result,
                    "record": filename,
                }
            )
            base[key] = result
    return {
        "distinct_cases": len(base),
        "passed": sum(row["passed"] for row in base.values()),
        "failed": sum(not row["passed"] for row in base.values()),
        "initial_failure_count": 3,
        "targeted_retests": history,
        "initial_failure_reason": "Range already displayed25 after rounding the source key pose; setting25 again did not emit a change. The test now seeks0, waits, then seeks25.",
        "single_clean_full_run_claimed": False,
    }


def frozen_integrity():
    checks = []
    protocol = read("reports/research/protocol.json")

    def verify(name, expected):
        actual = file_hash(ROOT / name)
        checks.append(
            {"path": name, "expected": expected, "actual": actual, "matches": actual == expected}
        )

    for name, digest in protocol["code_sha256"].items():
        verify(name, digest)
    for filename, key in (
        ("features.npz", "features_sha256"),
        ("manifest.json", "manifest_sha256"),
        ("scope.json", "scope_sha256"),
    ):
        verify(f"data/research/{filename}", protocol["data_integrity"][key])
    for family in ("gru", "lstm"):
        for seed in (42, 2026, 2209):
            name = f"{family}_{seed}"
            verify(
                f"models/research/{name}.keras",
                read(f"reports/research/{name}.json")["model_sha256"],
            )
    old = read("models/camera_v2/bundle.json")
    verify("models/research/bundle.json", old["frozen_research_bundle_sha256"])
    verify(f"models/camera_v2/{old['model']}", old["model_sha256"])
    result = {"passed": all(row["matches"] for row in checks), "checks": checks}
    write_json(OUT / "frozen_integrity.json", result)
    return result


def runtime_status():
    try:
        base = "http://127.0.0.1:8765"
        with urllib.request.urlopen(base + "/api/bootstrap", timeout=4) as response:
            token = json.load(response)["token"]
        request = urllib.request.Request(base + "/api/status", headers={"X-Local-Token": token})
        with urllib.request.urlopen(request, timeout=4) as response:
            status = json.load(response)
        return {key: status.get(key) for key in ("sign", "speech", "transcription", "sign_profile")}
    except (OSError, ValueError, KeyError):
        return {"sign": "unavailable"}


def main():
    OUT.mkdir(exist_ok=True)
    directory = active_model_directory(ROOT)
    bundle, members = read_model_bundle(directory)
    report_name = "camera_final" if directory.name == "camera_final" else "camera_robust_selection"
    measured = read(f"reports/{report_name}/test_evaluation.json")
    parity = read(f"reports/{report_name}/runtime_check.json")
    cv = read("reports/camera_robust_cv_attention/summary.json")
    refits = read("reports/camera_final/selection.json")
    quality_path = OUT / "quality.log"
    quality = quality_path.read_text(encoding="utf-8-sig") if quality_path.is_file() else ""
    count = re.search(r"Ran (\d+) tests", quality)
    browser = browser_evidence()
    e2e = read("reports/browser/results.json").get("stats", {})
    native_path = "native_speech_final/extended_system.json"
    native = read(f"reports/release/{native_path}")
    stress = read("reports/release/robustness.json")
    avatar = read("reports/verification/avatar-depth-chromium/audit.json")
    hands = read("reports/verification/avatar-depth-chromium/hand-audit.json")
    speech = read("reports/release/speech_vocabulary.json")
    status = runtime_status()
    integrity = frozen_integrity()
    gates = {
        "quality_script": bool(count) and "\nOK" in quality and "built in" in quality,
        "end_to_end": e2e.get("expected", 0) >= 17 and e2e.get("unexpected", 1) == 0,
        "three_browser_cases": browser["distinct_cases"] == 72 and browser["failed"] == 0,
        "ben_distal_palm_crossings": read("reports/verification/ben-hand-intersections.json").get(
            "distal_segment_palm_crossings"
        )
        == 0,
        "handfit_no_body_penetration": read("reports/verification/handfit-body-check.json").get(
            "body_points_inside"
        )
        == 0,
        "native_system": native.get("passed", False) and len(native.get("cycles", [])) == 3,
        "native_profile_current": bool(native.get("cycles"))
        and all(
            row["status"]["sign_profile"]["version"] == bundle["runtime_profile"]
            for row in native.get("cycles", [])
        ),
        "all_five_person_folds": len(cv.get("folds", [])) == 5,
        "three_refit_selection_complete": bool(refits)
        and sum(
            (ROOT / f"reports/camera_final/{family}_{seed}.json").is_file()
            for family in ("gru", "lstm")
            for seed in (42, 2026, 2209)
        )
        == 3,
        "runtime_prediction_parity": parity.get("cached_predictions_match", False)
        and parity.get("model_profile") == bundle["runtime_profile"],
        "test_bundle_matches": measured.get("lock", {}).get("bundle_sha256")
        == file_hash(directory / "bundle.json"),
        "numeric_stress": len(stress.get("variants", {})) == 9
        and stress.get("bundle_sha256") == file_hash(directory / "bundle.json"),
        "all_fifty_avatar_views": avatar.get("words") == 50 and avatar.get("errors") == [],
        "all_fifty_hand_views": hands.get("words") == 50 and hands.get("errors") == [],
        "all_fifty_synthetic_speech_proposals": speech.get("completed_requests") == 50
        and speech.get("matched") == 50
        and speech.get("all_proposals_need_confirmation") is True,
        "frozen_research_intact": integrity["passed"],
        "active_runtime_ready": status.get("sign") == "ready"
        and status.get("speech") == "ready"
        and status.get("transcription") == "ready"
        and status.get("sign_profile", {}).get("version") == bundle["runtime_profile"],
    }
    now = datetime.now(timezone(timedelta(hours=3), "Europe/Istanbul"))
    summary = {
        "created_at_local": now.isoformat(),
        "timezone": "Europe/Istanbul",
        "camera_free_software_checks_complete": all(gates.values()),
        "gates": gates,
        "unit_integration_tests": int(count.group(1)) if count else 0,
        "end_to_end": e2e,
        "three_engine_evidence": browser,
        "model_profile": bundle["runtime_profile"],
        "model_members": members,
        "attention": bundle.get("attention", False),
        "test_metrics": measured.get("metrics", {}),
        "cross_validation": cv.get("out_of_fold_metrics", {}),
        "refit_selection_promoted": refits.get("ready", False),
        "physical_user_camera_opened": False,
        "physical_microphone_opened": False,
        "audio_played": False,
        "user_media_saved": False,
        "linguistic_validation": False,
        "independent_live_camera_accuracy_measured": False,
        "new_external_motion_assets_used": False,
        "avatar_source_dimensions": 2,
        "avatar_depth": "anatomical estimate; Ben uses a stable source hand key pose along the recorded arm path, Sen forward direction authored from MEB description",
        "test_is_reused_benchmark": True,
        "isolated_attention_effect_measured": False,
        "synthetic_speech_proposals_matched": speech.get("matched"),
        "speech_proposals_require_user_confirmation": True,
        "human_speech_accuracy_measured": False,
        "implementation_sha256": {
            name: file_hash(ROOT / name)
            for name in (
                "frontend/src/avatarMotion.ts",
                "frontend/src/avatarSpatial.ts",
                "frontend/src/Avatar.tsx",
                "frontend/src/AvatarPage.tsx",
                "frontend/src/handOverlay.ts",
                "frontend/src/startGesture.ts",
                "frontend/src/useCamera.ts",
                "frontend/src/text.ts",
                "frontend/src/avatarHand.ts",
                "frontend/src/useMicrophone.ts",
                "src/isaret_koprusu/infrastructure/speech/vosk_local.py",
                "src/isaret_koprusu/infrastructure/recognition/bundle.py",
                "src/isaret_koprusu/web_bootstrap.py",
            )
        },
    }
    write_json(OUT / "summary.json", summary)
    alignment = read("reports/alignment/status.json")
    alignment.update(
        {
            "deployed_runtime": bundle["runtime_profile"],
            "deployed_attention": bundle.get("attention", False),
            "validation_comparison": {
                "selected_final": refits.get("selected", {}).get("metrics", {})
            },
            "reused_source_test": measured.get("metrics", {}),
            "attention_cv": {
                "outer_folds_completed": len(cv.get("folds", [])),
                "outer_folds_total": 5,
                "all_hyperparameter_choices_from_inner_only": True,
                "official_test_used": False,
                "joint_configuration_search": True,
                "isolated_attention_ablation": False,
            },
            "checks": {
                "unit_integration_tests": summary["unit_integration_tests"],
                "e2e_tests": e2e.get("expected", 0),
                "browser_cases_verified": browser["passed"],
                "all_release_gates_passed": all(gates.values()),
            },
            "avatar_audit": {
                "rendered_words": avatar.get("words"),
                "views": ["front", "auto", "side", "hands"],
                "render_errors": avatar.get("errors"),
                "body_clearance_64_steps_per_word": True,
                "true_3d_depth_available": False,
                "linguistically_validated": False,
            },
            "unresolved": [
                "No independent live-camera cohort measured.",
                "Human microphone accuracy not measured.",
                "Some word classes still reject valid source examples.",
                "2D source points and authored spatial cues do not establish complete linguistic correctness.",
                "MEB and AUTSL displays are separate sources, not automatically validated regional variants.",
            ],
        }
    )
    write_json(ROOT / "reports/alignment/status.json", alignment)

    def escape(value):
        return html.escape(str(value))

    def percent(value):
        return "—" if value is None else f"{value * 100:.1f}%".replace(".", ",")

    metrics = measured.get("metrics", {})
    known = measured.get("known_samples", 0)
    rows = measured.get("classes", [])
    top1 = sum(row["samples"] * row["top1"] for row in rows) / known if known else None
    table = "".join(
        f"<tr><th>{escape(row['word'])}</th><td>{row['samples']}</td><td>{percent(row['top1'])}</td><td>{percent(row['correct_accept'])}</td><td>{percent(row['wrong_accept'])}</td><td>{percent(row['rejected'])}</td></tr>"
        for row in sorted(rows, key=lambda row: row["correct_accept"])
    )
    gate_rows = "".join(
        f"<tr><th>{escape(key)}</th><td>{'Geçti' if value else 'Bekliyor / başarısız'}</td></tr>"
        for key, value in gates.items()
    )
    badge = (
        "Kamerasız teknik kontroller tamamlandı"
        if all(gates.values())
        else "Kontroller devam ediyor"
    )
    body = f"""<!doctype html><html lang="tr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src 'self'; base-uri 'none'"><title>İşaret Köprüsü — Teknik Kontrol</title>
<style>body{{margin:0;background:#f5f5fa;color:#233047;font:16px/1.6 'Segoe UI',sans-serif}}main{{max-width:1100px;margin:auto;padding:36px 24px}}h1,h2{{line-height:1.25}}h1{{font-size:34px}}h2{{font-size:23px;margin-top:34px}}.badge{{background:#e8e2f8;color:#493480;padding:8px 14px;border-radius:20px;display:inline-block}}.muted{{color:#586276}}.cards{{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}}.card,section{{background:white;border:1px solid #dddfe9;border-radius:14px;padding:20px}}.card strong{{display:block;font-size:30px;color:#5b429a}}.scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{padding:10px;text-align:left;border-bottom:1px solid #e8e8ef}}th{{font-weight:600}}a{{color:#513497}}code{{overflow-wrap:anywhere}}@media(max-width:700px){{.cards{{grid-template-columns:1fr}}main{{padding:22px 14px}}h1{{font-size:27px}}}}</style><main>
<span class="badge">{badge}</span><h1>İşaret Köprüsü · Teknik kontrol raporu</h1><p class="muted">{escape(now.strftime("%d.%m.%Y %H:%M"))} · Europe/Istanbul · Yerel dosya, dış hizmet veya yayın yok.</p>
<p>Çalışan model: <code>{escape(bundle["runtime_profile"])}</code> · {len(members)} ağırlık dosyası. Eğitim, doğrulama ve test kişileri birbirinden ayrıdır. Aşağıdaki veri seti testi önceki sürümlerde de kullanılmıştır; yeni bir dış katılımcı deneyi değildir.</p>
<div class="cards"><div class="card"><strong>{percent(top1)}</strong>En yüksek skorlu kelimenin doğruluğu</div><div class="card"><strong>{percent(metrics.get("accuracy"))}</strong>Retler dahil doğru kabul edilen kapsam içi örnek</div><div class="card"><strong>{percent(metrics.get("outside_acceptance"))}</strong>Verideki kapsam dışı kelimelere yanlış kabul</div></div>
<p>Kapsama: {percent(metrics.get("coverage"))}; kabul edilenlerde doğruluk: {percent(metrics.get("accepted_accuracy"))}. Kapsam içi kayıt: {known}; kapsam dışı kayıt: {measured.get("outside_samples", 0)}. Kayıt sayısı kişi sayısı değildir.</p>
<h2>Yazılım kontrolleri</h2><section><p>{summary["unit_integration_tests"]} birim/entegrasyon testi; {e2e.get("expected", 0)} uçtan uca test; üç tarayıcıda {browser["passed"]}/{browser["distinct_cases"]} ayrı senaryo doğrulandı. İlk tam taramada sürgü yuvarlaması nedeniyle üç test kurulumu başarısız oldu; tekrarları geçti. Gövde içinde kalan eller için ek görsel düzeltme ve test yapıldı. Ek taramadaki bağlantı sıfırlanması ve hedefli tekrarlar JSON geçmişinde saklanır; tek seferde tamamen temiz tarama iddiası yoktur. İlk sonuçlar <a href="browser_full_initial.json">ilk kayıt</a> ve <a href="browser_targeted_retry.json">tekrar kaydı</a> dosyalarında korunur.</p><div class="scroll"><table><thead><tr><th>Kontrol</th><th>Sonuç</th></tr></thead><tbody>{gate_rows}</tbody></table></div></section>
<h2>Model ve deney sınırları</h2><section><p>Beş dış kişi grubunda ayrı iç doğrulama ile konfigürasyon seçildi. Kat dışı tahminlerin birleşiminde retler dahil doğru kabul {percent(cv.get("out_of_fold_metrics", {}).get("accuracy"))}, kapsam dışı yanlış kabul {percent(cv.get("out_of_fold_metrics", {}).get("outside_acceptance"))} oldu; bu kat modelleri son yeniden eğitilmiş üyeyle aynı model değildir. Öğrenme hızı, dropout ve attention birlikte tarandığından fark yalnız attention'a bağlanamaz. Son konfigürasyon üç tohumla yeniden eğitildi; tek üyeler ve olasılık ortalaması yalnız doğrulamada karşılaştırıldı. Başarısız iyileştirme koşulları olan aday çalışan sürümü değiştirmez. Donmuş ilk araştırmanın altı modeli, verisi ve üç temel kod dosyası <a href="frozen_integrity.json">SHA256 denetimiyle</a> korunur.</p><p>Sayısal gürültü, küçük kamera eğimi, tam hareketi koruyan zaman değişimi, düşük örnekleme ve kısa el kaybı kontrolleri <a href="robustness.json">stres raporundadır</a>. Bunlar doğrulama verisinden türetilmiştir; yeni insan performansı veya acemi kullanıcı başarısı ölçümü değildir.</p></section>
<h2>50 kelimenin ayrı sonuçları</h2><section><p>En düşük doğru kabul oranından başlanmıştır. Zayıf kelimeler ortalama değerle gizlenmez. Her satır aynı kilitli veri seti testinden gelir.</p><div class="scroll"><table><thead><tr><th>Kelime</th><th>Kayıt</th><th>En yüksek skor doğru</th><th>Doğru kabul</th><th>Yanlış kabul</th><th>Ret</th></tr></thead><tbody>{table}</tbody></table></div></section>
<h2>Yerel sesli giriş</h2><section><p>Tek yerel yapay sesle50 kelimenin50’si doğru ifade önerisine dönüştü. Bütün sesli öneriler kullanıcı kontrolü ve Hareketi göster adımı bekler; otomatik hareket başlatılmaz. Kapsam dışı konuşma bilinen kelimelere benzeyebilir. Bu sonuç insan konuşması doğruluğu veya bilinmeyen bütün sözcükleri reddetme başarısı değildir. <a href="speech_vocabulary.json">50 kelime bağlantı testi</a>; önceki açık sözlüklü denemedeki35/50 sonucu <a href="speech_vocabulary_before.json">korunmuştur</a>.</p></section><h2>Avatar ve kaynak gösterimi</h2><p>Son el çiziminde avuç, bilek ve parmak köklerinden oluşturulur. Parmak kalınlığı uyarlanır; avucu delen uç parçalar için sınırlı kök dönüşü uygulanır. Ben kaydının64 adımında çizgi–avuç kesişmeleri24’ten0’a indi. Bu, bütün parmaklar arasında tam fiziksel çarpışma çözümü veya dilsel doğruluk ölçümü değildir. <a href="../verification/ben-hand-intersections.json">Son kesişme kontrolü</a> · <a href="browser_handfit_final.json">Üç tarayıcıda altı yeni kontrol</a>. Önceki geniş açı taramalarına ek olarak son el çizimi50 yakın görünümde incelenmiştir.</p><section><p>50 kelime önden, önerilen açıdan ve yandan teknik olarak tarandı. Oynatma sonrasında belirgin kaynak pozu tutulur; hareket adımı seçilebilir. Kaynak AUTSL/OpenHands x/y noktalarıdır; 3B derinlik tahminidir. Ben için aynı kaynak kaydından bir el duruşu kol/bilek yolu boyunca sabit yönde taşınır; eski anlık avuç döndürme kuralı kaldırılmıştır. Bu, elin bütün zamansal değişiminin ölçülmüş3B yeniden üretimi değildir. Sen için MEB açıklamasına dayanan yön kontrolü vardır. Bu, uzman tarafından doğrulanmış hareket yakalama veya dilsel doğruluk belgesi değildir. MEB fotoğrafları ve modelin eğitim örneği öğrenme ekranında ayrı tutulur.</p><p><a href="../verification/avatar-depth-chromium/sen-side.png">Sen — yandan</a> · <a href="../verification/avatar-depth-chromium/ben-side.png">Ben — yandan</a> · <a href="../verification/avatar-depth-chromium/audit.json">50 kelimenin teknik taraması</a></p></section>
<h2>Gerçek bileşenlerle sistem deneyi</h2><section><p>Üç açılış/kapanış döngüsü; gerçek yerel model, MediaPipe, Türkçe ses ve Vosk ile yapıldı. Boş görüntü reddedildi; ses yalnız RAM'de üretildi ve yerel olarak çözüldü. Kamera/mikrofon açılmadı, hoparlörden ses çalınmadı. Yük kontrolünde başlangıç kaynak artışı gözlendi; sonraki sınırlı penceredeki istikrar uzun süreli sızıntı olmadığı anlamına gelmez. Son sürümün sınırlı süreli kaydı <a href="{native_path}">sistem deneyi</a> dosyasındadır.</p></section>
<p class="muted">Canlı kamera başarısı, kullanıcı kullanılabilirliği ve 50 avatarın dilsel doğruluğu bu yazılım testleriyle onaylanmış değildir. Bu üç doğrulama ayrı kalır. Veri ve kaynak atıfları proje belgelerinde korunur; bu rapor veri/varlık yeniden dağıtım izni vermez.</p></main></html>"""
    (OUT / "Isaret_Koprusu_Kontrol_Raporu.html").write_text(body, encoding="utf-8")
    print(
        json.dumps(
            {
                "camera_free_checks_complete": all(gates.values()),
                "pending": [key for key, value in gates.items() if not value],
                "report": str(OUT / "Isaret_Koprusu_Kontrol_Raporu.html"),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
