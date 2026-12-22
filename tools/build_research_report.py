"""Readable report/CSV exports from frozen outputs; never trains or selects models."""

import csv
import hashlib
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    report = root / "reports/research"

    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))

    evaluation = read(report / "evaluation.json")
    selection = read(report / "selection_before_test.json")
    scope = read(root / "data/research/scope.json")
    controls = read(report / "technical_controls.json")
    classes = scope["classes"]
    selected = next(r for r in evaluation["results"] if r["id"] == evaluation["selected_model"])
    assert (
        evaluation["selection_sha256"]
        == hashlib.sha256((report / "selection_before_test.json").read_bytes()).hexdigest()
    )
    exports = report / "tables"
    exports.mkdir(exist_ok=True)

    def table(name, header, rows):
        with (exports / name).open("w", newline="", encoding="utf-8-sig") as output:
            writer = csv.writer(output)
            writer.writerow(header)
            writer.writerows(rows)

    people, per_class = [], []
    for run in evaluation["results"]:
        for name, policy in run["policies"].items():
            metrics = policy["metrics"]
            table(
                f"{run['id']}_{name}_confusion.csv",
                ["actual/predicted"] + [c["word"] for c in classes] + ["Reddedildi"],
                [
                    [c["word"]] + row
                    for c, row in zip(classes, metrics["confusion_matrix_with_reject"])
                ],
            )
            for c, f1 in zip(classes, metrics["class_f1"]):
                per_class.append([run["id"], name, c["word"], f1])
            for person, value in policy["by_person"].items():
                people.append(
                    [run["id"], name, person]
                    + [
                        value[k]
                        for k in (
                            "known_samples",
                            "outside_samples",
                            "coverage",
                            "accepted_accuracy",
                            "outside_acceptance",
                            "macro_f1",
                        )
                    ]
                )
    table("class_f1.csv", ["model", "policy", "word", "macro_component_f1"], per_class)
    table(
        "person_metrics.csv",
        [
            "model",
            "policy",
            "source_person",
            "known",
            "outside",
            "coverage",
            "accepted_accuracy",
            "outside_acceptance",
            "macro_f1",
        ],
        people,
    )

    lines = [
        "# İşaret Köprüsü — Yerel deney ve teknik sonuçlar",
        "",
        f"Değerlendirme zamanı: {evaluation['evaluated_at']}. Seçim kilidi: {selection['frozen_at']}.",
        "",
        "Bu belge uygulanmış deneyin çıktısıdır; gönderilmiş araştırma önerisini değiştirmez. Model ve karar eşikleri doğrulama verisiyle kilitlendikten sonra test değerlendirilmiştir. Test sonucuna göre yeniden seçim yapılmamıştır.",
        "",
        "## Veri ve yöntem",
        "",
        "OpenHands tarafından yayımlanan AUTSL nokta arşivi kullanılmıştır. Ham videolar indirilmemiştir. Kaynak resmî kişi ayrımları 31 eğitim, 6 doğrulama ve 6 test kişisidir. Seçili 50 kelimede 6.232 eğitim, 984 doğrulama ve 832 test örneği vardır. Doğrulamanın 5 sabit örneği teknik kontroller için ayrılmış, model/karar seçimine alınmamıştır. Diğer 176 sınıfın 3.434 doğrulama ve 2.910 test örneği sınıf dışı değerlendirmeye katılmıştır.",
        "",
        "75 nokta (33 gövde + 21 sol el + 21 sağ el), x/y ve görünürlük/algılanma maskesi, omuz merkezi/genişliği ile normalizasyon, eşit aralıklı 32 adım, toplam 32×225 giriş kullanılmıştır. Eksik noktalar normalizasyondan sonra sıfırlanır. Kaynak ve kamera aynı dönüşümü kullanır. El maskesi dilsel doğruluk göstergesi değildir.",
        "",
        "İki mimaride adım başına Dense64 ReLU, GRU64 veya LSTM64, Dropout0,20, Dense32 ReLU ve Dense50 softmax bulunur. Adam0,001, batch32, en çok80 dönem, doğrulama kaybında12 dönem sabır ve en iyi ağırlığa dönüş kullanılmıştır. Tohumlar42/2026/2209; her mimari sıfırdan üç kez eğitilmiştir. Python/TensorFlow sürümleri ve kod/veri SHA256 değerleri protocol.json içindedir.",
        "",
        f"Doğrulama ortalama macro-F1: GRU={selection['family_means']['GRU']['macro_f1']:.4f}, LSTM={selection['family_means']['LSTM']['macro_f1']:.4f}. Seçilen model: **{selected['id']}**. Testte başka bir model daha iyi görünse de seçim değiştirilmemiştir.",
        "",
        "## Altı eğitim ve kilitli kapsam içi test",
        "",
        "|Model|Tohum|Dönem|Parametre|Eğitim (sn)|Doğruluk|Macro-F1|Model ortanca / p95 (ms)|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in evaluation["results"]:
        lines.append(
            f"|{r['kind']}|{r['seed']}|{r['epochs']}|{r['parameters']}|{r['training_seconds']:.1f}|{r['closed_set']['accuracy']:.4f}|{r['closed_set']['macro_f1']:.4f}|{r['model_latency']['median_ms']:.2f} / {r['model_latency']['p95_ms']:.2f}|"
        )
    lines += [
        "",
        "Gecikmeler CPU üzerinde 10 ısınma + 100 çıkarım ile ölçülen yalnız model süreleridir; kamera, MediaPipe, HTTP veya ses süresi dahil değildir.",
        "",
        "## Seçilen modelde karar politikaları",
        "",
        "A: ortak geçerlilikten sonra en büyük skor. B: skor eşiği. C: skor, ilk iki sınıf farkı ve el görülen adım sınırı. Eşikler doğrulamada kapsam içi kapsama≥0,80 ve kabul doğruluğu≥A koşullarında en düşük sınıf dışı kabule göre seçilmiştir; eşitlikte macro-F1, ardından kapsama esas alınmıştır.",
        "",
        "|Politika|Skor|Fark|El adımı|Bilinen kabul / toplam|Kabul doğruluğu|Sınıf dışı kabul / toplam|Macro-F1*|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, p in selected["policies"].items():
        m, rule = p["metrics"], p["policy"]
        lines.append(
            f"|{name}|{rule['score']:.2f}|{rule['margin']:.2f}|{rule['min_hand_frames']}|{m['known_accepted']}/{m['known_samples']} ({m['coverage']:.2%})|{m['accepted_accuracy']:.2%}|{m['outside_accepted']}/{m['outside_samples']} ({m['outside_acceptance']:.2%})|{m['macro_f1']:.4f}|"
        )
    lines += [
        "",
        "*Bu macro-F1, bilinen sınıflardaki retleri yanlış negatif ve sınıf dışından kabul edilenleri ilgili sınıfa yanlış pozitif olarak sayar. İlk tablodaki yalnız kapsam içi kapalı küme macro-F1 ile aynı paydada değildir.",
        "",
        "**Önemli sınır:** C politikası sınıf dışı kabulleri azaltmış ancak testte 2.910 sınıf dışı örneğin 2.063'ünü (%70,89) hâlâ kabul etmiştir. Bu sonuç güçlü bir bilinmeyen işaret ayırıcısı olduğunu göstermez. Sistem açık kullanıcı onayı ister; model skoru kalibre başarı olasılığı değildir.",
        "",
        "## Kişi ve tekrar değerlendirmesi",
        "",
        "Tüm 6 model × 3 politika için kişi ölçümleri tables/person_metrics.csv, kelime F1 değerleri tables/class_f1.csv ve 50×51 ret sütunlu karışıklık matrisleri tables/*_confusion.csv içindedir. Gerçek kayıt bazında tahminler *_predictions.csv, olasılıklar *_test_scores.npy içindedir. Aynı tohumdaki GRU−LSTM farkları evaluation.json/paired_descriptive_differences alanındadır. Üç tekrar bağımsız yeni kişi sayılmaz; anlamlılık veya genellenmiş üstünlük iddiası kurulmamıştır.",
        "",
        "## Teknik testlerin kapsamı",
        "",
        f"6 aile × 5 sabit durum × 4 tekrar = {controls['executions']} teknik kontrol geçti. Boş/sayısal/şekil hatalarında ortak ret; kare kaybı, el gizleme ve zamansal bozulmalarda sonlu ve tekrarlanabilir çıktı kontrol edilmiştir. Bozulma altında kararın değişmeme oranı {controls['decision_stability']:.2%} (payda {controls['stability_denominator']}); kararın sabit olması dilsel doğruluk kanıtı değildir.",
        "",
        "10 sabit kaynak/kamera adaptör kontrolü 1e−6 toleransında geçti. Bu kontrol yazılımsal koordinat eşliğini sınar; iki algılayıcının gerçek görüntüde eşit sonuç ürettiğini kanıtlamaz. API'nin 10 yaşam döngüsü donanımsız portlarla, tarayıcıdaki kamera akışı sentetik test kamerasıyla sınanır. Gerçek MediaPipe/yerel model/Türkçe TTS bütünleşme kanıtı ../runtime_smoke.json, tarayıcı sonuçları ../browser/results.json içindedir. Varsayılan testler fiziksel kamerayı açmaz veya ses çalmaz.",
        "",
        "## Kalan bilimsel sınırlar",
        "",
        "Yeni gönüllü veya canlı kamera doğruluğu, TİD dilsel uzman doğrulaması ve öğretim etkisi ölçülmemiştir. Eğitim kaynağı eski MediaPipe Holistic noktaları, çalışma zamanı güncel Tasks algılayıcıları olduğundan dağılım farkı bulunabilir. 176 diğer kaynak kelimesi, günlük hayattaki her bilinmeyen hareketi temsil etmez. Sürekli cümle çevirisi ve doğrulanmamış deneysel avatar araştırma değerlendirmesine dahil değildir.",
        "",
        "## Kaynak ve kullanım",
        "",
        "- [AUTSL sahibi / akademik kullanım koşulları](https://cvml.ankara.edu.tr/datasets/)",
        "- [OpenHands nokta arşivi, Zenodo6674324](https://zenodo.org/records/6674324)",
        "- [OpenHands, ACL2022](https://aclanthology.org/2022.acl-long.150/)",
        "- Sincan, O. M. ve Keles, H. Y. (2020). AUTSL: A Large Scale Multi-modal Turkish Sign Language Dataset and Baseline Methods. IEEE Access8,181340–181355. [Sahibinin verdiği kaynakça](https://cvml.ankara.edu.tr/datasets/)",
        "",
        "Arşiv koleksiyonu veya yazılım lisansı özgün AUTSL koşullarını genişletmez. Bu projede ticari olmayan yerel akademik araştırma kullanımı esas alınmıştır; veri yeniden yayımlanmaz. Kaynak URL, hash ve CRC kayıtları data/autsl/sources.json içindedir.",
    ]
    (report / "SONUCLAR.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Report and {len(list(exports.glob('*.csv')))} CSV tables ready")


if __name__ == "__main__":
    main()
