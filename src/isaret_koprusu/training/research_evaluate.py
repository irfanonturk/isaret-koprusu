"""One frozen test evaluation, descriptive paired results and 120 technical executions."""

import csv
import json
import time
from pathlib import Path

import numpy as np

from ..application.policies import DecisionPolicy, classification_metrics, decide
from ..application.pose import prepare_pose
from ..infrastructure.datasets.numeric_pose import read_numeric_pose
from .contract_checks import run_contract_checks
from .research_data import file_hash, write_json
from .research_train import batched_scores, initialize_tensorflow, latency


def perturb(points, confidence, family, variant):
    p, c = points.copy(), confidence.copy()
    if family == "empty":
        return p[:0], c[:0]
    if family == "numeric":
        if variant < 2:
            p[0, 0, 0] = (np.nan, np.inf)[variant]
        else:
            c[0, 33] = (1.1, -0.1, 0.5)[variant - 2]
    elif family == "dimension":
        return (
            (p[:, :74], c[:, :74]),
            (p.reshape(len(p), -1), c),
            (p, c[:-1]),
            (p, c[:, :74]),
            (p[:, :, :1], c),
        )[variant]
    elif family == "frame_loss":
        ix = np.rint(np.linspace(0, len(p) - 1, (1, 2, 4, 8, 16)[variant])).astype(int)
        return p[ix], c[ix]
    elif family == "hand_visibility":
        if variant < 4:
            count = max(1, round(len(p) * (variant + 1) / 4))
            p[:count, 33:] = 0
            c[:count, 33:] = 0
        else:
            p[:, 54:] = 0
            c[:, 54:] = 0
    elif family == "temporal":
        choices = (
            np.arange(len(p))[::-1],
            np.arange(max(1, len(p) // 2)),
            np.arange(len(p) // 2, len(p)),
            np.roll(np.arange(len(p)), len(p) // 4),
            np.rint(np.linspace(0, len(p) - 1, max(1, len(p) // 3))).astype(int),
        )
        return p[choices[variant]], c[choices[variant]]
    return p, c


def technical_checks(root, model, policy, manifest):
    from zipfile import ZipFile

    cases, stable, total = [], 0, 0
    reference = {r["sample"]: r for r in manifest["records"] if r["split"] == "validation"}
    fixtures = []
    with ZipFile(root / "data/autsl/AUTSL.zip") as archive:
        for sample in manifest["technical_validation_ids"]:
            record = reference[sample]
            fixtures.append(read_numeric_pose(archive.read(record["member"])))
    assert len(fixtures) == 5
    for family in ("empty", "numeric", "dimension", "frame_loss", "hand_visibility", "temporal"):
        for variant, (points, confidence) in enumerate(fixtures):
            baseline = prepare_pose(points, confidence)
            base_scores = batched_scores(model, baseline.features[None])
            baseline_label = int(decide(base_scores, [baseline.detected_frames], [True], policy)[0])
            outputs = []
            for repeat in range(4):
                bad_p, bad_c = perturb(points, confidence, family, variant)
                try:
                    prepared = prepare_pose(bad_p, bad_c)
                    values = batched_scores(model, prepared.features[None])
                    label = int(decide(values, [prepared.detected_frames], [True], policy)[0])
                    status = "finite_result"
                except ValueError:
                    label, status = -1, "common_input_rejection"
                expected_reject = family in ("empty", "numeric", "dimension")
                passed = (
                    status == "common_input_rejection"
                    if expected_reject
                    else status == "finite_result"
                )
                outputs.append((label, status))
                if not expected_reject:
                    total += 1
                    stable += label == baseline_label
                cases.append(
                    {
                        "family": family,
                        "variant": variant + 1,
                        "repeat": repeat + 1,
                        "fixture": manifest["technical_validation_ids"][variant],
                        "decision": label,
                        "baseline_decision": baseline_label,
                        "status": status,
                        "passed": passed,
                    }
                )
            if len(set(outputs)) != 1:
                raise ValueError("Teknik kontrol tekrarları tutarsız çıktı.")
    return {
        "executions": len(cases),
        "cases_per_family": 5,
        "repeats": 4,
        "families": 6,
        "passed": all(c["passed"] for c in cases),
        "decision_stability": stable / total if total else None,
        "stability_denominator": total,
        "not_independent_sign_samples": True,
        "cases": cases,
    }


def evaluate(root: Path):
    tf = initialize_tensorflow()
    report, cache, models = (
        root / "reports/research",
        root / "data/research",
        root / "models/research",
    )
    selection_path = report / "selection_before_test.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    selection_hash = file_hash(selection_path)
    if (report / "evaluation.json").exists():
        previous = json.loads((report / "evaluation.json").read_text(encoding="utf-8"))
        if previous["selection_sha256"] != selection_hash:
            raise ValueError("Değerlendirilmiş deneyin seçimi değiştirilemez.")
        print("FROZEN_EVALUATION_ALREADY_EXISTS", flush=True)
        return
    for name, key in (
        ("features.npz", "features_sha256"),
        ("manifest.json", "manifest_sha256"),
        ("scope.json", "scope_sha256"),
    ):
        if file_hash(cache / name) != selection["protocol"]["data_integrity"][key]:
            raise ValueError("Kilitli değerlendirme verileri değişmiş.")
    scope = json.loads((cache / "scope.json").read_text(encoding="utf-8"))
    manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
    with np.load(cache / "features.npz", allow_pickle=False) as data:
        x, y, valid, visible, people, samples = (
            data[f"{key}_test"] for key in ("X", "y", "valid", "detected", "signer", "id")
        )
    known = y >= 0
    results, selected_model = [], None
    for run in selection["runs"]:
        if file_hash(models / f"{run['id']}.keras") != run["model_sha256"]:
            raise ValueError("Kilitli model ağırlıkları değişmiş.")
        model = tf.keras.models.load_model(
            models / f"{run['id']}.keras", compile=False, safe_mode=True
        )
        values = batched_scores(model, x)
        np.save(report / f"{run['id']}_test_scores.npy", values, allow_pickle=False)
        policies = {}
        for name in ("A", "B", "C"):
            policy = DecisionPolicy(**selection["policies"][run["id"]][name]["policy"])
            predicted = decide(values, visible, valid, policy)
            policies[name] = {
                "policy": policy.to_dict(),
                "validation_constraint_met": selection["policies"][run["id"]][name]["feasible"],
                "metrics": classification_metrics(y, predicted),
                "by_person": {
                    person: classification_metrics(y[people == person], predicted[people == person])
                    for person in sorted(set(people))
                },
            }
        baseline = decide(values, visible, valid, DecisionPolicy("A"))
        info = {
            "id": run["id"],
            "kind": run["kind"],
            "seed": run["seed"],
            "epochs": run["epochs"],
            "parameters": run["parameters"],
            "training_seconds": run["seconds"],
            "closed_set": classification_metrics(y[known], baseline[known]),
            "policies": policies,
            "model_latency": latency(tf, model, x[valid][:1]),
        }
        with (report / f"{run['id']}_predictions.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.writer(stream)
            writer.writerow(
                ["source_sample", "source_person", "truth_index_or_outside", "A", "B", "C"]
            )
            decisions = [
                decide(
                    values,
                    visible,
                    valid,
                    DecisionPolicy(**selection["policies"][run["id"]][name]["policy"]),
                )
                for name in ("A", "B", "C")
            ]
            writer.writerows(zip(samples, people, y, *decisions))
        results.append(info)
        if run["id"] == selection["selected"]:
            selected_model = model
        print(
            f"TEST_EVALUATED {run['id']} accuracy={info['closed_set']['accuracy']:.4f} macro-F1={info['closed_set']['macro_f1']:.4f}",
            flush=True,
        )
    pairs = []
    for seed in (42, 2026, 2209):
        gru = next(v for v in results if v["id"] == f"gru_{seed}")
        lstm = next(v for v in results if v["id"] == f"lstm_{seed}")
        pairs.append(
            {
                "seed": seed,
                "accuracy_difference_gru_minus_lstm": gru["closed_set"]["accuracy"]
                - lstm["closed_set"]["accuracy"],
                "macro_f1_difference_gru_minus_lstm": gru["closed_set"]["macro_f1"]
                - lstm["closed_set"]["macro_f1"],
                "by_person": {
                    person: {
                        metric: gru["policies"]["A"]["by_person"][person][metric]
                        - lstm["policies"]["A"]["by_person"][person][metric]
                        for metric in ("accuracy", "macro_f1")
                    }
                    for person in sorted(set(people))
                },
            }
        )
    selected_policy = DecisionPolicy(**selection["policies"][selection["selected"]]["C"]["policy"])
    controls = technical_checks(root, selected_model, selected_policy, manifest)
    adapters = run_contract_checks()
    write_json(report / "technical_controls.json", controls)
    write_json(report / "adapter_contract.json", adapters)
    families = {
        kind: {
            metric: {
                "mean": float(
                    np.mean([v["closed_set"][metric] for v in results if v["kind"] == kind])
                ),
                "std": float(
                    np.std([v["closed_set"][metric] for v in results if v["kind"] == kind], ddof=1)
                ),
            }
            for metric in ("accuracy", "macro_f1")
        }
        for kind in ("GRU", "LSTM")
    }
    evaluation = {
        "selection_sha256": selection_hash,
        "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "test_read_after_selection_frozen": True,
        "statistics": manifest["statistics"],
        "results": results,
        "family_summary": families,
        "paired_descriptive_differences": pairs,
        "selected_model": selection["selected"],
        "selected_by": "validation only",
        "source_people": sorted(set(people)),
        "not_new_independent_people": True,
        "technical_controls_passed": controls["passed"],
        "adapter_contract_passed": adapters["passed"],
        "webcam_accuracy_measured": False,
    }
    write_json(report / "evaluation.json", evaluation)
    selected_result = next(v for v in results if v["id"] == selection["selected"])
    public_runs = [
        {
            "id": v["id"],
            "kind": v["kind"],
            "seed": v["seed"],
            "accuracy": v["closed_set"]["accuracy"],
            "macro_f1": v["closed_set"]["macro_f1"],
            "epochs": v["epochs"],
            "latency": v["model_latency"],
        }
        for v in results
    ]
    public = {
        "selected_model": selection["selected"],
        "selection_basis": "Model ve eşikler yalnız doğrulama verisiyle seçildi.",
        "classes": len(scope["classes"]),
        "source_people": {k: len(v) for k, v in manifest["official_signers"].items()},
        "data_counts": manifest["statistics"],
        "runs": public_runs,
        "family_summary": families,
        "policies": {
            name: {
                "policy": v["policy"],
                "validation_constraint_met": v["validation_constraint_met"],
                "accuracy": v["metrics"]["accuracy"],
                "macro_f1": v["metrics"]["macro_f1"],
                "coverage": v["metrics"]["coverage"],
                "accepted_accuracy": v["metrics"]["accepted_accuracy"],
                "outside_acceptance": v["metrics"]["outside_acceptance"],
                "known_samples": v["metrics"]["known_samples"],
                "known_accepted": v["metrics"]["known_accepted"],
                "outside_samples": v["metrics"]["outside_samples"],
                "outside_accepted": v["metrics"]["outside_accepted"],
            }
            for name, v in selected_result["policies"].items()
        },
        "technical_controls": {
            "passed": controls["passed"],
            "executions": controls["executions"],
            "adapter_checks": len(adapters["cases"]),
            "adapter_passed": adapters["passed"],
        },
        "limits": [
            "Bulgular kaynak veri setinin seçilmiş 50 kelimesiyle sınırlıdır.",
            "Canlı kamera doğruluğu ve öğretim etkisi ölçülmedi.",
            "Sınıf dışı test, kaynak veri setinin diğer 176 kelimesini kapsar; bütün rastgele hareketleri temsil etmez.",
            "Model skorları kalibre edilmiş doğruluk olasılıkları değildir.",
            "Karşılaştırmalar betimseldir; üç eğitim tekrarı yeni bağımsız kişi sayılmaz.",
        ],
        "sources": [
            "https://zenodo.org/records/6674324",
            "https://cvml.ankara.edu.tr/datasets/",
            "https://aclanthology.org/2022.acl-long.150/",
        ],
    }
    write_json(report / "public_summary.json", public)
    if not controls["passed"] or not adapters["passed"]:
        raise RuntimeError("Araştırma teknik kontrolleri başarısız; sonuç dosyalarını inceleyin.")
    print("FROZEN_EVALUATION_COMPLETE", flush=True)


if __name__ == "__main__":
    evaluate(Path(__file__).resolve().parents[3])
