"""Verify all patient partitions and collect report-ready metrics with uncertainty."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy.stats import pearsonr

from arc_atlas_baseline_prep import ARC_T1, BASE as BASELINE
from arc_cv_segmentation import MODEL_ROOT
from arc_cv_split import CV_SPLITS, verify_split
from arc_cv_wab import CV_ROOT as WAB_CV
from arc_finetune_evaluate import EVALUATION
from arc_wab_train import RESULTS as WAB
from evaluate_atlas_hd95 import OUT as ATLAS_METRICS, RESULTS as ATLAS_MODELS


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "delivery_metrics.json"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def bootstrap(values):
    data = np.asarray([value for value in values if value is not None], dtype=np.float64)
    samples = np.random.default_rng(42).choice(data, size=(5000, len(data)), replace=True)
    return np.percentile(samples.mean(axis=1), [2.5, 97.5]).tolist()


def binary_metrics(counts):
    tp, fp, fn, tn = [int(counts[key]) for key in ("TP", "FP", "FN", "TN")]
    n = tp + fp + fn + tn
    obs = (tp + tn) / n
    truth, prediction = (tp + fn) / n, (tp + fp) / n
    expected = truth * prediction + (1 - truth) * (1 - prediction)
    return {"voxel_accuracy": obs, "cohen_kappa": (obs - expected) / (1 - expected), "f1": 2 * tp / (2 * tp + fp + fn)}


def reduce_folds(folds, keys):
    return {
        key: {"mean": mean(x["mean"][key] for x in folds), "sd": stdev(x["mean"][key] for x in folds)}
        for key in keys
    }


def atlas_metrics():
    report = load(ATLAS_METRICS)
    folds = []
    cases = []
    keys = ("dice", "iou", "hd95_mm", "voxel_accuracy", "cohen_kappa", "f1")
    for row in report["folds"]:
        f = row["fold"]
        validation = load(ATLAS_MODELS / f"fold_{f}" / "validation" / "summary.json")
        counts = {Path(i["reference_file"]).name.removesuffix(".nii.gz"): i["metrics"]["1"] for i in validation["metric_per_case"]}
        combined = [{**original, **binary_metrics(counts[original["case"]])} for original in row["cases"]]
        assert len(combined) == 131
        folds.append({"fold": f, "n": len(combined), "mean": {key: mean(i[key] for i in combined) for key in keys}})
        cases.extend(combined)
    assert len(folds) == 5 and len({case["case"] for case in cases}) == len(cases) == 655
    return {"folds": folds, "aggregate": reduce_folds(folds, keys),
            "ci95_oof": {key: bootstrap(i[key] for i in cases) for key in keys}}


def arc_cv(require):
    split = verify_split(load(CV_SPLITS))
    result = {"segmentation": [], "regression": []}
    patients = {key: [] for key in result}
    keys = {"segmentation": ("dice", "iou", "hd95_mm", "voxel_accuracy", "cohen_kappa", "f1"),
            "regression": ("mae", "pearson_r", "rmse")}
    for group in split["folds"]:
        index = group["fold"]
        sources = {
            "segmentation": MODEL_ROOT / f"fold_{index}" / "outer_validation" / "metrics.json",
            "regression": WAB_CV / f"fold_{index}" / "outer_metrics.json",
        }
        for method, path in sources.items():
            if not path.is_file():
                if require:
                    raise FileNotFoundError(path)
                continue
            row = load(path)
            people = row["cases"]
            assert len(people) == len(group["outer"]) and {item["subject"] for item in people} == set(group["outer"])
            averages = row["summary"]
            if method == "segmentation":
                averages = {key: averages[key]["mean"] for key in keys[method]}
            result[method].append({"fold": index, "n": len(people), "mean": averages})
            patients[method].extend(people)
    final = {}
    for task, folds in result.items():
        if len(folds) != 5:
            final[task] = {"folds": folds, "aggregate": None, "ci95_oof": None}
            continue
        rows = patients[task]
        assert len({item["subject"] for item in rows}) == len(rows) == 172
        if task == "segmentation":
            confidence = {key: bootstrap(item[key] for item in rows) for key in keys[task]}
        else:
            true, pred = (np.array([item[field] for item in rows]) for field in ("wab_aq_real", "wab_aq_predicted"))
            rng = np.random.default_rng(42)
            sample = rng.integers(0, len(rows), size=(5000, len(rows)))
            correlation = pearsonr(true[sample], pred[sample], axis=1).statistic
            confidence = {
                "mae": bootstrap(np.abs(pred - true)),
                "rmse": np.percentile(np.sqrt(np.mean((pred[sample] - true[sample]) ** 2, axis=1)), [2.5, 97.5]).tolist(),
                "pearson_r": np.percentile(correlation, [2.5, 97.5]).tolist(),
            }
        final[task] = {"folds": folds, "aggregate": reduce_folds(folds, keys[task]), "ci95_oof": confidence}
    return final


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--draft", action="store_true")
    args = parser.parse_args()
    paired = load(EVALUATION / "paired_comparison.json")
    paired.pop("cases")
    wab = load(WAB / "test_report.json")
    wab.pop("cases")
    quality = load(ARC_T1 / "alignment_qc.json")
    q = quality["cases"]
    panel = load(WAB / "gradcam_v1" / "gradcam_manifest.json")
    assert len(q) == 203 and len(panel["cases"]) == 10
    data = {
        "atlas_5fold": atlas_metrics(), "arc_5fold": arc_cv(require=not args.draft),
        "arc_holdout": paired, "wab_holdout": wab,
        "arc_qc": {"registered": len(q), "reviewed": sum(bool(row["flags"]) for row in q),
                   "max_absolute_volume_change_percent": max(abs(row["volume_change_percent"]) for row in q)},
        "gradcam": {"patients": len(panel["cases"]),
                    "planes": sum(len(row["slice_indices_xyz_by_plane"]) for row in panel["cases"])},
        "benchmark": load(HERE / "matlab_python_benchmark" / "full_benchmark" / "comparison.json"),
    }
    OUTPUT.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Verified summary: {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
