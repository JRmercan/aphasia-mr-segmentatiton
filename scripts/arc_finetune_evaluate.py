"""Choose a checkpoint using ARC validation only, and score it on the locked test split."""

import csv
import hashlib
import json
import statistics

import numpy as np
import SimpleITK as sitk

from arc_align_all import write_json
from arc_atlas_baseline import run_inference, score, summarize
from arc_atlas_baseline_prep import ARC_T1, BASE as BASELINE, load_test_cases
from arc_finetune_dataset import RAW_DATASET, freeze, load_split
from arc_finetune_train import FOLD_OUT, MODEL_OUT, set_environment


EVALUATION = FOLD_OUT / "native_T1_evaluation"


def checkpoint_record(name):
    import torch

    with (FOLD_OUT / name).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    checkpoint = torch.load(FOLD_OUT / name, map_location="cpu", weights_only=False)
    return {"checkpoint": name, "checkpoint_sha256": digest, "epochs_completed": checkpoint["current_epoch"]}


def evaluate(cases, model, output, images, registrations):
    path = output / "metrics.json"
    output.mkdir(parents=True, exist_ok=True)
    freeze(output / "checkpoint.json", model)
    if path.is_file():
        report = json.loads(path.read_text(encoding="utf-8"))
        if {row["subject"] for row in report["cases"]} != {case["subject"] for case in cases}:
            raise ValueError("Saved ARC evaluation cases differ from the locked split")
        return report
    mni, native = output / "predictions_mni", output / "predictions_native"
    native.mkdir(exist_ok=True)
    run_inference(cases, MODEL_OUT, model["checkpoint"], images, mni)
    rows = [score(case, images, mni, registrations, native) for case in cases]
    report = {"checkpoint": model, "summary": summarize(rows), "cases": rows}
    write_json(path, report)
    return report


def choose_checkpoint(validation):
    candidates = [checkpoint_record(name) for name in ("checkpoint_best.pth", "checkpoint_final.pth")]
    settings = json.loads((FOLD_OUT / "transfer_settings.json").read_text(encoding="utf-8"))
    if candidates[-1]["epochs_completed"] != settings["epochs"]:
        raise ValueError("ARC training must be complete before choosing and testing a checkpoint")
    summaries = []
    for model in candidates:
        output = EVALUATION / "validation" / model["checkpoint"].removesuffix(".pth")
        report = evaluate(validation, model, output, RAW_DATASET / "imagesTr", RAW_DATASET / "arc_registrations")
        summary = {**model, "summary": report["summary"]}
        summaries.append(summary)
        print(f'Validation {model["checkpoint"]}: Dice {summary["summary"]["dice"]["mean"]:.4f}', flush=True)
    index = max(range(len(summaries)), key=lambda i: summaries[i]["summary"]["dice"]["mean"])
    freeze(EVALUATION / "validation_selection.json", {"candidates": summaries, "selected": candidates[index]})
    return candidates[index]


def compare_to_baseline(report):
    before = json.loads((BASELINE / "metrics_native_T1.json").read_text(encoding="utf-8"))
    baseline = {row["subject"]: row for row in before["cases"]}
    if set(baseline) != {row["subject"] for row in report["cases"]}:
        raise ValueError("ARC before and after comparisons must use identical test participants")
    rows = []
    for after in report["cases"]:
        original = baseline[after["subject"]]
        if original["reference_voxels"] != after["reference_voxels"]:
            raise ValueError("Baseline and fine-tuning use different native T1 references")
        rows.append({
            "subject": after["subject"], "reference_volume_ml": after["reference_volume_ml"],
            "dice_atlas_only": original["dice"], "dice_after_arc": after["dice"],
            "dice_change": after["dice"] - original["dice"],
            "iou_atlas_only": original["iou"], "iou_after_arc": after["iou"],
            "hd95_atlas_only_mm": original["hd95_mm"], "hd95_after_arc_mm": after["hd95_mm"],
        })
    changes = np.array([row["dice_change"] for row in rows])
    bootstrap = np.random.default_rng(42).choice(changes, size=(10000, len(changes)), replace=True)
    results = {
        "test_n": len(rows), "before": before["summary"], "after": report["summary"],
        "paired_mean_dice_change": float(changes.mean()),
        "paired_mean_dice_change_95_percentile_bootstrap": np.percentile(bootstrap.mean(axis=1), [2.5, 97.5]).tolist(),
        "patients_with_higher_dice": int(np.count_nonzero(changes > 0)),
        "patients_with_lower_dice": int(np.count_nonzero(changes < 0)),
        "dice_at_least_0_8_before": sum(row["dice_atlas_only"] >= .8 for row in rows),
        "dice_at_least_0_8_after": sum(row["dice_after_arc"] >= .8 for row in rows),
        "checkpoint": report["checkpoint"],
    }
    small = [row for row in rows if row["reference_volume_ml"] < 5]
    if small:
        results["under_5_ml"] = {
            "n": len(small), "dice_before": statistics.mean(row["dice_atlas_only"] for row in small),
            "dice_after": statistics.mean(row["dice_after_arc"] for row in small),
        }
    write_json(EVALUATION / "paired_comparison.json", {**results, "cases": rows})
    with (EVALUATION / "paired_comparison.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(results, indent=2), flush=True)


def main():
    set_environment()
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(3)
    _, groups = load_split()
    manifest = json.loads((ARC_T1 / "alignment_qc.json").read_text(encoding="utf-8"))
    validation = sorted((case for case in manifest["cases"] if case["subject"] in groups["validation"]),
                        key=lambda case: case["subject"])
    if len(validation) != 31 or len({case["subject"] for case in validation}) != 31:
        raise ValueError("Expected 31 unique validation participants")
    selected = choose_checkpoint(validation)
    print(f'Locked test checkpoint: {selected["checkpoint"]}', flush=True)
    report = evaluate(load_test_cases(), selected, EVALUATION / "test", BASELINE / "images", BASELINE / "registrations")
    compare_to_baseline(report)


if __name__ == "__main__":
    main()
