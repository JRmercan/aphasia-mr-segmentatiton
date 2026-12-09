"""Record ARC alignment review and create a reproducible patient-level split."""

import csv
import json
import math

import numpy as np
from sklearn.model_selection import train_test_split

from arc_align_all import OUTPUT, RAW, write_json


SEED = 42
SMALL_LESION_ML = 5
GROUP_SIZES = {"train": 141, "validation": 31, "test": 31}
VISUAL_NOTES = {
    "sub-M2058": "The frontal mask follows the visible cavity in all three views; no gross shift.",
    "sub-M2105": "Brain contours and ventricular landmarks align more closely after the large displacement.",
    "sub-M2186": "The lateral lesion boundary is consistent between T1 and T2 in the sampled views.",
    "sub-M2198": "Lesion contours and the ventricular boundary show no gross shift in the sampled views.",
    "sub-M2216": "The mask follows the lateral injury on both modalities with no gross shift.",
    "sub-M2238": "The posterior lesion and adjacent ventricles show no gross shift in the sampled views.",
    "sub-M2269": "Outer brain contours and the midline align more closely after the large displacement.",
}


def freeze_json(path, value):
    if not path.exists():
        write_json(path, value)
    elif json.loads(path.read_text(encoding="utf-8")) != value:
        raise ValueError(f"Refusing to overwrite the existing version: {path}")


def record_review(cases):
    reviewed = {case["subject"]: case for case in cases if case["flags"]}
    if set(reviewed) != set(VISUAL_NOTES):
        raise ValueError("The recorded visual checks do not cover the current alignment flags")
    directory = OUTPUT / "review"
    decisions = []
    for subject, note in sorted(VISUAL_NOTES.items()):
        panel = f"{subject}_3_duzlem.jpg"
        if not (directory / panel).is_file():
            raise FileNotFoundError(directory / panel)
        decisions.append({
            "subject": subject, "session": reviewed[subject]["session"],
            "screening_flags": reviewed[subject]["flags"],
            "decision": "retain",
            "method": "Three-plane inspection of sampled T1/T2 sections and transferred contour",
            "note": note, "panel": panel,
        })
    freeze_json(directory / "visual_review_v1.json", decisions)


def stratification_labels(volume, aq):
    small = volume < SMALL_LESION_ML
    bounds = np.quantile(volume[~small], [1 / 3, 2 / 3])
    volume_bin = np.where(small, 0, np.digitize(volume, bounds) + 1)
    strata = np.zeros(len(volume), dtype=int)
    medians = []
    for level in (1, 2, 3):
        members = volume_bin == level
        median = float(np.median(aq[members]))
        medians.append(median)
        strata[members] = 2 * level - 1 + (aq[members] >= median)
    return strata, bounds.tolist(), medians


def main():
    manifest = json.loads((OUTPUT / "alignment_qc.json").read_text(encoding="utf-8"))
    cases = sorted(manifest["cases"], key=lambda item: item["subject"])
    subjects = [case["subject"] for case in cases]
    if manifest["failures"] or len(subjects) != sum(GROUP_SIZES.values()) or len(set(subjects)) != len(subjects):
        raise ValueError("The split requires exactly 203 unique, successfully aligned participants")
    record_review(cases)

    with (RAW / "participants.tsv").open(encoding="utf-8-sig", newline="") as stream:
        scores = {row["participant_id"]: row["wab_aq"] for row in csv.DictReader(stream, delimiter="\t")}
    aq = np.array([float(scores[subject]) for subject in subjects])
    if not all(math.isfinite(value) and 0 <= value <= 100 for value in aq):
        raise ValueError("A selected participant has missing or invalid WAB AQ")
    volume = np.array([case["aligned_volume_ml"] for case in cases])
    labels, bounds, medians = stratification_labels(volume, aq)
    train, held = train_test_split(np.arange(len(cases)), train_size=GROUP_SIZES["train"],
                                  random_state=SEED, stratify=labels)
    validation, test = train_test_split(held, test_size=GROUP_SIZES["test"],
                                        random_state=SEED, stratify=labels[held])
    groups = {}
    statistics = {}
    for name, indices in (("train", train), ("validation", validation), ("test", test)):
        groups[name] = sorted(subjects[index] for index in indices)
        statistics[name] = {
            "participants": len(indices),
            "masks_under_5_ml": int(np.count_nonzero(volume[indices] < SMALL_LESION_ML)),
            "median_lesion_ml": float(np.median(volume[indices])),
            "median_wab_aq": float(np.median(aq[indices])),
        }
    identifiers = [subject for group in groups.values() for subject in group]
    if sorted(identifiers) != subjects or any(len(groups[key]) != size for key, size in GROUP_SIZES.items()):
        raise ValueError("The split does not cover all patients exactly once at the planned group sizes")

    result = {
        "dataset": "OpenNeuro ds004884 1.0.2",
        "unit": "participant",
        "random_seed": SEED,
        "stratification": {
            "small_lesion_threshold_ml": SMALL_LESION_ML,
            "remaining_volume_tertile_boundaries_ml": bounds,
            "within_tertile_median_wab_aq": medians,
        },
        "statistics": statistics,
        **groups,
    }
    file = OUTPUT / "split_v1.json"
    freeze_json(file, result)
    print(json.dumps(statistics, indent=2))
    print(file)


if __name__ == "__main__":
    main()
