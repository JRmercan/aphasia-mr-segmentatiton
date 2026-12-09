"""Freeze shared outer folds and separate checkpoint-selection subsets."""

import hashlib
import json

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split

from arc_finetune_dataset import PREPROCESSED, SPLIT_PATH, freeze, load_split
from arc_make_split import stratification_labels
from arc_prepare_wab import OUTPUT as DATA


CV_SPLITS = PREPROCESSED / "arc_cv_splits_v1.json"
SEED = 42


def verify_split(value):
    _, groups = load_split()
    development = groups["train"] | groups["validation"]
    history = []
    if len(value["folds"]) != 5 or value["held_out_test_count"] != 31 or value["development_count"] != 172:
        raise ValueError("Invalid counts in ARC cross-validation split")
    for index, fold in enumerate(value["folds"]):
        fit, selection, outer = (set(fold[key]) for key in ("fit", "selection", "outer"))
        if fold["fold"] != index or ((fit & selection) or (fit & outer) or (selection & outer)):
            raise ValueError(f"Overlapping IDs in fold {index}")
        if fit | selection | outer != development or (fit | selection | outer) & groups["test"]:
            raise ValueError(f"Development participant inventory changed in fold {index}")
        history.extend(fold["outer"])
    if len(history) != len(development) or set(history) != development:
        raise ValueError("Each development case must appear in exactly one outer fold")
    return value


def main():
    _, groups = load_split()
    rows = []
    for name in ("train", "validation"):
        rows.extend(json.loads((DATA / name / "participants.json").read_text(encoding="utf-8")))
    rows.sort(key=lambda row: row["subject"])
    subjects = np.array([row["subject"] for row in rows])
    if len(subjects) != 172 or set(subjects) != groups["train"] | groups["validation"]:
        raise ValueError("WAB preparation and ARC development IDs differ")
    volume = np.array([row["lesion_volume_native_ml"] for row in rows])
    wab = np.array([row["wab_aq"] for row in rows])
    strata, _, _ = stratification_labels(volume, wab)
    folds = []
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (development, held) in enumerate(splitter.split(subjects, strata)):
        fit, select = train_test_split(
            development, test_size=20, random_state=SEED + fold, stratify=strata[development],
        )
        entry = {"fold": fold, "fit": sorted(subjects[fit].tolist()),
                 "selection": sorted(subjects[select].tolist()), "outer": sorted(subjects[held].tolist())}
        folds.append(entry)
        print(f"Fold {fold}: {len(fit)} fit, {len(select)} checkpoint selection, {len(held)} outer evaluation", flush=True)
    manifest = {"protocol": "Five shared outer folds; stratified by lesion volume and measured WAB-R AQ",
                "development_count": 172, "held_out_test_count": 31, "seed": SEED,
                "fixed_original_split_sha256": hashlib.sha256(SPLIT_PATH.read_bytes()).hexdigest(),
                "folds": folds}
    freeze(CV_SPLITS, verify_split(manifest))


if __name__ == "__main__":
    main()
