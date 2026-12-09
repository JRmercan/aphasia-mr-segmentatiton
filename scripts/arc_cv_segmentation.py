"""Retrain from the ATLAS baseline weights in each frozen ARC outer fold."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

import SimpleITK as sitk

from arc_align_all import write_json
from arc_atlas_baseline import CHECKPOINT, FOLD, run_inference, score, summarize
from arc_atlas_baseline_prep import ARC_T1, BASE as BASELINE
from arc_cv_split import CV_SPLITS, verify_split
from arc_finetune_dataset import ATLAS, CONFIGURATION, DATASET_NAME, NNUNET, PLANS_NAME, RAW_DATASET, freeze
from arc_finetune_train import set_environment, verify_preprocessed


TRAINER = "nnUNetTrainer_ARCcv12"
MODEL_ROOT = NNUNET / "results" / DATASET_NAME / f"{TRAINER}__{PLANS_NAME}__{CONFIGURATION}"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def train_fold(group, source, source_hash):
    import torch
    from nnunetv2.run.run_training import get_trainer_from_args

    index = group["fold"]
    location = MODEL_ROOT / f"fold_{index}"
    final, best, latest = [location / f"checkpoint_{suffix}.pth" for suffix in ("final", "best", "latest")]
    existing = [path for path in (best, latest) if path.is_file()]
    if final.is_file():
        checkpoint = torch.load(final, map_location="cpu", weights_only=False)
        if checkpoint["current_epoch"] != 12 or not best.is_file():
            raise ValueError(f"Fold {index} has inconsistent final checkpoints")
        return best
    torch.manual_seed(42 + index)
    trainer = get_trainer_from_args(
        DATASET_NAME, CONFIGURATION, index, trainer_name=TRAINER, plans_identifier=PLANS_NAME,
        continue_training=bool(existing), device=torch.device("cuda:0"),
    )
    if Path(trainer.output_folder) != location:
        raise ValueError("Unexpected ARC CV checkpoint path")
    freeze(location / "cv_settings.json", {
        "fold": index, "split_sha256": checksum(CV_SPLITS), "atlas_source_sha256": source_hash,
        "epochs": trainer.num_epochs, "iterations_per_epoch": trainer.num_iterations_per_epoch,
        "initial_lr": trainer.initial_lr, "selection": "best inner-validation EMA pseudo-Dice",
    })
    if existing:
        resume = max(existing, key=lambda path: path.stat().st_mtime_ns)
        trainer.load_checkpoint(str(resume))
    else:
        trainer.initialize()
        checkpoint = torch.load(source, map_location="cpu", weights_only=False)
        trainer.network.load_state_dict(checkpoint["network_weights"], strict=True)
        del checkpoint
    trainer.run_training()
    del trainer
    torch.cuda.empty_cache()
    if not final.is_file() or not best.is_file():
        raise ValueError(f"Missing training output for ARC CV fold {index}")
    return best


def evaluate_fold(group, checkpoint, cases):
    import torch

    fold = group["fold"]
    folder = MODEL_ROOT / f"fold_{fold}" / "outer_validation"
    folder.mkdir(exist_ok=True)
    snapshot = torch.load(checkpoint, map_location="cpu", weights_only=False)
    selection = {"file": checkpoint.name, "sha256": checksum(checkpoint), "epoch": snapshot["current_epoch"]}
    del snapshot
    freeze(folder / "selection.json", selection)
    rows = [cases[subject] for subject in group["outer"]]
    images = RAW_DATASET / "imagesTr"
    predicted, native = folder / "predictions_mni", folder / "predictions_native"
    native.mkdir(exist_ok=True)
    run_inference(rows, MODEL_ROOT, checkpoint.name, images, predicted, fold=fold)
    scored = [score(row, images, predicted, RAW_DATASET / "arc_registrations", native) for row in rows]
    statistics = summarize(scored)
    for key in ("f1", "voxel_accuracy", "cohen_kappa"):
        values = [row[key] for row in scored]
        statistics[key] = {"n": len(values), "mean": mean(values)}
    write_json(folder / "metrics.json", {"fold": fold, "checkpoint": selection, "summary": statistics, "cases": scored})
    print(f"ARC segmentation fold {fold} complete: Dice {statistics['dice']['mean']:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, choices=range(5))
    args = parser.parse_args()
    set_environment()
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("ARC CV requires the local CUDA device")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = True
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(3)
    verify_preprocessed()
    splits = verify_split(load(CV_SPLITS))
    cases = {item["subject"]: item for item in load(ARC_T1 / "alignment_qc.json")["cases"]}
    checkpoint = ATLAS / f"fold_{FOLD}" / CHECKPOINT
    digest = checksum(checkpoint)
    if digest != load(BASELINE / "baseline_settings.json")["checkpoint_sha256"]:
        raise ValueError("The ATLAS baseline checkpoint checksum does not match")
    print(f"ARC 5-fold segmentation on {torch.cuda.get_device_name(0)}", flush=True)
    for group in splits["folds"]:
        fold = group["fold"]
        if args.fold is not None and args.fold != fold:
            continue
        report = MODEL_ROOT / f"fold_{fold}" / "outer_validation" / "metrics.json"
        if report.is_file():
            if {row["subject"] for row in load(report)["cases"]} != set(group["outer"]):
                raise ValueError(f"Saved ARC fold {fold} does not match the frozen split")
            continue
        selected = train_fold(group, checkpoint, digest)
        evaluate_fold(group, selected, cases)


if __name__ == "__main__":
    main()
