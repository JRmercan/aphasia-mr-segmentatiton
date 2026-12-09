"""Train the locked ARC split from the exact ATLAS baseline weights."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from arc_atlas_baseline import CHECKPOINT, FOLD
from arc_atlas_baseline_prep import BASE as BASELINE
from arc_finetune_dataset import (
    ATLAS, CONFIGURATION, DATASET_NAME, NNUNET, PLANS_NAME, PREPROCESSED, SPLIT_PATH,
    freeze, load_split,
)


TRAINER_NAME = "nnUNetTrainer_ARC30"
TRAINER_DIRECTORY = Path(__file__).with_name("arc_trainers")
MODEL_OUT = NNUNET / "results" / DATASET_NAME / f"{TRAINER_NAME}__{PLANS_NAME}__{CONFIGURATION}"
FOLD_OUT = MODEL_OUT / "fold_0"


def set_environment():
    for name, directory in (("raw", "raw"), ("preprocessed", "preprocessed"), ("results", "results")):
        os.environ[f"nnUNet_{name}"] = str(NNUNET / directory)
    os.environ["nnUNet_extTrainer"] = str(TRAINER_DIRECTORY)
    os.environ["nnUNet_compile"] = "false"
    os.environ["nnUNet_n_proc_DA"] = "4"


def verify_preprocessed():
    _, groups = load_split()
    expected = groups["train"] | groups["validation"]
    plans = json.loads((PREPROCESSED / f"{PLANS_NAME}.json").read_text(encoding="utf-8"))
    folder = PREPROCESSED / plans["configurations"][CONFIGURATION]["data_identifier"]
    for suffix in (".pkl", "_seg.b2nd"):
        ids = {path.name.removesuffix(suffix) for path in folder.glob(f"sub-*{suffix}")}
        if ids != expected:
            raise ValueError(f"Preprocessed ARC IDs do not match the locked development groups: {suffix}")
    split = json.loads((PREPROCESSED / "splits_final.json").read_text(encoding="utf-8"))
    if len(split) != 1 or set(split[0]["train"]) != groups["train"] or set(split[0]["val"]) != groups["validation"]:
        raise ValueError("nnU-Net split differs from the frozen ARC split")


def train(preflight):
    import torch
    from nnunetv2.run.run_training import get_trainer_from_args

    if not torch.cuda.is_available():
        raise RuntimeError("The local CUDA device is not available")
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = True
    checkpoint_path = ATLAS / f"fold_{FOLD}" / CHECKPOINT
    baseline = json.loads((BASELINE / "baseline_settings.json").read_text(encoding="utf-8"))
    with checkpoint_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != baseline["checkpoint_sha256"]:
        raise ValueError("Fine-tuning weights are not the checkpoint used in the ARC baseline")

    if preflight:
        from nnunetv2.utilities.find_objects import recursive_find_trainer_class_by_name
        trainer = recursive_find_trainer_class_by_name(TRAINER_NAME)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        print(f"Preflight: {torch.cuda.get_device_name(0)}, {trainer.__name__}; "
              f"{len(checkpoint['network_weights'])} source tensors, checksum matches.", flush=True)
        return

    verify_preprocessed()
    latest, best, final = (FOLD_OUT / f"checkpoint_{name}.pth" for name in ("latest", "best", "final"))
    completed = final.is_file()
    resume = [path for path in (latest, best) if path.is_file()]
    trainer = get_trainer_from_args(
        DATASET_NAME, CONFIGURATION, 0, trainer_name=TRAINER_NAME, plans_identifier=PLANS_NAME,
        continue_training=bool(resume or completed), device=torch.device("cuda:0"),
    )
    if Path(trainer.output_folder) != FOLD_OUT:
        raise ValueError("nnU-Net is writing to an unexpected results folder")
    settings = {
        "atlas_checkpoint": str(checkpoint_path), "atlas_checkpoint_sha256": digest,
        "groups_file": str(SPLIT_PATH), "groups_sha256": hashlib.sha256(SPLIT_PATH.read_bytes()).hexdigest(),
        "epochs": trainer.num_epochs, "training_steps_per_epoch": trainer.num_iterations_per_epoch,
        "validation_steps_per_epoch": trainer.num_val_iterations_per_epoch,
        "initial_lr": trainer.initial_lr, "batch_size": trainer.configuration_manager.batch_size,
        "validation_checkpoint_policy": "Highest mean native T1 Dice on full ARC validation volumes: best vs final",
    }
    freeze(FOLD_OUT / "transfer_settings.json", settings)
    if completed:
        checkpoint = torch.load(final, map_location="cpu", weights_only=False)
        if checkpoint["current_epoch"] != trainer.num_epochs:
            raise ValueError("Final checkpoint does not match the requested training length")
        print("ARC training is already complete.", flush=True)
        return
    if resume:
        source = max(resume, key=lambda path: path.stat().st_mtime_ns)
        trainer.load_checkpoint(str(source))
        trainer.print_to_log_file(f"Resuming ARC checkpoint {source.name} at epoch index {trainer.current_epoch}.")
    else:
        trainer.initialize()
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        trainer.network.load_state_dict(checkpoint["network_weights"], strict=True)
        del checkpoint
        trainer.print_to_log_file("Loaded all ATLAS Fold 0 parameters, including the lesion head; fresh optimizer.")
    trainer.run_training()
    if not final.is_file() or not best.is_file():
        raise RuntimeError("Training finished without the expected ARC checkpoints")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    set_environment()
    train(args.preflight)


if __name__ == "__main__":
    main()
