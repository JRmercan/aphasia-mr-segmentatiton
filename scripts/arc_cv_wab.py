"""Fit WAB-R AQ models in the same five ARC outer folds as segmentation."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import pearsonr
import torch
from torch import nn

from arc_align_all import write_json
from arc_cv_split import CV_SPLITS, verify_split
from arc_finetune_dataset import freeze
from arc_wab_train import (
    DATA, DEVICE, RESULTS, SCORE_SCALE, batch_to_gpu, clinical_matrix, digest, infer,
    load_tensors, make_loader, model_on_gpu, save_checkpoint,
)


CV_ROOT = RESULTS.parent / "DenseNet121_CV_v1"
MAX_EPOCHS = 10
BATCH = 4
PATIENCE = 4
MIN_EPOCHS = 6


def fit_fold(group, rows, input_shape):
    fold = group["fold"]
    root = CV_ROOT / f"fold_{fold}"
    root.mkdir(parents=True, exist_ok=True)
    freeze(root / "settings.json", {
        "fold": fold, "splits_sha256": digest(CV_SPLITS), "maximum_epochs": MAX_EPOCHS,
        "minimum_epochs": MIN_EPOCHS, "patience": PATIENCE, "batch_size": BATCH,
        "selection": "lowest inner validation MAE", "model": "MONAI DenseNet121 3D and three clinical features",
    })
    best_file, latest_file, done = (root / name for name in ("checkpoint_best.pth", "checkpoint_latest.pth", "training_complete.json"))
    if done.is_file():
        if json.loads(done.read_text())["checkpoint_sha256"] != digest(best_file):
            raise ValueError(f"WAB fold {fold}: selected checkpoint changed")
        return best_file
    torch.manual_seed(42 + fold)
    fit_rows, val_rows = ([rows[subject] for subject in group[key]] for key in ("fit", "selection"))
    values = clinical_matrix(fit_rows)
    sigma = values.std(axis=0)
    norm = {"center": values.mean(axis=0).tolist(), "scale": np.where(sigma > 0, sigma, 1).tolist()}
    train = load_tensors(fit_rows, norm, input_shape)
    validation = make_loader(load_tensors(val_rows, norm, input_shape), BATCH)
    model = model_on_gpu()
    location = float(np.clip(np.mean([row["wab_aq"] for row in fit_rows]) / SCORE_SCALE, .01, .99))
    with torch.no_grad():
        model.regressor[-1].bias.fill_(math.log(location / (1 - location)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS)
    scaler = torch.amp.GradScaler("cuda")
    objective = nn.HuberLoss(delta=.1)
    best, best_epoch, start, history = math.inf, 0, 1, []
    existing = [file for file in (latest_file, best_file) if file.is_file()]
    if existing:
        source = max(existing, key=lambda path: path.stat().st_mtime_ns)
        record = torch.load(source, map_location="cpu", weights_only=True)
        if record["normalization"] != norm:
            raise ValueError(f"WAB fold {fold}: training subset statistics changed")
        model.load_state_dict(record["weights"], strict=True)
        optimizer.load_state_dict(record["optimizer"])
        schedule.load_state_dict(record["schedule"])
        scaler.load_state_dict(record["scaler"])
        torch.cuda.set_rng_state(record["cuda_rng"], device=DEVICE)
        start, best_epoch, best, history = record["epoch"] + 1, record["best_epoch"], record["best_mae"], record["history"]
        del record
    for epoch in range(start, MAX_EPOCHS + 1):
        if epoch > MIN_EPOCHS and epoch - 1 - best_epoch >= PATIENCE:
            break
        started = perf_counter()
        model.train()
        for batch in make_loader(train, BATCH, train_epoch=epoch):
            masks, clinical, actual = batch_to_gpu(batch)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                estimates = model(masks, clinical)
            loss = objective(estimates, actual / SCORE_SCALE)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        prediction, actual = infer(model, validation)
        mae = float(np.abs(prediction - actual).mean())
        if not math.isfinite(mae):
            raise ValueError(f"WAB fold {fold}: invalid validation MAE in epoch {epoch}")
        better = mae < best
        if better:
            best, best_epoch = mae, epoch
        schedule.step()
        elapsed = perf_counter() - started
        history.append({"epoch": epoch, "mae": mae, "seconds": elapsed})
        record = {
            "epoch": epoch, "best_epoch": best_epoch, "best_mae": best, "history": history,
            "weights": model.state_dict(), "optimizer": optimizer.state_dict(), "schedule": schedule.state_dict(),
            "scaler": scaler.state_dict(), "cuda_rng": torch.cuda.get_rng_state(device=DEVICE), "normalization": norm,
        }
        if better:
            save_checkpoint(best_file, record)
        save_checkpoint(latest_file, record)
        print(f"WAB fold {fold}, epoch {epoch}/{MAX_EPOCHS}: validation MAE {mae:.2f}, {elapsed:.1f}s", flush=True)
    write_json(done, {
        "epochs_completed": len(history), "best_epoch": best_epoch,
        "best_validation_mae": best, "checkpoint_sha256": digest(best_file),
    })
    return best_file


def test_fold(group, selected, rows, input_shape):
    final_rows = [rows[subject] for subject in group["outer"]]
    record = torch.load(selected, map_location="cpu", weights_only=True)
    model = model_on_gpu()
    model.load_state_dict(record["weights"], strict=True)
    data = make_loader(load_tensors(final_rows, record["normalization"], input_shape), BATCH)
    predicted, real = infer(model, data)
    if not np.isfinite(predicted).all() or np.std(predicted) <= 0:
        raise ValueError("WAB outer predictions are nonfinite or constant")
    residual = predicted - real
    summary = {"mae": float(np.mean(np.abs(residual))), "pearson_r": float(pearsonr(real, predicted).statistic),
               "rmse": float(np.sqrt(np.mean(residual ** 2)))}
    cases = [{"subject": row["subject"], "wab_aq_real": float(t), "wab_aq_predicted": float(p)}
             for row, t, p in zip(final_rows, real, predicted)]
    fold = group["fold"]
    write_json(selected.parent / "outer_metrics.json", {
        "fold": fold, "epoch": record["epoch"], "checkpoint_sha256": digest(selected),
        "summary": summary, "cases": cases,
    })
    print(f"WAB-AQ fold {fold} complete: MAE {summary['mae']:.2f}, r {summary['pearson_r']:.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, choices=range(5))
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.backends.cudnn.benchmark = False
    if not torch.cuda.is_available():
        raise RuntimeError("WAB CV requires the local CUDA device")
    splits = verify_split(json.loads(CV_SPLITS.read_text()))
    dataset = json.loads((DATA / "dataset.json").read_text())
    rows = {}
    for partition in ("train", "validation"):
        rows.update((row["subject"], row) for row in json.loads((DATA / partition / "participants.json").read_text()))
    if set(rows) != {subject for fold in splits["folds"] for subject in fold["outer"]}:
        raise ValueError("Unexpected development WAB records")
    print(f"WAB 5-fold regression on {torch.cuda.get_device_name(0)}", flush=True)
    for fold in splits["folds"]:
        index = fold["fold"]
        if args.fold is not None and args.fold != index:
            continue
        metrics = CV_ROOT / f"fold_{index}" / "outer_metrics.json"
        if metrics.is_file():
            if {row["subject"] for row in json.loads(metrics.read_text())["cases"]} != set(fold["outer"]):
                raise ValueError(f"WAB fold {index}: saved result differs from the frozen outer fold")
            continue
        checkpoint = fit_fold(fold, rows, dataset["input_shape_zyx"])
        torch.cuda.empty_cache()
        test_fold(fold, checkpoint, rows, dataset["input_shape_zyx"])
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
