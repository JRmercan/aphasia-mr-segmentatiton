"""Fit the coursework WAB-R AQ regressor on ARC expert lesion masks."""

from project_paths import PROJECT_ROOT, WAB_RESULTS

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
from time import perf_counter

import monai
import numpy as np
from scipy.stats import pearsonr
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from arc_align_all import write_json


DATA = Path(str(PROJECT_ROOT / "data" / "processed" / "ARC_WAB_AQ_v1"))
RESULTS = Path(str(WAB_RESULTS / "DenseNet121_v1"))
BEST = RESULTS / "checkpoint_best.pth"
LATEST = RESULTS / "checkpoint_latest.pth"
DEVICE = torch.device("cuda:0")
SEED = 42
SCORE_SCALE = 100.
FEATURES = ("age_at_stroke", "sex_female", "log1p_native_lesion_volume_ml")


class LesionToAQ(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = monai.networks.nets.DenseNet121(spatial_dims=3, in_channels=1, out_channels=256)
        self.regressor = nn.Sequential(
            nn.Linear(259, 128), nn.ReLU(), nn.Dropout(0.4), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1),
        )

    def forward(self, lesion, clinical):
        x = torch.cat((self.backbone(lesion), clinical), dim=1)
        return self.regressor(x).squeeze(1).float().sigmoid()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_group(group, split):
    rows = read_json(DATA / group / "participants.json")
    ids = {row["subject"] for row in rows}
    if ids != set(split[group]) or len(rows) != len(ids):
        raise ValueError(f"{group} participants differ from the original split")
    return rows


def clinical_matrix(rows):
    codes = {"M": 0, "F": 1}
    return np.array([
        (row["age_at_stroke"], codes[row["sex"]], math.log1p(row["lesion_volume_native_ml"])) for row in rows
    ], dtype=np.float32)


def load_tensors(rows, normalization, input_shape):
    masks = np.empty((len(rows), 1, *input_shape), dtype=np.uint8)
    for index, row in enumerate(rows):
        with np.load(DATA / row["features_2mm"], allow_pickle=False) as stream:
            counts = stream["lesion_voxels_1mm"]
            if counts.shape != tuple(input_shape) or counts.dtype != np.uint8:
                raise ValueError(f'{row["subject"]}: invalid 2 mm input')
            masks[index, 0] = counts
    mean_vector = np.array(normalization["center"], dtype=np.float32)
    std_vector = np.array(normalization["scale"], dtype=np.float32)
    features = (clinical_matrix(rows) - mean_vector) / std_vector
    targets = np.array([row["wab_aq"] for row in rows], dtype=np.float32)
    if not np.isfinite(features).all() or not np.all((targets >= 0) & (targets <= SCORE_SCALE)):
        raise ValueError("Nonfinite input features or invalid WAB-R AQ")
    return TensorDataset(torch.from_numpy(masks), torch.from_numpy(features), torch.from_numpy(targets))


def make_loader(dataset, batch_size, train_epoch=None):
    shuffle = train_epoch is not None
    rng = torch.Generator().manual_seed(SEED + train_epoch) if shuffle else None
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=rng, pin_memory=True)


def batch_to_gpu(batch):
    masks, clinical, aq = batch
    mask_table = masks.to(DEVICE, torch.float32, non_blocking=True, memory_format=torch.channels_last_3d)
    return mask_table.div_(8.), clinical.to(DEVICE, non_blocking=True), aq.to(DEVICE, non_blocking=True)


def model_on_gpu():
    return LesionToAQ().to(device=DEVICE, memory_format=torch.channels_last_3d)


@torch.inference_mode()
def infer(model, loader):
    model.eval()
    predictions, labels = [], []
    for batch in loader:
        masks, clinical, aq = batch_to_gpu(batch)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            estimate = model(masks, clinical)
        predictions.append(estimate.cpu().numpy() * SCORE_SCALE)
        labels.append(aq.cpu().numpy())
    return np.concatenate(predictions).astype(np.float64), np.concatenate(labels).astype(np.float64)


def save_checkpoint(path, checkpoint):
    temporary = path.with_suffix(".inprogress.pth")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def resolve_settings(args, info):
    settings = {
        "model": "MONAI DenseNet121 3D (default channels) and 3 clinical features",
        "monai": monai.__version__, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(DEVICE),
        "seed": SEED, "batch_size": args.batch_size, "max_epochs": args.epochs,
        "early_stop_patience": 8, "early_stop_minimum_epochs": 10,
        "learning_rate": 1e-4, "weight_decay": 1e-5, "huber_delta_aq_points": 10.,
        "input_shape_zyx": info["input_shape_zyx"],
        "clinical_features": list(FEATURES), "model_selection_metric": "minimum validation MAE (AQ points)",
        "splits_sha256": info["group_file_sha256"],
        "train_manifest_sha256": digest(DATA / "train" / "participants.json"),
        "validation_manifest_sha256": digest(DATA / "validation" / "participants.json"),
    }
    settings_file = RESULTS / "settings.json"
    if settings_file.is_file() and read_json(settings_file) != settings:
        raise ValueError("This run already exists with different settings or participants")
    write_json(settings_file, settings)
    return settings


def fit(args, info, split):
    settings = resolve_settings(args, info)
    status = RESULTS / "training_complete.json"
    if status.is_file():
        if read_json(status)["best_checkpoint_sha256"] != digest(BEST):
            raise ValueError("The saved best WAB-R checkpoint no longer matches the completed run")
        print("WAB-R AQ training is already complete", flush=True)
        return

    train_rows = read_group("train", split)
    val_rows = read_group("validation", split)
    clinical = clinical_matrix(train_rows)
    sigmas = clinical.std(axis=0)
    normalization = {
        "center": clinical.mean(axis=0).tolist(),
        "scale": np.where(sigmas > 0, sigmas, 1).tolist(),
    }
    train_set = load_tensors(train_rows, normalization, settings["input_shape_zyx"])
    val_set = load_tensors(val_rows, normalization, settings["input_shape_zyx"])
    val_loader = make_loader(val_set, args.batch_size)
    network = model_on_gpu()
    target_mean = np.clip(mean(row["wab_aq"] for row in train_rows) / SCORE_SCALE, .01, .99)
    with torch.no_grad():
        network.regressor[-1].bias.fill_(math.log(target_mean / (1 - target_mean)))
    optimizer = torch.optim.AdamW(network.parameters(), lr=settings["learning_rate"],
                                  weight_decay=settings["weight_decay"])
    scaler = torch.amp.GradScaler("cuda")
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.HuberLoss(delta=settings["huber_delta_aq_points"] / SCORE_SCALE)
    start_epoch, best_epoch, best_mae, history = 1, 0, math.inf, []

    previous = [path for path in (LATEST, BEST) if path.is_file()]
    if previous:
        resume = max(previous, key=lambda path: path.stat().st_mtime_ns)
        checkpoint = torch.load(resume, map_location="cpu", weights_only=True)
        if checkpoint["normalization"] != normalization:
            raise ValueError("Training normalization changed since the checkpoint was saved")
        network.load_state_dict(checkpoint["weights"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        torch.cuda.set_rng_state(checkpoint["cuda_rng"], device=DEVICE)
        start_epoch, best_epoch = checkpoint["epoch"] + 1, checkpoint["best_epoch"]
        best_mae, history = checkpoint["best_mae"], checkpoint["history"]
        del checkpoint
        print(f"Continuing WAB-R training at epoch {start_epoch}", flush=True)
    print(f'GPU {settings["gpu"]}; {len(train_set)} training and {len(val_set)} validation patients', flush=True)
    for epoch in range(start_epoch, args.epochs + 1):
        if epoch > settings["early_stop_minimum_epochs"] and epoch - 1 - best_epoch >= settings["early_stop_patience"]:
            print(f"Early stopping after epoch {epoch - 1}", flush=True)
            break
        started = perf_counter()
        network.train()
        train_loss = torch.zeros((), device=DEVICE)
        for batch in make_loader(train_set, args.batch_size, train_epoch=epoch):
            masks, inputs, target = batch_to_gpu(batch)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                estimate = network(masks, inputs)
            loss = criterion(estimate, target / SCORE_SCALE)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.detach() * target.numel()
        current_loss = float(train_loss / len(train_set))
        predicted, true = infer(network, val_loader)
        val_mae = float(np.abs(predicted - true).mean())
        if not math.isfinite(val_mae) or not math.isfinite(current_loss):
            raise ValueError(f"Nonfinite loss or validation MAE in epoch {epoch}")
        improved = val_mae < best_mae
        if improved:
            best_epoch, best_mae = epoch, val_mae
        elapsed = perf_counter() - started
        history.append({
            "epoch": epoch, "train_huber": current_loss, "validation_mae": val_mae,
            "learning_rate": optimizer.param_groups[0]["lr"], "seconds": elapsed,
        })
        scheduler.step()
        checkpoint = {
            "epoch": epoch, "best_epoch": best_epoch, "best_mae": best_mae,
            "weights": network.state_dict(), "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(), "scheduler": scheduler.state_dict(),
            "cuda_rng": torch.cuda.get_rng_state(device=DEVICE),
            "normalization": normalization, "history": history,
        }
        if improved:
            save_checkpoint(BEST, checkpoint)
        save_checkpoint(LATEST, checkpoint)
        print(f"{epoch:02}/{args.epochs}  validation MAE {val_mae:.2f}  "
              f"best {best_mae:.2f} (epoch {best_epoch})  {elapsed:.1f}s", flush=True)

    if not BEST.is_file() or not history:
        raise ValueError("No valid model was selected on validation")
    write_json(RESULTS / "training_history.json", history)
    write_json(status, {
        "epochs_completed": len(history), "best_epoch": best_epoch,
        "best_validation_mae": best_mae, "best_checkpoint_sha256": digest(BEST),
    })


def evaluate(info, split):
    status = read_json(RESULTS / "training_complete.json")
    if status["best_checkpoint_sha256"] != digest(BEST):
        raise ValueError("Test must use the model selected by validation")
    model = model_on_gpu()
    checkpoint = torch.load(BEST, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["weights"], strict=True)
    rows = read_group("test", split)
    data = load_tensors(rows, checkpoint["normalization"], info["input_shape_zyx"])
    chosen_epoch = checkpoint["epoch"]
    del checkpoint
    estimates, real = infer(model, make_loader(data, read_json(RESULTS / "settings.json")["batch_size"]))
    if len(estimates) != 31 or not np.isfinite(estimates).all() or not np.all((estimates >= 0) & (estimates <= 100)):
        raise ValueError("Expected exactly 31 finite held-out estimates in the AQ range")
    errors = estimates - real
    mae = float(np.abs(errors).mean())
    r, r_ci = None, None
    if np.std(real) > 0 and np.std(estimates) > 0:
        pearson = pearsonr(real, estimates)
        r = float(pearson.statistic)
        limits = pearson.confidence_interval(.95)
        r_ci = [float(limits.low), float(limits.high)]
    samples = np.random.default_rng(SEED).choice(np.abs(errors), (10000, len(rows)), replace=True)
    results = {
        "test_count": len(rows), "model_epoch": chosen_epoch,
        "checkpoint_sha256": status["best_checkpoint_sha256"],
        "mae_points": mae, "mae_95_percentile_bootstrap_points": np.percentile(samples.mean(axis=1), [2.5, 97.5]).tolist(),
        "pearson_r": r, "pearson_r_95_confidence_interval": r_ci,
        "rmse_points": float(np.sqrt(np.mean(errors ** 2))),
        "mean_prediction_minus_true_points": float(errors.mean()),
    }
    scores = [{
        "subject": row["subject"], "wab_aq_real": float(target),
        "wab_aq_predicted": float(pred), "error_pred_minus_true": float(error),
    } for row, target, pred, error in zip(rows, real, estimates, errors)]
    write_json(RESULTS / "test_report.json", {**results, "cases": scores})
    with (RESULTS / "test_predictions.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(scores[0]))
        writer.writeheader()
        writer.writerows(scores)
    print(json.dumps(results, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--test-only", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("Epochs and batch size must be positive")
    torch.set_num_threads(3)
    if not torch.cuda.is_available():
        raise RuntimeError("WAB-R AQ training uses the local CUDA GPU")
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    info = read_json(DATA / "dataset.json")
    path = Path(info["group_file"])
    if digest(path) != info["group_file_sha256"]:
        raise ValueError("Original ARC split has changed")
    split = read_json(path)
    if tuple(len(split[key]) for key in ("train", "validation", "test")) != (141, 31, 31):
        raise ValueError("Unexpected ARC split lengths")
    if len(set(split["train"] + split["validation"] + split["test"])) != 203:
        raise ValueError("ARC participant overlap detected")
    RESULTS.mkdir(parents=True, exist_ok=True)
    if not args.test_only:
        fit(args, info, split)
    evaluate(info, split)


if __name__ == "__main__":
    main()
