"""Score the ATLAS fold-0 checkpoint on the frozen ARC test patients."""

from project_paths import NNUNET_ROOT

import argparse
import csv
import hashlib
import json
import os
import statistics
from time import perf_counter

import nibabel as nib
import numpy as np
import SimpleITK as sitk

from arc_atlas_baseline_prep import ARC_T1, BASE, PREP_METHOD, RAW, load_test_cases
from arc_align_all import write_json
from arc_align_pilot import same_grid
from evaluate_atlas_hd95 import RESULTS as MODEL, hd95


FOLD = 0
CHECKPOINT = "checkpoint_final.pth"
PREDICTIONS = BASE / "predictions_mni"
NATIVE_PREDICTIONS = BASE / "predictions_native"


def predict(cases):
    os.environ.setdefault("nnUNet_raw", str(NNUNET_ROOT / "raw"))
    os.environ.setdefault("nnUNet_preprocessed", str(NNUNET_ROOT / "preprocessed"))
    os.environ.setdefault("nnUNet_results", str(NNUNET_ROOT / "results"))
    os.environ["nnUNet_compile"] = "false"
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("This baseline requires the local CUDA GPU.")
    with (MODEL / f"fold_{FOLD}" / CHECKPOINT).open("rb") as source:
        checkpoint_digest = hashlib.file_digest(source, "sha256").hexdigest()
    settings = {
        "source_model": str(MODEL), "fold": FOLD, "checkpoint": CHECKPOINT,
        "checkpoint_sha256": checkpoint_digest, "configuration": "3d_fullres",
        "device": torch.cuda.get_device_name(0), "torch_version": torch.__version__,
        "mni_template": "MNI152NLin2009aSym res-1", "t1_preparation": PREP_METHOD,
        "registration_retry": "Right-hemisphere image mask if whole-brain screening flags low similarity or coverage",
        "sliding_window_step": .5, "gaussian": True, "mirroring_tta": False,
        "score_space": "Patient native T1", "split_file": str(ARC_T1 / "split_v1.json"),
    }
    settings_path = BASE / "baseline_settings.json"
    if settings_path.is_file():
        previous = json.loads(settings_path.read_text(encoding="utf-8"))
        if any(settings.get(key) != value for key, value in previous.items()):
            raise ValueError("The existing predictions were created with different settings")
    write_json(settings_path, settings)
    print(f'GPU: {settings["device"]}. ATLAS fold {FOLD}, 250 epochs, final checkpoint.', flush=True)
    run_inference(cases, MODEL, CHECKPOINT, BASE / "images", PREDICTIONS)


def run_inference(cases, model, checkpoint, images, predictions, fold=FOLD):
    import torch
    from nnunetv2.inference.export_prediction import export_prediction_from_logits
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    if not torch.cuda.is_available():
        raise RuntimeError("This evaluation requires the local CUDA GPU.")
    torch.set_num_threads(3)
    predictor = nnUNetPredictor(
        tile_step_size=.5, use_gaussian=True, use_mirroring=False,
        perform_everything_on_device=False, device=torch.device("cuda:0"),
        verbose=False, verbose_preprocessing=False, allow_tqdm=False,
    )
    predictor.initialize_from_trained_model_folder(str(model), (fold,), checkpoint)
    preprocessor = predictor.configuration_manager.preprocessor_class(verbose=False)
    predictions.mkdir(parents=True, exist_ok=True)
    for index, case in enumerate(cases, 1):
        start = perf_counter()
        subject = case["subject"]
        output = predictions / f"{subject}.nii.gz"
        image = images / f"{subject}_0000.nii.gz"
        if output.is_file():
            print(f"{index}/{len(cases)} {subject} saved prediction", flush=True)
            continue
        data, _, properties = preprocessor.run_case(
            [str(image)], None, predictor.plans_manager, predictor.configuration_manager, predictor.dataset_json,
        )
        logits = predictor.predict_logits_from_preprocessed_data(torch.from_numpy(data))
        temporary = output.with_name(f".{subject}.inprogress")
        export_prediction_from_logits(
            logits, properties, predictor.configuration_manager, predictor.plans_manager,
            predictor.dataset_json, str(temporary), False,
        )
        temporary.with_name(temporary.name + ".nii.gz").replace(output)
        print(f"{index}/{len(cases)} {subject} GPU prediction saved ({perf_counter() - start:.1f}s)", flush=True)


def score(case, images=BASE / "images", predictions=PREDICTIONS,
          registrations=BASE / "registrations", native_output=NATIVE_PREDICTIONS):
    subject = case["subject"]
    mni_image = sitk.ReadImage(str(images / f"{subject}_0000.nii.gz"))
    predicted = sitk.ReadImage(str(predictions / f"{subject}.nii.gz"), sitk.sitkUInt8)
    fixed = sitk.ReadImage(str(RAW / case["t1_arc_path"]))
    reference_path = ARC_T1 / case["aligned_mask_path"]
    native_reference = sitk.ReadImage(str(reference_path), sitk.sitkUInt8)
    if not (same_grid(mni_image, predicted) and same_grid(fixed, native_reference)):
        raise ValueError(f"{subject}: image and mask voxel grids do not agree")
    mapping = sitk.ReadTransform(str(registrations / subject / "MNI_to_native_sampling.tfm"))
    native = sitk.Resample(predicted, fixed, mapping.GetInverse(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    destination = native_output / f"{subject}.nii.gz"
    temporary = destination.with_name(f".{subject}.inprogress.nii.gz")
    sitk.WriteImage(native, str(temporary))
    temporary.replace(destination)
    label = nib.load(reference_path)
    prediction = nib.load(destination)
    if label.shape != prediction.shape or not np.allclose(label.affine, prediction.affine, atol=.001, rtol=0):
        raise ValueError(f"{subject}: NIfTI grids do not match for scoring")
    ref = np.asarray(label.dataobj) > 0
    mask_data = np.asarray(prediction.dataobj)
    if np.max(mask_data) > 1:
        raise ValueError(f"{subject}: prediction contains unexpected labels")
    pred = mask_data == 1
    true_count, pred_count, tp = [int(np.count_nonzero(x)) for x in (ref, pred, ref & pred)]
    if not true_count:
        raise ValueError(f"{subject}: reference annotation is empty")
    dice = 2 * tp / (true_count + pred_count)
    accuracy = (ref.size - true_count - pred_count + 2 * tp) / ref.size
    prevalence, predicted_fraction = true_count / ref.size, pred_count / ref.size
    chance = prevalence * predicted_fraction + (1 - prevalence) * (1 - predicted_fraction)
    return {
        "subject": subject, "session": case["session"], "dice": dice, "f1": dice,
        "voxel_accuracy": accuracy, "cohen_kappa": (accuracy - chance) / (1 - chance),
        "iou": tp / (true_count + pred_count - tp),
        "hd95_mm": hd95(ref, pred, label.affine) if pred_count else None,
        "reference_volume_ml": case["aligned_volume_ml"],
        "reference_voxels": true_count, "prediction_voxels": pred_count, "overlap_voxels": tp,
    }


def summarize(cases):
    stats = {"n": len(cases), "empty_predictions": sum(row["prediction_voxels"] == 0 for row in cases)}
    for metric in ("dice", "iou", "hd95_mm"):
        values = [row[metric] for row in cases if row[metric] is not None]
        stats[metric] = {
            "n": len(values),
            "mean": statistics.mean(values) if values else None,
            "median": statistics.median(values) if values else None,
            "sd": statistics.stdev(values) if len(values) >= 2 else None,
        }
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    cases = load_test_cases()
    if args.pilot:
        cases = [cases[0]]
    for case in cases:
        metadata = BASE / "registrations" / case["subject"] / "prep.json"
        if not metadata.is_file() or json.loads(metadata.read_text(encoding="utf-8")).get("method") != PREP_METHOD:
            raise ValueError(f'{case["subject"]}: MNI preparation has not finished')
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(3)
    predict(cases)
    if args.pilot:
        return
    NATIVE_PREDICTIONS.mkdir(exist_ok=True)
    rows = [score(case) for case in cases]
    summary = summarize(rows)
    write_json(BASE / "metrics_native_T1.json", {"summary": summary, "cases": rows})
    with (BASE / "metrics_native_T1.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
