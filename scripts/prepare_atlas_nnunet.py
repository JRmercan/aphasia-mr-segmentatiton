"""Prepare ATLAS R2.0 binary lesion labels, respecting NIfTI scaling."""

from project_paths import ATLAS_TRAINING, NNUNET_ROOT, PROJECT_ROOT
from pathlib import Path
import csv
import json
import shutil
import nibabel as nib
import numpy as np

SOURCE = Path(str(ATLAS_TRAINING))
TARGET = Path(str(NNUNET_ROOT / "raw" / "Dataset501_ATLAS"))
REPORT = Path(str(PROJECT_ROOT / "outputs"))


def main():
    images = sorted(SOURCE.rglob("*_T1w.nii.gz"))
    if len(images) != 655:
        raise ValueError(f"655 goruntu bekleniyordu, bulunan: {len(images)}")
    image_dir = TARGET / "imagesTr"
    label_dir = TARGET / "labelsTr"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    mapping = []
    print("Donusum basladi...", flush=True)

    for number, image_path in enumerate(images, 1):
        candidates = list(image_path.parent.glob("*_mask.nii.gz"))
        if len(candidates) != 1:
            raise ValueError(f"Tek maske bulunamadi: {image_path.parent}")
        mask_path = candidates[0]
        image = nib.load(image_path)
        label = nib.load(mask_path)
        if image.shape != label.shape or not np.allclose(
            image.affine, label.affine, atol=0.001, rtol=0
        ):
            raise ValueError(f"Geometri eslesmiyor: {image_path.name}")

        values = label.get_fdata(dtype=np.float32)
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError(f"Gecersiz maske degeri: {mask_path.name}")
        binary = (values > 0).astype(np.uint8)
        if not binary.any():
            raise ValueError(f"Bos lezyon maskesi: {mask_path.name}")

        case_id = f"atlas_{number:04d}"
        shutil.copy2(image_path, image_dir / f"{case_id}_0000.nii.gz")
        header = label.header.copy()
        header.set_data_dtype(np.uint8)
        output = nib.Nifti1Image(binary, label.affine, header)
        output.header.set_slope_inter(1.0, 0.0)
        output_path = label_dir / f"{case_id}.nii.gz"
        nib.save(output, output_path)

        # Verify the saved values: this catches unintended NIfTI rescaling.
        saved = nib.load(output_path)
        if not np.array_equal(saved.get_fdata(dtype=np.float32), binary):
            raise ValueError(f"Kaydedilen etiketler degismis: {output_path}")

        mapping.append([
            case_id, str(image_path), str(mask_path),
            label.dataobj.slope, label.dataobj.inter,
            float(values.max()), int(binary.sum()),
        ])
        if number % 100 == 0 or number == len(images):
            print(f"{number}/{len(images)} cift hazirlandi.", flush=True)

    metadata = {
        "channel_names": {"0": "T1"},
        "labels": {"background": 0, "lesion": 1},
        "numTraining": len(images),
        "file_ending": ".nii.gz",
    }
    (TARGET / "dataset.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    REPORT.mkdir(parents=True, exist_ok=True)
    with (REPORT / "atlas_case_mapping.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "case_id", "original_image", "original_mask",
            "source_slope", "source_intercept", "source_max", "lesion_voxels",
        ])
        writer.writerows(mapping)
    print("DONUSUM TAMAMLANDI", flush=True)
    print("Veri klasoru:", TARGET)
    print("Eslesme tablosu:", REPORT / "atlas_case_mapping.csv")


if __name__ == "__main__":
    main()
