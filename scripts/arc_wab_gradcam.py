"""Create signed Grad-CAM overlays for held-out WAB-R AQ predictions."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
import nibabel as nib
from nibabel.processing import resample_from_to
import numpy as np
import torch

from arc_align_all import write_json
from arc_atlas_baseline_prep import BASE as BASELINE, TEMPLATE_DIRECTORY, TEMPLATE_NAME
from arc_wab_train import (
    BEST, DATA, DEVICE, RESULTS, SCORE_SCALE, batch_to_gpu, digest, load_tensors, make_loader,
    model_on_gpu, read_group,
)


OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"
RECORDS = RESULTS / "gradcam_v1"
LAYER = "backbone.features.denseblock3"
PLANES = ((2, "Aksiyal"), (1, "Koronal"), (0, "Sagital"))
COLORS = colors.LinearSegmentedColormap.from_list("signed_cam", ["#2079e4", "#f5f7fb", "#ee512d"])
INK = "#18263d"
SUBTLE = "#516581"


def select_cases(score_report, rows):
    estimates = {row["subject"]: row for row in score_report["cases"]}
    if set(estimates) != {row["subject"] for row in rows} or len(rows) != 31:
        raise ValueError("The Grad-CAM gallery requires the same frozen 31 test predictions")
    for row in rows:
        if not np.isclose(row["wab_aq"], estimates[row["subject"]]["wab_aq_real"], rtol=0, atol=1e-5):
            raise ValueError(f'{row["subject"]}: test and clinical scores differ')
    by_score = sorted(rows, key=lambda row: (row["wab_aq"], row["subject"]))
    ranks = np.rint(np.linspace(0, len(rows) - 1, 10)).astype(int)
    return [by_score[index] for index in ranks], estimates, (ranks + 1).tolist()


def get_map(model, batch):
    tensors = []
    handle = model.get_submodule(LAYER).register_forward_hook(lambda module, inputs, output: tensors.append(output))
    try:
        masks, clinical, _ = batch_to_gpu(batch)
        score = model(masks.requires_grad_(True), clinical)[0] * SCORE_SCALE
        if len(tensors) != 1:
            raise ValueError("Grad-CAM did not capture exactly one spatial tensor")
        activation = tensors[0]
        (gradient,) = torch.autograd.grad(score, activation)
        weights = gradient.mean(dim=(2, 3, 4), keepdim=True)
        spatial = (weights * activation).sum(dim=1)[0]
        array = spatial.detach().cpu().numpy()
        grad_norm = float(gradient.detach().norm())
        if not np.isfinite(array).all() or not np.isfinite(grad_norm) or grad_norm <= 0 or np.ptp(array) == 0:
            raise ValueError("Grad-CAM yielded a nonfinite or spatially constant heatmap")
        return array, float(score.detach()), grad_norm
    finally:
        handle.remove()


def on_mni_grid(coarse_zyx, input_affine, reference):
    # Two stride-two padded stem operations and two 2/2 average pools reach denseblock3.
    # The coarse centers occur at input indices 6, 22, 38, ... in each spatial dimension.
    input_from_layer = np.diag([16., 16., 16., 1.])
    input_from_layer[:3, 3] = 6.
    feature_affine = input_affine @ input_from_layer
    activation = nib.Nifti1Image(coarse_zyx.transpose(2, 1, 0), feature_affine)
    return resample_from_to(activation, (reference.shape, reference.affine), order=1, mode="nearest")


def load_panel(case, batch, model, estimate, input_affine, brain_image):
    subject = case["subject"]
    volume = nib.load(BASELINE / "images" / f"{subject}_0000.nii.gz")
    expert = nib.load(case["mask_mni_1mm"])
    if any(item.shape != brain_image.shape or not np.allclose(item.affine, brain_image.affine, rtol=0, atol=.001)
           for item in (volume, expert)):
        raise ValueError(f"{subject}: T1, expert mask and template are not on the same MNI grid")
    image = volume.get_fdata(dtype=np.float32)
    mask = np.asanyarray(expert.dataobj) > 0
    brain = np.asanyarray(brain_image.dataobj) > 0
    coarse, reproduced, grad_norm = get_map(model, batch)
    if abs(reproduced - estimate["wab_aq_predicted"]) > .5:
        raise ValueError(f"{subject}: Grad-CAM pass did not reproduce the reported prediction")
    heat = on_mni_grid(coarse, input_affine, volume)
    raw_map = heat.get_fdata(dtype=np.float32)
    scale = float(np.percentile(np.abs(raw_map[brain]), 99))
    if not scale > 0 or not np.isfinite(raw_map).all() or not mask.any():
        raise ValueError(f"{subject}: invalid registered map or mask")
    relative = np.clip(raw_map / scale, -1, 1)
    visible = brain | mask
    valid_intensities = image[brain & (image > 0)]
    limits = np.percentile(valid_intensities, [2, 98])
    panels, slices = [], {}
    for axis, name in PLANES:
        index = int(np.argmax(mask.sum(axis=tuple(dim for dim in range(3) if dim != axis))))
        gray, cam, screen, lesion = (np.take(item, index, axis=axis).T for item in (image, relative, visible, mask))
        rgba = COLORS((cam + 1) / 2)
        rgba[..., 3] = .77 * np.abs(cam) * screen
        panels.append((gray, rgba, lesion))
        slices[name] = index
    path = RECORDS / f"{subject}_gradcam_signed_MNI.nii.gz"
    temporary = RECORDS / f".{subject}_gradcam.inprogress.nii.gz"
    nib.save(nib.Nifti1Image(raw_map, volume.affine, volume.header), temporary)
    temporary.replace(path)
    row = {
        "subject": subject, "session": case["session"], "wab_aq_real": estimate["wab_aq_real"],
        "wab_aq_predicted": estimate["wab_aq_predicted"], "reproduced_score_fp32": reproduced,
        "layer_shape_zyx": list(coarse.shape), "gradient_l2_norm": grad_norm,
        "display_clip_abs_percentile_99": scale, "slice_indices_xyz_by_plane": slices,
        "raw_map_mni": path.name,
    }
    return panels, limits, row


def make_gallery(pages, brain_bounds, first_rank):
    figure, axes = plt.subplots(5, 3, figsize=(8.7, 11.2), facecolor="#f4f7fb")
    figure.subplots_adjust(left=.075, right=.925, top=.842, bottom=.142, hspace=.32, wspace=.085)
    figure.text(.074, .968, "WAB-AQ tahmini için Grad-CAM",
                va="top", fontsize=17, weight="bold", color=INK)
    figure.text(.074, .936, f"ARC test grubu   ·   {first_rank}–{first_rank + 4}. hastalar   ·   MNI152",
                va="top", fontsize=10, color=SUBTLE)
    for axis, (_, name) in zip(axes[0], PLANES):
        bbox = axis.get_position()
        figure.text((bbox.x0 + bbox.x1) / 2, .883, name, ha="center", color=INK, fontsize=10, weight="bold")

    for ax_row, (panels, limits, record) in zip(axes, pages):
        for ax, (gray, heat, lesion), (cut, _) in zip(ax_row, panels, PLANES):
            ax.imshow(gray, origin="lower", cmap="gray", vmin=limits[0], vmax=limits[1])
            ax.imshow(heat, origin="lower", interpolation="nearest")
            ax.contour(lesion, [.5], colors=["#151d2b"], linewidths=1.6)
            ax.contour(lesion, [.5], colors=["#ffffff"], linewidths=.73)
            horizontal, vertical = [i for i in range(3) if i != cut]
            ax.set_xlim(*brain_bounds[horizontal])
            ax.set_ylim(*brain_bounds[vertical])
            ax.axis("off")
        true_aq, estimate = [f'{record[key]:.1f}'.replace(".", ",") for key in ("wab_aq_real", "wab_aq_predicted")]
        bbox = ax_row[1].get_position()
        figure.text(.50, bbox.y1 + .009, f'{record["subject"]}   ·   Gerçek {true_aq}   ·   Tahmin {estimate}',
                    color=INK, weight="bold", ha="center", fontsize=8.8)
    bar_ax = figure.add_axes((.24, .092, .52, .013))
    figure.colorbar(plt.cm.ScalarMappable(cmap=COLORS, norm=colors.Normalize(-1, 1)),
                    cax=bar_ax, orientation="horizontal", ticks=[])
    figure.text(.24, .074, "Daha düşük tahmin yönü", ha="left", fontsize=8.4, color=INK)
    figure.text(.76, .074, "Daha yüksek tahmin yönü", ha="right", fontsize=8.4, color=INK)
    figure.text(.074, .044, "Beyaz çizgi uzman maskesi   ·   Renk şiddeti her hasta için ayrı ölçeklendi",
                fontsize=8.4, color=SUBTLE)
    figure.savefig(OUTPUTS / f"arc_gradcam_{first_rank:02d}_{first_rank + 4:02d}.png", dpi=165)
    plt.close(figure)


def main():
    torch.set_num_threads(3)
    if not torch.cuda.is_available():
        raise RuntimeError("Grad-CAM requires the local CUDA GPU")
    status = json.loads((RESULTS / "training_complete.json").read_text(encoding="utf-8"))
    report = json.loads((RESULTS / "test_report.json").read_text(encoding="utf-8"))
    best_digest = digest(BEST)
    if report["checkpoint_sha256"] != best_digest or status["best_checkpoint_sha256"] != best_digest:
        raise ValueError("Grad-CAM must use the same checkpoint as the WAB-R test report")
    info = json.loads((DATA / "dataset.json").read_text(encoding="utf-8"))
    file = Path(info["group_file"])
    if digest(file) != info["group_file_sha256"]:
        raise ValueError("The frozen ARC split changed")
    split = json.loads(file.read_text(encoding="utf-8"))
    patients, estimates, ranks = select_cases(report, read_group("test", split))

    checkpoint = torch.load(BEST, map_location="cpu", weights_only=True)
    model = model_on_gpu()
    model.load_state_dict(checkpoint["weights"], strict=True)
    model.eval().requires_grad_(False)
    data = load_tensors(patients, checkpoint["normalization"], info["input_shape_zyx"])
    del checkpoint
    brain = nib.load(TEMPLATE_DIRECTORY / (TEMPLATE_NAME + "desc-brain_mask.nii.gz"))
    affine_2mm = np.asarray(info["input_affine_ras_xyz"])
    coords = np.argwhere(np.asanyarray(brain.dataobj) > 0)
    bounds = tuple(zip(coords.min(axis=0) - 8, coords.max(axis=0) + 8))

    RECORDS.mkdir(parents=True, exist_ok=True)
    OUTPUTS.mkdir(exist_ok=True)
    pages = []
    for case, batch in zip(patients, make_loader(data, 1), strict=True):
        panel = load_panel(case, batch, model, estimates[case["subject"]], affine_2mm, brain)
        pages.append(panel)
        entry = panel[2]
        print(f'{entry["subject"]}: three slices from {entry["layer_shape_zyx"]}, score {entry["reproduced_score_fp32"]:.2f}',
              flush=True)
    for index in (0, 5):
        make_gallery(pages[index:index + 5], bounds, index + 1)
    write_json(RECORDS / "gradcam_manifest.json", {
        "selection": "10 evenly spaced ranks after sorting the 31 test participants by measured WAB-R AQ",
        "test_ranks_1_based": ranks, "checkpoint_sha256": best_digest, "target": "Predicted WAB-R AQ in points",
        "layer": LAYER, "method": "Signed gradient-weighted activation map without final ReLU",
        "reference": "https://arxiv.org/abs/1610.02391",
        "visualization": "MNI linear resampling; per-case absolute 99th percentile color scale",
        "cases": [panel[2] for panel in pages],
    })


if __name__ == "__main__":
    main()
