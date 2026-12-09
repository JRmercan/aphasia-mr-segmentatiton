
from project_paths import NNUNET_ROOT
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import statistics

import nibabel as nib
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree


RESULTS = Path(str(NNUNET_ROOT / "results" / "Dataset501_ATLAS" / "nnUNetTrainer_250epochs__nnUNetPlans__3d_fullres"))
OUT = Path(__file__).with_name('atlas250_validation_with_hd95.json')
SURFACE_CONNECTIVITY = ndimage.generate_binary_structure(3, 1)


def surface_points(mask, affine, origin):
    surface = mask & ~ndimage.binary_erosion(mask, structure=SURFACE_CONNECTIVITY)
    coordinates = np.argwhere(surface) + origin
    return nib.affines.apply_affine(affine, coordinates)


def hd95(ref, pred, affine):
    if not ref.any() or not pred.any():
        raise ValueError('Hausdorff distance requires two nonempty masks.')
    extent = ndimage.find_objects(ref | pred, max_label=1)[0]
    origin = np.array([s.start for s in extent])
    first = surface_points(ref[extent], affine, origin)
    second = surface_points(pred[extent], affine, origin)
    first_to_second = cKDTree(second).query(first, k=1)[0]
    second_to_first = cKDTree(first).query(second, k=1)[0]
    return float(max(np.percentile(first_to_second, 95), np.percentile(second_to_first, 95)))


def evaluate(row):
    prediction = nib.load(row['prediction_file'])
    reference = nib.load(row['reference_file'])
    if prediction.shape != reference.shape or not np.allclose(prediction.affine, reference.affine, atol=.001, rtol=0):
        raise ValueError(f'Inconsistent prediction and reference geometry: {row["prediction_file"]}')
    if reference.header.get_xyzt_units()[0] != 'mm':
        raise ValueError(f'Unexpected world coordinate units: {row["reference_file"]}')
    pred = np.asarray(prediction.dataobj) > 0
    true = np.asarray(reference.dataobj) > 0
    metrics = row['metrics']['1']
    counts = (int(np.count_nonzero(true)), int(np.count_nonzero(pred)), int(np.count_nonzero(true & pred)))
    if counts != tuple(metrics[key] for key in ('n_ref', 'n_pred', 'TP')):
        raise ValueError(f'Mask counts differ from nnU-Net validation: {row["prediction_file"]}')
    return {'case': Path(row['prediction_file']).name.removesuffix('.nii.gz'),
            'dice': metrics['Dice'], 'iou': metrics['IoU'],
            'reference_voxels': counts[0], 'hd95_mm': hd95(true, pred, reference.affine)}


def main():
    # Known one-point distances verify the physical scaling and surface handling.
    point = np.zeros((4, 4, 4), dtype=bool)
    shifted = point.copy()
    point[1, 1, 1], shifted[2, 1, 1] = True, True
    affine = np.diag([3, 2, 1, 1])
    assert hd95(point, point, affine) == 0 and hd95(point, shifted, affine) == 3

    output = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for fold in range(5):
            path = RESULTS / f'fold_{fold}' / 'validation' / 'summary.json'
            rows = json.loads(path.read_text(encoding='utf-8'))['metric_per_case']
            cases = list(pool.map(evaluate, rows))
            assert len(cases) == 131
            scores = {key: statistics.mean(case[key] for case in cases) for key in ('dice', 'iou', 'hd95_mm')}
            output.append({'fold': fold, 'mean': scores, 'cases': cases})
            print(f'Fold {fold}: {len(cases)} patients, {scores}', flush=True)

    identifiers = [case['case'] for fold in output for case in fold['cases']]
    assert len(identifiers) == len(set(identifiers)) == 655
    fold_stats = {key: {'mean': statistics.mean(fold['mean'][key] for fold in output),
                        'sd': statistics.stdev(fold['mean'][key] for fold in output)}
                  for key in ('dice', 'iou', 'hd95_mm')}
    print('Cross-validation:', json.dumps(fold_stats), flush=True)
    OUT.write_text(json.dumps({'folds': output, 'cross_validation': fold_stats}, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
