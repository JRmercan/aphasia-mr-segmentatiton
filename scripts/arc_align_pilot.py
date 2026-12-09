
from project_paths import PROJECT_ROOT
from pathlib import Path
import csv
import json
import math
import shutil
from time import perf_counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk


PROJECT = Path(str(PROJECT_ROOT))
RAW = PROJECT / 'data' / 'ARC'
OUTPUT = PROJECT / 'data' / 'processed' / 'ARC_T1_Pilot'
GALLERY = Path(__file__).resolve().parents[1] / 'outputs' / 'arc_t2_t1_hizalama_pilotu.png'
CASES = [
    ('sub-M2275', 'ses-871'),
    ('sub-M2106', 'ses-786'),
    ('sub-M2276', 'ses-1364'),
    ('sub-M2146', 'ses-2612'),
    ('sub-M2186', 'ses-378'),
]


def one_file(directory, pattern):
    files = list(directory.glob(pattern))
    if len(files) != 1:
        raise ValueError(f'Expected one {pattern} under {directory}; found {len(files)}')
    return files[0]


def same_grid(first, second):
    return first.GetSize() == second.GetSize() and all(
        np.allclose(a, b, atol=1e-3, rtol=0)
        for a, b in ((first.GetOrigin(), second.GetOrigin()),
                     (first.GetSpacing(), second.GetSpacing()),
                     (first.GetDirection(), second.GetDirection()))
    )


def rigid_registration(fixed, moving):
    initial = sitk.CenteredTransformInitializer(
        fixed, moving, sitk.Euler3DTransform(), sitk.CenteredTransformInitializerFilter.GEOMETRY
    )
    method = sitk.ImageRegistrationMethod()
    method.SetMetricAsMattesMutualInformation(50)
    method.SetMetricSamplingStrategy(method.RANDOM)
    method.SetMetricSamplingPercentage(0.1, 42)
    method.SetInterpolator(sitk.sitkLinear)
    method.SetOptimizerAsRegularStepGradientDescent(learningRate=1.0, minStep=0.001, numberOfIterations=200)
    method.SetOptimizerScalesFromPhysicalShift()
    method.SetShrinkFactorsPerLevel([4, 2, 1])
    method.SetSmoothingSigmasPerLevel([2, 1, 0])
    method.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    method.SetInitialTransform(initial, inPlace=False)
    transform = method.Execute(fixed, moving)
    return transform, method.GetOptimizerStopConditionDescription()


def paired_mi(fixed, before, after):
    first, baseline, aligned = [sitk.GetArrayViewFromImage(image)[::3, ::3, ::3]
                                for image in (fixed, before, after)]
    common = (first > 0) & (baseline > 0) & (aligned > 0)
    if np.count_nonzero(common) < 1000:
        raise ValueError('Too few common positive-intensity voxels for registration QA.')
    first, baseline, aligned = (array[common] for array in (first, baseline, aligned))
    limits = [np.percentile(first, [2, 98]), np.percentile(np.concatenate((baseline, aligned)), [2, 98])]

    def measure(moving):
        histogram, _, _ = np.histogram2d(np.clip(first, *limits[0]), np.clip(moving, *limits[1]),
                                        bins=48, range=limits)
        joint = histogram / histogram.sum()
        marginal = joint.sum(axis=0, keepdims=True) * joint.sum(axis=1, keepdims=True)
        positive = joint > 0
        return float(np.sum(joint[positive] * np.log(joint[positive] / marginal[positive])))

    return measure(baseline), measure(aligned)


def to_ras_array(image):
    return sitk.GetArrayFromImage(sitk.DICOMOrient(image, 'RAS')).transpose(2, 1, 0)


def intensity_limits(array):
    return np.percentile(array[np.isfinite(array) & (array > 0)], [2, 98])


def slice_views(volumes, mask, axis):
    index = int(np.argmax(mask.sum(axis=tuple(i for i in range(3) if i != axis))))
    return [np.take(volume, index, axis=axis).T for volume in (*volumes, mask)]


def draw_row(axes, slices, limits):
    t1, t2, mask = slices
    for ax, grayscale, contrast in zip(axes, (t1, t2, t1), (limits[0], limits[1], limits[0])):
        ax.imshow(grayscale, cmap='gray', origin='lower', vmin=contrast[0], vmax=contrast[1])
        ax.axis('off')
    for ax in axes[1:]:
        overlay = np.zeros((*mask.shape, 4))
        overlay[mask] = (1.0, .58, .18, .59)
        ax.imshow(overlay, origin='lower', interpolation='nearest')


def align_case(subject, session):
    started = perf_counter()
    anatomy = RAW / subject / session / 'anat'
    source_label = RAW / 'derivatives' / 'lesion_masks' / subject / session / 'anat'
    mask_path = one_file(source_label, '*_T2w_desc-lesion_mask.nii.gz')
    t1_path = one_file(anatomy, '*_T1w.nii.gz')
    t2_path = anatomy / mask_path.name.replace('_desc-lesion_mask.nii.gz', '.nii.gz')

    fixed = sitk.ReadImage(str(t1_path), sitk.sitkFloat32)
    moving = sitk.ReadImage(str(t2_path), sitk.sitkFloat32)
    label = sitk.ReadImage(str(mask_path))
    if not same_grid(moving, label):
        raise ValueError(f'T2 and its original annotation differ in geometry: {subject}')
    label = sitk.Cast(label > 0, sitk.sitkUInt8)
    original_count = int(np.count_nonzero(sitk.GetArrayViewFromImage(label)))
    if original_count == 0:
        raise ValueError(f'Original annotation is empty: {subject}')

    transform, stop = rigid_registration(fixed, moving)
    aligned = sitk.Resample(moving, fixed, transform, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    moved_label = sitk.Resample(label, fixed, transform, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    baseline = sitk.Resample(moving, fixed, sitk.Transform(3, sitk.sitkIdentity),
                             sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    if not (same_grid(fixed, aligned) and same_grid(fixed, moved_label)):
        raise ValueError(f'Resampled output grid does not match the target T1: {subject}')
    moved_count = int(np.count_nonzero(sitk.GetArrayViewFromImage(moved_label)))
    if moved_count == 0:
        raise ValueError(f'Transformed annotation is empty: {subject}')
    before_ml = original_count * math.prod(label.GetSpacing()) / 1000
    after_ml = moved_count * math.prod(moved_label.GetSpacing()) / 1000
    change_pct = (after_ml / before_ml - 1) * 100
    mi_before, mi_after = paired_mi(fixed, baseline, aligned)

    output = OUTPUT / subject / session
    output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(t1_path, output / 'T1w.nii.gz')
    sitk.WriteImage(aligned, str(output / 'T2w_in_T1.nii.gz'))
    sitk.WriteImage(moved_label, str(output / 'lesion_in_T1.nii.gz'))
    sitk.WriteTransform(transform, str(output / 'T1_to_T2_sampling.tfm'))

    volumes = [to_ras_array(image) for image in (fixed, aligned)]
    mask = to_ras_array(moved_label) > 0
    limits = [intensity_limits(volume) for volume in volumes]
    views = [slice_views(volumes, mask, axis) for axis in (2, 1, 0)]
    fig, axes = plt.subplots(3, 3, figsize=(9, 9), facecolor='#f5f7fb')
    for row, slices, plane in zip(axes, views, ('Aksiyal', 'Koronal', 'Sagital')):
        draw_row(row, slices, limits)
        row[0].set_title(plane + ' T1', fontsize=9)
        row[1].set_title(plane + ' hizalanmış T2 + maske', fontsize=9)
        row[2].set_title(plane + ' T1 + maske', fontsize=9)
    fig.suptitle(f'{subject}  •  {session}', fontsize=14, weight='bold')
    fig.tight_layout(rect=(0, 0, 1, .965))
    fig.savefig(output / 'qc_three_planes.png', dpi=140)
    plt.close(fig)

    result = {'subject': subject, 'session': session, 'original_voxels': original_count,
              'resampled_voxels': moved_count, 'original_volume_ml': before_ml,
              'resampled_volume_ml': after_ml, 'volume_change_percent': change_pct,
              'mi_before': mi_before, 'mi_after': mi_after, 'optimizer_stop': stop,
              'seconds': perf_counter() - started}
    (output / 'qc_metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result, views[0], limits


def main():
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(4)
    gallery, axes = plt.subplots(len(CASES), 3, figsize=(9.2, 13.0), facecolor='#f5f7fb')
    gallery.subplots_adjust(left=.10, right=.94, top=.87, bottom=.055, hspace=.32, wspace=.08)
    gallery.text(.095, .969, 'ARC T2 → T1 maske hizalama pilotu', fontsize=18, weight='bold', color='#13213a')
    gallery.text(.095, .941, 'Aynı aksiyal kesit  •  Turuncu alan taşınan uzman maskesi', fontsize=10, color='#40516d')
    for axis, title in zip(axes[0], ('T1 MR', 'Hizalanmış T2 ve maske', 'T1 ve taşınan maske')):
        pos = axis.get_position()
        gallery.text((pos.x0 + pos.x1) / 2, .907, title, ha='center', fontsize=10, weight='bold', color='#13213a')

    results = []
    for (subject, session), row in zip(CASES, axes):
        print('Aligning', subject, session, flush=True)
        result, axial, limits = align_case(subject, session)
        results.append(result)
        draw_row(row, axial, limits)
        change = f'{result["volume_change_percent"]:+.2f}'.replace('.', ',')
        gallery.text(.52, row[1].get_position().y1 + .009, f'{subject}  •  {session}  •  Hacim farkı %{change}',
                     ha='center', fontsize=9, weight='bold', color='#13213a')
        print(json.dumps(result), flush=True)

    gallery.text(.095, .023, 'Ayrıntılı sagittal, koronal ve aksiyal kontroller proje klasöründe kayıtlıdır.',
                 fontsize=8.5, color='#40516d')
    GALLERY.parent.mkdir(parents=True, exist_ok=True)
    gallery.savefig(GALLERY, dpi=160)
    plt.close(gallery)
    with (OUTPUT / 'pilot_qc.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print('Gallery:', GALLERY, flush=True)


if __name__ == '__main__':
    main()
