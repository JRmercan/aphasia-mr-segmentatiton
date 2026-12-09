"""Estimate a brain-masked, multiscale linear mapping from MNI to native T1."""

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import map_coordinates
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation


def matrix_for(parameters):
    rotation = Rotation.from_euler("xyz", parameters[3:6], degrees=True).as_matrix()
    if len(parameters) == 6:
        return rotation
    sx, sy, sz, xy, xz, yz = parameters[6:]
    deformation = np.array([[sx, xy, xz], [0, sy, yz], [0, 0, sz]])
    return rotation @ deformation


def foreground_center(mask):
    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(mask)
    return np.asarray(stats.GetCentroid(1))


def inputs(fixed, brain, moving, sigma, stride, center):
    indices_zyx = np.argwhere(sitk.GetArrayViewFromImage(brain)[::stride, ::stride, ::stride] > 0) * stride
    coordinates_xyz = indices_zyx[:, ::-1].astype(np.float64)
    fixed_direction = np.asarray(fixed.GetDirection()).reshape(3, 3)
    fixed_points = (coordinates_xyz * fixed.GetSpacing()) @ fixed_direction.T + fixed.GetOrigin()
    fixed_values = sitk.GetArrayFromImage(sitk.SmoothingRecursiveGaussian(fixed, sigma))[tuple(indices_zyx.T)]
    fixed_values = np.clip(fixed_values, *np.percentile(fixed_values, [1, 98]))
    fixed_values = (fixed_values - fixed_values.mean()) / fixed_values.std()
    moving_pixels = sitk.GetArrayFromImage(sitk.SmoothingRecursiveGaussian(moving, sigma))
    native_spacing = np.asarray(moving.GetSpacing())
    native_direction = np.asarray(moving.GetDirection()).reshape(3, 3)
    native_origin = np.asarray(moving.GetOrigin())
    return fixed_points - center, fixed_values, moving_pixels, native_spacing, native_direction, native_origin


def objective(parameters, data):
    points, expected, moving, spacing, direction, origin = data
    mapped_xyz = points @ matrix_for(parameters).T + parameters[:3]
    indices_xyz = ((mapped_xyz - origin) @ direction) / spacing
    values = map_coordinates(moving, indices_xyz[:, ::-1].T, order=1, prefilter=False)
    mask = values > 0
    coverage = mask.mean()
    if coverage < .55:
        return 3.0 - coverage
    voxels = values[mask]
    ref = expected[mask]
    lo, hi = np.quantile(voxels, [0.01, .98])
    voxels = np.clip(voxels, lo, hi)
    ref = ref - ref.mean()
    voxels = voxels - voxels.mean()
    denom = float(np.linalg.norm(ref) * np.linalg.norm(voxels))
    if not denom:
        return 3.0
    value = -float(np.dot(ref, voxels) / denom) + .6 * (1 - coverage)
    if len(parameters) == 12:
        value += .13 * np.sum(np.square(parameters[6:9] - 1)) + .2 * np.sum(np.square(parameters[9:]))
    return value


def register_correlation(fixed, brain, moving, whole_brain=None, constrained_center=False):
    fixed_center = foreground_center(brain)
    head = sitk.OtsuThreshold(moving, 0, 1, 128)
    moving_center = foreground_center(head)
    if whole_brain is not None:
        moving_center += fixed_center - foreground_center(whole_brain)
    center_margin = (18, 40, 40)
    angle_limit = 30
    if constrained_center:
        moving_center += (0, 0, 8)
        center_margin = (14, 17, 16)
        angle_limit = 22
    coarse = inputs(fixed, brain, moving, 4.0, 6, fixed_center)
    starts = [
        np.r_[moving_center + (dx, dy, dz), [0., 0., 0.]]
        for dx in (-8, 0, 8) for dy in np.linspace(-.6 * center_margin[1], .6 * center_margin[1], 5)
        for dz in np.linspace(-.6 * center_margin[2], .6 * center_margin[2], 5)
    ]
    start = min(starts, key=lambda candidate: objective(candidate, coarse))
    bounds = [(point - step, point + step) for point, step in zip(moving_center, center_margin)]
    bounds += [(-angle_limit, angle_limit)] * 3
    rigid = minimize(objective, start, args=(coarse,), method="Powell", bounds=bounds,
                     options={"maxiter": 18, "xtol": .10, "ftol": .0003}).x
    fine = inputs(fixed, brain, moving, 1.8, 5, fixed_center)
    rigid = minimize(objective, rigid, args=(fine,), method="Powell", bounds=bounds,
                     options={"maxiter": 15, "xtol": .08, "ftol": .0003}).x
    initialized = np.r_[rigid, [1, 1, 1, 0, 0, 0]]
    affine = minimize(objective, initialized, args=(fine,), method="Powell",
                      bounds=bounds + [(.81, 1.20)] * 3 + [(-.12, .12)] * 3,
                      options={"maxiter": 20, "xtol": .025, "ftol": .00025}).x
    if objective(affine, fine) > objective(initialized, fine):
        affine = initialized
    result = sitk.AffineTransform(3)
    result.SetCenter(fixed_center.tolist())
    result.SetTranslation((affine[:3] - fixed_center).tolist())
    result.SetMatrix(matrix_for(affine).ravel().tolist())
    return result
