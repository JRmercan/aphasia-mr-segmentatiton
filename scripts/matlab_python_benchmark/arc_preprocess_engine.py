"""Run the same N4 and ANTs SyN engines for the two coursework implementations."""

import argparse
import os
from pathlib import Path
import sys


ANTSPY = Path(__file__).resolve().parents[1] / "antspy_runtime"


def n4_correction(source, output):
    import SimpleITK as sitk

    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    image = sitk.ReadImage(str(source), sitk.sitkFloat32)
    small = sitk.Shrink(image, [3, 3, 3])
    tissue = sitk.OtsuThreshold(small, 0, 1, 128)
    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    corrector.SetMaximumNumberOfIterations([35, 25, 15])
    corrector.Execute(small, tissue)
    field = sitk.Cast(sitk.Exp(corrector.GetLogBiasFieldAsImage(image)), sitk.sitkFloat32)
    corrected = sitk.Cast(image / field, sitk.sitkFloat32)
    sitk.WriteImage(corrected, str(output))


def register_mni(corrected, lesion, template, brain_mask, destination):
    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "2"
    sys.path.insert(0, str(ANTSPY))
    sys.path.insert(0, str(ANTSPY.parent))
    import ants
    import numpy as np
    import SimpleITK as sitk
    from threadpoolctl import threadpool_limits
    from arc_mni_affine import register_correlation

    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    fixed_itk = sitk.ReadImage(str(template), sitk.sitkFloat32)
    brain_itk = sitk.ReadImage(str(brain_mask), sitk.sitkUInt8)
    moving_itk = sitk.ReadImage(str(corrected), sitk.sitkFloat32)
    with threadpool_limits(1):
        linear = register_correlation(fixed_itk, brain_itk, moving_itk)
    initial = destination / "initialAffine.mat"
    sitk.WriteTransform(linear, str(initial))

    fixed = ants.image_read(str(template))
    moving = ants.image_read(str(corrected))
    fixed_brain = ants.image_read(str(brain_mask))
    mask = ants.image_read(str(lesion), pixeltype="unsigned char")
    result = ants.registration(
        fixed=fixed, moving=moving, mask=fixed_brain,
        type_of_transform="SyNOnly", initial_transform=str(initial),
        reg_iterations=(24, 12, 0), write_composite_transform=True,
        random_seed=42, singleprecision=True, verbose=False,
        outprefix=str(destination / "to_MNI_"),
    )
    transforms = result["fwdtransforms"]
    if not isinstance(transforms, str) or not transforms.endswith("Composite.h5"):
        raise ValueError(f"Incomplete affine plus nonlinear transform chain: {transforms}")
    transforms = [transforms]
    reproduction = ants.apply_transforms(fixed=fixed, moving=moving, transformlist=transforms)
    if not np.allclose(reproduction.numpy(), result["warpedmovout"].numpy(), rtol=1e-3, atol=.05):
        raise ValueError("The saved linear and nonlinear transforms do not reproduce the registered T1")
    transformed_label = ants.apply_transforms(
        fixed=fixed, moving=mask, transformlist=transforms, interpolator="genericLabel",
    )
    ants.image_write(result["warpedmovout"], str(destination / "T1_MNI.nii"))
    ants.image_write(transformed_label.clone("unsigned char"), str(destination / "mask_MNI.nii"))


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="stage", required=True)
    n4 = commands.add_parser("n4")
    for field in ("source", "output"):
        n4.add_argument(field, type=Path)
    syn = commands.add_parser("syn")
    for field in ("corrected", "lesion", "template", "brain_mask", "destination"):
        syn.add_argument(field, type=Path)
    args = parser.parse_args()
    if args.stage == "n4":
        n4_correction(args.source, args.output)
    else:
        args.destination.mkdir(parents=True, exist_ok=True)
        register_mni(args.corrected, args.lesion, args.template, args.brain_mask, args.destination)


if __name__ == "__main__":
    main()
