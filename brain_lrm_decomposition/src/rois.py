"""ROI groupings used in the encoding-model analysis.

Matches the ROI families from the VGDL-fMRI paper: visual, parietal/temporal,
motor, frontal, striatum.
"""
from dataclasses import dataclass


ROIS = ["visual", "parietal", "motor", "striatum", "frontal"]


@dataclass(frozen=True)
class RoiSpec:
    name: str
    n_voxels: int


DEFAULT_ROI_SIZES = {
    "visual": 400,
    "parietal": 300,
    "motor": 150,
    "striatum": 80,
    "frontal": 350,
}


def default_roi_specs():
    return [RoiSpec(name=r, n_voxels=DEFAULT_ROI_SIZES[r]) for r in ROIS]
