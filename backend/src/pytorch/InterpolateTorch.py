from .BaseInterpolate import BaseInterpolate
from .InterpolateArchs.DetectInterpolateArch import ArchDetect
from .InterpolateGIMM import InterpolateGIMMTorch
from .InterpolateGMFSS import InterpolateGMFSSTorch
from .InterpolateIFRNET import InterpolateIFRNetTorch
from .InterpolateRIFE import InterpolateRifeTorch

INTERPOLATORS = {
    "rife": InterpolateRifeTorch,
    "gimm": InterpolateGIMMTorch,
    "gmfss": InterpolateGMFSSTorch,
    "ifrnet": InterpolateIFRNetTorch,
}


def interpolation_class(model_path: str) -> type[BaseInterpolate]:
    return INTERPOLATORS[ArchDetect(model_path).getArchBase()]
