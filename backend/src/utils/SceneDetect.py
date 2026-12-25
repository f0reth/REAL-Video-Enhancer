import sys

import cv2
import numpy as np

from .Frame import Frame
from .PySceneDetectUtils import ContentDetector


class BaseDetector:
    """Never reports a scene change; the "none" method."""

    def __init__(self, threshold: int = 0):
        pass

    def sceneDetect(self, frame: Frame) -> bool:
        return False


class NPMeanSCDetect(BaseDetector):
    """
    takes in an image as np array and calculates the mean, with ability to use it for scene detect and upscale skip
    """

    def __init__(self, threshold: int = 2):
        self.image0mean = None
        # multiply sensitivity by 10 for more representative results
        self.sensitivity = threshold * 10

    # a simple scene detect based on mean
    def sceneDetect(self, frame: Frame):
        previous, self.image0mean = self.image0mean, np.mean(frame.get_frame_np())
        return previous is not None and bool(abs(previous - self.image0mean) > self.sensitivity)


class NPMeanSegmentedSCDetect(BaseDetector):
    """
    takes in an image as np array and calculates the mean, with ability to use it for scene detect
    Args:
        sensitivity: int: sensitivity of the scene detect
        segments: int: number of segments to split the image into
        maxDetections: int: number of detections in a segmented scene to trigger a scene change, default is half the segments
    """

    def __init__(
        self, threshold: int = 2, segments: int = 10, maxDetections: int = None
    ):
        self.segmentsImg1Mean = None
        if maxDetections is None:
            maxDetections = segments // 2 if segments > 1 else 1
        # multiply sensitivity by 10 for more representative results
        self.sensitivity = threshold * 10
        self.segments = segments
        self.maxDetections = maxDetections

    def segmentImage(self, img: np.ndarray):
        # split image into segments
        # calculate mean of each segment
        # return list of means
        h, w = img.shape[:2]
        segment_height = h // self.segments
        segment_width = w // self.segments

        means = {}
        for i in range(self.segments):
            for j in range(self.segments):
                segment = img[
                    i * segment_height : (i + 1) * segment_height,
                    j * segment_width : (j + 1) * segment_width,
                ]
                means[i] = np.mean(segment)

        return means

    # a simple scene detect based on mean
    def sceneDetect(self, img1: Frame):
        previous, self.segmentsImg1Mean = self.segmentsImg1Mean, self.segmentImage(img1.get_frame_np())
        if previous is None:
            return False
        detections = sum(abs(previous[key] - mean) > self.sensitivity
                         for key, mean in self.segmentsImg1Mean.items())
        return bool(detections >= self.maxDetections)


class NPMeanDiffSCDetect(BaseDetector):
    def __init__(self, threshold=2):
        self.sensitivity = threshold * 10  # multiply by 10 for more representative results
        self.i0 = None

    def sceneDetect(self, img1: Frame):
        previous, self.i0 = self.i0, cv2.cvtColor(img1.get_frame_np(), cv2.COLOR_BGR2GRAY)
        return previous is not None and bool(np.mean(cv2.absdiff(self.i0, previous)) > self.sensitivity)


class PySceneDetect(BaseDetector):
    def __init__(self, threshold=2):
        self.detector = ContentDetector(
            threshold=threshold * 10, min_scene_len=1
        )  # has to be 1 to stay synced
        self.frameNum = 0

    def sceneDetect(self, frame: Frame):
        frame = cv2.resize(frame.get_np_sdr(), (640, 360))
        frameList = self.detector.process_frame(self.frameNum, frame)
        self.frameNum += 1
        if len(frameList) > 0:
            if self.frameNum != frameList[0] + 1:
                print(
                    f"Transition Mismatch {self.frameNum} is not equal to {frameList[0] + 1}, skipping",
                    file=sys.stderr,
                )
                return False

        return len(frameList) > 0


class PyTorchSudoSceneDetect(BaseDetector):
    def __init__(self, threshold, model_path, model_dtype, model_device):
        import torch

        from ..pytorch.scenechangedetect.PyTorchEfficientNetSC import InferenceSceneChangeDetectEfficientNet

        self.interpolate = torch.nn.functional.interpolate
        self.model = InferenceSceneChangeDetectEfficientNet(
            threshold=threshold, model_path=model_path, model_dtype=model_dtype, model_device=model_device)
        self.i0 = None

    def sceneDetect(self, frame: Frame):
        previous, self.i0 = self.i0, self.interpolate(
            frame.get_frame_tensor(), size=(256, 256), mode="bilinear", align_corners=False).squeeze(0)
        return previous is not None and self.model(previous, self.i0)


class NCNNSudoSceneDetect(BaseDetector):
    def __init__(self, threshold, model_path):
        from ..ncnn.NCNNEfficientNetSC import InferenceSceneChangeDetectEfficientNetNCNN

        self.model = InferenceSceneChangeDetectEfficientNetNCNN(threshold=threshold, model_path=model_path)
        self.i0 = None

    def sceneDetect(self, frame: Frame):
        previous, self.i0 = self.i0, frame.clone().resize_frame(256, 256).get_frame_np()
        return previous is not None and self.model(previous, self.i0)


class SceneDetect:
    """Detect scene changes with the chosen method.

    A lower sceneChangeSensitivity makes a scene change more likely to be reported.
    Any method other than the built-in ones requires model_path.
    """

    METHODS = {
        "mean": NPMeanSCDetect,
        "mean_diff": NPMeanDiffSCDetect,
        "mean_segmented": NPMeanSegmentedSCDetect,
        "pyscenedetect": PySceneDetect,
        "none": BaseDetector,
    }

    def __init__(
        self,
        sceneChangeMethod: str = "mean",
        sceneChangeSensitivity: float = 2.0,
        model_path: str | None = None,
        model_backend: str = "pytorch",
        model_dtype: str = "float32",
        model_device: str = "cpu",
    ):
        method = self.METHODS.get(sceneChangeMethod.lower())
        self.detector: BaseDetector
        if method is not None:
            self.detector = method(threshold=sceneChangeSensitivity)
        elif model_path is None:
            raise ValueError("Model-based scene detection requires --scene-detect-model")
        elif model_backend == "ncnn":
            self.detector = NCNNSudoSceneDetect(sceneChangeSensitivity, model_path)
        else:
            self.detector = PyTorchSudoSceneDetect(sceneChangeSensitivity, model_path, model_dtype, model_device)

    def detect(self, frame: Frame) -> bool:
        return self.detector.sceneDetect(frame)
