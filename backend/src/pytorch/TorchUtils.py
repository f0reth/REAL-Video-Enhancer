import sys
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F

from ..utils.BackendDetect import BackendDetect
from ..utils.Util import log

backendDetect = BackendDetect()


class TorchUtils:
    # device and precision are in string formats, loaded straight from the command line arguments
    def __init__(self, width, height, device_type:str, hdr_mode=False):
        self.width = width
        self.height = height
        self.hdr_mode = hdr_mode
        if device_type == "auto":
            self.device_type = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "xpu" if torch.xpu.is_available() else "cpu"    
        else:
            self.device_type = device_type
        try:
            test_tensor = torch.tensor([1.0]).cpu().numpy()
            del test_tensor
            self.use_numpy = True
        except Exception:
            log("Failed to create a Numpy tensor, This will heavily reduce performance.")
            self.use_numpy = False

    def init_stream(self, gpu_id = 0) -> torch.Stream:
        """
        Initializes the stream based on the device type.
        """
        log(f"Initializing stream for device {self.device_type} (GPU ID: {gpu_id})")
        device = self.handle_device(self.device_type, gpu_id)
        if self.device_type == "cuda":
            return torch.cuda.Stream(device=device)
        elif self.device_type == "xpu":
            return torch.xpu.Stream(device=device)
        else:
            return None  # CPU and MPS have no streams

    def run_stream(self, stream):
        """Context manager that queues work on the given stream."""
        if self.device_type == "cuda":
            return torch.cuda.stream(stream)
        if self.device_type == "xpu":
            return torch.xpu.stream(stream)
        return nullcontext()

    def sync_stream(self, stream: torch.Stream):
        if self.device_type in ("cuda", "xpu"):
            stream.synchronize()
        elif self.device_type == "mps":
            torch.mps.synchronize()

    def sync_all_streams(self):
        if self.device_type == "cuda":
            torch.cuda.synchronize()
        elif self.device_type == "xpu":
            torch.xpu.synchronize()
        elif self.device_type == "mps":
            torch.mps.synchronize()

    @staticmethod
    def handle_device(device, gpu_id: int = 0) -> torch.device:
        """
        returns device based on gpu id and device parameter
        """
        log(f"Handling device: {device}, GPU ID: {gpu_id}")
        if device == "auto":
            if torch.cuda.is_available():
                torchdevice = torch.device("cuda", gpu_id)
            else:
                torchdevice = torch.device("mps" if torch.backends.mps.is_available() else "xpu" if torch.xpu.is_available() else "cpu")
        
        elif device == "cuda":
            torchdevice = torch.device(
                device, gpu_id
            )  # 0 is the device index, may have to change later
        else:
            torchdevice = torch.device(device)
    
        device = backendDetect.get_gpus_torch()[gpu_id]
        print("Using Device: " + str(device), file=sys.stderr)
        return torchdevice

    @staticmethod
    def handle_precision(precision) -> torch.dtype:
        log(f"Handling precision: {precision}")
        if precision == "auto":
            return torch.float16 if backendDetect.get_half_precision() else torch.float32
        return torch.float16 if precision == "float16" else torch.float32

    @torch.inference_mode()
    def copy_tensor(self, tensorToCopy: torch.Tensor, tensorCopiedTo: torch.Tensor, stream: torch.Stream): # stream might be None
        with self.run_stream(stream):  # type: ignore
            tensorToCopy.copy_(tensorCopiedTo, non_blocking=True)
        
            self.sync_stream(stream)

    @torch.inference_mode()
    def frame_to_tensor(self, frame, stream: torch.Stream, device: torch.device, dtype: torch.dtype) -> torch.Tensor: # stream might be None
        with self.run_stream(stream):  # type: ignore
            frame = torch.frombuffer(
                    frame,
                    dtype=torch.uint16 if self.hdr_mode else torch.uint8,
                ).to(device=device, non_blocking=True) 
            
            frame = (
                frame
                .div(65535.0 if self.hdr_mode else 255.0)
                .clamp(0.0, 1.0)
                .reshape(self.height, self.width, 3)
                .permute(2, 0, 1)
                .unsqueeze(0)
                .contiguous()
                ).to(dtype=dtype, non_blocking=True)
                
            self.sync_stream(stream)

        # No explicit sync for CPU here.
        return frame
    
    @staticmethod
    def clear_cache():
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    @torch.inference_mode()
    def tensor_to_frame(self, frame: torch.Tensor, downscale: int = 1):
        """Quantize to RGB24/RGB48 on the device and download it.

        An integer downscale averages k x k blocks of the quantized pixels before
        the download, bit-exact with cv2.INTER_AREA on the downloaded frame.
        """
        frame = frame.squeeze(0)
        if self.hdr_mode:
            # FP16 overflows at 65535 and has 32-step spacing above 32768.
            frame = frame.float()
        frame = frame.clamp(0., 1.).mul(65535.0 if self.hdr_mode else 255.0).round()
        if downscale > 1:
            # float32 holds every block sum exactly, including RGB48.
            frame = F.avg_pool2d(frame.float(), downscale)
            # OpenCV rounds 2x averages half up and other factors half to even.
            frame = frame.add_(0.5).floor_() if downscale == 2 else frame.round_()
        tensor = (
            frame.permute(1, 2, 0)
            .to(torch.uint16 if self.hdr_mode else torch.uint8)
            .contiguous()
            .cpu()
        )
        if self.use_numpy:
            # Convert to numpy array if possible
            return tensor.numpy()
        else:
            np_dtype = np.uint16 if self.hdr_mode else np.uint8
            return np.array(tensor.tolist(), dtype=np_dtype)
    
    @staticmethod
    @torch.inference_mode()
    def np_to_tensor(arr: np.ndarray, device, dtype):
        return torch.from_numpy(arr).to(device=device, dtype=dtype).permute(2, 0, 1).unsqueeze(0)

    
    @staticmethod
    @torch.inference_mode()
    def tensor_to_np(tensor: torch.Tensor) -> np.ndarray:
        return tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()

    @staticmethod
    @torch.inference_mode()
    def tensor_to_sdr_np(tensor: torch.Tensor) -> np.ndarray:
        # Match get_np_sdr's float32 arithmetic and round-to-even, including
        # FP16/HDR inference output. Never modify the inference tensor in place.
        return (tensor.squeeze(0).permute(1, 2, 0).float().clamp(0, 1)
                .mul(255).round().to(torch.uint8).contiguous().cpu().numpy())

    @staticmethod
    @torch.inference_mode()
    def resize_tensor(
        tensor: torch.Tensor,
        new_width: int,
        new_height: int,
        mode: str = "bilinear",
    ) -> torch.Tensor:
        return F.interpolate(
            tensor,
            size=(new_height, new_width),
            mode=mode,
            align_corners=False if mode in ["linear", "bilinear", "bicubic", "trilinear"] else None,
        )
