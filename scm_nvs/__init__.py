"""Synthesize a target camera view with the four-step sCM-NVS student."""

from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file
from torch import nn

from .camera_utils import load_scene
from .model import Student
from .vae import FrameVAE


REPO = "baegyuli/sCM-NVS"
REVISION = "0248bda4f7db7d64cf79fc14aa57d750aa04f782"
FILENAME = "scm_nvs.safetensors"


class SCMNVS(nn.Module):
    def __init__(self):
        super().__init__()
        self.student = Student()
        self.vae = FrameVAE()
        self.register_buffer("context", torch.empty(1, 512, 4096))

    @classmethod
    def from_pretrained(cls, checkpoint: Path | None = None):
        """Load the release checkpoint once and reuse it across target views."""
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(
            including_emulation=False
        ):
            raise RuntimeError("sCM-NVS requires a CUDA GPU with native BF16 support.")
        if checkpoint is None:
            checkpoint = hf_hub_download(repo_id=REPO, filename=FILENAME, revision=REVISION)
        with torch.device("meta"):
            model = cls()
        weights = load_file(checkpoint, device="cpu")
        if any(t.dtype != torch.bfloat16 for t in weights.values()):
            raise ValueError("Expected the BF16 sCM-NVS inference checkpoint")
        model.load_state_dict(weights, strict=True, assign=True)
        model.eval().requires_grad_(False).cuda()
        model.student.set_precision()
        return model

    def _condition(self, images, rays):
        images = images.to(self.context) / 127.5 - 1.0
        slots = [self.vae.encode(frame[None, :, None]) for frame in images]
        # The unobserved camera gets a zero image in normalized RGB space.
        slots.append(self.vae.encode(torch.zeros_like(images[:1, :, None])))
        latents = torch.cat(slots, dim=2)
        mask = torch.ones_like(latents[:, :4])
        mask[:, :, -1] = 0
        rays = rays.transpose(0, 1).unsqueeze(0).to(self.context)
        return torch.cat([mask, latents, rays], dim=1).contiguous()

    def generate(self, images: list[Path], poses_npz: Path, seed: int = 42) -> Image.Image:
        """Return the target RGB image. Image order must match camera rows 0 to 5."""
        return self.render(*load_scene(images, poses_npz), seed=seed)

    @torch.inference_mode()
    def render(self, frames: torch.Tensor, rays: torch.Tensor, seed: int = 42) -> Image.Image:
        """Render preprocessed tensors from camera_utils.load_scene."""
        # Use the same CUDA precision for the API and command line, then restore it.
        previous_tf32 = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
            with torch.backends.cudnn.flags(enabled=True, benchmark=True, allow_tf32=True):
                condition = self._condition(frames, rays)
                target = self.student.sample(condition, self.context, seed)
                frame = self.vae.decode(target.bfloat16())[0, :, 0].float().cpu()
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous_tf32
        if not torch.isfinite(frame).all():
            raise RuntimeError("Non-finite output. Check the input camera matrices.")
        rgb = ((frame.clamp(-1, 1) + 1) * 127.5).round().byte()
        return Image.fromarray(rgb.permute(1, 2, 0).numpy())
