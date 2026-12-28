from pathlib import Path
import sys

from huggingface_hub import snapshot_download
import numpy as np
import open_clip
from PIL import Image
import torch
from torch.nn.functional import normalize


MODEL = "ViT-B-32-SigLIP2-256"
WEIGHTS = "webli"
WEIGHT_REPO = "timm/ViT-B-32-SigLIP2-256"
WEIGHT_REVISION = "cd1efb47643f2794413dd79ef24397c175032780"
EMBEDDING_SIZE = 768
CACHE = Path(__file__).resolve().parents[1] / "artifacts" / "models" / MODEL

# A larger model that sees each frame as two big squares. It ranks frames; the model above also picks the close-ups.
FRAME_MODEL = "PE-Core-L-14-336"
FRAME_WEIGHT_REVISION = "8eff41b3f687e50a323662c2dda5eb3588c6dd35"
FRAME_EMBEDDING_SIZE = 1024


class ClipEncoder:
    repo, revision, cache = WEIGHT_REPO, WEIGHT_REVISION, CACHE
    files = ("open_clip_model.safetensors", "tokenizer.json")
    download = "1.5 GB"
    precision, dtype = "fp32", torch.float32

    def __init__(self, device: str):
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        if self.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable; use --device cpu or --device auto")
        if not all((self.cache / name).is_file() for name in self.files):
            print(f"Downloading {self.cache.name}, {self.download}. This happens once.", file=sys.stderr, flush=True)
            snapshot_download(
                self.repo, revision=self.revision, local_dir=self.cache,
                allow_patterns=["*.json", "open_clip_model.safetensors"],
            )
        # The folder holds the weights with their own preprocessing and tokenizer settings.
        source = f"local-dir:{self.cache}"
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            source, device=self.device, precision=self.precision,
        )
        self.model.eval()
        self.tokenize = open_clip.get_tokenizer(source)

    @property
    def device_name(self) -> str:
        return torch.cuda.get_device_name() if self.device == "cuda" else "CPU"

    @torch.inference_mode()
    def encode_images(self, images: list[Image.Image]) -> np.ndarray:
        pixels = torch.stack([self.preprocess(image) for image in images]).to(self.device, self.dtype)
        features = self.model.encode_image(pixels)
        return normalize(features.float(), dim=-1).cpu().numpy()

    @torch.inference_mode()
    def encode_text(self, text: str) -> np.ndarray:
        tokens = self.tokenize([text]).to(self.device)
        features = self.model.encode_text(tokens)
        return normalize(features.float(), dim=-1).cpu().numpy()[0]


class FrameEncoder(ClipEncoder):
    repo, revision, cache = f"timm/{FRAME_MODEL}", FRAME_WEIGHT_REVISION, CACHE.parent / FRAME_MODEL
    files = ("open_clip_model.safetensors", "open_clip_config.json")
    download = "2.7 GB"
    precision, dtype = "bf16", torch.bfloat16  # Half the memory, and almost twice as fast on the CPU.
