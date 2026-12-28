from pathlib import Path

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


class ClipEncoder:
    def __init__(self, device: str):
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        if self.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable; use --device cpu or --device auto")
        if not all((CACHE / name).is_file() for name in ("open_clip_model.safetensors", "tokenizer.json")):
            snapshot_download(
                WEIGHT_REPO, revision=WEIGHT_REVISION, local_dir=CACHE,
                allow_patterns=["*.json", "open_clip_model.safetensors"],
            )
        # The folder holds the weights with their own preprocessing and tokenizer settings.
        source = f"local-dir:{CACHE}"
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(source, device=self.device)
        self.model.eval()
        self.tokenize = open_clip.get_tokenizer(source)

    @property
    def device_name(self) -> str:
        return torch.cuda.get_device_name() if self.device == "cuda" else "CPU"

    @torch.inference_mode()
    def encode_images(self, images: list[Image.Image]) -> np.ndarray:
        pixels = torch.stack([self.preprocess(image) for image in images]).to(self.device)
        features = self.model.encode_image(pixels)
        return normalize(features.float(), dim=-1).cpu().numpy()

    @torch.inference_mode()
    def encode_text(self, text: str) -> np.ndarray:
        tokens = self.tokenize([text]).to(self.device)
        features = self.model.encode_text(tokens)
        return normalize(features.float(), dim=-1).cpu().numpy()[0]
