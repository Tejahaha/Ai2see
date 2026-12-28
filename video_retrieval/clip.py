from pathlib import Path

from huggingface_hub import hf_hub_download
import numpy as np
import open_clip
from PIL import Image
import torch
from torch.nn.functional import normalize


MODEL = "ViT-B-32-quickgelu"
WEIGHTS = "openai"
WEIGHT_REPO = "timm/vit_base_patch32_clip_224.openai"
WEIGHT_REVISION = "a6f597a30f7b82c51704746581f9a4e41421e878"
CACHE = Path(__file__).resolve().parents[1] / "artifacts" / "models"


class ClipEncoder:
    def __init__(self, device: str):
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        if self.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable; use --device cpu or --device auto")
        weights = CACHE / "open_clip_model.safetensors"
        if not weights.is_file():
            weights = hf_hub_download(
                WEIGHT_REPO, filename="open_clip_model.safetensors", revision=WEIGHT_REVISION,
                local_dir=CACHE,
            )
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            MODEL, pretrained=str(weights), device=self.device,
        )
        self.model.eval()
        self.tokenize = open_clip.get_tokenizer(MODEL)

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
