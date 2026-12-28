from pathlib import Path
import sys

from huggingface_hub import snapshot_download
from PIL import Image
import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration


REPO = "Qwen/Qwen3-VL-2B-Instruct"
REVISION = "89644892e4d85e24eaac8bacfd4f463576704203"
CACHE = Path(__file__).resolve().parents[1] / "artifacts" / "models" / "Qwen3-VL-2B-Instruct"
# The wording, the images and the thresholds belong together. They were chosen on the Stage 3 calibration queries only.
QUESTION = (
    "The first image is a video frame. The second image is a closer crop of the same frame.\n"
    "Request: {request}\n"
    "Is every object, color, action and place in this request clearly visible? Answer yes or no."
)
MIN_YES = 0.8940
MIN_YES_THREE_CLOSE_UPS = 0.9402  # Higher, because the best of three close-ups scores higher by chance.
GPU_BYTES = 6e9


class Checker:
    """Asks a small vision model whether a frame shows everything in a request."""

    def __init__(self, device: str):
        if device == "auto":
            # A model that does not fit is slower on the GPU than on the CPU, or fails.
            torch.cuda.empty_cache()
            fits = torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= GPU_BYTES
            device = "cuda" if fits else "cpu"
        self.device = device
        if not all((CACHE / name).is_file() for name in ("model.safetensors", "tokenizer.json")):
            print("Downloading the checker, 4.3 GB. This happens once.", file=sys.stderr, flush=True)
            snapshot_download(
                REPO, revision=REVISION, local_dir=CACHE, allow_patterns=["*.json", "merges.txt", "model.safetensors"],
            )
        self.processor = AutoProcessor.from_pretrained(CACHE)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(CACHE, dtype=torch.bfloat16).to(device).eval()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        encode = self.processor.tokenizer.encode
        self.yes, self.no = (
            [encode(form, add_special_tokens=False)[0] for form in (word, word.lower(), f" {word}", f" {word.lower()}")]
            for word in ("Yes", "No")
        )

    @property
    def peak_gpu_gb(self) -> float | None:
        return torch.cuda.max_memory_reserved() / 1e9 if self.device == "cuda" else None

    @torch.inference_mode()
    def chance_of_yes(self, request: str, *images: Image.Image) -> float:
        """Return P(yes) / (P(yes) + P(no)) for the first word of the reply."""
        content = [
            *({"type": "image", "image": image} for image in images),
            {"type": "text", "text": QUESTION.format(request=request)},
        ]
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        ).to(self.device)
        chances = self.model(**inputs, logits_to_keep=1).logits[0, -1].float().softmax(-1).cpu()
        if self.device == "cuda":
            torch.cuda.empty_cache()  # Frames differ in size, so kept memory would pile up.
        yes, no = float(chances[self.yes].sum()), float(chances[self.no].sum())
        return yes / (yes + no) if yes + no > 0 else 0.0  # An unusable result counts as no.
