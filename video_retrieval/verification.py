from dataclasses import dataclass
from collections.abc import Callable
from functools import partial
from math import isfinite
from unittest.mock import patch

import torch

from .checker import QUESTION, Checker
from .evidence import Evidence, EvidenceReader
from .ranking import Moment
from .telemetry import Telemetry


@dataclass(frozen=True)
class Check:
    question: str
    evidence: Evidence

    @classmethod
    def frame(cls, text: str, evidence: Evidence) -> "Check":
        return cls(QUESTION.format(request=text), evidence)


class Verifier(Checker):
    """The pinned Stage 3 checker with batched inputs and optional trial instrumentation."""

    def __init__(self, device: str):
        super().__init__(device)
        self.features: dict[tuple[int, int], tuple[tuple[int, ...], torch.Tensor, list[torch.Tensor]]] = {}

    def clear(self) -> None:
        self.features.clear()

    def _get_features(self, original, telemetry, reuse_key, pixels, grid):
        with telemetry.step("vision_features"):
            if reuse_key is None:
                return original(pixels, grid)
            width = int(grid[0].prod())
            grid_key = tuple(int(value) for value in grid[0])
            cached = self.features.get(reuse_key)
            if cached is not None and cached[0] == grid_key:
                _, first, first_deep = cached
                telemetry.reused_images += 1
            else:
                (first,), first_deep = original(pixels[:width], grid[:1])
                self.features[reuse_key] = (grid_key, first, first_deep)
            rest, rest_deep = original(pixels[width:], grid[1:])
            return (first, *rest), [torch.cat((a, b)) for a, b in zip(first_deep, rest_deep)]

    @torch.inference_mode()
    def score(self, checks: list[Check], telemetry: Telemetry, *, reuse: bool = False) -> list[float]:
        conversations = [[{
            "role": "user",
            "content": [
                *({"type": "image", "image": image} for image in check.evidence.images),
                {"type": "text", "text": check.question},
            ],
        }] for check in checks]
        with telemetry.step("feature_input_prep"):
            inputs = self.processor.apply_chat_template(
                conversations if len(checks) > 1 else conversations[0],
                tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
                padding=len(checks) > 1, padding_side="left",
            ).to(self.device)
            grid = inputs["image_grid_thw"]
            telemetry.images += grid.shape[0]
            telemetry.image_tokens += int(grid.prod(dim=1).sum().item()) // self.model.model.visual.spatial_merge_size**2
        key = checks[0].evidence.frame_key if reuse and len(checks) == 1 else None
        if len(checks) > 1 and not bool(inputs["attention_mask"][:, -1].all()):
            raise RuntimeError("checker batching requires left padding")
        model = self.model.model
        features = partial(self._get_features, model.get_image_features, telemetry, key)
        with patch.object(model, "get_image_features", features), telemetry.step("checker_forward"):
            probabilities = self.model(**inputs, logits_to_keep=1).logits[:, -1].float().softmax(-1).cpu()
        if self.device == "cuda":
            torch.cuda.empty_cache()
        yes = probabilities[:, self.yes].sum(dim=1).tolist()
        no = probabilities[:, self.no].sum(dim=1).tolist()
        return [a / (a + b) if isfinite(a + b) and a + b > 0 else 0.0 for a, b in zip(yes, no)]


@dataclass
class Verification:
    chances: list[list[float]]
    first_complete: bool = False
    best_passing: Moment | None = None
    best_score: float = -1.0

    def record(self, position: int, moment: Moment, score: float, threshold: float) -> None:
        self.chances[position].append(score)
        if score >= threshold and score > self.best_score:
            self.best_passing = moment
            self.best_score = score


def verify_moments(
    request: str, moments: list[Moment], reader: EvidenceReader,
    score: Callable[[list[Check]], list[float]], telemetry: Telemetry,
    state: Verification, *, first_threshold: float, second_threshold: float,
    side: int = 1280, batch: int = 1, stop_above: float = 2.0,
) -> Moment | None:
    for pass_number, threshold, views in (
        (1, first_threshold, slice(0, 1)), (2, second_threshold, slice(1, None)),
    ):
        jobs = [(position, moment, view) for position, moment in enumerate(moments) for view in moment.views[views]]
        with telemetry.step(f"checker_pass_{pass_number}"):
            for offset in range(0, len(jobs), batch):
                group = jobs[offset:offset + batch]
                with telemetry.step("read_and_prepare_frames"):
                    inputs = [Check.frame(request, reader.pair(moment.frame, view, side))
                              for _, moment, view in group]
                for (position, moment, _), chance in zip(group, score(inputs), strict=True):
                    state.record(position, moment, chance, threshold)
                if state.best_passing is not None and state.best_score >= stop_above:
                    return state.best_passing
        state.first_complete = True
        if state.best_passing is not None:
            return state.best_passing
    return None
