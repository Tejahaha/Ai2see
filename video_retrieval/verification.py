from dataclasses import dataclass
from collections.abc import Callable
from functools import partial
from math import isfinite
import re
from unittest.mock import patch

from PIL import Image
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


    @torch.inference_mode()
    def locate(self, what: str, image: Image.Image) -> tuple[int, int, int, int] | None:
        """Return the box of an object in thousandths of the image width and height."""
        start = '{"bbox_2d": ['
        text = self.processor.apply_chat_template([{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": f"Locate {what} in the image. Output the bounding box in JSON format like "
                                     '{"bbox_2d": [x1, y1, x2, y2]}.'},
        ]}], tokenize=False, add_generation_prompt=True) + start
        inputs = self.processor(text=[text], images=[image], return_tensors="pt").to(self.device)
        output = self.model.generate(**inputs, max_new_tokens=24, do_sample=False)
        reply = self.processor.tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        match = re.match(r"\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+)", reply)
        if match is None:
            return None
        left, top, right, bottom = map(int, match.groups())
        return (left, top, right, bottom) if left < right <= 1000 and top < bottom <= 1000 else None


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
    settle: Callable[[Moment, bool], Moment | None] | None = None, first: int | None = None,
) -> Moment | None:
    """Return the best passing moment. `settle` may move it to a nearby frame or turn it down.

    The moments after the `first` ones get their first look only when none of those passes.
    """
    everything = range(len(moments))
    turned_down: list[int] = []
    for pass_number, threshold, views, positions in (
        (1, first_threshold, slice(0, 1), everything[:first]),
        (1, first_threshold, slice(0, 1), everything[first:] if first else ()),
        (2, second_threshold, slice(1, None), everything),
    ):
        jobs = [(position, moments[position], view) for position in positions for view in moments[position].views[views]]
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
        if settle is None:
            if state.best_passing is not None:
                return state.best_passing
            continue
        passing = sorted(((max(chances), position) for position, chances in enumerate(state.chances)
                          if chances and max(chances) >= threshold), key=lambda item: (-item[0], item[1]))
        for _, position in passing:
            if position not in turned_down:
                settled = settle(moments[position], False)
                if settled is not None:
                    return settled
                turned_down.append(position)
        state.best_passing, state.best_score = None, -1.0
    # Every passing frame itself comes before the frames around them.
    for position in turned_down:
        settled = settle(moments[position], True)
        if settled is not None:
            return settled
    return None
