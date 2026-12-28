"""Pass independently identified frames or image regions through the unchanged Stage 3 checker."""

from argparse import ArgumentParser
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from main import write_json
from video_retrieval.clip import ClipEncoder
from video_retrieval.evidence import Evidence, EvidenceReader
from video_retrieval.ranking import Timeline
from video_retrieval.retrieval import FrameIndex, read_queries
from video_retrieval.telemetry import Telemetry
from video_retrieval.verification import Check, Verifier


RANK_ORACLES = (
    ("Q11", "V4", 26.5, 35.0),
    ("Q12", "V3", 43.0, 46.5),
)
IMAGE_ORACLES = (
    ("Q05", "V2", 49.5, (0.44, 0.45, 0.74, 0.90)),
    ("Q19", "V4", 51.0, (0.40, 0.35, 0.75, 0.91)),
)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    queries = {row["id"]: row["text"] for row in read_queries(
        Path(__file__).resolve().parents[1] / "submission/stage3/queries.json",
    )}
    index = FrameIndex.load(args.index)
    timeline, reader = Timeline(index), EvidenceReader(index)
    encoder = ClipEncoder(args.device)
    rank_probes = []
    for query, video, start, end in RANK_ORACLES:
        ranking = timeline.rank(encoder.encode_text(queries[query]))
        valid = [frame for frame in timeline.by_video[video] if start <= timeline.times[frame] <= end]
        frame = max(valid, key=lambda row: ranking.scores[row])
        rank_probes.append((query, ranking.moment(frame)))
    del encoder
    verifier = Verifier(args.device)
    telemetry = Telemetry(args.device == "cuda")
    result = {"rank_oracle": [], "crop_oracle": []}
    for query, moment in rank_probes:
        chances = [verifier.score([Check.frame(queries[query], reader.pair(moment.frame, view, 1280))], telemetry)[0]
                   for view in moment.views]
        result["rank_oracle"].append({"id": query, **moment.evidence(), "chances": chances,
                                      "passes_stage3": chances[0] >= 0.894 or max(chances) >= 0.9402})
        write_json(args.out, result)
    for query, video, seconds, region in IMAGE_ORACLES:
        frame = next(int(frame) for frame in timeline.by_video[video] if timeline.times[frame] == seconds)
        image = index.frame_image(frame)
        crop = image.crop(tuple(round(edge * (image.width if i % 2 == 0 else image.height))
                                for i, edge in enumerate(region)))
        image.thumbnail((1280, 1280))
        chance = verifier.score([Check.frame(queries[query], Evidence((image, crop)))], telemetry)[0]
        result["crop_oracle"].append({"id": query, "video_id": video, "time_s": seconds,
                                      "region_fraction": region, "checker_score": chance, "passes_stage3": chance >= 0.894})
        write_json(args.out, result)


if __name__ == "__main__":
    main()
