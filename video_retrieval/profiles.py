from dataclasses import dataclass

from .checker import MIN_YES, MIN_YES_THREE_CLOSE_UPS


@dataclass(frozen=True)
class SearchProfile:
    name: str
    temporal: bool
    first_threshold: float = MIN_YES
    second_threshold: float = MIN_YES_THREE_CLOSE_UPS
    full_side: int = 1280
    motion_side: int = 896
    condition_probes: int = 4
    condition_threshold: float = 0.88
    motion_threshold: float = 0.86
    absence_threshold: float = 0.5  # Not visible: the checker answers no. Presence keeps its higher bar.
    pair_checks: int = 3  # Likely frames to compare with a confirmed condition.
    appearance_reach_s: float = 15  # How far from the action to look for the clothing.
    extra_moments: int = 0  # From the frame model, checked only when the first five fail.
    front_share: float = 0.5  # Part of the narrower box that must overlap for "in front of".
    front_reach_s: float = 3
    front_frames: int = 8
    improvement: str = "off"


STAGE3 = SearchProfile("stage3", temporal=False)
STAGE4_IMPROVEMENT = "reuse"
STAGE4 = SearchProfile("stage4", temporal=True, extra_moments=3, improvement=STAGE4_IMPROVEMENT)
PROFILES = {profile.name: profile for profile in (STAGE3, STAGE4)}
