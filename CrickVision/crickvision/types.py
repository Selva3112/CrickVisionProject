"""Typed observations shared by the CrickVision pipeline."""
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Detection:
    label: str
    xyxy: tuple[float, float, float, float]
    confidence: float
    source: str = "full_frame"

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.xyxy
        return ((x1 + x2) / 2, (y1 + y2) / 2)


@dataclass
class TrackPoint:
    track_id: str
    x: float
    y: float
    confidence: Optional[float]
    status: str  # observed | predicted (never conflate the two)
    box: tuple[float, float, float, float]
    source: str = "tracker"
    gap_frames: int = 0


@dataclass
class PoseObservation:
    # Landmarks map landmark-name to (pixel x, pixel y, visibility).
    landmarks: dict[str, tuple[float, float, float]] = field(default_factory=dict)


@dataclass
class EventHypothesis:
    kind: str
    frame: int
    time_s: float
    segment_id: int
    confidence: float
    evidence: str
    status: str = "candidate_not_verified"

    def to_dict(self):
        return vars(self).copy()
