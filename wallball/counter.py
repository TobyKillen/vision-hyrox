"""Rep metrics and the calibrated wall-ball movement state machine."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
from statistics import median


class RepState(str, Enum):
    """Observable phases of a wall-ball squat repetition."""

    CALIBRATING = "STAND TALL — CALIBRATING"
    READY = "READY"
    DESCENDING = "DESCENDING"
    DEPTH = "DEPTH OK"
    ASCENDING = "ASCENDING — STAND TALL"


@dataclass(frozen=True)
class CounterConfig:
    """Thresholds controlling calibration, smoothing, and depth validation."""

    calibration_frames: int = 12
    smoothing_window: int = 3
    depth_frames: int = 2
    standing_frames: int = 4
    pose_lost_reset_frames: int = 30
    min_visibility: float = 0.50
    standing_knee_angle: float = 155.0
    standing_hip_angle: float = 145.0
    descent_knee_angle: float = 145.0
    depth_knee_angle: float = 110.0
    depth_hip_angle: float = 105.0
    hip_crease_ratio: float = 0.24
    depth_margin_ratio: float = 0.0
    min_descent_ratio: float = 0.12


@dataclass(frozen=True)
class RepMetrics:
    """Normalised pose measurements for one video frame."""

    hip_y: float
    knee_y: float
    shoulder_y: float
    wrist_y: float
    knee_angle: float
    hip_angle: float
    visibility: float
    target_hit: bool = False
    thigh_length: float = 0.20
    torso_length: float = 0.25
    in_frame: bool = True


class WallBallCounter:
    """Body-relative, temporally smoothed side-on squat-depth counter."""

    def __init__(self, config: CounterConfig | None = None) -> None:
        """Create a fresh, uncalibrated counter."""
        self.config = config or CounterConfig()
        self.state = RepState.CALIBRATING
        self.reps = 0
        self.guidance = "Stand tall and hold still"
        self.depth_score = -1.0
        self.calibration_progress = 0.0
        self.smoothed: RepMetrics | None = None
        self._history: deque[RepMetrics] = deque(maxlen=self.config.smoothing_window)
        self._calibration: list[RepMetrics] = []
        self._standing_hip_y: float | None = None
        self._standing_frames = 0
        self._depth_frames = 0
        self._lost_frames = 0
        self._lowest_hip_y = 0.0

    def reset(self) -> None:
        """Clear the session count and restart standing calibration."""
        self.__init__(self.config)

    def _valid(self, m: RepMetrics | None) -> bool:
        return bool(m and m.visibility >= self.config.min_visibility and m.in_frame)

    def _standing(self, m: RepMetrics) -> bool:
        return (
            m.knee_angle >= self.config.standing_knee_angle
            and m.hip_angle >= self.config.standing_hip_angle
            and m.hip_y < m.knee_y
        )

    def _smooth(self) -> RepMetrics:
        fields = (
            "hip_y",
            "knee_y",
            "shoulder_y",
            "wrist_y",
            "knee_angle",
            "hip_angle",
            "visibility",
            "thigh_length",
            "torso_length",
        )
        values = {name: median(getattr(x, name) for x in self._history) for name in fields}
        latest = self._history[-1]
        return RepMetrics(**values, target_hit=latest.target_hit, in_frame=all(x.in_frame for x in self._history))

    def _at_depth(self, m: RepMetrics) -> bool:
        crease_y = m.hip_y + self.config.hip_crease_ratio * m.thigh_length
        required_y = m.knee_y + self.config.depth_margin_ratio * m.thigh_length
        self.depth_score = (crease_y - required_y) / max(m.thigh_length, 1e-4)
        return (
            self.depth_score >= 0
            and m.knee_angle <= self.config.depth_knee_angle
            and m.hip_angle <= self.config.depth_hip_angle
        )

    def _finish_calibration(self) -> None:
        self._standing_hip_y = median(x.hip_y for x in self._calibration)
        self.state = RepState.READY
        self.calibration_progress = 1.0
        self.guidance = "Begin your squat"
        self._history.clear()

    def update(self, raw: RepMetrics | None) -> bool:
        """Process one frame, returning ``True`` exactly once per valid rep."""
        if not self._valid(raw):
            self._lost_frames += 1
            self.guidance = "Keep your full side profile in frame"
            if self.state == RepState.CALIBRATING:
                self._calibration.clear()
                self.calibration_progress = 0.0
            if self._lost_frames >= self.config.pose_lost_reset_frames:
                self._history.clear()
            return False

        assert raw is not None
        self._lost_frames = 0
        if self.state == RepState.CALIBRATING:
            if self._standing(raw):
                self._calibration.append(raw)
                self.calibration_progress = min(1.0, len(self._calibration) / self.config.calibration_frames)
                self.guidance = f"Hold still: {int(self.calibration_progress * 100)}%"
                if len(self._calibration) >= self.config.calibration_frames:
                    self._finish_calibration()
            else:
                self._calibration.clear()
                self.calibration_progress = 0.0
                self.guidance = "Stand fully upright to calibrate"
            return False

        self._history.append(raw)
        if len(self._history) < self.config.smoothing_window:
            self.guidance = "Tracking movement…"
            return False
        m = self.smoothed = self._smooth()
        standing = self._standing(m)
        at_depth = self._at_depth(m)
        thigh = max(m.thigh_length, 1e-4)
        descent = 0.0 if self._standing_hip_y is None else (m.hip_y - self._standing_hip_y) / thigh

        if self.state == RepState.READY:
            if standing:
                assert self._standing_hip_y is not None
                self._standing_hip_y = 0.98 * self._standing_hip_y + 0.02 * m.hip_y
                self.guidance = "Begin your squat"
            elif descent >= self.config.min_descent_ratio and m.knee_angle <= self.config.descent_knee_angle:
                self.state = RepState.DESCENDING
                self._lowest_hip_y = m.hip_y
                self.guidance = "Keep going"

        elif self.state == RepState.DESCENDING:
            self._lowest_hip_y = max(self._lowest_hip_y, m.hip_y)
            if standing:
                self.state = RepState.READY
                self._depth_frames = 0
                self.guidance = "No rep — squat deeper"
            elif at_depth:
                self._depth_frames += 1
                self.guidance = "Depth reached"
                if self._depth_frames >= self.config.depth_frames:
                    self.reps += 1
                    self.state = RepState.DEPTH
                    self._depth_frames = 0
                    return True
            else:
                self._depth_frames = 0
                self.guidance = "Keep going"

        elif self.state == RepState.DEPTH:
            self.guidance = "Stand tall"
            if not at_depth and m.hip_y < self._lowest_hip_y - 0.02 * thigh:
                self.state = RepState.ASCENDING

        elif self.state == RepState.ASCENDING:
            self.guidance = "Stand tall to reset"
            if standing:
                self._standing_frames += 1
                if self._standing_frames >= self.config.standing_frames:
                    self.state = RepState.READY
                    self._standing_frames = 0
                    self.guidance = "Begin your squat"
            else:
                self._standing_frames = 0
        return False

    def is_at_depth(self) -> bool:
        """Return whether the latest smoothed pose satisfies depth rules."""
        return bool(self.smoothed and self._at_depth(self.smoothed))
