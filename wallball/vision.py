"""MediaPipe-based, single-athlete side-on pose measurement."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np

from .counter import RepMetrics


@dataclass
class PoseFrame:
    """Pose measurements and drawable pixel coordinates for one frame."""

    metrics: RepMetrics | None
    points: dict[str, tuple[int, int]]
    side: str = ""


def angle(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
    """Return the interior angle ABC in degrees, or zero for a degenerate limb."""
    ba = (a[0] - b[0], a[1] - b[1])
    bc = (c[0] - b[0], c[1] - b[1])
    denom = math.hypot(*ba) * math.hypot(*bc)
    if denom == 0:
        return 0.0
    cosine = max(-1.0, min(1.0, (ba[0] * bc[0] + ba[1] * bc[1]) / denom))
    return math.degrees(math.acos(cosine))


class PoseEstimator:
    """Estimate the most visible side of one athlete with MediaPipe Pose."""

    def __init__(self, complexity: int = 1) -> None:
        """Initialise the pose model at MediaPipe complexity level 0–2."""
        if complexity not in (0, 1, 2):
            raise ValueError("complexity must be 0, 1, or 2")
        self._pose = mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=complexity,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=0.55,
            min_tracking_confidence=0.55,
        )

    def close(self) -> None:
        """Release native MediaPipe resources."""
        self._pose.close()

    def process(self, frame: np.ndarray, target_hit: bool = False) -> PoseFrame:
        """Measure a BGR image; return an empty pose when no athlete is found."""
        if frame is None or frame.size == 0:
            raise ValueError("frame must be a non-empty BGR image")
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("frame must have shape (height, width, 3)")
        height, width = frame.shape[:2]
        result = self._pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if not result.pose_landmarks:
            return PoseFrame(None, {})

        lm = result.pose_landmarks.landmark
        P = mp.solutions.pose.PoseLandmark
        sides = {
            "LEFT": (P.LEFT_SHOULDER, P.LEFT_HIP, P.LEFT_KNEE, P.LEFT_ANKLE, P.LEFT_WRIST),
            "RIGHT": (P.RIGHT_SHOULDER, P.RIGHT_HIP, P.RIGHT_KNEE, P.RIGHT_ANKLE, P.RIGHT_WRIST),
        }
        # The camera-facing side is usually the more reliably visible chain.
        side, ids = max(sides.items(), key=lambda item: sum(lm[i].visibility for i in item[1][:4]))
        shoulder_i, hip_i, knee_i, ankle_i, wrist_i = ids
        selected = [lm[i] for i in ids]
        body_chain = selected[:4]
        visibility = min(p.visibility for p in body_chain)

        def xy(i: int) -> tuple[float, float]:
            return lm[i].x, lm[i].y

        shoulder, hip, knee, ankle, wrist = map(xy, ids)
        left_wrist, right_wrist = xy(P.LEFT_WRIST), xy(P.RIGHT_WRIST)
        both_wrists_reliable = min(lm[P.LEFT_WRIST].visibility, lm[P.RIGHT_WRIST].visibility) >= 0.30
        # max(y) is the lower hand because image Y increases downward. When
        # both hands are visible this requires both to clear the throw height.
        throw_wrist_y = max(left_wrist[1], right_wrist[1]) if both_wrists_reliable else wrist[1]
        thigh_length = math.dist(hip, knee)
        torso_length = math.dist(shoulder, hip)
        in_frame = all(0.02 <= p.x <= 0.98 and 0.02 <= p.y <= 0.98 for p in body_chain)
        metrics = RepMetrics(
            hip_y=hip[1],
            knee_y=knee[1],
            shoulder_y=shoulder[1],
            wrist_y=throw_wrist_y,
            knee_angle=angle(hip, knee, ankle),
            hip_angle=angle(shoulder, hip, knee),
            visibility=visibility,
            target_hit=target_hit,
            thigh_length=thigh_length,
            torso_length=torso_length,
            in_frame=in_frame,
        )
        points = {
            name: (int(point[0] * width), int(point[1] * height))
            for name, point in zip(
                ("shoulder", "hip", "knee", "ankle", "wrist"),
                (shoulder, hip, knee, ankle, wrist),
                strict=True,
            )
        }
        return PoseFrame(metrics, points, side)
