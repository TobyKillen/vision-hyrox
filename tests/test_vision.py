"""Unit tests for pose geometry and defensive input validation."""

import numpy as np
import pytest

from wallball.vision import PoseEstimator, angle


def test_angle_returns_right_angle() -> None:
    """Three perpendicular points should produce a 90-degree angle."""
    assert angle((1.0, 0.0), (0.0, 0.0), (0.0, 1.0)) == pytest.approx(90.0)


def test_angle_handles_degenerate_limb() -> None:
    """Coincident points should not cause division by zero."""
    assert angle((0.0, 0.0), (0.0, 0.0), (1.0, 1.0)) == 0.0


def test_pose_estimator_rejects_empty_frame() -> None:
    """Invalid input should fail clearly before native pose processing."""
    estimator = PoseEstimator(complexity=0)
    try:
        with pytest.raises(ValueError, match="non-empty"):
            estimator.process(np.empty((0, 0, 3), dtype=np.uint8))
    finally:
        estimator.close()


def test_pose_estimator_rejects_invalid_complexity() -> None:
    """Unsupported MediaPipe complexity levels should be rejected."""
    with pytest.raises(ValueError, match="complexity"):
        PoseEstimator(complexity=4)
