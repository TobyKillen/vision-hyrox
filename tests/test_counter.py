"""Unit tests for calibration and repetition state transitions."""

from wallball import CounterConfig, RepMetrics, RepState, WallBallCounter

CFG = CounterConfig(calibration_frames=3, smoothing_window=3, depth_frames=2, standing_frames=2)


def frame(*, hip=0.42, knee=0.64, knee_angle=175, hip_angle=170, thigh=0.22, visibility=0.95, in_frame=True):
    """Build a synthetic pose frame with useful standing defaults."""
    return RepMetrics(hip, knee, 0.22, 0.45, knee_angle, hip_angle, visibility, thigh_length=thigh, in_frame=in_frame)


def feed(counter, value, count):
    """Feed the same synthetic pose into a counter repeatedly."""
    return [counter.update(value) for _ in range(count)]


def calibrated_counter():
    """Return a counter calibrated with three standing frames."""
    counter = WallBallCounter(CFG)
    feed(counter, frame(), 3)
    assert counter.state == RepState.READY
    return counter


def perform_rep(counter):
    """Feed a complete descending and deep-squat sequence."""
    feed(counter, frame(hip=0.52, knee_angle=125, hip_angle=115), 4)
    return feed(counter, frame(hip=0.64, knee=0.64, knee_angle=75, hip_angle=70), 5)


def test_calibrates_from_consecutive_standing_frames():
    """Consecutive upright poses should complete calibration."""
    counter = WallBallCounter(CFG)
    feed(counter, frame(), 2)
    assert counter.state == RepState.CALIBRATING
    assert 0 < counter.calibration_progress < 1
    counter.update(frame())
    assert counter.state == RepState.READY


def test_invalid_pose_restarts_calibration():
    """A clipped body should invalidate an incomplete calibration."""
    counter = WallBallCounter(CFG)
    feed(counter, frame(), 2)
    counter.update(frame(in_frame=False))
    assert counter.calibration_progress == 0
    assert counter.state == RepState.CALIBRATING


def test_deep_squat_counts_once():
    """Sustained depth should emit exactly one count event."""
    counter = calibrated_counter()
    results = perform_rep(counter)
    assert any(results)
    assert counter.reps == 1
    assert counter.state == RepState.DEPTH
    feed(counter, frame(hip=0.64, knee=0.64, knee_angle=75, hip_angle=70), 10)
    assert counter.reps == 1


def test_shallow_squat_is_rejected():
    """A partial squat should return to ready without a count."""
    counter = calibrated_counter()
    feed(counter, frame(hip=0.52, knee_angle=125, hip_angle=115), 8)
    feed(counter, frame(), 6)
    assert counter.reps == 0
    assert counter.state == RepState.READY


def test_requires_standing_reset_before_second_rep():
    """Remaining flexed must not allow a duplicate repetition."""
    counter = calibrated_counter()
    perform_rep(counter)
    feed(counter, frame(hip=0.55, knee_angle=120, hip_angle=110), 10)
    perform_rep(counter)
    assert counter.reps == 1
    feed(counter, frame(), 8)
    assert counter.state == RepState.READY
    perform_rep(counter)
    assert counter.reps == 2


def test_depth_is_body_relative_at_different_scales():
    """Equivalent poses should count at different image scales."""
    close = calibrated_counter()
    far = WallBallCounter(CFG)
    feed(far, frame(hip=0.30, knee=0.41, thigh=0.11), 3)
    feed(close, frame(hip=0.52, knee_angle=125, hip_angle=115), 4)
    feed(far, frame(hip=0.35, knee=0.41, thigh=0.11, knee_angle=125, hip_angle=115), 4)
    feed(close, frame(hip=0.64, knee=0.64, thigh=0.22, knee_angle=75, hip_angle=70), 5)
    feed(far, frame(hip=0.41, knee=0.41, thigh=0.11, knee_angle=75, hip_angle=70), 5)
    assert close.reps == far.reps == 1
