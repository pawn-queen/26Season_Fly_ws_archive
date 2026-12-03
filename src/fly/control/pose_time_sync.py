"""Match PX4 samples to image times without extrapolation or clock guessing.

PX4's DDS bridge has already translated ``timestamp_sample`` to the ROS clock
domain. This module deliberately does not estimate or apply another offset.
All time comparisons use integer nanoseconds; floating point is used only for
the interpolation fraction and geometry. The module has no ROS dependency.
"""

from collections import deque
from dataclasses import dataclass, replace
from bisect import bisect_left
from itertools import takewhile
import math
import threading


@dataclass(frozen=True)
class TimeContext:
    time_epoch: int = 0
    ned_epoch: int = 0
    attitude_epoch: int = 0


@dataclass(frozen=True)
class PositionSample:
    time_ns: int
    position: tuple
    velocity: tuple
    heading: float
    received_ns: int
    source: object = None
    xy_valid: bool = True
    z_valid: bool = True
    v_xy_valid: bool = True
    v_z_valid: bool = True
    heading_valid: bool = True


@dataclass(frozen=True)
class AttitudeSample:
    time_ns: int
    quaternion: tuple  # PX4 order: w, x, y, z; body FRD to local NED.
    received_ns: int
    source: object = None


@dataclass(frozen=True)
class SyncedPose:
    sample_ns: int
    position: tuple
    velocity: tuple
    quaternion: tuple
    roll: float
    pitch: float
    heading: float
    rotation: tuple | None
    position_support_ns: int
    attitude_support_ns: int
    position_received_ns: int
    attitude_received_ns: int
    source_position: object
    source_attitude: object
    position_sources: tuple
    attitude_sources: tuple
    context: TimeContext
    velocity_valid: bool
    heading_valid: bool


@dataclass(frozen=True)
class PoseMatch:
    pose: object = None
    reason: str = ""
    wait_for_future: bool = False


@dataclass(frozen=True)
class ClockJump:
    jumped: bool = False
    reason: str = ""
    delta_ns: int = 0


@dataclass(frozen=True)
class HistorySnapshot:
    positions: tuple
    attitudes: tuple
    context: TimeContext
    minimum_sample_ns: int
    max_support_ns: int


def _positive_timestamp(value):
    # bool is an int subclass, but is never a valid timestamp.
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def px4_sample_timestamp_ns(message):
    """Return the already bridged sample time, never publication/receive time."""
    value = getattr(message, "timestamp_sample", None)
    if not _positive_timestamp(value):
        return None
    return value * 1000


def _finite_tuple(values, size):
    try:
        result = tuple(float(value) for value in values)
    except (TypeError, ValueError, OverflowError):
        return None
    if len(result) != size or not all(math.isfinite(value) for value in result):
        return None
    return result


def _normalized_quaternion(values):
    quaternion = _finite_tuple(values, 4)
    if quaternion is None:
        return None
    scale = max(abs(value) for value in quaternion)
    if scale < 1e-12:
        return None
    # Scaling first also handles finite but extremely large malformed inputs
    # without overflowing a norm into infinity and creating a zero quaternion.
    scaled = tuple(value / scale for value in quaternion)
    norm = math.hypot(*scaled)
    return tuple(value / norm for value in scaled)


def position_sample_from_message(message, received_ns, *, require_heading=True):
    """Copy geometric values while retaining the unmodified ingress message."""
    time_ns = px4_sample_timestamp_ns(message)
    if time_ns is None:
        return None
    try:
        sample = PositionSample(
            time_ns=time_ns,
            position=(message.x, message.y, message.z),
            velocity=(message.vx, message.vy, message.vz),
            heading=message.heading,
            received_ns=received_ns,
            source=message,
            xy_valid=bool(getattr(message, "xy_valid", False)),
            z_valid=bool(getattr(message, "z_valid", False)),
            v_xy_valid=bool(getattr(message, "v_xy_valid", False)),
            v_z_valid=bool(getattr(message, "v_z_valid", False)),
            heading_valid=bool(getattr(message, "heading_good_for_control", False)),
        )
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None
    return _validated_position(sample, require_heading)


def attitude_sample_from_message(message, received_ns):
    """Only NED attitude samples can be composed with local-position heading."""
    time_ns = px4_sample_timestamp_ns(message)
    if time_ns is None or getattr(message, "pose_frame", None) != 1:
        return None
    quaternion = _normalized_quaternion(getattr(message, "q", None))
    if quaternion is None or not _positive_timestamp(received_ns):
        return None
    return AttitudeSample(time_ns, quaternion, received_ns, message)


def _validated_position(sample, require_heading):
    if not isinstance(sample, PositionSample):
        return None
    if not _positive_timestamp(sample.time_ns) or not _positive_timestamp(sample.received_ns):
        return None
    if not (sample.xy_valid and sample.z_valid):
        return None
    position = _finite_tuple(sample.position, 3)
    velocity = _finite_tuple(sample.velocity, 3)
    try:
        heading = float(sample.heading)
    except (TypeError, ValueError, OverflowError):
        return None
    heading_valid = sample.heading_valid and math.isfinite(heading)
    if position is None or velocity is None or (require_heading and not heading_valid):
        return None
    return replace(sample, position=position, velocity=velocity, heading=heading, heading_valid=heading_valid)


def _validated_attitude(sample):
    if not isinstance(sample, AttitudeSample):
        return None
    if not _positive_timestamp(sample.time_ns) or not _positive_timestamp(sample.received_ns):
        return None
    quaternion = _normalized_quaternion(sample.quaternion)
    return replace(sample, quaternion=quaternion) if quaternion is not None else None


def _support(samples, time_ns, max_support_ns, stream):
    if not samples:
        return None, PoseMatch(reason=stream + "_missing", wait_for_future=True)
    index = bisect_left(tuple(sample.time_ns for sample in samples), time_ns)
    if index < len(samples) and samples[index].time_ns == time_ns:
        return (samples[index], samples[index], 0.0), None
    if index == 0:
        return None, PoseMatch(reason=stream + "_before_history")
    if index == len(samples):
        return None, PoseMatch(reason=stream + "_needs_future", wait_for_future=True)
    left, right = samples[index - 1], samples[index]
    span = right.time_ns - left.time_ns
    if span > max_support_ns:
        return None, PoseMatch(reason=stream + "_support_too_wide")
    return (left, right, (time_ns - left.time_ns) / span), None


def _linear(left, right, fraction):
    return tuple(a + (b - a) * fraction for a, b in zip(left, right))


def _interpolate_heading(left, right, fraction):
    difference = math.atan2(math.sin(right - left), math.cos(right - left))
    heading = left + fraction * difference
    return math.atan2(math.sin(heading), math.cos(heading))


def _slerp(left, right, fraction):
    dot = sum(a * b for a, b in zip(left, right))
    if dot < 0.0:
        right = tuple(-value for value in right)
        dot = -dot
    dot = min(1.0, max(-1.0, dot))
    if dot > 0.9995:
        return _normalized_quaternion(_linear(left, right, fraction))
    angle = math.acos(dot)
    denominator = math.sin(angle)
    left_weight = math.sin((1.0 - fraction) * angle) / denominator
    right_weight = math.sin(fraction * angle) / denominator
    return _normalized_quaternion(tuple(
        left_weight * a + right_weight * b for a, b in zip(left, right)
    ))


def _roll_pitch(quaternion):
    w, x, y, z = quaternion
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(min(1.0, max(-1.0, 2.0 * (w * y - z * x))))
    return roll, pitch


def _rotation_xyz(roll, pitch, heading):
    sr, cr = math.sin(roll), math.cos(roll)
    sp, cp = math.sin(pitch), math.cos(pitch)
    sy, cy = math.sin(heading), math.cos(heading)
    return (
        (cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
        (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
        (-sp, cp * sr, cp * cr),
    )


def _match_snapshot(snapshot, time_ns, context=None, *, require_heading=True):
    if not _positive_timestamp(time_ns):
        return PoseMatch(reason="invalid_sample_time")
    if context is not None and context != snapshot.context:
        return PoseMatch(reason="context_changed")
    if time_ns < snapshot.minimum_sample_ns:
        return PoseMatch(reason="before_reference_boundary")
    position_support, position_failure = _support(
        snapshot.positions, time_ns, snapshot.max_support_ns, "position"
    )
    attitude_support, attitude_failure = _support(
        snapshot.attitudes, time_ns, snapshot.max_support_ns, "attitude"
    )
    failures = [failure for failure in (position_failure, attitude_failure) if failure]
    if failures:
        # A permanent failure in either stream cannot be repaired by waiting
        # for the other stream. In particular, do not extrapolate old frames.
        failure = next((item for item in failures if not item.wait_for_future), failures[0])
        return failure
    p0, p1, p_fraction = position_support
    q0, q1, q_fraction = attitude_support
    heading_valid = p0.heading_valid and p1.heading_valid
    if require_heading and not heading_valid:
        return PoseMatch(reason="heading_not_aligned")
    quaternion = _slerp(q0.quaternion, q1.quaternion, q_fraction)
    roll, pitch = _roll_pitch(quaternion)
    heading = _interpolate_heading(p0.heading, p1.heading, p_fraction) if heading_valid else math.nan
    p_nearest = p0 if p_fraction <= 0.5 else p1
    q_nearest = q0 if q_fraction <= 0.5 else q1
    return PoseMatch(pose=SyncedPose(
        sample_ns=time_ns,
        position=_linear(p0.position, p1.position, p_fraction),
        velocity=_linear(p0.velocity, p1.velocity, p_fraction),
        quaternion=quaternion,
        roll=roll,
        pitch=pitch,
        heading=heading,
        rotation=_rotation_xyz(roll, pitch, heading) if heading_valid else None,
        position_support_ns=p1.time_ns - p0.time_ns,
        attitude_support_ns=q1.time_ns - q0.time_ns,
        position_received_ns=max(p0.received_ns, p1.received_ns),
        attitude_received_ns=max(q0.received_ns, q1.received_ns),
        source_position=p_nearest.source,
        source_attitude=q_nearest.source,
        position_sources=(p0.source, p1.source),
        attitude_sources=(q0.source, q1.source),
        context=snapshot.context,
        velocity_valid=bool(p0.v_xy_valid and p0.v_z_valid and p1.v_xy_valid and p1.v_z_valid),
        heading_valid=heading_valid,
    ))


class PoseTimeSynchronizer:
    """Independent bounded sample histories, protected only while copying."""

    def __init__(self, max_history=400, max_support_ns=100_000_000):
        if not isinstance(max_history, int) or isinstance(max_history, bool) or max_history < 1:
            raise ValueError("max_history must be a positive integer")
        if not _positive_timestamp(max_support_ns):
            raise ValueError("max_support_ns must be a positive integer")
        self._lock = threading.Lock()
        self._positions = deque(maxlen=max_history)
        self._attitudes = deque(maxlen=max_history)
        self._context = TimeContext()
        self._minimum_sample_ns = 0
        # Callers may request a stricter tolerance; never weaken the 100 ms cap.
        self._max_support_ns = min(max_support_ns, 100_000_000)

    def reset(self, context, minimum_sample_ns=0):
        if not isinstance(context, TimeContext):
            raise TypeError("context must be TimeContext")
        if (not isinstance(minimum_sample_ns, int) or
                isinstance(minimum_sample_ns, bool) or minimum_sample_ns < 0):
            raise ValueError("minimum_sample_ns must be a nonnegative integer")
        with self._lock:
            self._context = context
            self._minimum_sample_ns = minimum_sample_ns
            self._positions.clear()
            self._attitudes.clear()

    def add_position(self, sample, context=None, *, require_heading=True):
        sample = _validated_position(sample, require_heading)
        if sample is None:
            return False
        with self._lock:
            if context is not None and context != self._context:
                return False
            if sample.time_ns < self._minimum_sample_ns:
                return False
            if self._positions and sample.time_ns <= self._positions[-1].time_ns:
                return False
            self._positions.append(sample)
        return True

    def add_attitude(self, sample, context=None):
        sample = _validated_attitude(sample)
        if sample is None:
            return False
        with self._lock:
            if context is not None and context != self._context:
                return False
            if sample.time_ns < self._minimum_sample_ns:
                return False
            if self._attitudes and sample.time_ns <= self._attitudes[-1].time_ns:
                return False
            self._attitudes.append(sample)
        return True

    def snapshot(self, max_sample_ns=None):
        with self._lock:
            snapshot = HistorySnapshot(
                tuple(self._positions), tuple(self._attitudes), self._context,
                self._minimum_sample_ns, self._max_support_ns,
            )
        if max_sample_ns is None:
            return snapshot
        # DDS samples may reach ROS before the next Gazebo /clock message.
        # Defer them until simulation time reaches their original timestamp.
        return replace(
            snapshot,
            positions=tuple(takewhile(lambda sample: sample.time_ns <= max_sample_ns, snapshot.positions)),
            attitudes=tuple(takewhile(lambda sample: sample.time_ns <= max_sample_ns, snapshot.attitudes)),
        )

    def match(self, time_ns, context=None, *, max_sample_ns=None):
        return _match_snapshot(self.snapshot(max_sample_ns), time_ns, context)

    def latest_common(self, context=None, *, max_sample_ns=None, require_heading=True):
        snapshot = self.snapshot(max_sample_ns)
        if context is not None and context != snapshot.context:
            return PoseMatch(reason="context_changed")
        if not snapshot.positions:
            return PoseMatch(reason="position_missing", wait_for_future=True)
        if not snapshot.attitudes:
            return PoseMatch(reason="attitude_missing", wait_for_future=True)
        latest_ns = min(snapshot.positions[-1].time_ns, snapshot.attitudes[-1].time_ns)
        return _match_snapshot(snapshot, latest_ns, context, require_heading=require_heading)


class ClockJumpDetector:
    """Detect wall-clock steps independently of callback arrival jitter.

    A wrong but stable calendar date, including a positive time in 1970, is not
    a jump. In simulated time, normal changes of rate and pauses are allowed;
    backwards time or a change of clock source still invalidate histories.
    """

    def __init__(self, threshold_ns=50_000_000):
        if not _positive_timestamp(threshold_ns):
            raise ValueError("threshold_ns must be a positive integer")
        self._threshold_ns = threshold_ns
        self._lock = threading.Lock()
        self._previous = None

    def observe(self, ros_ns, monotonic_ns, use_sim_time=False, clock_source=None):
        if (not isinstance(ros_ns, int) or isinstance(ros_ns, bool) or ros_ns < 0 or
                not isinstance(monotonic_ns, int) or isinstance(monotonic_ns, bool) or
                monotonic_ns < 0):
            raise ValueError("clock values must be nonnegative integer nanoseconds")
        current = (ros_ns, monotonic_ns, bool(use_sim_time), clock_source)
        with self._lock:
            previous = self._previous
            self._previous = current
        if previous is None:
            return ClockJump()
        previous_ros, previous_monotonic, previous_sim, previous_source = previous
        ros_delta = ros_ns - previous_ros
        monotonic_delta = monotonic_ns - previous_monotonic
        discrepancy = ros_delta - monotonic_delta
        if previous_source != clock_source or previous_sim != bool(use_sim_time):
            return ClockJump(True, "clock_source_changed", discrepancy)
        if monotonic_delta < 0:
            return ClockJump(True, "monotonic_time_reversed", discrepancy)
        if ros_delta < 0:
            return ClockJump(True, "ros_time_reversed", discrepancy)
        if not use_sim_time and abs(discrepancy) > self._threshold_ns:
            return ClockJump(True, "ros_time_step", discrepancy)
        return ClockJump()
