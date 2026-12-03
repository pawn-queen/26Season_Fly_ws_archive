"""Replay controller decisions without opening cameras or publishing flight commands."""

import ast
from enum import Enum
from io import StringIO
import math
from pathlib import Path
import subprocess
import threading
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from control.jetson_target_anchor import TargetAnchorTracker
from control.pose_time_sync import (
    AttitudeSample, PositionSample, PoseTimeSynchronizer, TimeContext, position_sample_from_message,
)
from control.sim.drop_evaluator import KinematicDropEvaluator


WORKSPACE = Path(__file__).resolve().parents[3]
SOURCE = WORKSPACE / 'src/fly/control/0821auto.py'
REFERENCE = 'a5976be:src/fly/control/0821auto.py'
VEHICLE_STATUS = SimpleNamespace(
    NAVIGATION_STATE_OFFBOARD=14, NAVIGATION_STATE_AUTO_RTL=5, ARMING_STATE_DISARMED=1,
    ARMING_STATE_ARMED=2,
)


class ReplayTime:
    def __init__(self, nanoseconds):
        self.nanoseconds = nanoseconds

    def __sub__(self, other):
        return ReplayTime(self.nanoseconds - other.nanoseconds)


def load_callbacks(source, names):
    tree = ast.parse(source)
    controller = next(
        item for item in tree.body if isinstance(item, ast.ClassDef) and item.name == 'OffboardControl'
    )
    enums = [
        item for item in tree.body if isinstance(item, ast.ClassDef)
        and item.name in ('MissionState', 'DroppingState')
    ]
    functions = [
        item for item in controller.body if isinstance(item, ast.FunctionDef) and item.name in names
    ]
    assert {function.name for function in functions} == names
    namespace = dict(
        Enum=Enum, VehicleStatus=VEHICLE_STATUS, np=np, String=SimpleNamespace,
        TrajectorySetpoint=SimpleNamespace,
        time=Mock(), math=math, Image=object,
        SIM_SAMPLE_LEAD_LIMIT_NS=200_000_000, PX4_SAMPLE_MAX_AGE_NS=1_200_000_000,
        WideCameraFrame=lambda sequence, sample_ns, frame, context: SimpleNamespace(
            sequence=sequence, sample_ns=sample_ns, frame=frame, context=context,
        ),
    )
    namespace['time'].time.return_value = 4.0
    exec(compile(ast.Module(body=enums + functions, type_ignores=[]), str(SOURCE), 'exec'), namespace)
    return namespace


@pytest.fixture
def callbacks():
    return load_callbacks(SOURCE.read_text(encoding='utf-8'), {
        'control_timer_callback', 'handle_rtl_state', 'request_rtl_once',
        '_enter_recon_transit', '_start_recon_search',
        'vision_timer_callback', '_evaluate_simulated_drop', '_current_target_name',
        '_latest_depth_target_and_dropper_world', 'drop_payload', 'image_callback',
        '_px4_sample_in_ingress_window', '_sim_heading_bootstrap_active',
        'takeoff_relative', 'takeoff_height_check', 'publish_position_setpoint',
        '_wake_pending_target_observation',
    })


def controller_for_replay(callbacks):
    calls = []
    now = ReplayTime(2_000_000_000)
    node = SimpleNamespace(
        calls=calls,
        get_logger=Mock(), get_clock=lambda: SimpleNamespace(now=lambda: now, ros_time_is_active=False),
        _capture_control_snapshot=lambda: None, _precision_pose_is_current=lambda: True,
        _pose_is_current=lambda **kwargs: True,
        _vision_ready_event=SimpleNamespace(is_set=lambda: True), _frame_lock=threading.Lock(),
        latest_frame=object(), latest_frame_sample_ns=now.nanoseconds, image_timeout_sec=3.0,
        target_timeout_duration=1.2, _state_lock=threading.Lock(),
        _pose_context_locked=lambda: TimeContext(),
        handle_rtl_state=lambda: False, request_rtl_once=lambda: None,
        mission_state=callbacks['MissionState'].START,
        vehicle_status=SimpleNamespace(nav_state=0, timestamp=1, arming_state=2),
        vehicle_local_position=SimpleNamespace(x=1.0, y=2.0, z=3.0),
        offboard_setpoint_counter=0, forward_x=3.0, log_counter=0,
        publish_position_setpoint=lambda *position: calls.append(position),
        engage_offboard_mode=lambda: calls.append('OFFBOARD'),
        return_to_launch=lambda: calls.append('RTL'),
        offboard_heartbeat_enabled=False,
        vehicle_land_detected=SimpleNamespace(landed=False), rtl_request_sent=False,
        rtl_active_logged=False, done_logged=False,
        current_dropping_state={number: callbacks['DroppingState'].IDLE for number in (1, 2)},
        Is_Finish_1st_Drop=False, Is_Finish_2nd_Drop=False,
        is_ReadyToTakeoff=True, is_AtTakeoffHeight=True, is_AtDropArea=True,
        is_FinishDrop=False, drop_phase_start_time=now, drop_phase_timeout=90.0,
        is_smoothing_descent=False, current_target_index=0, visited_targets_count=0,
        mission_targets_ned=[], _deactivate_final_alignment=Mock(),
    )
    for name, method in callbacks.items():
        if name not in ('Enum', 'MissionState', 'DroppingState') and callable(method) and name.startswith((
            'control_', 'handle_', 'request_', 'offboard_', 'vision_', '_enter_', '_start_',
            '_evaluate_', '_current_', '_latest_', 'drop_', 'image_', '_px4_sample_',
            '_sim_heading_', 'takeoff_', '_wake_pending_',
        )):
            setattr(node, name, MethodType(method, node))
    return node


def test_start_only_enables_heartbeat_after_a_current_pose(callbacks):
    node = controller_for_replay(callbacks)
    node._precision_pose_is_current = lambda: False
    node.control_timer_callback()
    assert node.calls == []
    assert node.offboard_setpoint_counter == 0
    assert not node.offboard_heartbeat_enabled

    node._precision_pose_is_current = lambda: True
    node.control_timer_callback()
    assert node.calls == [(1.0, 2.0, 3.0), 'OFFBOARD']
    assert node.offboard_heartbeat_enabled


def test_sitl_holds_xy_until_armed_and_waits_for_heading_before_horizontal_motion(callbacks):
    node = controller_for_replay(callbacks)
    now = node.get_clock().now()
    node.get_clock = lambda: SimpleNamespace(now=lambda: now, ros_time_is_active=True)
    node._precision_pose_is_current = lambda: node.vehicle_local_position.heading_good_for_control
    node.vehicle_local_position.heading = 0.7
    node.vehicle_local_position.heading_good_for_control = False
    node.vehicle_status.nav_state = VEHICLE_STATUS.NAVIGATION_STATE_OFFBOARD
    node.vehicle_status.arming_state = VEHICLE_STATUS.ARMING_STATE_DISARMED
    node.is_ReadyToTakeoff = False
    node.is_AtTakeoffHeight = False
    node.is_AtDropArea = False
    node.initial_x = node.initial_y = node.initial_z = node.init_yaw = None
    node.takeoff_height = -2.0
    node.takeoff_threshold = 0.1
    node.is_drop_area_calculated = False
    node.enable_smooth_transit = False
    node.initPositionChecker = Mock()
    node.initPositionChecker.is_stable.return_value = True
    node.arm = Mock()
    node.calculate_drop_area_once = Mock()
    node.navigate_to_drop_area = Mock()

    node.control_timer_callback()
    node.arm.assert_called_once()
    assert node.calls[-1] == (1.0, 2.0, 3.0)
    assert node.init_yaw is None
    node.vehicle_status.arming_state = VEHICLE_STATUS.ARMING_STATE_ARMED
    node.vehicle_local_position.x = 1.02
    node.control_timer_callback()
    assert node.calls[-1] == (1.0, 2.0, 1.0)
    node.vehicle_local_position.z = 1.0
    node.control_timer_callback()
    assert not node.is_AtTakeoffHeight
    assert node.calls[-1] == (1.0, 2.0, 1.0)
    node.navigate_to_drop_area.assert_not_called()

    node.vehicle_local_position.heading_good_for_control = True
    node.control_timer_callback()
    assert node.is_AtTakeoffHeight
    assert node.init_yaw == 0.7
    node.navigate_to_drop_area.assert_called_once()


def test_sitl_bootstrap_setpoints_leave_yaw_to_px4(callbacks):
    node = controller_for_replay(callbacks)
    now = node.get_clock().now()
    node.get_clock = lambda: SimpleNamespace(now=lambda: now, ros_time_is_active=True)
    node.is_AtTakeoffHeight = False
    node.init_yaw = None
    node._check_timebase = lambda: True
    node._position_commit_lock = threading.Lock()
    node._sync_reset_pending = False
    node._session_epoch = node._control_ned_epoch = node._control_time_epoch = node._control_attitude_epoch = 0
    node._received_pose = SimpleNamespace(ned_epoch=0, time_epoch=0, attitude_epoch=0)
    node._control_target_snapshot = SimpleNamespace(session_epoch=0)
    node._control_pose_snapshot = SimpleNamespace(synchronized=True)
    node.trajectory_setpoint_publisher = Mock()
    publish = MethodType(callbacks['publish_position_setpoint'], node)

    publish(1.0, 2.0, -2.0)
    assert math.isnan(node.trajectory_setpoint_publisher.publish.call_args.args[0].yaw)
    node.is_AtTakeoffHeight = True
    node.init_yaw = 0.7
    publish(1.0, 2.0, -2.0)
    assert node.trajectory_setpoint_publisher.publish.call_args.args[0].yaw == 0.7


def retry_and_exhaustion_trace(callbacks):
    node = controller_for_replay(callbacks)
    for index, state in ((0, 0), (99, 0), (100, 0)):
        node.offboard_setpoint_counter = index
        node.vehicle_status.nav_state = state
        node.control_timer_callback()
    node.offboard_setpoint_counter = 5
    node.vehicle_status.nav_state = VEHICLE_STATUS.NAVIGATION_STATE_OFFBOARD
    node.mission_state = callbacks['MissionState'].TARGETING_CYCLE
    node.control_timer_callback()
    return node.calls, node.mission_state.name


def test_retry_and_target_exhaustion_match_pinned_jetson_replay(callbacks):
    expected = ([(1.0, 2.0, 3.0), 'OFFBOARD'] * 2, 'TIMEOUT_DROP')
    assert retry_and_exhaustion_trace(callbacks) == expected

    # The locally linked worktree has the baseline object. A clean clone may
    # have only the committed regression trace until that baseline is pushed.
    reference = subprocess.run(
        ['git', 'show', REFERENCE], cwd=WORKSPACE, capture_output=True, text=True,
    )
    if reference.returncode == 0:
        original = load_callbacks(reference.stdout, {'control_timer_callback'})
        assert retry_and_exhaustion_trace(original) == expected


def test_camera_loss_hands_control_to_px4_once_and_keeps_heartbeat_silent(callbacks):
    node = controller_for_replay(callbacks)
    node.vehicle_status.nav_state = VEHICLE_STATUS.NAVIGATION_STATE_OFFBOARD
    node.offboard_heartbeat_enabled = True
    node.latest_frame_sample_ns = node.get_clock().now().nanoseconds - 4_000_000_000
    node.control_timer_callback()
    node.control_timer_callback()
    assert node.calls == ['RTL']
    assert not node.offboard_heartbeat_enabled
    assert node.mission_state == callbacks['MissionState'].REQUEST_RTL

    node.vehicle_status.nav_state = VEHICLE_STATUS.NAVIGATION_STATE_AUTO_RTL
    node.control_timer_callback()
    node.vehicle_land_detected.landed = True
    node.control_timer_callback()
    assert node.mission_state == callbacks['MissionState'].DONE
    assert node.calls == ['RTL']


def test_separate_heartbeat_uses_steady_dispatch_and_px4_sim_timestamps():
    messages = []

    class StubNode:
        def __init__(self, name, **kwargs):
            self.name = name
            self.options = kwargs
            self.clock = SimpleNamespace(now=lambda: ReplayTime(0))

        def create_publisher(self, message_type, topic, qos_profile):
            assert topic == '/fmu/in/offboard_control_mode'
            return SimpleNamespace(publish=messages.append)

        def create_timer(self, period, callback, *, clock):
            assert period == 0.03
            assert clock.clock_type == 'steady'
            return callback

        def get_clock(self):
            return self.clock

    tree = ast.parse(SOURCE.read_text(encoding='utf-8'))
    definition = next(item for item in tree.body if isinstance(item, ast.ClassDef) and item.name == 'OffboardHeartbeat')
    scope = dict(
        Node=StubNode, OffboardControlMode=SimpleNamespace,
        Clock=SimpleNamespace, ClockType=SimpleNamespace(STEADY_TIME='steady'),
        Parameter=lambda name, value: (name, value),
    )
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(SOURCE), 'exec'), scope)
    state = SimpleNamespace(enabled=False)
    heartbeat = scope['OffboardHeartbeat'](0.03, lambda: state.enabled, 'qos', context=None, use_sim_time=True)
    assert heartbeat.options['parameter_overrides'] == [('use_sim_time', True)]
    heartbeat._timer()
    assert messages == []
    state.enabled = True
    heartbeat._timer()
    assert messages == []
    heartbeat.clock.now = lambda: ReplayTime(2_345_678_901)
    heartbeat._timer()
    assert len(messages) == 1
    assert messages[0].position
    assert messages[0].timestamp == 2_345_678
    state.enabled = False
    heartbeat._timer()
    assert len(messages) == 1


def test_pose_ingress_only_wakes_target_callback_when_an_observation_is_pending(callbacks):
    node = controller_for_replay(callbacks)
    node._target_pose_guard = Mock()
    node._pending_observation = None
    node._wake_pending_target_observation()
    node._target_pose_guard.trigger.assert_not_called()
    node._pending_observation = object()
    node._wake_pending_target_observation()
    node._target_pose_guard.trigger.assert_called_once()


def test_recon_discards_frames_captured_before_the_new_session(callbacks):
    node = controller_for_replay(callbacks)
    node._vision_result_lock = threading.Lock()
    node.vision_epoch = 0
    node.vision_reset_applied_epoch = 0
    node._apply_pending_vision_reset = lambda: True
    node._enter_recon_transit()
    assert node.latest_vision_info == []
    assert node.vision_epoch == 1

    node._start_recon_search()
    node.vision_reset_applied_epoch = 1
    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    node.last_processed_frame_sequence = -1
    node._capture_widecam_pose_snapshot = Mock(return_value={'z': 0.0, 'roll': 0.0, 'pitch': 0.0})
    node._widecam_frames = [SimpleNamespace(
        frame=frame, context=TimeContext(), sequence=0, sample_ns=node.recon_started_ns - 1,
    )]
    process = Mock(return_value=([{'name': 'new'}], frame))
    node.vision_controller = SimpleNamespace(process_frame=process)
    node.initial_z = 0.0
    node.show_video = False
    node.vision_timer_callback()
    process.assert_not_called()

    node._widecam_frames.append(SimpleNamespace(
        frame=frame, context=TimeContext(), sequence=1, sample_ns=node.recon_started_ns,
    ))
    node.vision_timer_callback()
    assert node.latest_vision_info == [{'name': 'new'}]
    assert process.call_args.kwargs['max_targets_to_confirm'] == 5


def test_camera_ingress_discards_stale_and_out_of_order_samples(callbacks):
    node = controller_for_replay(callbacks)
    node._widecam_frames = []
    node._widecam_frame_context = None
    node.latest_frame_sequence = 0
    node.latest_frame_sample_ns = None
    node.bridge = Mock()

    for value in (1.9, 1.8, 6.0, 1.95):
        nanoseconds = round(value * 1e9)
        sec, nanosec = divmod(nanoseconds, 1_000_000_000)
        stamp = SimpleNamespace(sec=sec, nanosec=nanosec)
        node.image_callback(SimpleNamespace(header=SimpleNamespace(stamp=stamp)))

    assert [item.sample_ns for item in node._widecam_frames] == [1_900_000_000, 1_950_000_000]


def test_observer_ignores_an_old_anchor_even_when_new_observations_arrive(callbacks):
    node = controller_for_replay(callbacks)
    node.sim_drop_target_max_age = 0.5
    node._current_dropper_ned = lambda: np.zeros(3)
    node._control_target_snapshot = SimpleNamespace(
        anchor_ned=(1.0, 0.0, 0.0), anchor_observed_at_s=1.0, last_observation_at_s=1.99,
    )
    assert node._latest_depth_target_and_dropper_world() is None
    node._control_target_snapshot.anchor_observed_at_s = 1.75
    assert node._latest_depth_target_and_dropper_world()[2] == 0.25
    node._control_target_snapshot.last_observation_at_s = None
    assert node._latest_depth_target_and_dropper_world() is None


def test_observer_failure_does_not_block_the_simulated_release_sequence(callbacks):
    node = controller_for_replay(callbacks)
    node.drop_eval_enabled = True
    node._evaluate_simulated_drop = Mock(side_effect=OSError('CSV unavailable'))
    node.servo_control = Mock()
    node.last_servo_command_time = {}
    node.drop_payload(1, reason='aligned')
    assert node.current_dropping_state[1] == callbacks['DroppingState'].STEP_1_COMMANDED
    node.servo_control.open_servo.assert_called_once()
    node.get_logger().error.assert_called_once()


def test_observer_records_hit_and_miss_in_headless_mode(callbacks):
    node = controller_for_replay(callbacks)
    node.vehicle_local_position = SimpleNamespace(vx=0.0, vy=0.0, vz=0.0)
    node.second_alignment_complete = True
    node.sim_drop_ground_z = 0.0
    node.drop_evaluator = KinematicDropEvaluator(hit_radius_m=0.15)
    node.drop_eval_file = StringIO()
    node.drop_eval_writer = Mock()
    node.simulated_drop_result_publisher = Mock()
    node._latest_depth_target_and_dropper_world = Mock(side_effect=[
        (np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, -1.0]), 0.1),
        (np.array([0.5, 0.0, 0.0]), np.array([0.0, 0.0, -1.0]), 0.1),
    ])
    node._evaluate_simulated_drop(1, 'aligned')
    node._evaluate_simulated_drop(2, 'mission_timeout')
    rows = [call.args[0] for call in node.drop_eval_writer.writerow.call_args_list]
    assert [row['status'] for row in rows] == ['HIT', 'MISS']
    assert [row['reason'] for row in rows] == ['aligned', 'mission_timeout']
    messages = [call.args[0].data for call in node.simulated_drop_result_publisher.publish.call_args_list]
    assert ['status=HIT' in messages[0], 'status=MISS' in messages[1]] == [True, True]


def test_jetson_anchor_and_pose_reset_verification():
    tracker = TargetAnchorTracker(selection_mode='newest', newest_confidence_threshold=0.9)
    assert not tracker.ingest_observation((0.0, 0.0, 0.0), 1.0, confidence=0.89).accepted
    assert tracker.ingest_observation((1.0, 0.0, 0.0), 1.1, confidence=0.90).accepted
    assert tracker.anchor_ned == (1.0, 0.0, 0.0)

    sync = PoseTimeSynchronizer()
    for timestamp, x in ((1_000_000_000, 0.0), (1_040_000_000, 2.0)):
        sync.add_position(PositionSample(timestamp, (x, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0, timestamp))
        sync.add_attitude(AttitudeSample(timestamp, (1.0, 0.0, 0.0, 0.0), timestamp))
    assert sync.match(1_020_000_000).pose.position == (1.0, 0.0, 0.0)
    sync.reset(TimeContext(ned_epoch=1), 1_040_000_000)
    assert sync.match(1_020_000_000).pose is None


def test_sim_transport_defers_early_px4_samples_until_clock_catches_up(callbacks):
    node = controller_for_replay(callbacks)
    node.get_clock = lambda: SimpleNamespace(ros_time_is_active=True)
    assert node._px4_sample_in_ingress_window(1_160_000_000, 1_000_000_000)
    assert not node._px4_sample_in_ingress_window(1_201_000_000, 1_000_000_000)
    node.get_clock = lambda: SimpleNamespace(ros_time_is_active=False)
    assert not node._px4_sample_in_ingress_window(1_160_000_000, 1_000_000_000)

    sync = PoseTimeSynchronizer()
    for timestamp in (1_000_000_000, 1_080_000_000):
        sync.add_position(PositionSample(timestamp, (1.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0, timestamp))
        sync.add_attitude(AttitudeSample(timestamp, (1.0, 0.0, 0.0, 0.0), timestamp))
    assert sync.latest_common(max_sample_ns=1_020_000_000).pose.sample_ns == 1_000_000_000
    assert sync.match(1_020_000_000, max_sample_ns=1_060_000_000).pose is None
    assert sync.match(1_020_000_000, max_sample_ns=1_080_000_000).pose.sample_ns == 1_020_000_000


def test_unaligned_heading_is_available_only_for_vertical_bootstrap():
    position = SimpleNamespace(
        x=1.0, y=2.0, z=-2.0, vx=0.0, vy=0.0, vz=0.0, heading=0.7,
        xy_valid=True, z_valid=True, v_xy_valid=True, v_z_valid=True,
        heading_good_for_control=False, timestamp_sample=1_000_000,
    )
    sync = PoseTimeSynchronizer()
    now = 1_010_000_000
    assert position_sample_from_message(position, now) is None
    sample = position_sample_from_message(position, now, require_heading=False)
    assert sync.add_position(sample, require_heading=False)
    assert sync.add_attitude(AttitudeSample(1_000_000_000, (1.0, 0.0, 0.0, 0.0), now))
    assert sync.match(1_000_000_000).reason == 'heading_not_aligned'
    assert sync.latest_common().pose is None
    bootstrap_pose = sync.latest_common(require_heading=False).pose
    assert bootstrap_pose.position == (1.0, 2.0, -2.0)
    assert not bootstrap_pose.heading_valid
    assert math.isnan(bootstrap_pose.heading)
    assert bootstrap_pose.rotation is None
    assert position.heading == 0.7
    assert not position.heading_good_for_control

    aligned = SimpleNamespace(**vars(position))
    aligned.heading_good_for_control = True
    aligned.timestamp_sample = 1_020_000
    assert sync.add_position(position_sample_from_message(aligned, 1_030_000_000))
    assert sync.add_attitude(AttitudeSample(1_020_000_000, (1.0, 0.0, 0.0, 0.0), 1_030_000_000))
    assert sync.match(1_010_000_000).pose is None
    assert sync.latest_common().pose.heading_valid
