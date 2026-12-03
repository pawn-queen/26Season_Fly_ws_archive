#!/usr/bin/env python3
"""Wait for real SITL samples before launching a simulation profile."""

import argparse
from functools import partial
import time

import rclpy
from px4_msgs.msg import VehicleLocalPosition, VehicleOdometry, VehicleStatus
from rcl_interfaces.msg import ParameterType
from rcl_interfaces.srv import GetParameters
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image


def ros_stamp_ns(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def image_stamp_ns(message):
    if message.width > 0 and message.height > 0 and message.data:
        return ros_stamp_ns(message.header.stamp)
    return 0


def px4_topic(name, message_type):
    version = getattr(message_type, 'MESSAGE_VERSION', 0)
    suffix = f'_v{version}' if version else ''
    return f'/fmu/out/{name}{suffix}'


class TransportCheck:
    def __init__(self, node, require_sim_clock):
        self.require_sim_clock = require_sim_clock
        self.samples = {}
        self.clock_advanced = False
        self.topics = {
            px4_topic('vehicle_status', VehicleStatus): (
                VehicleStatus, lambda message: message.timestamp * 1_000,
            ),
            px4_topic('vehicle_local_position', VehicleLocalPosition): (
                VehicleLocalPosition, lambda message: message.timestamp_sample * 1_000,
            ),
            px4_topic('vehicle_odometry', VehicleOdometry): (
                VehicleOdometry, lambda message: message.timestamp_sample * 1_000,
            ),
            '/camera': (Image, image_stamp_ns),
            '/depth_camera': (Image, image_stamp_ns),
        }
        if require_sim_clock:
            self.topics['/clock'] = (Clock, lambda message: ros_stamp_ns(message.clock))

        for topic, (msg_type, stamp_from) in self.topics.items():
            node.create_subscription(
                msg_type, topic, partial(self.record, topic, stamp_from), qos_profile_sensor_data,
            )

    def record(self, topic, stamp_from, message):
        stamp = stamp_from(message)
        if stamp <= 0:
            return
        if topic == '/clock' and 0 < self.samples.get(topic, stamp) < stamp:
            self.clock_advanced = True
        self.samples[topic] = stamp

    def pending(self):
        missing = sorted(self.topics.keys() - self.samples.keys())
        if not self.require_sim_clock or missing:
            return missing
        if not self.clock_advanced:
            return ['/clock has yet to advance']
        clock_ns = self.samples['/clock']
        return [
            f'{topic} differs from /clock by {(stamp_ns - clock_ns) / 1e9:+.2f} s'
            for topic, stamp_ns in self.samples.items()
            if abs(stamp_ns - clock_ns) > 2_000_000_000
        ]


def wait_for_node(node, target, deadline, require_sim_clock):
    service = f'/{target.strip("/")}/get_parameters'
    client = node.create_client(GetParameters, service)
    print(f'Waiting for {service}', flush=True)
    while time.monotonic() < deadline:
        remaining = max(0, deadline - time.monotonic())
        if not client.wait_for_service(timeout_sec=min(remaining, 0.2)):
            continue
        future = client.call_async(GetParameters.Request(names=['use_sim_time']))
        # Discovery may report a service before its response writer matches our reader.
        remaining = max(0, deadline - time.monotonic())
        rclpy.spin_until_future_complete(
            node, future, timeout_sec=min(remaining, 3.0),
        )
        if not future.done():
            client.remove_pending_request(future)
            future.cancel()
            continue
        if future.done() and not future.cancelled():
            response = future.result()
            if response and response.values:
                value = response.values[0]
                if value.type == ParameterType.PARAMETER_BOOL and (value.bool_value or not require_sim_clock):
                    print(f'{target} is spinning (use_sim_time={value.bool_value})', flush=True)
                    return 0
                print(f'{target} returned an unexpected use_sim_time value', flush=True)
                return 1
    print(f'No response from {service} before the readiness timeout', flush=True)
    return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', choices=('legacy', 'jetson'))
    parser.add_argument('timeout', type=int)
    parser.add_argument('--node', help='Wait for a response from this node instead of data samples.')
    args = parser.parse_args()

    rclpy.init(args=[])
    node = rclpy.create_node('sim_transport_check')
    try:
        require_sim_clock = args.profile == 'jetson'
        deadline = time.monotonic() + args.timeout
        if args.node:
            return wait_for_node(node, args.node, deadline, require_sim_clock)
        check = TransportCheck(node, require_sim_clock)
        pending = check.pending()
        print('Waiting for: ' + ', '.join(pending), flush=True)
        while pending and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.2)
            pending = check.pending()
        if pending:
            print('SITL readiness timed out: ' + ', '.join(pending), flush=True)
            return 1
        print('Received SITL samples on ' + ', '.join(sorted(check.samples)), flush=True)
        return 0
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
