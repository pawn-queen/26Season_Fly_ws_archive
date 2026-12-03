import warnings
warnings.simplefilter('ignore', category=FutureWarning)

import rclpy
from rclpy.clock import JumpThreshold
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
import message_filters
from sensor_msgs.msg import CameraInfo, ChannelFloat32, Image, PointCloud
from geometry_msgs.msg import Point, Point32
from std_msgs.msg import Float32, Header, String
from cv_bridge import CvBridge
import torch
import cv2
import numpy as np
from ultralytics import YOLO
import csv
import os
import time
from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from detect.target_selection import (
    TARGET_OBSERVATION_FRAME_ID,
    align_depth_to_color,
    choose_highest_confidence_candidate,
    depth_scale_for_encoding,
    gazebo_image_pair_error,
    image_timestamps_within_skew,
    source_stamp_nanoseconds,
    source_timestamp_matches_node_clock,
)


class GazeboImageSubscriber(message_filters.Subscriber):
    """Reject malformed timestamps before the ROS image synchronizer sees them."""

    def callback(self, msg):
        if source_stamp_nanoseconds(msg.header.stamp) is None:
            self.node.get_logger().warn(
                'Discarding Gazebo image with a zero or invalid timestamp.',
                throttle_duration_sec=2,
            )
            return
        super().callback(msg)


class YOLOv5ROS2(Node):
    def __init__(self): # <<< MODIFIED:  def init -> def __init__ (这是Python类的标准构造函数名)
        super().__init__('yolov5_ros2')

        # --- 参数声明 ---
        pkg_name = 'detect'  # 替换的包名
        
        try:
            pkg_share_dir = get_package_share_directory(pkg_name)
            
            # 假设你的pt文件在包的根目录
            default_weights_path = os.path.join(pkg_share_dir, 'models', '26n_0807_bright_needle.pt')
            
            # 检查文件是否存在，不存在则使用备用路径
            if not os.path.exists(default_weights_path):
                self.get_logger().warn(f"Default weights file not found at {default_weights_path}")
                # 可以设置为空字符串或其他默认值
                default_weights_path = ""
                
        except PackageNotFoundError:
            self.get_logger().error(f"Package {pkg_name} not found")
            default_weights_path = ""

        self.declare_parameter('weights_path', default_weights_path)
        self.declare_parameter('conf_threshold', 0.4)
        self.declare_parameter('color_topic', '/camera')
        self.declare_parameter('depth_topic', '/depth_camera')
        self.declare_parameter('show_image', False)
        self.declare_parameter('record_rgb_video', False)
        self.declare_parameter('video_output_path', '/home/depth_videos')
        self.declare_parameter('roi_scale', 0.5)
        self.declare_parameter('allow_full_frame_reacquisition', True)
        self.declare_parameter('publish_legacy_target_position', False)
        self.declare_parameter('enable_detection_log', True)
        self.declare_parameter('detection_log_dir', '~/flylogs/detection_eval')
        self.declare_parameter('max_rgb_depth_skew', 0.04)
        self.declare_parameter('jetson_profile', False)
        self.declare_parameter('max_observation_age', 1.2)
        self.declare_parameter(
            'color_fx',
            float(320.0 / np.tan(1.204 / 2.0)),
        )
        self.declare_parameter(
            'color_fy',
            float(320.0 / np.tan(1.204 / 2.0)),
        )
        self.declare_parameter('color_cx', 320.0)
        self.declare_parameter('color_cy', 240.0)
        self.declare_parameter(
            'depth_fx',
            float(320.0 / np.tan(1.274 / 2.0)),
        )
        self.declare_parameter(
            'depth_fy',
            float(320.0 / np.tan(1.274 / 2.0)),
        )
        self.declare_parameter('depth_cx', 320.0)
        self.declare_parameter('depth_cy', 240.0)
        # OakD-Lite SDF: depth origin is 0.1 m ahead of RGB.  With the
        # downward-facing ROS optical axes this is [0, -0.1, 0] in RGB.
        # Override these three parameters whenever the simulated model or
        # calibrated mounting changes.
        self.declare_parameter('depth_to_color_tx', 0.0)
        self.declare_parameter('depth_to_color_ty', -0.1)
        self.declare_parameter('depth_to_color_tz', 0.0)

        # --- 获取参数 ---
        weights_path = self.get_parameter('weights_path').get_parameter_value().string_value
        self.weights_path = weights_path
        self.model_name = os.path.basename(weights_path) if weights_path else 'unknown_model'
        self.conf_threshold = self.get_parameter('conf_threshold').get_parameter_value().double_value
        color_topic = self.get_parameter('color_topic').get_parameter_value().string_value
        depth_topic = self.get_parameter('depth_topic').get_parameter_value().string_value
        self.show_image = self.get_parameter('show_image').get_parameter_value().bool_value
        self.record_rgb = self.get_parameter('record_rgb_video').get_parameter_value().bool_value
        self.video_path = self.get_parameter('video_output_path').get_parameter_value().string_value
        self.roi_scale = self.get_parameter('roi_scale').get_parameter_value().double_value
        self.allow_full_frame_reacquisition = self.get_parameter(
            'allow_full_frame_reacquisition'
        ).get_parameter_value().bool_value
        self.publish_legacy_target_position = self.get_parameter(
            'publish_legacy_target_position'
        ).get_parameter_value().bool_value
        self.enable_detection_log = self.get_parameter('enable_detection_log').get_parameter_value().bool_value
        self.detection_log_dir = os.path.expanduser(
            self.get_parameter('detection_log_dir').get_parameter_value().string_value
        )
        self.max_rgb_depth_skew = self.get_parameter(
            'max_rgb_depth_skew'
        ).get_parameter_value().double_value
        self.jetson_profile = self.get_parameter('jetson_profile').value
        if self.jetson_profile:
            if not self.get_parameter('use_sim_time').value:
                raise ValueError('jetson_profile requires use_sim_time:=true')
            max_observation_age = self.get_parameter('max_observation_age').value
            if not np.isfinite(max_observation_age) or max_observation_age < 1e-9:
                raise ValueError('max_observation_age must be positive')
            self.max_observation_age_ns = int(max_observation_age * 1e9)
            self.last_gazebo_image_stamps = None
        self.clock_jump_handle = None
        if not (0.0 < self.roi_scale <= 1.0):
            self.get_logger().warn("roi_scale must be between 0 and 1. Defaulting to 0.5")
            self.roi_scale = 0.5

        qos_profile_target = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )
        qos_profile_observation = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        
        self.fx = self.get_parameter('color_fx').value
        self.fy = self.get_parameter('color_fy').value
        self.cx = self.get_parameter('color_cx').value
        self.cy = self.get_parameter('color_cy').value
        self.depth_intrinsics = (
            self.get_parameter('depth_fx').value,
            self.get_parameter('depth_fy').value,
            self.get_parameter('depth_cx').value,
            self.get_parameter('depth_cy').value,
        )
        self.color_intrinsics = (self.fx, self.fy, self.cx, self.cy)
        self.depth_to_color_translation = np.array([
            self.get_parameter('depth_to_color_tx').value,
            self.get_parameter('depth_to_color_ty').value,
            self.get_parameter('depth_to_color_tz').value,
        ], dtype=float)
        if (
            not np.isfinite(self.max_rgb_depth_skew)
            or self.max_rgb_depth_skew <= 0.0
        ):
            raise ValueError("max_rgb_depth_skew must be positive")
        if not all(np.isfinite(value) for value in (
            *self.color_intrinsics,
            *self.depth_intrinsics,
        )):
            raise ValueError("color/depth intrinsics must be finite")
        if not all(value > 0.0 for value in (
            self.fx,
            self.fy,
            self.depth_intrinsics[0],
            self.depth_intrinsics[1],
        )):
            raise ValueError("color/depth focal lengths must be positive")
        if not np.all(np.isfinite(self.depth_to_color_translation)):
            raise ValueError("depth-to-color translation must be finite")
        self.intrinsics_received = True
        self.current_mission_state = 'UNKNOWN'
        self.current_mission_phase = 'UNKNOWN'

        # --- 发布者 ---
        self.publisher = self.create_publisher(Point, '/target_position', qos_profile_target)
        self.observation_publisher = self.create_publisher(
            PointCloud,
            '/target_observation',
            qos_profile_observation,
        )
        self.centerHeight_Pub = self.create_publisher(Float32, '/current_height', 10)
        self.mission_state_subscriber = self.create_subscription(
            String,
            '/mission_state',
            self.mission_state_callback,
            10
        )

        # --- 模型加载 ---
        self.model = YOLO(weights_path)
        self.frame_index = 0
        self.detection_log_file = None
        self.detection_log_writer = None
        if self.enable_detection_log:
            os.makedirs(self.detection_log_dir, exist_ok=True)
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            model_stem = os.path.splitext(self.model_name)[0].replace(' ', '_')
            self.detection_log_path = os.path.join(
                self.detection_log_dir,
                f"detection_eval_{timestamp}_{model_stem}.csv"
            )
            self.detection_log_file = open(self.detection_log_path, 'w', newline='', encoding='utf-8')
            self.detection_log_writer = csv.writer(self.detection_log_file)
            self.detection_log_writer.writerow([
                'timestamp_sec', 'frame_index', 'mission_state', 'mission_phase',
                'model_name', 'weights_path', 'conf_threshold', 'roi_scale', 'detections_in_frame',
                'target_index', 'class_id', 'class_name', 'confidence',
                'x1', 'y1', 'x2', 'y2', 'center_x', 'center_y',
                'in_roi', 'depth_m', 'world_x', 'world_y', 'world_z', 'published'
            ])
            self.get_logger().info(f"Detection evaluation log: {self.detection_log_path}")

        # --- OpenCV 桥接 ---
        self.bridge = CvBridge()

        # --- 消息同步 ---
        subscriber = GazeboImageSubscriber if self.jetson_profile else message_filters.Subscriber
        color_sub = subscriber(self, Image, color_topic, qos_profile=qos_profile_sensor_data)
        depth_sub = subscriber(self, Image, depth_topic, qos_profile=qos_profile_sensor_data)
        self.ts = message_filters.ApproximateTimeSynchronizer(
            [color_sub, depth_sub],
            queue_size=10,
            slop=self.max_rgb_depth_skew,
        )
        self.ts.registerCallback(self.synced_callback)

        # --- 视频录制相关初始化 ---
        self.video_writer = None
        self.is_recording = False
        if self.record_rgb:
            if not os.path.exists(self.video_path):
                os.makedirs(self.video_path)
                self.get_logger().info(f"Created video directory: {self.video_path}")

        self.get_logger().info('YOLOv5 ROS 2 Node Initialized!')
        if self.show_image: self.get_logger().info('Debug image display is ENABLED.')
        
        if self.record_rgb:
            self.get_logger().info(f'RGB video recording is ENABLED. Output path: {self.video_path}')
        else:
            self.get_logger().info('RGB video recording is DISABLED.')
        self.get_logger().info(f"Detection ROI is set to the central {self.roi_scale*100}% of the image.")
        if self.jetson_profile:
            self.get_logger().info('Using full-frame class 0 selection and Gazebo source time.')
        else:
            self.get_logger().info(
                "Full-frame highest-confidence reacquisition is %s."
                % ("ENABLED" if self.allow_full_frame_reacquisition else "DISABLED")
            )
        self.get_logger().info(
            "RGB/depth registration enabled: max skew=%.3fs, t_depth_in_color=%s"
            % (
                self.max_rgb_depth_skew,
                self.depth_to_color_translation.tolist(),
            )
        )

        # <<< ADDED: 为 2Hz 发布频率限制做准备 >>>
        self.publish_period = 1.0 / 2.0  # 2 Hz 的周期为 0.5 秒
        self.last_publish_time = None if self.jetson_profile else self.get_clock().now()
        if self.jetson_profile:
            self.clock_jump_handle = self.get_clock().create_jump_callback(
                JumpThreshold(min_forward=None, min_backward=Duration(nanoseconds=-1)),
                post_callback=self._reset_gazebo_timing,
            )
        self.get_logger().info(f"Publisher frequency is limited to {1.0/self.publish_period:.1f} Hz.")

    def destroy_node(self):
        self.get_logger().info("Node is shutting down, attempting to clean up...")
        if self.clock_jump_handle is not None:
            self.clock_jump_handle.unregister()
        if self.video_writer is not None:
            self.get_logger().info("Releasing video writer...")
            self.video_writer.release()
            self.get_logger().info("Video writer released.")
        else:
            self.get_logger().warn("Video writer was not initialized, no video to save.")
        if self.detection_log_file is not None and not self.detection_log_file.closed:
            self.detection_log_file.close()
            self.get_logger().info("Detection evaluation log closed.")
        if self.show_image:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
        super().destroy_node()

    def write_detection_log(self, row):
        if self.detection_log_writer is None:
            return
        self.detection_log_writer.writerow(row)
        self.detection_log_file.flush()

    def mission_state_callback(self, msg):
        state_text = msg.data.strip()
        if '|' in state_text:
            mission_state, mission_phase = state_text.split('|', 1)
            self.current_mission_state = mission_state.strip() or 'UNKNOWN'
            self.current_mission_phase = mission_phase.strip() or 'UNKNOWN'
        else:
            self.current_mission_state = state_text or 'UNKNOWN'
            self.current_mission_phase = state_text or 'UNKNOWN'

    def camera_info_callback(self, msg):
        # ... (此部分代码不变)
        pass

    def _reset_gazebo_timing(self, _time_jump):
        self.last_gazebo_image_stamps = None
        self.last_publish_time = None
        # Clock and image callbacks run on the same executor thread.
        for queue in self.ts.queues:
            queue.clear()

    def _gazebo_pair_error(self, stamps_ns, now, previous_stamps_ns=None):
        if not self.get_clock().ros_time_is_active:
            return 'simulation time is disabled'
        return gazebo_image_pair_error(
            stamps_ns, now.nanoseconds, self.max_observation_age_ns,
            int(self.max_rgb_depth_skew * 1e9), previous_stamps_ns,
        )

    def _log_gazebo_time_rejection(self, reason):
        self.get_logger().warn(
            f'Discarding Gazebo observation: {reason}', throttle_duration_sec=2,
        )

    def synced_callback(self, color_msg, depth_msg):
        current_time = self.get_clock().now()
        color_stamp = color_msg.header.stamp
        depth_stamp = depth_msg.header.stamp
        gazebo_image_stamps = None
        if self.jetson_profile:
            gazebo_image_stamps = (
                source_stamp_nanoseconds(color_stamp),
                source_stamp_nanoseconds(depth_stamp),
            )
            reason = self._gazebo_pair_error(
                gazebo_image_stamps, current_time, self.last_gazebo_image_stamps,
            )
            if reason:
                self._log_gazebo_time_rejection(reason)
                return
        elif not image_timestamps_within_skew(
            color_stamp.sec + color_stamp.nanosec / 1e9,
            depth_stamp.sec + depth_stamp.nanosec / 1e9,
            self.max_rgb_depth_skew,
        ):
            self.get_logger().warn(
                "RGB与深度帧时间差超过 %.3fs，丢弃该图像对。"
                % self.max_rgb_depth_skew,
                throttle_duration_sec=2,
            )
            return

        if self.last_publish_time is not None:
            elapsed_time = (current_time - self.last_publish_time).nanoseconds / 1e9
            if elapsed_time < self.publish_period:
                return
        self.last_publish_time = current_time

        if not self.intrinsics_received:
            self.get_logger().warn('Waiting for camera intrinsics, skipping frame...', throttle_duration_sec=2)
            return
        
        try:
            color_image = self.bridge.imgmsg_to_cv2(color_msg, desired_encoding='bgr8')
            depth_image = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough')
            if self.jetson_profile:
                self.last_gazebo_image_stamps = gazebo_image_stamps
                header = Header(stamp=color_stamp, frame_id=TARGET_OBSERVATION_FRAME_ID)
            else:
                header = self._pose_matching_header(color_msg.header, current_time)
            self.process_images(
                color_image,
                depth_image,
                depth_msg.encoding,
                header,
                gazebo_image_stamps=gazebo_image_stamps,
            )
        except Exception as e:
            self.get_logger().error(f"Failed to process synced images: {e}")

    def _pose_matching_header(self, source_header, frame_received_at):
        """Use the source stamp only when it shares this node's clock domain."""
        source_stamp_s = (
            float(source_header.stamp.sec)
            + float(source_header.stamp.nanosec) / 1e9
        )
        received_at_s = frame_received_at.nanoseconds / 1e9
        header = Header(frame_id=TARGET_OBSERVATION_FRAME_ID)
        if source_timestamp_matches_node_clock(source_stamp_s, received_at_s):
            header.stamp = source_header.stamp
        else:
            header.stamp = frame_received_at.to_msg()
            self.get_logger().warn(
                "图像时间戳与节点时钟域不一致，改用该帧进入检测节点的时刻。",
                throttle_duration_sec=5,
            )
        return header

    def get_unique_filename(self):
        # ... (此部分代码不变)
        base_name = "rgb_video"
        ext = ".avi"
        i = 1
        while True:
            file_name = f"{base_name}_{i}{ext}"
            full_path = os.path.join(self.video_path, file_name)
            if not os.path.exists(full_path):
                return full_path
            i += 1
        
    def process_images(
        self,
        color_image,
        depth_image,
        depth_encoding='',
        observation_header=None,
        *,
        gazebo_image_stamps=None,
    ):
        # ... (此方法内的所有代码都不需要改变)
        self.frame_index += 1
        frame_time = self.get_clock().now().nanoseconds / 1e9
        if self.record_rgb and not self.is_recording:
            try:
                filename = self.get_unique_filename()
                fps = 15
                h, w, _ = color_image.shape
                fourcc = cv2.VideoWriter_fourcc(*'XVID')
                self.video_writer = cv2.VideoWriter(filename, fourcc, fps, (w, h), isColor=True)
                
                if not self.video_writer.isOpened():
                    self.get_logger().error(f"!!! Failed to open video writer for file: {filename}")
                    self.record_rgb = False
                else:
                    self.is_recording = True
                    self.get_logger().info(f"SUCCESS: Started recording RGB video to {filename}")
            except Exception as e:
                self.get_logger().error(f"!!! EXCEPTION while creating video writer: {e}")
                self.record_rgb = False

        if self.is_recording and self.video_writer is not None:
            self.video_writer.write(color_image)
            
        try:
            depth_scale = depth_scale_for_encoding(
                depth_encoding,
                getattr(depth_image.dtype, 'kind', None),
            )
        except ValueError as exc:
            self.get_logger().error(str(exc), throttle_duration_sec=2)
            return

        depth_image_color_m = align_depth_to_color(
            np.asarray(depth_image, dtype=float) * depth_scale,
            self.depth_intrinsics,
            self.color_intrinsics,
            color_image.shape[:2],
            depth_to_color_translation=self.depth_to_color_translation,
        )

        height, width, _ = color_image.shape
        center_y_img, center_x_img = height // 2, width // 2
        depth_center = self.get_robust_depth(
            depth_image_color_m,
            center_x_img,
            center_y_img,
        )
        
        center_height = Float32()
        center_height.data = float(depth_center)
        self.centerHeight_Pub.publish(center_height)
        
        roi_w = int(width * self.roi_scale)
        roi_h = int(height * self.roi_scale)
        roi_x1 = center_x_img - roi_w // 2
        roi_y1 = center_y_img - roi_h // 2
        roi_x2 = roi_x1 + roi_w
        roi_y2 = roi_y1 + roi_h
        
        display_image = color_image.copy()
        cv2.rectangle(display_image, (roi_x1, roi_y1), (roi_x2, roi_y2), (255, 0, 0), 2)
        
        results = self.detect_objects(color_image)
        detections_in_frame = len(results)
        if detections_in_frame == 0:
            self.write_detection_log([
                f"{frame_time:.6f}", self.frame_index,
                self.current_mission_state, self.current_mission_phase,
                self.model_name, self.weights_path, self.conf_threshold, self.roi_scale, 0,
                '', '', '', '', '', '', '', '', '', '', '', '', '', '', '', False
            ])
        
        candidates = []
        for i, result in enumerate(results):
            x1, y1, x2, y2, conf, cls = result
            center_x_pixel = int((x1 + x2) / 2)
            center_y_pixel = int((y1 + y2) / 2)
            class_name = self.model.names[int(cls)] if hasattr(self.model, "names") else str(int(cls))
            in_roi = roi_x1 <= center_x_pixel <= roi_x2 and roi_y1 <= center_y_pixel <= roi_y2
            depth = self.get_robust_depth(
                depth_image_color_m,
                center_x_pixel,
                center_y_pixel,
            )
            candidates.append({
                'target_index': i + 1,
                'class_id': int(cls),
                'class_name': class_name,
                'confidence': float(conf),
                'box': (x1, y1, x2, y2),
                'center_x': center_x_pixel,
                'center_y': center_y_pixel,
                'center_distance_sq': (
                    (center_x_pixel - center_x_img) ** 2
                    + (center_y_pixel - center_y_img) ** 2
                ),
                'in_roi': in_roi,
                'depth_m': depth,
            })

        selected = choose_highest_confidence_candidate(
            candidates,
            allow_outside_roi=self.jetson_profile or self.allow_full_frame_reacquisition,
            required_class_id=0 if self.jetson_profile else None,
            prefer_roi=not self.jetson_profile,
        )

        if selected is None and candidates:
            message = (
                'No class 0 detection had valid registered depth.' if self.jetson_profile
                else 'Detections were present, but none had valid depth in the allowed search area.'
            )
            self.get_logger().warn(message)

        for candidate in candidates:
            x1, y1, x2, y2 = candidate['box']
            is_selected = candidate is selected
            if is_selected:
                color = (0, 255, 0)
                thickness = 3
                selection_text = "SELECTED"
            elif candidate['depth_m'] <= 0.0:
                color = (0, 0, 255)
                thickness = 1
                selection_text = "NO_DEPTH"
            else:
                color = (0, 165, 255)
                thickness = 1
                selection_text = "CANDIDATE"

            cv2.rectangle(
                display_image,
                (int(x1), int(y1)),
                (int(x2), int(y2)),
                color,
                thickness,
            )
            label = (
                f"{candidate['class_name']} {candidate['confidence']:.2f} "
                f"{selection_text}"
            )
            cv2.putText(
                display_image,
                label,
                (int(x1), max(int(y1) - 8, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )
            X = Y = Z = ''
            published = False
            if is_selected:
                X, Y, Z = self.pixel_to_world(
                    candidate['center_x'],
                    candidate['center_y'],
                    candidate['depth_m'],
                )
                published = self.process_and_publish(
                    X,
                    Y,
                    Z,
                    candidate['confidence'],
                    observation_header,
                    gazebo_image_stamps=gazebo_image_stamps,
                )
                location = 'inside ROI' if candidate['in_roi'] else 'outside ROI'
                if not self.jetson_profile and not candidate['in_roi']:
                    location += ' (reacquired)'
                self.get_logger().info(
                    "Selected highest-confidence target %d: conf=%.3f, %s, "
                    "pixel=(%d,%d), depth=%.3fm"
                    % (
                        candidate['target_index'],
                        candidate['confidence'],
                        location,
                        candidate['center_x'],
                        candidate['center_y'],
                        candidate['depth_m'],
                    )
                )
            self.write_detection_log([
                f"{frame_time:.6f}", self.frame_index,
                self.current_mission_state, self.current_mission_phase,
                self.model_name, self.weights_path, self.conf_threshold, self.roi_scale, detections_in_frame,
                candidate['target_index'], candidate['class_id'], candidate['class_name'],
                f"{candidate['confidence']:.6f}",
                f"{x1:.2f}", f"{y1:.2f}", f"{x2:.2f}", f"{y2:.2f}",
                candidate['center_x'], candidate['center_y'], candidate['in_roi'],
                f"{candidate['depth_m']:.6f}" if candidate['depth_m'] > 0.0 else '',
                f"{X:.6f}" if published else '',
                f"{Y:.6f}" if published else '',
                f"{Z:.6f}" if published else '',
                published
            ])

        if self.show_image:
            cv2.imshow("Detection with ROI", display_image)
            cv2.waitKey(1)

    @torch.no_grad()
    def detect_objects(self, image):
        # ... (此部分代码不变)
        results = self.model(image,verbose=False)[0]
        detections = []
        for box in results.boxes:
            x1, y1, x2, y2 = map(float, box.xyxy[0])
            conf = float(box.conf[0])
            cls = float(box.cls[0])
            if conf > self.conf_threshold:
                detections.append([x1, y1, x2, y2, conf, cls])
        return np.array(detections)

    def get_robust_depth(self, depth_image, x, y, size=5, depth_scale=1.0):
        # ... (此部分代码不变)
        h, w = depth_image.shape
        x1 = max(0, x - size // 2); x2 = min(w - 1, x + size // 2)
        y1 = max(0, y - size // 2); y2 = min(h - 1, y + size // 2)
        patch = depth_image[y1:y2+1, x1:x2+1]
        valid_depths = patch[np.isfinite(patch) & (patch > 0)]
        if valid_depths.size > 0:
            return float(np.median(valid_depths)) * depth_scale
        return 0.0

    def pixel_to_world(self, u, v, depth):
        # ... (此部分代码不变)
        X = (u - self.cx) * depth / self.fx
        Y = (v - self.cy) * depth / self.fy
        Z = depth
        return X, Y, Z

    def process_and_publish(
        self, X, Y, Z, confidence, observation_header=None, *, gazebo_image_stamps=None,
    ):
        if self.jetson_profile:
            if observation_header is None or gazebo_image_stamps is None:
                self._log_gazebo_time_rejection('verified image timestamps are unavailable')
                return False
            reason = self._gazebo_pair_error(gazebo_image_stamps, self.get_clock().now())
            if reason:
                self._log_gazebo_time_rejection(reason)
                return False
        observation_msg = PointCloud()
        if observation_header is None:
            observation_msg.header.stamp = self.get_clock().now().to_msg()
            observation_msg.header.frame_id = TARGET_OBSERVATION_FRAME_ID
        else:
            observation_msg.header = observation_header
        observation_msg.points = [Point32(x=float(X), y=float(Y), z=float(Z))]
        observation_msg.channels = [
            ChannelFloat32(name='confidence', values=[float(confidence)])
        ]
        self.observation_publisher.publish(observation_msg)

        if self.publish_legacy_target_position:
            point_msg = Point(x=float(X), y=float(Y), z=float(Z))
            self.publisher.publish(point_msg)
        self.get_logger().info(
            'Published Target: X=%.3f, Y=%.3f, Z=%.3f, confidence=%.3f'
            % (X, Y, Z, confidence)
        )
        return True

def main(args=None):
    rclpy.init(args=args)
    node = YOLOv5ROS2()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('KeyboardInterrupt received, shutting down.')
    finally:
        node.destroy_node()
        rclpy.try_shutdown()

if __name__ == '__main__': # <<< MODIFIED: name -> __name__, main -> '__main__'
    main()
