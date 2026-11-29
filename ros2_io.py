"""ROS 2 transport for the Isaac predictive lane, using the Isaac Python process."""
import math

import rclpy
from geometry_msgs.msg import PointStamped, TwistStamped
from nav_msgs.msg import Odometry
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import QoSProfile
from rosgraph_msgs.msg import Clock

FRAME = "map"
PREFIX = "/mir250"
NANOSECONDS = 1_000_000_000


def set_stamp(stamp, seconds):
    stamp.sec, stamp.nanosec = divmod(round(seconds * NANOSECONDS), NANOSECONDS)


def stamp_ns(stamp):
    return stamp.sec * NANOSECONDS + stamp.nanosec


class Ros2IO:
    def __init__(self, speed_cap):
        self.speed_cap = speed_cap
        self.context = Context()
        rclpy.init(args=[], context=self.context)
        self.node = rclpy.create_node("mir250_isaac", context=self.context)
        self.executor = SingleThreadedExecutor(context=self.context)
        self.executor.add_node(self.node)
        self.command = None
        self.now = 0
        self.sent = 0
        qos = QoSProfile(depth=8)
        self.clock_pub = self.node.create_publisher(Clock, "/clock", qos)
        self.odom_pub = self.node.create_publisher(Odometry, PREFIX + "/odom", qos)
        self.obstacle_pub = self.node.create_publisher(PointStamped, PREFIX + "/obstacle_observation", qos)
        self.subscription = self.node.create_subscription(
            TwistStamped, PREFIX + "/cmd_vel", self._on_command, qos
        )

    def _on_command(self, msg):
        stamp = stamp_ns(msg.header.stamp)
        speed = msg.twist.linear.x
        if msg.header.frame_id != FRAME or not (0 < stamp <= self.sent):
            return
        if not math.isfinite(speed) or not 0.0 <= speed <= self.speed_cap:
            return
        if self.command is None or stamp > self.command[0]:
            self.command = stamp, speed

    def step(self, time_s):
        self.now = round(time_s * NANOSECONDS)
        msg = Clock()
        set_stamp(msg.clock, time_s)
        self.clock_pub.publish(msg)
        for _ in range(8):
            self.executor.spin_once(timeout_sec=0.0)

    def observe(self, time_s, agent, measured):
        self.sent = round(time_s * NANOSECONDS)
        odom = Odometry()
        set_stamp(odom.header.stamp, time_s)
        odom.header.frame_id = FRAME
        odom.child_frame_id = "mir250_base"
        odom.pose.pose.position.x = agent.x_m
        odom.pose.pose.position.y = agent.lane_y_m
        odom.pose.pose.orientation.w = 1.0
        odom.twist.twist.linear.x = agent.speed_mps
        point = PointStamped()
        point.header = odom.header
        point.point.x, point.point.y = measured
        self.odom_pub.publish(odom)
        self.obstacle_pub.publish(point)

    def target(self, time_s):
        if self.command is None:
            return 0.0, None
        stamp, speed = self.command
        age = (round(time_s * NANOSECONDS) - stamp) / NANOSECONDS
        return (speed if 0.0 <= age <= 0.30 else 0.0), age

    def close(self):
        self.executor.shutdown()
        self.node.destroy_node()
        self.context.try_shutdown()
