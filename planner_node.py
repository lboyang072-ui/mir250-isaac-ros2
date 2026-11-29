"""Compute commands from timestamp-matched ROS 2 observations."""
from collections import deque
import math

import rclpy
from geometry_msgs.msg import PointStamped, TwistStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node

# Isaac modules in the simulation copy are imported only on its simulation path.
from mir250_ros2_sim import Agent, Config, Sample, estimate_velocity, plan_speed
from ros2_io import FRAME, PREFIX, NANOSECONDS, stamp_ns


class PlannerNode(Node):
    def __init__(self):
        super().__init__("mir250_predictive_planner")
        self.cfg = Config()
        self.history = deque(maxlen=self.cfg.observation_history)
        self.odometry = {}
        self.obstacles = {}
        self.last_stamp = -1
        self.commands = self.create_publisher(TwistStamped, PREFIX + "/cmd_vel", 8)
        self.create_subscription(Odometry, PREFIX + "/odom", self.on_odom, 8)
        self.create_subscription(PointStamped, PREFIX + "/obstacle_observation", self.on_obstacle, 8)

    def on_odom(self, msg):
        self.accept(self.odometry, msg)

    def on_obstacle(self, msg):
        self.accept(self.obstacles, msg)

    def accept(self, buffer, msg):
        stamp = stamp_ns(msg.header.stamp)
        if msg.header.frame_id != FRAME or stamp <= self.last_stamp:
            return
        buffer[stamp] = msg
        if len(buffer) > 16:
            del buffer[min(buffer)]
        if stamp not in self.odometry or stamp not in self.obstacles:
            return

        odom = self.odometry.pop(stamp)
        observation = self.obstacles.pop(stamp)
        self.last_stamp = stamp
        position = odom.pose.pose.position
        speed = odom.twist.twist.linear.x
        measured = observation.point.x, observation.point.y
        if not all(map(math.isfinite, (position.x, position.y, speed, *measured))):
            return
        if not 0.0 <= speed <= self.cfg.speed_cap_mps:
            return

        self.history.append(Sample(stamp / NANOSECONDS, *measured))
        velocity = estimate_velocity(self.history)
        agent = Agent("predictive", position.y, position.x, speed_mps=speed)
        cmd = TwistStamped()
        cmd.header = observation.header
        cmd.twist.linear.x = plan_speed(agent, measured, velocity, self.cfg)
        self.commands.publish(cmd)


def main():
    rclpy.init()
    node = PlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
