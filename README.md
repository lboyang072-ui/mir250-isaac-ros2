# MiR250 Isaac Sim 与 ROS 2

复制此目录中的三个 Python 文件到运行环境。Windows 上的 Isaac Sim 解释器和规划节点使用的 ROS 2 Python 都需要能导入 rclpy、geometry_msgs、nav_msgs 和 rosgraph_msgs。先在两个解释器中检查：

```bat
python -c "import rclpy, geometry_msgs, nav_msgs, rosgraph_msgs"
```

Isaac 端将上面的 python 换成实际用于启动 Isaac Sim 的解释器。本实现直接通过 rclpy 通信，无需另外创建 OmniGraph，也不需要 colcon。若 Isaac 捆绑的 Python 无法加载与其 ABI 匹配的 ROS 库，先解决运行环境兼容性，该交付尚未在 Windows 上验证。

先在已加载 ROS 2 环境的终端启动规划节点，再用 Isaac Sim 的 Python 启动仿真。两端使用相同的 ROS_DOMAIN_ID。跨主机或 WSL 时还需验证 DDS 发现和网络互通。

```text
python planner_node.py
python.bat mir250_ros2_sim.py --planner-backend ros2 --output-dir results_ros2
```

默认场景与 FULL_023 参数一致。蓝色 Reference 在 Isaac 内规划，绿色 Predictive 使用 ROS 2 返回的指令。Isaac 发布 /clock、/mir250/odom 和 /mir250/obstacle_observation。规划节点配对相同仿真时间戳的输入，复用原算法并以 TwistStamped 发布 /mir250/cmd_vel。该消息保留输入时间戳，Isaac 每个物理步检查有效性，指令超过 0.30 秒仿真时间后，目标归零，车辆按原模型制动。原保护层仍可优先覆盖目标。重开场景时同时重启两个进程。

```text
ros2 topic info -v /mir250/cmd_vel
ros2 topic echo /mir250/cmd_vel
ros2 bag record /clock /mir250/odom /mir250/obstacle_observation /mir250/cmd_vel
```

检查 trace CSV 中的 planner_backend、ros2_command_age_s、planner_target_speed_mps、applied_target_speed_mps 和 speed_mps。验收时在绿车行驶期间停止规划节点，确认其减速停车。ROS 2 异步通信会引入延迟，请单独保存此次结果。使用 --planner-backend local 可检查原本的本地控制路径。
