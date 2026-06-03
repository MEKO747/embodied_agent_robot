"""
启动完整的 Embodied Agent 系统 (运行在笔记本/上位机)

启动节点:
  - vision_node   — OWL-ViT 视觉检测
  - cmd_vel_mux   — 速度指令仲裁器
  - agent_node    — LLM Agent + 工具调用 + 视觉伺服

用法:
  ros2 launch embodied_agent agent_system.launch.py

配合下位机 (树莓派) 运行的:
  ros2 launch mecanum_car full_robot.launch.py
"""

import os
from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    pkg_dir = get_package_share_directory('embodied_agent')

    vision_params = os.path.join(pkg_dir, 'config', 'vision_params.yaml')
    agent_params = os.path.join(pkg_dir, 'config', 'agent_params.yaml')

    return LaunchDescription([
        # ── 视觉检测节点 ──
        Node(
            package='embodied_agent',
            executable='vision_node',
            name='vision_node',
            output='screen',
            parameters=[vision_params],
            # 在笔记本本地等待 OWL-ViT 模型加载
            # 首次运行会下载 ~700MB 模型
        ),

        # ── cmd_vel 仲裁器 ──
        Node(
            package='embodied_agent',
            executable='cmd_vel_mux',
            name='cmd_vel_mux',
            output='screen',
        ),

        # ── Agent 节点 ──
        Node(
            package='embodied_agent',
            executable='agent_node',
            name='agent_node',
            output='screen',
            parameters=[agent_params],
        ),
    ])
