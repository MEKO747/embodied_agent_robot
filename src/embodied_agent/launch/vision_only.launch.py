"""
仅启动视觉检测节点 (调试用)

用法:
  ros2 launch embodied_agent vision_only.launch.py

查看检测结果:
  ros2 topic echo /detections
"""

import os
from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    pkg_dir = get_package_share_directory('embodied_agent')
    vision_params = os.path.join(pkg_dir, 'config', 'vision_params.yaml')

    return LaunchDescription([
        Node(
            package='embodied_agent',
            executable='vision_node',
            name='vision_node',
            output='screen',
            parameters=[vision_params],
        ),
    ])
