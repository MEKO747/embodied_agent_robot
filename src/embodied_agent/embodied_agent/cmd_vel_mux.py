"""
cmd_vel 优先级仲裁器

订阅多个 /cmd_vel 来源，按优先级选择一个发布到 /cmd_vel。

优先级 (1 = 最高, 数字越小越优先):
  1. /cmd_vel/teleop  — 手动遥控 (超时 1s)
  2. /cmd_vel/agent   — 自主 Agent (超时 2s)
  3. /cmd_vel/avoid   — 紧急避障 (超时 5s)

所有源超时 → 发布零速度 (安全停止, 50Hz 输出)
"""

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist


# (topic, priority, timeout_seconds)
SOURCE_SPECS = [
    ("/cmd_vel/teleop", 1, 1.0),
    ("/cmd_vel/agent",  2, 2.0),
    ("/cmd_vel/avoid",  3, 5.0),
]


class CmdVelMux(Node):
    """cmd_vel 多路优先级仲裁器"""

    def __init__(self):
        super().__init__('cmd_vel_mux')

        self.declare_parameter('publish_rate', 50.0)
        self.declare_parameter('deadband', 0.01)

        publish_rate = self.get_parameter('publish_rate').value
        self._deadband = self.get_parameter('deadband').value

        # 每个源: {'msg': Twist, 'stamp': rclpy.time.Time, 'priority': int, 'timeout': float}
        self._sources: dict[str, dict] = {}
        self._subs: list = []

        for topic, priority, timeout in SOURCE_SPECS:
            self._sources[topic] = {
                'msg': Twist(),
                'stamp': self.get_clock().now(),
                'priority': priority,
                'timeout': timeout,
            }
            sub = self.create_subscription(
                Twist, topic,
                lambda msg, t=topic: self._topic_cb(t, msg),
                10
            )
            self._subs.append(sub)
            self.get_logger().info(f'  Subscribing to {topic} (pri={priority}, timeout={timeout}s)')

        self._pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self._timer = self.create_timer(1.0 / publish_rate, self._timer_cb)

        self._last_active_source: str | None = None
        self.get_logger().info('cmd_vel_mux started')

    def _topic_cb(self, topic: str, msg: Twist):
        self._sources[topic]['msg'] = msg
        self._sources[topic]['stamp'] = self.get_clock().now()

    def _timer_cb(self):
        now = self.get_clock().now()

        # 按优先级排序选择活跃源
        sources_by_priority = sorted(self._sources.items(), key=lambda x: x[1]['priority'])

        selected_topic: str | None = None
        selected_msg = Twist()

        for topic, info in sources_by_priority:
            dt = (now - info['stamp']).nanoseconds / 1e9
            if dt <= info['timeout']:
                msg = info['msg']
                # 检查是否非零
                moving = (
                    abs(msg.linear.x) >= self._deadband or
                    abs(msg.linear.y) >= self._deadband or
                    abs(msg.angular.z) >= self._deadband
                )
                if moving or topic == '/cmd_vel/avoid':
                    # 避障即使是零也放行（避障节点自己决定的停止）
                    selected_topic = topic
                    selected_msg = msg
                    break

        # 日志：仅在源切换时打印
        if selected_topic != self._last_active_source:
            if selected_topic:
                self.get_logger().info(f'Active: {selected_topic}')
            else:
                if self._last_active_source is not None:
                    self.get_logger().info('Active: NONE (all timed out → STOP)')
            self._last_active_source = selected_topic

        self._pub.publish(selected_msg)


def main(args=None):
    rclpy.init(args=args)
    node = CmdVelMux()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
