"""
自然语言交互终端 — 直接打字控制小车

用法:
  python3 agent_cli.py

  输入自然语言命令，Agent 自动执行。
  例: "turn left", "前进", "find the green bottle"
  输入 quit / exit / q 退出
"""

import sys
import threading

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class AgentCLI(Node):
    """自然语言命令输入节点"""

    def __init__(self):
        super().__init__('agent_cli')

        self._pub = self.create_publisher(String, '/agent/command', 10)
        self._sub = self.create_subscription(
            String, '/agent/status', self._status_cb, 10
        )

    def _status_cb(self, msg: String):
        """打印 Agent 状态"""
        text = msg.data
        # 用不同前缀区分状态类型
        if text.startswith("THINKING"):
            print(f"\n🤔 {text}")
        elif text.startswith("RESULT"):
            print(f"\n✅ {text}")
        elif text.startswith("DONE"):
            print(f"\n📢 {text}")
        elif text.startswith("SEARCHING"):
            print(f"\n🔍 {text}")
        elif text.startswith("FOUND"):
            print(f"\n🎯 {text}")
        elif text.startswith("FOLLOWING"):
            print(f"\n🏃 {text}")
        elif text.startswith("REACHED"):
            print(f"\n🛑 {text}")
        elif text.startswith("REPLY"):
            print(f"\n💬 {text}")
        else:
            print(f"\n📡 {text}")

    def send(self, command: str):
        msg = String()
        msg.data = command
        self._pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)

    cli = AgentCLI()

    # ROS2 spin 在后台线程
    spin_thread = threading.Thread(target=lambda: rclpy.spin(cli), daemon=True)
    spin_thread.start()

    print("=" * 50)
    print("  具身智能小车 — 自然语言控制")
    print("=" * 50)
    print()
    print("  输入命令控制小车:")
    print("    前进 / move forward")
    print("    后退 / move backward")
    print("    左转 / turn left")
    print("    右转 / turn right")
    print("    停止 / stop")
    print("    找绿色瓶子")
    print("    quit / exit / q 退出")
    print()

    try:
        while rclpy.ok():
            try:
                cmd = input("🗣  > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nBye!")
                break

            if not cmd:
                continue

            if cmd.lower() in ('quit', 'exit', 'q'):
                print("Bye!")
                break

            cli.send(cmd)

    finally:
        cli.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
