"""
具身智能 Agent 节点 — Mimo 多模态 LLM + 工具调用 + 视觉伺服

架构:
  - 双线程: ROS2 spin 线程 + LLM worker 线程
  - 状态机: IDLE → THINKING → (MOVING|SEARCHING|FOLLOWING) → REPORTING → IDLE
  - 视觉: 直接抓相机帧 → base64 编码 → 发给 Mimo 多模态理解
  - 订阅 /agent/command (用户命令) 和 /camera/image_raw/compressed (相机)
  - 发布 /cmd_vel/agent (速度指令) 和 /agent/status (状态反馈)
"""

from __future__ import annotations

import base64
import json
import logging
import os
import threading
import time
from collections import deque
from typing import Optional

import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from geometry_msgs.msg import Twist

from .config import AgentState, ToolResult
from .llm_interface import (
    LLMInterface, LLMResponse, create_llm,
    build_user_message_with_image, build_system_prompt,
)
from .tool_registry import ToolExecutor, TOOL_SCHEMAS, TOOL_SYSTEM_PROMPT
from .visual_servoing import VisualServo

logger = logging.getLogger(__name__)


class AgentNode(Node):
    """具身 Agent 主节点 — Mimo 多模态视觉"""

    def __init__(self):
        super().__init__('agent_node')

        # ── 参数 ──
        self.declare_parameter('command_topic', '/agent/command')
        self.declare_parameter('status_topic', '/agent/status')
        self.declare_parameter('cmd_vel_topic', '/cmd_vel/agent')
        self.declare_parameter('camera_http_url', 'http://10.246.251.19:8080/latest.jpg')
        self.declare_parameter('llm_backend', 'openai_compatible')
        self.declare_parameter('llm_model', 'mimo-v2.5')
        self.declare_parameter('llm_base_url', 'https://api.xiaomimimo.com/v1')
        self.declare_parameter('llm_api_key', '')
        self.declare_parameter('llm_temperature', 0.3)
        self.declare_parameter('llm_max_tokens', 1024)
        self.declare_parameter('llm_timeout', 15.0)
        self.declare_parameter('jpeg_quality', 70)            # 发给 Mimo 的 JPEG 质量
        self.declare_parameter('default_linear_speed', 0.3)
        self.declare_parameter('default_angular_speed', 0.5)
        self.declare_parameter('move_duration_per_meter', 3.0)
        self.declare_parameter('rotate_duration_per_90deg', 1.2)
        self.declare_parameter('search_angular_speed', 0.4)
        self.declare_parameter('search_scan_segment', 60.0)
        self.declare_parameter('search_segment_pause', 1.0)
        self.declare_parameter('search_full_scan_timeout', 45.0)
        self.declare_parameter('servo_kp_angular', 0.004)
        self.declare_parameter('servo_kp_linear', 0.002)
        self.declare_parameter('servo_target_bbox_area_ratio', 0.12)
        self.declare_parameter('servo_center_deadband', 25.0)
        self.declare_parameter('servo_stop_bbox_height', 200.0)
        self.declare_parameter('servo_max_approach_speed', 0.25)
        self.declare_parameter('servo_max_turn_speed', 0.4)
        self.declare_parameter('watchdog_timeout', 2.0)

        # 运动参数
        self.move_duration_per_meter = self.get_parameter('move_duration_per_meter').value
        self.rotate_duration_per_90deg = self.get_parameter('rotate_duration_per_90deg').value

        # ── LLM 初始化 ──
        api_key = self.get_parameter('llm_api_key').value or os.environ.get('MIMO_API_KEY', '')
        llm_config = {
            'llm_backend': self.get_parameter('llm_backend').value,
            'llm_model': self.get_parameter('llm_model').value,
            'llm_base_url': self.get_parameter('llm_base_url').value,
            'llm_api_key': api_key,
            'llm_temperature': self.get_parameter('llm_temperature').value,
            'llm_max_tokens': self.get_parameter('llm_max_tokens').value,
            'llm_timeout': self.get_parameter('llm_timeout').value,
        }
        self._llm: LLMInterface = create_llm(llm_config)
        self.get_logger().info(f"LLM: {llm_config['llm_backend']} ({llm_config['llm_model']})")

        # ── 视觉伺服 ──
        self._servo = VisualServo(
            kp_angular=self.get_parameter('servo_kp_angular').value,
            kp_linear=self.get_parameter('servo_kp_linear').value,
            target_bbox_area_ratio=self.get_parameter('servo_target_bbox_area_ratio').value,
            center_deadband=self.get_parameter('servo_center_deadband').value,
            stop_bbox_height=self.get_parameter('servo_stop_bbox_height').value,
            max_linear=self.get_parameter('servo_max_approach_speed').value,
            max_angular=self.get_parameter('servo_max_turn_speed').value,
        )

        # ── 工具执行器 ──
        self._tool_exec = ToolExecutor(self)

        # ── 线程安全 ──
        self._state_lock = threading.Lock()
        self._cmd_lock = threading.Lock()

        # ── 状态机 ──
        self._state: AgentState = AgentState.IDLE
        self._state_enter_time: float = time.time()

        # ── 命令队列 ──
        self._command_queue: deque[str] = deque()
        self._command_event = threading.Event()

        # ── 相机帧缓存 (HTTP 从 RPi 获取, 绕过 DDS) ──
        self._camera_url = self.get_parameter('camera_http_url').value
        self._latest_jpeg_b64: Optional[str] = None
        self._frame_lock = threading.Lock()

        # ── 搜索/跟随状态 ──
        self._search_target: str = ""
        self._search_color: Optional[str] = None
        self._search_done = threading.Event()
        self._search_result: Optional[ToolResult] = None

        self._follow_stop_mode: str = "close"
        self._follow_done = threading.Event()
        self._follow_result: Optional[ToolResult] = None

        # 搜索/跟随控制属性 (必须在 __init__ 初始化)
        self._asked_mimo_this_segment: bool = False
        self._last_mimo_follow_query: float = 0.0
        self._mimo_query_pending: bool = False

        # ── Mimo 视觉理解结果 ──
        self._last_vision_result: dict = {}  # Mimo 返回的物体位置描述
        self._vision_lock = threading.Lock()

        # ── Agent 输出 Twist ──
        self._agent_twist: Twist = Twist()
        self._twist_stamp: float = time.time()

        # ── ROS2 接口 ──
        self._cmd_pub = self.create_publisher(
            Twist, self.get_parameter('cmd_vel_topic').value, 10
        )
        self._status_pub = self.create_publisher(
            String, self.get_parameter('status_topic').value, 10
        )
        self._cmd_sub = self.create_subscription(
            String, self.get_parameter('command_topic').value, self._command_cb, 10
        )
        # 注意: 图像不再通过 DDS 订阅，改用 HTTP 直取 (camera_http_url)

        # ── 定时器 ──
        self._control_timer = self.create_timer(0.05, self._control_cb)  # 20Hz
        self._jpeg_timer = self.create_timer(0.5, self._fetch_camera_frame)  # 2Hz
        self._watchdog_timer = self.create_timer(0.5, self._watchdog_cb)

        # ── LLM 线程 ──
        self._llm_running = True
        self._llm_thread = threading.Thread(target=self._llm_loop, daemon=True)
        self._llm_thread.start()

        self.get_logger().info('agent_node started — Mimo multimodal mode — /agent/command')

    # ── 相机 ──────────────────────────────────────────

    def _fetch_camera_frame(self):
        """HTTP 从 RPi 获取最新 JPEG → base64 缓存"""
        try:
            import urllib.request
            req = urllib.request.Request(self._camera_url)
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                jpeg_bytes = resp.read()
            if jpeg_bytes and len(jpeg_bytes) > 100:
                b64 = base64.b64encode(jpeg_bytes).decode('ascii')
                with self._frame_lock:
                    self._latest_jpeg_b64 = b64
        except Exception:
            pass  # 网络抖动时忽略, 保留旧帧

    def _get_frame_b64(self) -> Optional[str]:
        """获取最新帧 base64"""
        with self._frame_lock:
            return self._latest_jpeg_b64

    # ── ROS2 回调 ──────────────────────────────────────

    def _command_cb(self, msg: String):
        cmd = msg.data.strip()
        if not cmd:
            return
        # 去重: 连续相同命令只保留一个
        with self._cmd_lock:
            if self._command_queue and self._command_queue[-1] == cmd:
                return
            self._command_queue.append(cmd)
        self._command_event.set()

    def _control_cb(self):
        """20Hz 控制循环"""
        with self._state_lock:
            state = self._state

        twist = Twist()

        if state == AgentState.SEARCHING:
            twist = self._search_control()
        elif state == AgentState.FOLLOWING:
            twist = self._follow_control()
        else:
            # IDLE / THINKING / REPORTING / MOVING:
            # 直接使用 _agent_twist (由 tool_executor 设置)
            # 仅在时间戳有效期内有效
            if time.time() - self._twist_stamp < self.get_parameter('watchdog_timeout').value:
                twist = self._agent_twist

        self._cmd_pub.publish(twist)

    def _watchdog_cb(self):
        if time.time() - self._twist_stamp > self.get_parameter('watchdog_timeout').value:
            if self._state not in (AgentState.IDLE, AgentState.THINKING, AgentState.REPORTING):
                self._agent_twist = Twist()

    # ── LLM 循环 ───────────────────────────────────────

    def _llm_loop(self):
        """LLM worker 线程"""
        while self._llm_running:
            signaled = self._command_event.wait(timeout=1.0)
            if not signaled:
                continue

            with self._cmd_lock:
                if not self._command_queue:
                    self._command_event.clear()
                    continue
                command = self._command_queue.popleft()
                if not self._command_queue:
                    self._command_event.clear()

            self._transition_to(AgentState.THINKING)
            self._publish_status(f"THINKING: {command}")
            self.get_logger().info(f'Processing: {command}')

            # 判断是否需要视觉 (搜索/找/寻找/看看 → 需要图片)
            needs_vision = any(w in command.lower() for w in
                               ('find', 'search', 'look', 'see', '找', '看', '搜索', '绿色', '红色',
                                '蓝色', 'bottle', 'cup', 'chair', 'person', 'object'))

            # 构建消息
            system_msg = build_system_prompt(TOOL_SYSTEM_PROMPT)

            if needs_vision:
                # 带图片的多模态请求
                img_b64 = self._get_frame_b64()
                if img_b64:
                    user_msg = build_user_message_with_image(
                        f"用户命令: {command}\n\n请观察图片，判断目标物体在画面中的位置（左侧/右侧/中间/未出现），"
                        f"决定调用哪个工具。",
                        img_b64,
                    )
                else:
                    # 还没有图像 → 纯文本
                    user_msg = {
                        "role": "user",
                        "content": f"用户命令: {command}\n\n(摄像头图像暂无数据，请先尝试旋转搜索)"
                    }
            else:
                user_msg = {
                    "role": "user",
                    "content": f"用户命令: {command}\n\n这是一个纯运动指令，决定调用哪个工具。"
                }

            messages = [system_msg, user_msg]

            try:
                response = self._llm.chat(messages, TOOL_SCHEMAS)
            except Exception as e:
                self.get_logger().error(f'LLM call failed: {e}')
                self._transition_to(AgentState.IDLE)
                self._publish_status(f"IDLE (LLM error: {e})")
                continue

            if response.tool_call:
                tool_name = response.tool_call.name
                params = response.tool_call.params

                self.get_logger().info(f'Tool: {tool_name}({params})')

                result = self._tool_exec.execute(tool_name, params)

                self._transition_to(AgentState.REPORTING)
                self._publish_status(f"RESULT: {result.message}")

                # 让 LLM 总结
                summary_msg = {
                    "role": "user",
                    "content": f"工具执行结果: {result.message}\n请用简短中文向用户报告。"
                }
                try:
                    summary_resp = self._llm.chat([system_msg, summary_msg])
                    self._publish_status(f"DONE: {summary_resp.text}")
                except Exception:
                    self._publish_status(f"DONE: {result.message}")
            else:
                self._publish_status(f"REPLY: {response.text}")

            self._transition_to(AgentState.IDLE)

    # ── Mimo 视觉理解 ──────────────────────────────────

    def _ask_mimo_about_scene(self, params: dict) -> Optional[str]:
        """
        将当前相机帧发给 Mimo，询问目标物体在画面中的位置和距离。
        返回自然语言文本。
        """
        img_b64 = self._get_frame_b64()
        if not img_b64:
            return None

        object_name = params.get('object_name', 'object')
        color = params.get('color', '')

        # 要求结构化回复, 便于解析
        target_desc = f"{color} {object_name}".strip() if color else object_name
        question = (
            f"图中是否有「{target_desc}」？请用一句话回答，格式: "
            f"「[有/没有]。[左/中/右]。[大/中/小]」"
            f"例如「有。中。小」或「有。右。大」或「没有」。"
        )

        try:
            response = self._llm.chat([
                build_system_prompt("你是视觉分析助手。严格按用户要求的格式回答，不要多余的话。"),
                build_user_message_with_image(question, img_b64),
            ])
            self.get_logger().info(f'Mimo vision: {response.text[:150]}')
            with self._vision_lock:
                self._last_vision_result = {'text': response.text, 'params': params}
            return response.text
        except Exception as e:
            self.get_logger().error(f'Mimo vision query failed: {e}')
            return None

    def _check_scene_for_target(self) -> Optional[str]:
        """
        搜索过程中查询 Mimo: 目标是否在画面中？
        返回 'left' / 'center' / 'right' / None (未找到)
        """
        result = self._ask_mimo_about_scene({
            'object_name': self._search_target,
            'color': self._search_color or '',
        })
        if not result:
            return None
        text = result.strip()
        # 检查是否说 "没有"
        if text.startswith('没有') or text.startswith('没看到') or 'not found' in text.lower():
            return None
        if '没有。' in text or '没看到。' in text:
            return None
        # 解析位置关键词: 优先匹配完整词
        # "中。" / "中间" → center; "右。" / "右侧" → right; "左。" / "左侧" → left
        # 用句号分隔的第二个字段通常是位置
        parts = [p.strip() for p in text.replace('。', '.').split('.')]
        if len(parts) >= 2:
            pos_part = parts[1]
            if pos_part in ('右', '右侧', '右边', 'right'):
                return 'right'
            if pos_part in ('左', '左侧', '左边', 'left'):
                return 'left'
            if pos_part in ('中', '中间', '中心', 'center'):
                return 'center'
        # Fallback: 整个文本中搜索
        if '右侧' in text or '右边' in text or ('右' in text and '左右' not in text):
            return 'right'
        if '左侧' in text or '左边' in text or ('左' in text and '左右' not in text):
            return 'left'
        if '中间' in text or '中心' in text:
            return 'center'
        return 'found'  # 有目标但不确定位置

    # ── 状态机 ────────────────────────────────────────

    def _transition_to(self, new_state: AgentState):
        with self._state_lock:
            old = self._state
            if old != new_state:
                self.get_logger().info(f'State: {old.name} → {new_state.name}')
                self._state = new_state
                self._state_enter_time = time.time()

    # ── 搜索模式 ──────────────────────────────────────

    def set_search_target(self, object_name: str, color: Optional[str]):
        self._search_target = object_name
        self._search_color = color
        self._search_detected = False
        self._search_result = None
        self._search_done.clear()
        self.get_logger().info(
            f'Search target: {object_name} color={color}'
        )

    def enter_search_mode(self):
        self._transition_to(AgentState.SEARCHING)
        self._publish_status(f"SEARCHING: {self._search_target}")

    def wait_for_search_done(self) -> ToolResult:
        self._search_done.wait(timeout=self.get_parameter('search_full_scan_timeout').value)
        if self._search_result is None:
            self._transition_to(AgentState.IDLE)
            return ToolResult(False, f"Search timeout: {self._search_target} not found")
        return self._search_result

    def _search_control(self) -> Twist:
        """搜索控制 — 分段旋转, 每段停顿让 Mimo 看图"""
        now = time.time()
        elapsed = now - self._state_enter_time
        search_timeout = self.get_parameter('search_full_scan_timeout').value
        segment = self.get_parameter('search_scan_segment').value
        pause = self.get_parameter('search_segment_pause').value
        ang_speed = self.get_parameter('search_angular_speed').value

        if elapsed > search_timeout:
            self._search_result = ToolResult(False, f"Search exhausted: {self._search_target} not found")
            self._search_done.set()
            self._transition_to(AgentState.REPORTING)
            return Twist()

        seg_duration = (segment / 360.0) * (2 * 3.14159) / ang_speed
        cycle = seg_duration + pause
        phase = elapsed % cycle

        twist = Twist()
        if phase < seg_duration:
            # 旋转阶段 — 进入下一段前重置标志
            self._asked_mimo_this_segment = False
            twist.angular.z = ang_speed
        elif not self._asked_mimo_this_segment:
            # 刚进入停顿 → 异步问 Mimo（仅一次）
            self._asked_mimo_this_segment = True
            threading.Thread(target=self._mimo_search_check, daemon=True).start()
            twist.angular.z = 0.0
        else:
            # 停顿剩余时间
            twist.angular.z = 0.0

        return twist

    def _mimo_search_check(self):
        """异步查询 Mimo 目标是否在画面中"""
        # 防止旧线程在状态已变更后误触发
        if self._state != AgentState.SEARCHING:
            return
        result = self._check_scene_for_target()
        if result:
            self._search_result = ToolResult(
                True,
                f"Found {self._search_target} at {result}",
                {"position": result}
            )
            self._search_done.set()
            self.enter_follow_mode("close")
            self._transition_to(AgentState.FOLLOWING)
            self._publish_status(f"FOUND: {self._search_target} at {result} — following")

    # ── 跟随模式 ──────────────────────────────────────

    def enter_follow_mode(self, stop_mode: str = "close"):
        self._follow_stop_mode = stop_mode
        self._follow_result = None
        self._follow_done.clear()
        self._transition_to(AgentState.FOLLOWING)
        self._publish_status(f"FOLLOWING: {self._search_target}")

    def wait_for_follow_done(self) -> ToolResult:
        self._follow_done.wait(timeout=60.0)
        if self._follow_result is None:
            self._transition_to(AgentState.IDLE)
            return ToolResult(False, "Follow timeout or target lost")
        return self._follow_result

    def _follow_control(self) -> Twist:
        """
        追踪靠近控制 — Mimo 视觉反馈 + 精细速度控制

        策略:
          每 0.8s 发一帧给 Mimo, 解析结构化回复决定动作:
          - 丢失 → 慢转重新搜索
          - 左/右 (不论大小) → 只旋转, 不前进 (保持目标在视野内)
          - 中 + 小 → 慢速前进靠近
          - 中 + 中 → 中速前进
          - 中 + 大 → 停止 (已到达)
          - found (位置不明) → 极慢前进 + 微转
        """
        elapsed = time.time() - self._state_enter_time
        max_ang = self.get_parameter('servo_max_turn_speed').value
        max_lin = self.get_parameter('servo_max_approach_speed').value

        # 高频查询 Mimo (0.8s 间隔, 更快响应)
        if not self._mimo_query_pending and elapsed - self._last_mimo_follow_query > 0.8:
            self._mimo_query_pending = True
            self._last_mimo_follow_query = elapsed
            threading.Thread(target=self._async_mimo_follow_query, daemon=True).start()

        with self._vision_lock:
            vision_text = self._last_vision_result.get('text', '')
        pos, size = self._parse_vision_reply(vision_text)

        twist = Twist()

        if pos == 'lost':
            # 目标丢失 → 慢转回找, 不倒车
            twist.angular.z = max_ang * 0.3
            if elapsed > 8.0:
                self._follow_result = ToolResult(False, "Target lost during follow")
                self._follow_done.set()
                self._transition_to(AgentState.REPORTING)
                return Twist()

        elif pos == '左':
            # 偏左 → 只旋转对齐, 不前进
            twist.angular.z = max_ang * (0.6 if size == '大' else 0.8)
        elif pos == '右':
            twist.angular.z = -max_ang * (0.6 if size == '大' else 0.8)

        elif pos == '中':
            if size == '大':
                # 居中且很近 → 到达!
                self._follow_result = ToolResult(True, f"Reached {self._search_target}")
                self._follow_done.set()
                self._transition_to(AgentState.REPORTING)
                self._publish_status("REACHED target — stopped")
                return Twist()
            elif size == '中':
                twist.linear.x = max_lin * 0.7   # 居中中距 → 中速前进
            else:
                twist.linear.x = max_lin * 0.4   # 居中远距 → 慢速前进

        elif pos == 'found':
            # 有目标但位置不确定 → 极慢前进 (不旋转, 避免错误方向)
            twist.linear.x = max_lin * 0.2

        # 总超时
        if elapsed > 45.0:
            self._follow_result = ToolResult(False, "Follow timeout")
            self._follow_done.set()
            self._transition_to(AgentState.REPORTING)
            return Twist()

        return twist

    def _parse_vision_reply(self, text: str) -> tuple[str, str]:
        """
        解析 Mimo 结构化回复: 「有。左。小」 → ('左', '小')
        返回 (position, size)，position: '左'/'中'/'右'/'found'/'lost'
        """
        if not text:
            return ('lost', '')
        t = text.strip()
        # 否定
        if t.startswith('没有') or '没看到' in t:
            return ('lost', '')
        # 按句号/点分割
        parts = [p.strip() for p in t.replace('。', '.').split('.')]
        pos = 'found'
        size = ''
        for p in parts:
            p_clean = p.strip()
            if p_clean in ('左', '左侧', '左边', 'left'):
                pos = '左'
            elif p_clean in ('右', '右侧', '右边', 'right'):
                pos = '右'
            elif p_clean in ('中', '中间', '中心', 'center'):
                pos = '中'
            elif p_clean in ('大', '近', '很大', 'close', 'large', 'big'):
                size = '大'
            elif p_clean in ('中', '中等', 'medium'):
                if not size:
                    size = '中'
            elif p_clean in ('小', '远', 'small', 'far'):
                size = '小'
        return (pos, size)

    def _async_mimo_follow_query(self):
        """异步查询 Mimo: 目标位置和大小"""
        try:
            self._ask_mimo_about_scene({
                'object_name': self._search_target,
                'color': self._search_color or '',
            })
        finally:
            self._mimo_query_pending = False

    # ── 辅助方法 ──────────────────────────────────────

    def set_agent_twist(self, twist: Twist):
        self._agent_twist = twist
        self._twist_stamp = time.time()

    def _publish_status(self, text: str):
        msg = String()
        msg.data = text
        self._status_pub.publish(msg)
        self.get_logger().info(f'Status: {text}')

    def destroy_node(self):
        self._llm_running = False
        self._command_event.set()
        if self._llm_thread.is_alive():
            self._llm_thread.join(timeout=2.0)
        self._cmd_pub.publish(Twist())
        self.get_logger().info('agent_node shut down')
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = AgentNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
