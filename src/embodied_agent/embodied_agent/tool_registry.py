"""
工具注册与执行

注册的 7 个工具:
  move_forward(distance=0.5)   — 前进指定距离 (米)
  move_backward(distance=0.5)  — 后退指定距离 (米)
  rotate_left(degrees=90)      — 左转指定角度
  rotate_right(degrees=90)     — 右转指定角度
  stop_robot()                 — 立即停止
  search_object(name, color)   — 旋转搜索指定目标
  follow_object(name, stop_distance) — 视觉伺服跟踪目标
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING

from geometry_msgs.msg import Twist

from .config import ToolResult

if TYPE_CHECKING:
    from .agent_node import AgentNode

logger = logging.getLogger(__name__)

# ── 工具 Schema（发送给 LLM）────────────────────────────────

TOOL_SCHEMAS = [
    {
        "name": "move_forward",
        "description": "向前移动指定距离（米）。用于前进、靠近目标。",
        "parameters": {
            "type": "object",
            "properties": {
                "distance": {
                    "type": "number",
                    "description": "移动距离，单位米，范围 0.1-2.0",
                    "default": 0.5,
                }
            },
            "required": [],
        },
    },
    {
        "name": "move_backward",
        "description": "向后移动指定距离（米）。用于后退、远离障碍。",
        "parameters": {
            "type": "object",
            "properties": {
                "distance": {
                    "type": "number",
                    "description": "移动距离，单位米，范围 0.1-2.0",
                    "default": 0.5,
                }
            },
            "required": [],
        },
    },
    {
        "name": "rotate_left",
        "description": "向左（逆时针）旋转指定角度。用于左转、调整方向。",
        "parameters": {
            "type": "object",
            "properties": {
                "degrees": {
                    "type": "number",
                    "description": "旋转角度，范围 1-360",
                    "default": 90,
                }
            },
            "required": [],
        },
    },
    {
        "name": "rotate_right",
        "description": "向右（顺时针）旋转指定角度。用于右转、调整方向。",
        "parameters": {
            "type": "object",
            "properties": {
                "degrees": {
                    "type": "number",
                    "description": "旋转角度，范围 1-360",
                    "default": 90,
                }
            },
            "required": [],
        },
    },
    {
        "name": "stop_robot",
        "description": "立即停止机器人所有运动。用于紧急停车或完成操作。",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "search_object",
        "description": (
            "搜索指定物体。机器人将原地旋转扫描环境，使用摄像头寻找目标。"
            "找到后自动对齐并靠近。如果没找到会报告失败。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "object_name": {
                    "type": "string",
                    "description": "要搜索的物体名称，如 'bottle', 'cup', 'chair'",
                },
                "color": {
                    "type": "string",
                    "description": "可选的颜色限定，如 'green', 'red', 'blue'。不指定则不限颜色。",
                },
            },
            "required": ["object_name"],
        },
    },
    {
        "name": "follow_object",
        "description": (
            "跟踪并跟随已检测到的物体。使用视觉伺服保持物体在画面中心，"
            "自动靠近直到距离足够近。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "object_name": {
                    "type": "string",
                    "description": "要跟踪的物体名称",
                },
                "stop_distance": {
                    "type": "number",
                    "description": "停止距离。'close'=很近, 'medium'=中等, 默认为 close",
                    "default": "close",
                },
            },
            "required": ["object_name"],
        },
    },
]

# ── 工具系统提示 (发送给 LLM) ─────────────────────────────

TOOL_SYSTEM_PROMPT = """你是运行在麦克纳姆轮小车上的具身智能机器人控制代理。

你的大脑是一个多模态视觉模型，可以直接看摄像头画面理解场景。

你有以下工具。回复时使用格式:
TOOL_CALL: tool_name | param1=0.5 | param2="green"

可用工具:
- move_forward(distance=0.5): 前进指定距离(米)。范围 0.1-2.0。
- move_backward(distance=0.5): 后退指定距离(米)。范围 0.1-2.0。
- rotate_left(degrees=90): 左转指定角度。范围 1-360。
- rotate_right(degrees=90): 右转指定角度。范围 1-360。
- stop_robot(): 立即停止。
- search_object(object_name="bottle", color="green"): 旋转搜索指定物体和颜色。找到后自动跟踪靠近并停止。
- follow_object(object_name="bottle"): 视觉伺服跟踪已检测到的物体直到靠近。

语言支持: 中文/English/Français/日本語 等任何语言均可。

规则:
1. 每次只输出一个 TOOL_CALL
2. 用户说"找X" / "find X" / "search X" / "cherche X" → 使用 search_object
3. 用户说"左转" / "turn left" / "à gauche" → 使用 rotate_left
4. 用户说"前进" / "go forward" / "avance" → 使用 move_forward
5. 用户说"停" / "stop" / "arrête" → 使用 stop_robot
6. 执行完成后报告状态"""


# ── 工具执行器 ─────────────────────────────────────────────

class ToolExecutor:
    """工具执行器 — 将 LLM 工具调用映射到机器人动作"""

    def __init__(self, agent: AgentNode):
        self._agent = agent

    def execute(self, tool_name: str, params: dict) -> ToolResult:
        """执行工具调用，返回结果。在 LLM 线程中调用。"""
        method = getattr(self, f'_tool_{tool_name}', None)
        if method is None:
            return ToolResult(False, f"Unknown tool: {tool_name}")

        logger.info(f"Executing tool: {tool_name}({params})")
        try:
            return method(params)
        except Exception as e:
            logger.exception(f"Tool {tool_name} failed")
            return ToolResult(False, f"Tool execution error: {e}")

    # ── 运动工具 ───────────────────────────────────────

    def _tool_move_forward(self, params: dict) -> ToolResult:
        distance = float(params.get("distance", 0.5))
        distance = max(0.1, min(2.0, distance))
        duration = self._agent.move_duration_per_meter * distance
        return self._execute_move(0.25, 0.0, 0.0, duration, f"Forward {distance:.1f}m")

    def _tool_move_backward(self, params: dict) -> ToolResult:
        distance = float(params.get("distance", 0.5))
        distance = max(0.1, min(2.0, distance))
        duration = self._agent.move_duration_per_meter * distance
        return self._execute_move(-0.2, 0.0, 0.0, duration, f"Backward {distance:.1f}m")

    def _tool_rotate_left(self, params: dict) -> ToolResult:
        degrees = float(params.get("degrees", 90))
        degrees = max(1, min(360, degrees))
        duration = self._agent.rotate_duration_per_90deg * (degrees / 90.0)
        return self._execute_move(0.0, 0.0, 0.5, duration, f"Rotate left {degrees}°")

    def _tool_rotate_right(self, params: dict) -> ToolResult:
        degrees = float(params.get("degrees", 90))
        degrees = max(1, min(360, degrees))
        duration = self._agent.rotate_duration_per_90deg * (degrees / 90.0)
        return self._execute_move(0.0, 0.0, -0.5, duration, f"Rotate right {degrees}°")

    def _tool_stop_robot(self, params: dict) -> ToolResult:
        self._execute_move(0.0, 0.0, 0.0, 0.0, "Stop")
        return ToolResult(True, "Robot stopped")

    def _execute_move(self, vx: float, vy: float, vz: float, duration: float, desc: str) -> ToolResult:
        """发布速度指令，等待 duration 秒，然后停止"""
        twist = Twist()
        twist.linear.x = vx
        twist.linear.y = vy
        twist.angular.z = vz

        self._agent.set_agent_twist(twist)

        if duration > 0:
            import time
            time.sleep(duration)

        # 停止
        self._agent.set_agent_twist(Twist())

        return ToolResult(True, f"Completed: {desc}", {"duration": duration, "description": desc})

    # ── 搜索工具 ───────────────────────────────────────

    def _tool_search_object(self, params: dict) -> ToolResult:
        object_name = params.get("object_name", "")
        color = params.get("color")

        if not object_name:
            return ToolResult(False, "object_name is required")

        # 设置搜索目标
        self._agent.set_search_target(object_name, color)

        # 进入 SEARCHING 状态 — 控制循环旋转扫描
        self._agent.enter_search_mode()

        # 等待搜索完成（阻塞在 LLM 线程）
        search_result = self._agent.wait_for_search_done()

        if not search_result.success:
            return search_result

        # 搜索成功找到目标 → 自动等待跟随完成
        # (_mimo_search_check 已触发 enter_follow_mode)
        follow_result = self._agent.wait_for_follow_done()
        return follow_result

    # ── 跟随工具 ───────────────────────────────────────

    def _tool_follow_object(self, params: dict) -> ToolResult:
        object_name = params.get("object_name", "")
        stop_mode = params.get("stop_distance", "close")

        if not object_name:
            return ToolResult(False, "object_name is required")

        # 设置跟随目标
        self._agent.set_search_target(object_name, None)
        self._agent.enter_follow_mode(stop_mode)

        result = self._agent.wait_for_follow_done()

        return result
