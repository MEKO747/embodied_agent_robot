"""
共享常量、枚举和类型定义
"""

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional


# ── Agent 状态机 ─────────────────────────────────────────

class AgentState(Enum):
    IDLE = auto()           # 空闲，等待命令
    THINKING = auto()       # LLM 推理中
    MOVING = auto()         # 执行开环运动 (前进/后退/旋转)
    SEARCHING = auto()      # 旋转搜索目标
    FOLLOWING = auto()      # 视觉伺服跟踪目标
    REPORTING = auto()      # LLM 报告执行结果


# ── 工具结果 ─────────────────────────────────────────────

@dataclass
class ToolResult:
    success: bool
    message: str
    data: dict = field(default_factory=dict)


# ── 检测结果 ─────────────────────────────────────────────

@dataclass
class Detection:
    """单个检测结果"""
    label: str              # 类别名 (e.g. "bottle", "cup")
    color: str              # 检测到的颜色 (e.g. "green", "red", "unknown")
    cx: float               # 边界框中心 x (像素坐标)
    cy: float               # 边界框中心 y
    bbox_width: float       # 边界框宽度
    bbox_height: float      # 边界框高度
    confidence: float       # 置信度 [0, 1]


# ── 视觉伺服指令 ─────────────────────────────────────────

@dataclass
class ServoCommand:
    """视觉伺服 P 控制器的输出"""
    linear_x: float         # 前进速度 m/s (正=前进, 负=后退)
    linear_y: float         # 横向平移 m/s
    angular_z: float        # 旋转速度 rad/s
    state: str              # 当前状态: "centered" | "aligning" | "approaching" | "stopped" | "lost"
    error_x: float          # 水平误差 (px), cx - image_center
    error_area: float       # 面积误差 (比例值)


# ── 颜色映射 ─────────────────────────────────────────────

# 可识别的颜色名
KNOWN_COLORS = {"red", "green", "blue", "yellow", "orange", "purple", "white", "black"}

# 中文颜色名 → 英文
CN_COLOR_MAP = {
    "红": "red", "红色": "red",
    "绿": "green", "绿色": "green",
    "蓝": "blue", "蓝色": "blue",
    "黄": "yellow", "黄色": "yellow",
    "橙": "orange", "橙色": "orange",
    "紫": "purple", "紫色": "purple",
    "白": "white", "白色": "white",
    "黑": "black", "黑色": "black",
}
