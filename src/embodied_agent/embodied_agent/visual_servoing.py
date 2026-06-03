"""
视觉伺服 P 控制器 — 基于图像中心对齐

输入: bbox 中心坐标和尺寸
输出: (linear_x, angular_z) 速度指令

核心逻辑:
  angular_z = (image_center_x - bbox_cx) * kp_angular   — 水平对齐
  linear_x  = (bbox_area_ratio - target_area) * kp_linear — 距离控制

死区: |error_x| < deadband → 不旋转，直接前进
停止: bbox_height > stop_height → 足够近，停止
"""

import numpy as np


class VisualServo:
    """视觉伺服 P 控制器"""

    def __init__(
        self,
        kp_angular: float = 0.004,
        kp_linear: float = 0.002,
        target_bbox_area_ratio: float = 0.12,
        center_deadband: float = 25.0,
        stop_bbox_height: float = 200.0,
        max_linear: float = 0.25,
        max_angular: float = 0.4,
        image_width: int = 640,
        image_height: int = 480,
    ):
        self.kp_ang = kp_angular
        self.kp_lin = kp_linear
        self.target_area = target_bbox_area_ratio
        self.deadband = center_deadband
        self.stop_height = stop_bbox_height
        self.max_lin = max_linear
        self.max_ang = max_angular
        self.img_w = image_width
        self.img_h = image_height
        self._img_area = image_width * image_height

    def compute(
        self, cx: float, cy: float, bbox_w: float, bbox_h: float
    ) -> tuple[float, float, str]:
        """
        计算伺服速度指令。

        Args:
            cx, cy: 边界框中心 (像素坐标)
            bbox_w, bbox_h: 边界框宽高 (像素)

        Returns:
            (linear_x, angular_z, state):
              state ∈ {"centered_and_close", "approaching", "aligning", "searching"}
        """
        # ── 水平误差（正值 = 目标偏右，机器人需要右转）──
        center_x = self.img_w / 2.0
        error_x = cx - center_x

        # ── 面积误差 ──
        bbox_area = bbox_w * bbox_h
        current_area_ratio = bbox_area / self._img_area
        error_area = self.target_area - current_area_ratio  # 正值 = 太远, 负值 = 太近

        # ── angular_z: 水平对齐 ──
        angular_z = error_x * self.kp_ang
        angular_z = np.clip(angular_z, -self.max_ang, self.max_ang)

        # ── linear_x: 距离控制 ──
        linear_x = error_area * self.kp_lin
        linear_x = np.clip(linear_x, -self.max_lin, self.max_lin)

        # ── 死区处理 ──
        if abs(error_x) < self.deadband:
            # 水平已对齐，不旋转
            angular_z = 0.0
            # 检查距离
            if bbox_h >= self.stop_height:
                # 足够近，停止
                linear_x = 0.0
                state = "centered_and_close"
            else:
                # 对齐但还远 → 前进
                if linear_x < 0.05:
                    linear_x = 0.15  # 最低前进速度
                state = "approaching"
        else:
            # 未对齐 → 降低前进速度，优先对齐
            linear_x *= 0.5
            state = "aligning"

        return linear_x, angular_z, state

    def compute_with_linear_y(
        self, cx: float, cy: float, bbox_w: float, bbox_h: float
    ) -> tuple[float, float, float, str]:
        """
        带横向偏移的伺服（用于麦克纳姆底盘）。
        不仅水平对齐，也垂直对齐（linear_y 微调）。

        Returns:
            (linear_x, linear_y, angular_z, state)
        """
        center_x = self.img_w / 2.0
        center_y = self.img_h / 2.0
        error_x = cx - center_x
        error_y = cy - center_y

        bbox_area = bbox_w * bbox_h
        current_area_ratio = bbox_area / self._img_area
        error_area = self.target_area - current_area_ratio

        angular_z = np.clip(error_x * self.kp_ang, -self.max_ang, self.max_ang)
        linear_x = np.clip(error_area * self.kp_lin, -self.max_lin, self.max_lin)
        linear_y = np.clip(error_y * self.kp_ang * 0.5, -self.max_lin * 0.5, self.max_lin * 0.5)

        if abs(error_x) < self.deadband:
            angular_z = 0.0
            linear_y = 0.0
            if bbox_h >= self.stop_height:
                linear_x = 0.0
                return 0.0, 0.0, 0.0, "centered_and_close"
            if linear_x < 0.05:
                linear_x = 0.15
            return linear_x, 0.0, 0.0, "approaching"

        return linear_x, linear_y, angular_z, "aligning"

    def center_error(self, cx: float) -> float:
        """返回水平误差 (px)，正值=目标偏右"""
        return cx - self.img_w / 2.0
