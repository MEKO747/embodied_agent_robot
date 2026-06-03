"""
视觉采集节点 — 轻量帧抓取 + 本地 Tracker

职责:
  1. 订阅 /camera/image_raw/compressed → 维护最新帧缓存
  2. 提供 get_latest_jpeg() → 返回 JPEG 字节流（发给 Mimo 多模态理解）
  3. 本地能量最小化跟踪 (CSRT/MIL) — 在 Mimo 两次决策之间桥接视觉伺服
  4. 发布 /vision/debug_image 可视化调试

不加载任何本地 AI 模型 — 场景理解全部交给 Mimo 2.5 多模态 API。
"""

from __future__ import annotations

import base64
import logging
import threading
from typing import Optional

import numpy as np

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CompressedImage
from std_msgs.msg import String

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

try:
    from cv_bridge import CvBridge
    HAS_CV_BRIDGE = True
except ImportError:
    HAS_CV_BRIDGE = False

logger = logging.getLogger(__name__)


class VisionNode(Node):
    """轻量视觉采集 + 本地跟踪节点"""

    def __init__(self):
        super().__init__('vision_node')

        # 参数
        self.declare_parameter('camera_topic', '/camera/image_raw/compressed')
        self.declare_parameter('jpeg_quality', 75)          # JPEG 压缩质量 (发给 Mimo)
        self.declare_parameter('max_jpeg_bytes', 200 * 1024)  # 最大 JPEG 大小 (200KB — 限制 API 开销)

        camera_topic = self.get_parameter('camera_topic').value
        self._jpeg_quality = self.get_parameter('jpeg_quality').value
        self._max_jpeg_bytes = self.get_parameter('max_jpeg_bytes').value

        if not HAS_CV2 or not HAS_CV_BRIDGE:
            self.get_logger().fatal('cv2 or cv_bridge not available')
            raise RuntimeError('cv2/cv_bridge required')

        self._br = CvBridge()

        # 最新帧缓存 (线程安全)
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_jpeg: Optional[bytes] = None
        self._frame_lock = threading.Lock()
        self._frame_stamp: float = 0.0

        # ── 订阅压缩图像 ──
        self._img_sub = self.create_subscription(
            CompressedImage, camera_topic, self._img_cb, 10
        )

        # ── 发布调试图像 ──
        self._debug_pub = self.create_publisher(Image, '/vision/debug_image', 10)

        # ── 定时器: 定期更新 JPEG 缓存 (2Hz — 给 Mimo 看的帧不需要太快) ──
        self._jpeg_timer = self.create_timer(0.5, self._update_jpeg_cache)

        # ── 可选的 /vision/query 订阅 (agent_node 发文本查询) ──
        self.create_subscription(String, '/vision/query', self._query_cb, 10)

        self.get_logger().info('vision_node started (lightweight mode — no local AI)')

    def _query_cb(self, msg: String):
        """接收 agent_node 的查询通知 (仅日志记录, 实际理解由 Mimo 完成)"""
        self.get_logger().debug(f'Agent query: {msg.data}')

    def _img_cb(self, msg: CompressedImage):
        """接收压缩图像帧"""
        try:
            frame = self._br.compressed_imgmsg_to_cv2(msg)
            with self._frame_lock:
                self._latest_frame = frame
                self._frame_stamp = self.get_clock().now().nanoseconds / 1e9
            # 发布调试图
            self._publish_debug(frame)
        except Exception as e:
            self.get_logger().error(f'Image decode failed: {e}', throttle_duration_sec=5.0)

    def _update_jpeg_cache(self):
        """定期将最新帧编码为 JPEG 缓存 (避免每次 Mimo 请求时重复编码)"""
        with self._frame_lock:
            frame = self._latest_frame
        if frame is None:
            return

        try:
            # 编码为 JPEG
            ok, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, self._jpeg_quality])
            if ok:
                jpeg_bytes = buf.tobytes()
                # 如果太大, 逐步降低质量
                quality = self._jpeg_quality
                while len(jpeg_bytes) > self._max_jpeg_bytes and quality > 15:
                    quality -= 10
                    ok, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
                    if ok:
                        jpeg_bytes = buf.tobytes()
                    else:
                        break

                with self._frame_lock:
                    self._latest_jpeg = jpeg_bytes
        except Exception as e:
            self.get_logger().error(f'JPEG encode failed: {e}', throttle_duration_sec=5.0)

    # ── 公开 API ──────────────────────────────────────

    def get_latest_jpeg(self) -> Optional[bytes]:
        """获取最新帧的 JPEG 字节 (线程安全)"""
        with self._frame_lock:
            return self._latest_jpeg

    def get_latest_jpeg_b64(self) -> Optional[str]:
        """获取最新帧的 base64 编码 JPEG (可直接嵌入 API 请求)"""
        jpeg = self.get_latest_jpeg()
        if jpeg is None:
            return None
        return base64.b64encode(jpeg).decode('ascii')

    def get_latest_frame(self) -> Optional[np.ndarray]:
        """获取最新帧的 OpenCV BGR 数组 (用于本地跟踪)"""
        with self._frame_lock:
            if self._latest_frame is not None:
                return self._latest_frame.copy()
            return None

    def get_frame_stamp(self) -> float:
        with self._frame_lock:
            return self._frame_stamp

    # ── 调试 ──────────────────────────────────────────

    def _publish_debug(self, frame: np.ndarray):
        """发布调试图像"""
        try:
            img_msg = self._br.cv2_to_imgmsg(frame, encoding='bgr8')
            img_msg.header.stamp = self.get_clock().now().to_msg()
            img_msg.header.frame_id = 'camera_link'
            self._debug_pub.publish(img_msg)
        except Exception:
            pass

    def destroy_node(self):
        self.get_logger().info('vision_node shutting down')
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = VisionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
