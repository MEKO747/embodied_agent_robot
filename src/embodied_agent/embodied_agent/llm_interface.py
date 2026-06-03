"""
LLM 接口抽象层

支持三种后端:
  - openai_compatible: Mimo 2.5 / 任何 OpenAI-compatible API (含多模态视觉)
  - anthropic: Anthropic Messages API
  - local: 本地 HuggingFace transformers 模型

默认使用 Mimo 2.5 (OpenAI-compatible)。
多模态: chat() 方法支持 content 为 list 格式 (text + image_url) 直接发给 Mimo。
"""

from __future__ import annotations

import json
import logging
import re
import urllib.request
import urllib.error
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

# ── 工具调用解析 ───────────────────────────────────────────

# 匹配 "TOOL_CALL: tool_name | key=value | key=value" 格式
TOOL_CALL_RE = re.compile(
    r'TOOL_CALL:\s*(\w+)\s*(?:\|\s*([^|]+(?:\|\s*[^|]+)*))?',
    re.IGNORECASE
)
TOOL_PARAM_RE = re.compile(r'(\w+)\s*=\s*"([^"]*)"|(\w+)\s*=\s*([^\s|]+)')


@dataclass
class ToolCall:
    name: str
    params: dict[str, str] = field(default_factory=dict)


def parse_tool_call(text: str) -> Optional[ToolCall]:
    """从 LLM 响应文本中提取 TOOL_CALL: ... 格式"""
    m = TOOL_CALL_RE.search(text)
    if not m:
        return None
    name = m.group(1).strip()
    params_str = m.group(2) or ""

    params: dict[str, str] = {}
    for pm in TOOL_PARAM_RE.finditer(params_str):
        if pm.group(1) is not None:  # key="value"
            params[pm.group(1)] = pm.group(2)
        elif pm.group(3) is not None:  # key=value (无引号)
            params[pm.group(3)] = pm.group(4)

    return ToolCall(name=name, params=params)


# ── LLM 接口 ──────────────────────────────────────────────

@dataclass
class LLMResponse:
    text: str
    tool_call: Optional[ToolCall] = None
    raw_json: dict | None = None


class LLMInterface(ABC):
    """LLM 后端抽象基类"""

    @abstractmethod
    def chat(self, messages: list[dict], tools_schema: Optional[list[dict]] = None) -> LLMResponse:
        """发送消息，返回结构化响应"""
        ...


# ── OpenAI-compatible 实现 (Mimo 2.5) ────────────────────

class OpenAICompatibleLLM(LLMInterface):
    """OpenAI / Mimo 兼容后端 — 使用 urllib (无需 openai SDK)"""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str = "mimo-v2.5",
        temperature: float = 0.3,
        max_tokens: int = 1024,
        timeout: float = 15.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout

    def chat(self, messages: list[dict], tools_schema: Optional[list[dict]] = None) -> LLMResponse:
        endpoint = f"{self.base_url}/chat/completions"

        payload: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

        # 如果支持 function calling 且提供了 schema, 使用原生 tool calling
        if tools_schema:
            # 转为 OpenAI function calling 格式
            payload["tools"] = [
                {"type": "function", "function": t} for t in tools_schema
            ]
            payload["tool_choice"] = "auto"

        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            error_body = e.read().decode("utf-8") if e.fp else ""
            logger.error(f"LLM HTTP {e.code}: {error_body}")
            return LLMResponse(text=f"LLM API error: {e.code}")
        except Exception as e:
            logger.error(f"LLM request failed: {e}")
            return LLMResponse(text=f"LLM connection error: {e}")

        try:
            choice = body["choices"][0]
            msg = choice.get("message", {})

            # 检查是否有原生 function call
            tool_calls = msg.get("tool_calls", [])
            if tool_calls:
                tc = tool_calls[0]
                func_name = tc["function"]["name"]
                try:
                    func_args = json.loads(tc["function"]["arguments"])
                except json.JSONDecodeError:
                    func_args = {}
                return LLMResponse(
                    text=msg.get("content", ""),
                    tool_call=ToolCall(name=func_name, params=func_args),
                    raw_json=body,
                )

            # 检查 content 中的 TOOL_CALL: 字符串格式
            content = msg.get("content", "")
            tool_call = parse_tool_call(content)

            return LLMResponse(text=content, tool_call=tool_call, raw_json=body)

        except (KeyError, IndexError, json.JSONDecodeError) as e:
            logger.error(f"Failed to parse LLM response: {e}")
            return LLMResponse(text=str(body))


# ── Anthropic 实现 ────────────────────────────────────────

class AnthropicLLM(LLMInterface):
    """Anthropic Messages API 后端"""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str = "claude-sonnet-4-20250514",
        temperature: float = 0.3,
        max_tokens: int = 1024,
        timeout: float = 15.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout

    def chat(self, messages: list[dict], tools_schema: Optional[list[dict]] = None) -> LLMResponse:
        endpoint = f"{self.base_url}/messages"

        # 转换消息格式: OpenAI → Anthropic
        system_prompt = ""
        anthropic_msgs: list[dict] = []
        for m in messages:
            role = m["role"]
            content = m["content"]
            if role == "system":
                system_prompt = content
            elif role == "user":
                anthropic_msgs.append({"role": "user", "content": content})
            elif role == "assistant":
                # 分离 tool_calls 和文本
                text_parts = []
                for c in (content if isinstance(content, list) else [{"type": "text", "text": content}]):
                    if c.get("type") == "text":
                        text_parts.append(c["text"])
                anthropic_msgs.append({"role": "assistant", "content": "\n".join(text_parts)})
            elif role == "tool":
                # 工具返回值 → user 消息
                anthropic_msgs.append({
                    "role": "user",
                    "content": f"Tool result: {json.dumps(content, ensure_ascii=False)}"
                })

        payload: dict = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": anthropic_msgs,
            "temperature": self.temperature,
        }
        if system_prompt:
            payload["system"] = system_prompt

        if tools_schema:
            payload["tools"] = tools_schema

        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            error_body = e.read().decode("utf-8") if e.fp else ""
            logger.error(f"Anthropic HTTP {e.code}: {error_body}")
            return LLMResponse(text=f"Anthropic API error: {e.code}")
        except Exception as e:
            logger.error(f"Anthropic request failed: {e}")
            return LLMResponse(text=f"Anthropic connection error: {e}")

        try:
            text_parts = []
            tool_calls = []
            for block in body.get("content", []):
                if block.get("type") == "text":
                    text_parts.append(block["text"])
                elif block.get("type") == "tool_use":
                    tool_calls.append(block)

            text = "\n".join(text_parts)
            if tool_calls:
                tc = tool_calls[0]
                return LLMResponse(
                    text=text,
                    tool_call=ToolCall(name=tc["name"], params=tc.get("input", {})),
                    raw_json=body,
                )

            tool_call = parse_tool_call(text)
            return LLMResponse(text=text, tool_call=tool_call, raw_json=body)

        except (KeyError, IndexError) as e:
            logger.error(f"Failed to parse Anthropic response: {e}")
            return LLMResponse(text=str(body))


# ── 多模态消息构建 ──────────────────────────────────────

def build_user_message_with_image(text: str, image_b64: str, mime: str = "image/jpeg") -> dict:
    """
    构建包含文本 + 图片的 multimodal user 消息。

    Args:
        text: 用户指令文本
        image_b64: base64 编码的图片 (不含 data:xxx;base64, 前缀)
        mime: 图片 MIME 类型

    Returns:
        OpenAI-compatible 格式的 user message dict
    """
    # 检查 base64 大小 (API 通常限制 ~20MB 编码后)
    if len(image_b64) > 20 * 1024 * 1024:
        raise ValueError(f"Image too large: {len(image_b64)} bytes (max 20MB)")

    return {
        "role": "user",
        "content": [
            {"type": "text", "text": text},
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:{mime};base64,{image_b64}",
                    "detail": "high",  # 高细节模式 — 对物体检测更准确
                },
            },
        ],
    }


def build_system_prompt(tools_text: str) -> dict:
    """构建 system 消息"""
    return {"role": "system", "content": tools_text}


# ── 工厂函数 ──────────────────────────────────────────────

def create_llm(config: dict) -> LLMInterface:
    """根据配置创建 LLM 后端实例"""
    backend = config.get("llm_backend", "openai_compatible")

    if backend == "openai_compatible":
        return OpenAICompatibleLLM(
            base_url=config["llm_base_url"],
            api_key=config["llm_api_key"],
            model=config.get("llm_model", "mimo-v2.5"),
            temperature=float(config.get("llm_temperature", 0.3)),
            max_tokens=int(config.get("llm_max_tokens", 1024)),
            timeout=float(config.get("llm_timeout", 15.0)),
        )
    elif backend == "anthropic":
        return AnthropicLLM(
            base_url=config["llm_base_url"],
            api_key=config["llm_api_key"],
            model=config.get("llm_model", "claude-sonnet-4-20250514"),
            temperature=float(config.get("llm_temperature", 0.3)),
            max_tokens=int(config.get("llm_max_tokens", 1024)),
            timeout=float(config.get("llm_timeout", 15.0)),
        )
    else:
        raise ValueError(f"Unknown LLM backend: {backend}")
