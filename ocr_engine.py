"""OCR engine: extract text from frames via a vision LLM.

Supports two wire protocols, selected by ``PROVIDER``:

* ``openai``    – OpenAI-compatible ``/chat/completions`` (e.g. Gemini/Qwen via
                  an OpenAI-style gateway). Uses ``image_url`` data-URI blocks.
* ``anthropic`` – Anthropic ``/messages``. Uses base64 ``image`` source blocks.

Config comes from four env vars. Each is read unprefixed first, then with an
``LLM_`` prefix, then via the legacy SDK names — so old configs still work:

    PROVIDER   openai | anthropic   (default: anthropic)
    BASE_URL   API base url         (legacy: ANTHROPIC_BASE_URL)
    API_KEY    API key              (legacy: ANTHROPIC_API_KEY)
    MODEL      model name           (legacy: CLAUDE_MODEL, else a default)
"""

from __future__ import annotations

import base64
import io
import os

import numpy as np
from PIL import Image


def _cfg(name: str, *legacy: str) -> str | None:
    """Read config from env: unprefixed first, then LLM_<name>, then legacy names."""
    for key in (name, f"LLM_{name}", *legacy):
        value = os.environ.get(key)
        if value:
            return value
    return None


_PROMPT = (
    "以上是对一个文档页面滚动录屏中按顺序截取的多张截图，相邻截图之间有大量重叠内容。\n"
    "请提取这些截图中的完整文字内容，去除重叠重复的部分，按文档原始顺序输出。\n"
    "要求：\n"
    "- 严格按照原文输出，不要添加任何解释、总结或标注\n"
    "- 保持原文的格式结构（标题、列表、代码块等）\n"
    "- 去除所有重复内容，每段文字只输出一次\n"
    "- 只输出文字内容\n"
)


class OcrEngine:
    """Use a vision LLM (OpenAI- or Anthropic-compatible) to extract text."""

    def __init__(self) -> None:
        self.provider = (_cfg("PROVIDER") or "anthropic").lower()
        api_key = _cfg("API_KEY", "ANTHROPIC_API_KEY")
        base_url = _cfg("BASE_URL", "ANTHROPIC_BASE_URL")

        if self.provider == "openai":
            from openai import OpenAI

            self.model = _cfg("MODEL", "CLAUDE_MODEL") or "vertex_ai/gemini-2.5-pro"
            self._client = OpenAI(api_key=api_key, base_url=base_url)
        elif self.provider == "anthropic":
            from anthropic import Anthropic

            self.model = _cfg("MODEL", "CLAUDE_MODEL") or "claude-sonnet-4-6"
            # Anthropic() also reads ANTHROPIC_API_KEY/_BASE_URL from env on its
            # own; pass explicitly only when set so LLM_* takes precedence.
            kwargs: dict = {}
            if api_key:
                kwargs["api_key"] = api_key
            if base_url:
                kwargs["base_url"] = base_url
            self._client = Anthropic(**kwargs)
        else:
            raise ValueError(
                f"Unknown PROVIDER={self.provider!r}; expected 'openai' or 'anthropic'."
            )

    def _frame_to_base64(self, frame_rgb: np.ndarray) -> str:
        img = Image.fromarray(frame_rgb)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return base64.standard_b64encode(buf.getvalue()).decode("utf-8")

    def _build_prompt(self, previous_text: str) -> str:
        prompt = _PROMPT
        if previous_text:
            prompt += (
                "\n【重要】上一批截图已提取到的末尾内容如下，请严格从这之后继续，"
                "绝对不要重复输出以下内容：\n"
                f"```\n{previous_text}\n```\n"
            )
        return prompt

    def ocr_batch(
        self,
        frames: list[np.ndarray],
        previous_text: str = "",
    ) -> str:
        """Extract text from a batch of overlapping frames.

        Sends multiple frames to the model at once so it can visually detect
        overlap and produce deduplicated text.

        Parameters
        ----------
        frames : list of ndarray
            Batch of RGB frames (consecutive screenshots with scroll overlap).
        previous_text : str
            The tail of already-extracted text, so the model knows where to
            continue from and avoids duplicating.
        """
        prompt = self._build_prompt(previous_text)
        if self.provider == "openai":
            return self._ocr_openai(frames, prompt)
        return self._ocr_anthropic(frames, prompt)

    def _ocr_openai(self, frames: list[np.ndarray], prompt: str) -> str:
        content: list[dict] = []
        for frame in frames:
            b64 = self._frame_to_base64(frame)
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                }
            )
        content.append({"type": "text", "text": prompt})

        response = self._client.chat.completions.create(
            model=self.model,
            max_tokens=8192,
            messages=[{"role": "user", "content": content}],
        )
        return response.choices[0].message.content or ""

    def _ocr_anthropic(self, frames: list[np.ndarray], prompt: str) -> str:
        content: list[dict] = []
        for frame in frames:
            b64 = self._frame_to_base64(frame)
            content.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": b64,
                    },
                }
            )
        content.append({"type": "text", "text": prompt})

        response = self._client.messages.create(
            model=self.model,
            max_tokens=8192,
            messages=[{"role": "user", "content": content}],
        )
        # Concatenate all text blocks; non-text blocks (if any) are ignored.
        return "".join(
            block.text for block in response.content if block.type == "text"
        )
