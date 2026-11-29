"""Vision-LLM OCR through any OpenAI-compatible chat endpoint.

Works with a hosted API, or a local server (LM Studio, `mlx_vlm.server`, Ollama) by
pointing `base_url` at it.
"""

import base64
import json
import os
import re
from pathlib import Path

import cv2
from openai import OpenAI

from .base import OcrResult, PageText

PROMPT = """You are a meticulous OCR engine digitizing a book from an overhead photo.
The photo shows one page or an open two-page spread.

Transcribe every printed word exactly as printed. Rules:
- Do not correct spelling, grammar, or punctuation. Do not paraphrase, summarize, or add commentary.
- Reflow lines within a paragraph into one line; keep paragraph breaks as blank lines.
- Rejoin words hyphenated only because of a line break; keep real hyphens.
- Include headings, running headers, footnotes, captions, and printed page numbers.
- Describe pictures only with a bracketed note like [Figure: ...]. Do not invent text.
- If a word is unreadable, write [illegible] rather than guessing.
- For a spread, transcribe the left page fully, then the right page.

Reply with JSON only, no code fence, in this shape:
{"pages": [{"position": "left|right|single", "page_number": "printed number or null", "text": "..."}],
 "legible": true,
 "issues": []}

Set "legible" to false and describe the problem in "issues" if any text is cut off by the image edge,
hidden by a hand or finger, blurred, glared out, or otherwise could not be read with full confidence."""

PROOFREAD_PROMPT = """You are proofreading local OCR text against the photo of a book page.
Compare the OCR text below against the photo and return ONLY the small errors that need fixing.
Do NOT repeat unchanged text.

Reply with JSON only, no code fence:
{"replacements": [{"find": "exact wrong substring from OCR text", "replace": "exact corrected text"}],
 "legible": true,
 "issues": []}

Set "legible" to false and describe the problem in "issues" if text is cut off, covered by a hand, blurred, or unreadable.

Local OCR text:
"""


class RecitationBlockedError(RuntimeError):
    """Raised when a cloud model refuses verbatim transcription via its recitation/content filter."""


def _encode(image_path: Path, max_side: int) -> str:
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Cannot read image {image_path}")
    h, w = image.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1:
        image = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return base64.b64encode(buf.tobytes()).decode()


def parse_response(content: str) -> OcrResult:
    body = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())
    if not body.startswith("{"):
        start, end = body.find("{"), body.rfind("}")
        if start != -1 and end > start:
            body = body[start : end + 1]
    data = json.loads(body, strict=False)
    pages = [
        PageText(
            position=str(p.get("position", "single")),
            label=None if p.get("page_number") in (None, "", "null") else str(p["page_number"]),
            text=str(p["text"]),
        )
        for p in data["pages"]
    ]
    return OcrResult(
        pages=pages,
        legible=bool(data.get("legible", True)),
        issues=[str(i) for i in data.get("issues", [])],
    )


GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def resolve_llm_config(
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
) -> tuple[str, str | None, str, str | None]:
    """Resolve (model, base_url, api_key, reasoning_effort) from flags and environment variables.

    Only reads pageturn-specific vars (PAGETURN_LLM_*) and standard provider keys
    (GEMINI_API_KEY, OPENAI_API_KEY, OPENROUTER_API_KEY) so unrelated shell vars like
    LLM_MODEL/LLM_BASE_URL from other tools do not hijack scans.
    """
    m = model or os.environ.get("PAGETURN_LLM_MODEL")
    url = base_url or os.environ.get("PAGETURN_LLM_BASE_URL")
    key = api_key or os.environ.get("PAGETURN_LLM_API_KEY")
    effort: str | None = None

    if m and m.startswith("gemini-"):
        url = url or GEMINI_OPENAI_BASE_URL
        key = key or os.environ.get("GEMINI_API_KEY") or os.environ.get("OPENAI_API_KEY")
        # Disable thinking tokens on Gemini Flash so OCR output tokens are not inflated.
        if "lite" not in m:
            effort = "none"
    elif url and "openrouter.ai" in url:
        key = key or os.environ.get("OPENROUTER_API_KEY")
    elif url:
        key = key or os.environ.get("OPENAI_API_KEY") or "local"
    else:
        if os.environ.get("GEMINI_API_KEY") and (not m or m.startswith("gemini-")):
            m = m or "gemini-flash-lite-latest"
            url = GEMINI_OPENAI_BASE_URL
            key = key or os.environ["GEMINI_API_KEY"]
            if "lite" not in m:
                effort = "none"
        elif os.environ.get("OPENAI_API_KEY"):
            key = key or os.environ["OPENAI_API_KEY"]
        elif os.environ.get("OPENROUTER_API_KEY"):
            url = OPENROUTER_BASE_URL
            key = key or os.environ["OPENROUTER_API_KEY"]

    if not m:
        raise ValueError("Specify --llm-model (or set GEMINI_API_KEY / PAGETURN_LLM_MODEL)")
    if not key:
        raise ValueError("Set GEMINI_API_KEY, OPENAI_API_KEY, OPENROUTER_API_KEY, or pass --llm-base-url for a local server")
    return m, url, key, effort


class LlmOcr:
    def __init__(
        self,
        model: str,
        base_url: str | None,
        api_key: str,
        max_side: int = 2048,
        reasoning_effort: str | None = None,
    ):
        self.name = f"llm:{model}"
        self.model = model
        self.max_side = max_side
        self.reasoning_effort = reasoning_effort
        self.client = OpenAI(base_url=base_url, api_key=api_key, max_retries=3, timeout=180)

    def _call(self, messages: list[dict]) -> str:
        kwargs: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "response_format": {"type": "json_object"},
        }
        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort
        try:
            response = self.client.chat.completions.create(**kwargs)
        except Exception:
            # Retry without optional parameters if the server/model does not support them.
            kwargs.pop("reasoning_effort", None)
            kwargs.pop("response_format", None)
            response = self.client.chat.completions.create(**kwargs)
        choice = response.choices[0]
        content = choice.message.content or ""
        finish = str(getattr(choice, "finish_reason", "") or "")
        if not content.strip() and ("recitation" in finish.lower() or "content_filter" in finish.lower()):
            raise RecitationBlockedError(f"Model blocked verbatim transcription ({finish})")
        return content

    def read(self, image_path: Path) -> OcrResult:
        data_url = "data:image/jpeg;base64," + _encode(image_path, self.max_side)
        messages = [{"role": "user", "content": [
            {"type": "text", "text": PROMPT},
            {"type": "image_url", "image_url": {"url": data_url}},
        ]}]
        last_error: Exception | None = None
        for _ in range(2):  # one retry for a malformed (non-JSON) reply
            content = self._call(messages)
            try:
                return parse_response(content)
            except (json.JSONDecodeError, KeyError, TypeError) as e:
                last_error = e
        raise RuntimeError(f"Model returned unparseable OCR output: {last_error}")

    def proofread(self, image_path: Path, local_result: OcrResult) -> OcrResult:
        """Patch local OCR text against the image without reciting the full page (avoids recitation filters)."""
        data_url = "data:image/jpeg;base64," + _encode(image_path, self.max_side)
        messages = [{"role": "user", "content": [
            {"type": "text", "text": PROOFREAD_PROMPT + local_result.full_text},
            {"type": "image_url", "image_url": {"url": data_url}},
        ]}]
        content = self._call(messages)
        body = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())
        if not body.startswith("{"):
            start, end = body.find("{"), body.rfind("}")
            if start != -1 and end > start:
                body = body[start : end + 1]
        data = json.loads(body, strict=False)
        replacements = data.get("replacements") or []
        new_pages: list[PageText] = []
        for p in local_result.pages:
            txt = p.text
            for rep in replacements:
                if not isinstance(rep, dict):
                    continue
                find = str(rep.get("find", ""))
                replace = str(rep.get("replace", ""))
                if find and find in txt:
                    txt = txt.replace(find, replace, 1)
            new_pages.append(PageText(position=p.position, label=p.label, text=txt))
        return OcrResult(
            pages=new_pages,
            legible=bool(data.get("legible", True)),
            issues=[str(i) for i in data.get("issues", [])],
            lines=local_result.lines,
            rotation_cw=local_result.rotation_cw,
        )
