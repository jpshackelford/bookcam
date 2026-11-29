import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import cv2
import numpy as np
import pytest
from synth import render_spread

from pageturn.ocr.llm import LlmOcr, parse_response

GOOD = {"pages": [{"position": "left", "page_number": "12", "text": "Left text."},
                  {"position": "right", "page_number": None, "text": "Right text."}],
        "legible": False, "issues": ["thumb covers the last line"]}


class FakeOpenAIServer:
    """Speaks just enough of the OpenAI chat completions protocol, replaying scripted replies."""

    def __init__(self, replies: list[str]):
        self.replies = replies
        self.requests: list[dict] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append(body)
                content = outer.replies[min(len(outer.requests), len(outer.replies)) - 1]
                payload = json.dumps({
                    "id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": content}}],
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"

    def close(self):
        self.httpd.shutdown()


@pytest.fixture
def page_image(tmp_path):
    path = tmp_path / "page.jpg"
    cv2.imwrite(str(path), render_spread(1, 0, False))
    return path


@pytest.fixture
def server():
    servers = []

    def make(replies):
        s = FakeOpenAIServer(replies)
        servers.append(s)
        return s

    yield make
    for s in servers:
        s.close()


def test_reads_a_page_through_the_chat_api(server, page_image):
    s = server(["```json\n" + json.dumps(GOOD) + "\n```"])
    result = LlmOcr("vision-model", s.url, "key", max_side=640).read(page_image)

    assert [p.text for p in result.pages] == ["Left text.", "Right text."]
    assert [p.label for p in result.pages] == ["12", None]
    assert not result.legible and result.issues == ["thumb covers the last line"]

    request = s.requests[0]
    assert request["model"] == "vision-model" and request["temperature"] == 0
    parts = request["messages"][0]["content"]
    url = next(p["image_url"]["url"] for p in parts if p["type"] == "image_url")
    assert url.startswith("data:image/jpeg;base64,")
    sent = cv2.imdecode(np.frombuffer(base64.b64decode(url.split(",", 1)[1]), np.uint8), cv2.IMREAD_COLOR)
    assert max(sent.shape[:2]) == 640  # downscaled to the requested longest side


def test_one_malformed_reply_is_retried(server, page_image):
    s = server(["Sorry, here is the text: ...", json.dumps(GOOD)])
    result = LlmOcr("m", s.url, "key").read(page_image)
    assert result.pages[0].text == "Left text." and len(s.requests) == 2


def test_repeated_malformed_replies_raise(server, page_image):
    s = server(["not json", "still not json"])
    with pytest.raises(RuntimeError, match="unparseable"):
        LlmOcr("m", s.url, "key").read(page_image)


def test_missing_legible_field_defaults_to_legible():
    result = parse_response(json.dumps({"pages": [{"position": "single", "page_number": "null", "text": "x"}]}))
    assert result.legible and result.pages[0].label is None


def test_parse_response_allows_unescaped_newlines_and_preamble():
    from pageturn.ocr.llm import parse_response

    raw = (
        "Here is the transcription:\n```json\n"
        "{\"pages\": [{\"position\": \"single\", \"page_number\": \"5\", "
        "\"text\": \"Line one\nLine two\"}], \"legible\": true, \"issues\": []}"
        "\n```"
    )
    res = parse_response(raw)
    assert len(res.pages) == 1
    assert res.pages[0].label == "5"
    assert "Line one\nLine two" == res.pages[0].text


def test_resolve_llm_config_supports_gemini_and_local(monkeypatch):
    from pageturn.ocr.llm import GEMINI_OPENAI_BASE_URL, resolve_llm_config

    for k in ("PAGETURN_LLM_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY", "LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"):
        monkeypatch.delenv(k, raising=False)

    monkeypatch.setenv("GEMINI_API_KEY", "test-gem-key")
    m, url, key, effort = resolve_llm_config()
    assert m == "gemini-flash-lite-latest"
    assert url == GEMINI_OPENAI_BASE_URL
    assert key == "test-gem-key"
    assert effort is None

    m2, url2, key2, effort2 = resolve_llm_config(model="gemini-flash-latest")
    assert m2 == "gemini-flash-latest"
    assert url2 == GEMINI_OPENAI_BASE_URL
    assert effort2 == "none"

    m3, url3, key3, effort3 = resolve_llm_config(model="gemma3:4b", base_url="http://127.0.0.1:11434/v1")
    assert m3 == "gemma3:4b" and url3 == "http://127.0.0.1:11434/v1" and key3 == "local" and effort3 is None


def test_resolve_llm_config_ignores_unrelated_llm_model_env(monkeypatch):
    from pageturn.ocr.llm import GEMINI_OPENAI_BASE_URL, resolve_llm_config

    for k in ("PAGETURN_LLM_API_KEY", "PAGETURN_LLM_MODEL", "PAGETURN_LLM_BASE_URL", "OPENAI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    # Simulate another tool (e.g. OpenHands) setting generic LLM_MODEL / LLM_BASE_URL in the shell
    monkeypatch.setenv("LLM_MODEL", "litellm_proxy/unrelated-model")
    monkeypatch.setenv("LLM_BASE_URL", "https://proxy.example.com")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-key")

    m, url, key, _ = resolve_llm_config()
    assert m == "gemini-flash-lite-latest"
    assert url == GEMINI_OPENAI_BASE_URL
    assert key == "gem-key"


def test_recitation_filter_raises_and_proofread_patches_local_text(tmp_path):
    import cv2
    import numpy as np
    import pytest
    from pageturn.ocr.base import OcrResult, PageText
    from pageturn.ocr.llm import LlmOcr, RecitationBlockedError

    img = tmp_path / "page.jpg"
    cv2.imwrite(str(img), np.full((200, 300, 3), 240, np.uint8))

    class _Msg:
        def __init__(self, content):
            self.content = content

    class _Choice:
        def __init__(self, content, finish_reason):
            self.message = _Msg(content)
            self.finish_reason = finish_reason

    class _Resp:
        def __init__(self, content, finish_reason):
            self.choices = [_Choice(content, finish_reason)]

    calls = []
    class _FakeCompletions:
        def create(self, **kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                return _Resp(None, "content_filter: RECITATION")
            return _Resp(
                '{"replacements": [{"find": "Corpus Christ", "replace": "Corpus Christi"}, {"find": "1948", "replace": "1347"}], "legible": true, "issues": []}',
                "stop",
            )

    ocr = LlmOcr("gemini-flash-lite-latest", "https://example.invalid/v1", "test-key")
    ocr.client = type("C", (), {"chat": type("Ch", (), {"completions": _FakeCompletions()})()})()

    with pytest.raises(RecitationBlockedError):
        ocr.read(img)
    assert len(calls) == 1  # must not waste a duplicate retry on RECITATION

    local = OcrResult(pages=[PageText("single", "viii", "John Hatcher, Corpus Christ College, 1948.")])
    patched = ocr.proofread(img, local)
    assert patched.legible
    assert patched.pages[0].label == "viii"
    assert patched.pages[0].text == "John Hatcher, Corpus Christi College, 1347."
