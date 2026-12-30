import base64
import io

from PIL import Image

import src.engine.local_api_engine as api_mod
from src.engine.local_api_engine import LocalAPIEngine


class _Resp:
    def __init__(self, data, status=200):
        self._data, self.status_code, self.ok, self.text = data, status, status == 200, ""

    def json(self):
        return self._data


def _fake_server(monkeypatch, owned_by):
    sent = []

    def get(url, timeout=None):
        return _Resp({"data": [{"id": "gemma-4-31b-it-qat", "owned_by": owned_by, "max_model_len": 16384}]})

    def post(url, json=None, timeout=None):
        sent.append(json)
        text = next(c["text"] for c in json["messages"][-1]["content"] if c["type"] == "text")
        return _Resp({"choices": [{"message": {"content": f"echo {text} {len(sent)}"}}],
                      "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}})

    monkeypatch.setattr(api_mod.requests, "get", get)
    monkeypatch.setattr(api_mod.requests, "post", post)
    return sent


def test_vllm_requests_carry_the_cuda_engine_inputs(monkeypatch):
    sent = _fake_server(monkeypatch, "vllm")
    eng = LocalAPIEngine(api_url="http://x/v1", model_id="google/gemma-4-31b-it")
    assert eng.exact_inputs and eng.context_window == 16384
    page = Image.new("RGB", (2480, 3508), "white")
    eng.generate_multimodal(page, "Transcribe.", system_prompt="sys", max_new_tokens=3072)
    p = sent[-1]
    url = p["messages"][-1]["content"][0]["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
    img = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
    assert img.size == (2480, 3508)                                   # not downscaled
    texts = [c["text"] for c in p["messages"][-1]["content"] if c["type"] == "text"]
    assert texts[-1].startswith("\n(Do NOT include any external commentary")
    assert p["max_tokens"] == 3072 and p["chat_template_kwargs"] == {"enable_thinking": False}
    assert "reasoning_effort" not in p


def test_other_servers_keep_the_old_request(monkeypatch):
    sent = _fake_server(monkeypatch, "lmstudio")
    eng = LocalAPIEngine(api_url="http://x/v1")
    assert not eng.exact_inputs
    eng.generate_multimodal(Image.new("RGB", (2480, 3508), "white"), "Transcribe.", max_new_tokens=3072)
    p = sent[-1]
    assert p["messages"][-1]["content"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert p["max_tokens"] == 1536 and p["reasoning_effort"] == "none"
    assert len(p["messages"][-1]["content"]) == 2


def test_batch_keeps_order_and_counts_every_request(monkeypatch):
    _fake_server(monkeypatch, "vllm")
    eng = LocalAPIEngine(api_url="http://x/v1", max_concurrency=4)
    before = eng.usage_totals["calls"]
    crops = [Image.new("RGB", (100 + i, 40), "white") for i in range(6)]
    out = eng.generate_multimodal_batch(crops, "Read the line.")
    assert len(out) == 6 and all(o.startswith("echo Read the line.") for o in out)
    assert eng.usage_totals["calls"] - before == 6
    assert eng.last_usage["prompt_tokens"] == 60
    assert eng.last_usage["completion_tokens"] == 12
    assert eng.last_usage["total_tokens"] == 72


def test_vllm_respects_thinking_mode_flag(monkeypatch):
    sent = _fake_server(monkeypatch, "vllm")
    eng = LocalAPIEngine(api_url="http://x/v1", model_id="google/gemma-4-31b-it")
    page = Image.new("RGB", (200, 100), "white")
    eng.generate_multimodal(page, "Grade.", thinking_mode=True)
    assert sent[-1]["chat_template_kwargs"] == {"enable_thinking": True}
    eng.generate_multimodal(page, "Grade.", thinking_mode=False)
    assert sent[-1]["chat_template_kwargs"] == {"enable_thinking": False}

