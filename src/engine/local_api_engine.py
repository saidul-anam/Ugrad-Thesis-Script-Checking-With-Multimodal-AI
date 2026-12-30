import io
import base64
import requests
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, Dict, Any, List, Tuple
from PIL import Image
from src.engine.base_engine import BaseVLMEngine


class LocalAPIEngine(BaseVLMEngine):
    """
    Inference Engine using a local OpenAI-compatible API endpoint (e.g. LM Studio, vLLM, Ollama).
    Enables GPU-accelerated inference without allocating additional VRAM when a model
    is already running locally on a shared machine.

    On a vLLM server the requests carry the same inputs as GemmaCudaEngine: the full-resolution image
    (lossless PNG; the server's Gemma processor resizes it as the local processor does), the same
    instruction suffix, and the chat template's own thinking switch instead of `reasoning_effort`.
    Other servers keep the older settings (1280 px JPEG, at most 1536 new tokens on image requests).
    """

    def __init__(
        self,
        api_url: str = "http://localhost:1234/v1",
        model_id: Optional[str] = None,
        timeout: float = 300.0,
        max_concurrency: int = 16,
    ):
        self.api_url = api_url.rstrip("/")
        self.timeout = timeout
        self.max_concurrency = max(1, int(max_concurrency))
        self.context_window = 16384
        self.last_usage: Dict[str, Any] = {}
        self.server_kind = "unknown"
        self.model_id = self._resolve_model_id(model_id)
        self.exact_inputs = self.server_kind == "vllm"
        print(f"[LocalAPIEngine] Connected to {self.api_url} (model: '{self.model_id}', ctx: {self.context_window}, "
              f"server: {self.server_kind})")

    def _resolve_model_id(self, requested: Optional[str]) -> str:
        """Query /v1/models and match the requested model ID or active server model."""
        try:
            resp = requests.get(f"{self.api_url}/models", timeout=5.0)
            if resp.status_code == 200:
                data = resp.json().get("data", [])
                if any(m.get("owned_by") == "vllm" for m in data):
                    self.server_kind = "vllm"
                    max_len = next((m.get("max_model_len") for m in data if m.get("max_model_len")), None)
                    if max_len:
                        self.context_window = int(max_len)
                available_ids = [m.get("id", "") for m in data if m.get("id")]
                if available_ids:
                    # 1. Exact match
                    if requested and requested in available_ids:
                        return requested
                    # 2. Fuzzy match (e.g. 'google/gemma-4-31b-it' -> 'google/gemma-4-31b')
                    if requested:
                        clean_req = requested.lower().replace("-it", "").replace("_it", "").split("/")[-1]
                        for aid in available_ids:
                            clean_aid = aid.lower().split("/")[-1]
                            if clean_req in clean_aid or clean_aid in clean_req:
                                print(f"[LocalAPIEngine] Mapping model '{requested}' -> '{aid}' on API server.")
                                return aid
                    # 3. Prefer gemma if present
                    for aid in available_ids:
                        if "gemma" in aid.lower():
                            return aid
                    return available_ids[0]
        except Exception as e:
            print(f"[LocalAPIEngine] Note: Could not query {self.api_url}/models ({e}). Using requested ID.")
        return requested or "google/gemma-4-31b"

    def _payload(self, messages: List[Dict[str, Any]], temperature: float, top_p: float, max_tokens: int,
                 thinking_mode: bool) -> Dict[str, Any]:
        payload = {
            "model": self.model_id,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
        }
        if self.exact_inputs:
            payload["chat_template_kwargs"] = {"enable_thinking": bool(thinking_mode)}
        elif not thinking_mode:
            payload["reasoning_effort"] = "none"
        return payload

    def _post(self, payload: Dict[str, Any], timeout_val: float) -> Tuple[str, Dict[str, Any]]:
        """One chat completion; returns the text and its usage record (assigned by the caller, so that
        concurrent requests do not race on the usage totals)."""
        resp = requests.post(f"{self.api_url}/chat/completions", json=payload, timeout=timeout_val)
        if not resp.ok:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text}")
        data = resp.json()
        usage = data.get("usage", {})
        usage_rec = {
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "total_tokens": usage.get("total_tokens", 0),
            "context_window": self.context_window
        }
        choice = data["choices"][0]["message"]
        content = choice.get("content") or ""
        # If content is empty but reasoning is present, use reasoning as fallback
        if not content.strip() and "reasoning_content" in choice:
            content = choice.get("reasoning_content") or ""
        return content.strip(), usage_rec

    def _image_url(self, image: Image.Image) -> str:
        cache_attr = "_cached_png_b64" if self.exact_inputs else "_cached_b64"
        img_b64 = getattr(image, cache_attr, None)
        if not img_b64:
            src = image
            if image.mode != "RGB":
                image = image.convert("RGB")
            buf = io.BytesIO()
            if self.exact_inputs:
                image.save(buf, format="PNG")
            else:
                # Constrain image resolution to keep vision tokens within context budget
                max_dim = 1280
                if max(image.width, image.height) > max_dim:
                    scale = max_dim / max(image.width, image.height)
                    new_size = (int(image.width * scale), int(image.height * scale))
                    image = image.resize(new_size, Image.Resampling.LANCZOS)
                image.save(buf, format="JPEG", quality=85)
            img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
            try:
                setattr(src, cache_attr, img_b64)
            except Exception:
                pass
        mime = "png" if self.exact_inputs else "jpeg"
        return f"data:image/{mime};base64,{img_b64}"

    def _multimodal_payload(self, image: Image.Image, prompt: str, system_prompt: Optional[str], temperature: float,
                            top_p: float, max_new_tokens: int, thinking_mode: bool) -> Dict[str, Any]:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        user_content: List[Dict[str, Any]] = [
            {"type": "image_url", "image_url": {"url": self._image_url(image)}},
            {"type": "text", "text": prompt}
        ]
        if thinking_mode:
            user_content.append({"type": "text", "text": "\n(Include your analytical reasoning steps before concluding.)"})
        elif self.exact_inputs:
            user_content.append({"type": "text", "text": "\n(Do NOT include any external commentary. Output only the requested result.)"})

        messages.append({"role": "user", "content": user_content})

        # Cap max_tokens to preserve context headroom for image tokens (not needed on vLLM: the server
        # rejects a request that does not fit its max_model_len instead of truncating it)
        max_tokens = max_new_tokens if self.exact_inputs else min(max_new_tokens, 1536)
        return self._payload(messages, temperature, top_p, max_tokens, thinking_mode)

    def generate_text(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        top_p: float = 0.1,
        max_new_tokens: int = 3072,
        thinking_mode: bool = False,
        **kwargs: Any
    ) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        user_text = prompt
        if thinking_mode:
            user_text += "\n(Include your reasoning breakdown step by step.)"

        messages.append({"role": "user", "content": user_text})

        payload = self._payload(messages, temperature, top_p, max_new_tokens, thinking_mode)
        timeout_val = kwargs.get("max_time") or self.timeout
        try:
            content, self.last_usage = self._post(payload, timeout_val)
            return content
        except requests.exceptions.ConnectionError:
            raise ConnectionError(
                f"Could not connect to local API at {self.api_url}. "
                "Ensure LM Studio or your local API server is active and the model is loaded."
            )
        except Exception as e:
            raise RuntimeError(f"[LocalAPIEngine] API request failed: {e}")

    def generate_multimodal(
        self,
        image: Image.Image,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        top_p: float = 0.1,
        max_new_tokens: int = 3072,
        thinking_mode: bool = False,
        **kwargs: Any
    ) -> str:
        payload = self._multimodal_payload(image, prompt, system_prompt, temperature, top_p, max_new_tokens, thinking_mode)
        timeout_val = kwargs.get("max_time") or self.timeout
        try:
            content, self.last_usage = self._post(payload, timeout_val)
            return content
        except requests.exceptions.ConnectionError:
            raise ConnectionError(
                f"Could not connect to local API at {self.api_url}. "
                "Ensure LM Studio or your local API server is active and the model is loaded."
            )
        except Exception as e:
            raise RuntimeError(f"[LocalAPIEngine] Multimodal API request failed: {e}")

    def generate_multimodal_batch(
        self,
        images: List[Image.Image],
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        top_p: float = 0.1,
        max_new_tokens: int = 3072,
        thinking_mode: bool = False,
        **kwargs: Any
    ) -> List[str]:
        """Concurrent requests (a vLLM server batches them); answers come back in input order."""
        if len(images) <= 1 or self.max_concurrency <= 1:
            return super().generate_multimodal_batch(images, prompt, system_prompt, temperature, top_p,
                                                     max_new_tokens, thinking_mode, **kwargs)
        payloads = [self._multimodal_payload(im, prompt, system_prompt, temperature, top_p, max_new_tokens, thinking_mode)
                    for im in images]
        timeout_val = kwargs.get("max_time") or self.timeout
        try:
            with ThreadPoolExecutor(max_workers=min(self.max_concurrency, len(payloads))) as pool:
                results = list(pool.map(lambda p: self._post(p, timeout_val), payloads))
        except requests.exceptions.ConnectionError:
            raise ConnectionError(
                f"Could not connect to local API at {self.api_url}. "
                "Ensure LM Studio or your local API server is active and the model is loaded."
            )
        except Exception as e:
            raise RuntimeError(f"[LocalAPIEngine] Multimodal API request failed: {e}")
        for _, usage_rec in results:
            self.last_usage = usage_rec
        if results:
            self.__dict__["_last_usage"] = {
                "prompt_tokens": sum(int(u.get("prompt_tokens", 0) or 0) for _, u in results),
                "completion_tokens": sum(int(u.get("completion_tokens", 0) or 0) for _, u in results),
                "total_tokens": sum(int(u.get("total_tokens", 0) or 0) for _, u in results),
                "context_window": self.context_window,
            }
        return [content for content, _ in results]

    def get_engine_info(self) -> Dict[str, Any]:
        return {
            "engine": "LocalAPIEngine",
            "api_url": self.api_url,
            "model_id": self.model_id,
            "server_kind": self.server_kind,
            "exact_inputs": self.exact_inputs,
            "backend": "OpenAI-compatible HTTP API (LM Studio / vLLM / Ollama)"
        }
