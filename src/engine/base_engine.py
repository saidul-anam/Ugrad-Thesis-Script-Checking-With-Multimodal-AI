from abc import ABC, abstractmethod
from typing import Optional, Dict, Any, List
from PIL import Image


class BaseVLMEngine(ABC):
    """Abstract interface for Multimodal Vision-Language and Text Inference Engines."""

    @abstractmethod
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
        """Generate response from an input image and prompt."""
        pass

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
        """The same prompt on several images, one answer per image, in order. Engines that can run the
        requests together override this; the default runs them one by one."""
        return [self.generate_multimodal(image=im, prompt=prompt, system_prompt=system_prompt,
                                         temperature=temperature, top_p=top_p, max_new_tokens=max_new_tokens,
                                         thinking_mode=thinking_mode, **kwargs)
                for im in images]

    @abstractmethod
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
        """Generate response for text-only input."""
        pass

    @abstractmethod
    def get_engine_info(self) -> Dict[str, Any]:
        """Return engine metadata, hardware profile, and runtime configuration."""
        pass

    # Every engine reports a request's tokens by assigning `self.last_usage`; the setter also keeps running
    # totals, so a caller can measure the calls and tokens of any stretch of work (src/utils/stage_timer.py).
    @property
    def last_usage(self) -> Dict[str, Any]:
        return self.__dict__.get("_last_usage", {})

    @last_usage.setter
    def last_usage(self, value: Dict[str, Any]) -> None:
        self.__dict__["_last_usage"] = value or {}
        if value:
            t = self.usage_totals
            t["calls"] += 1
            t["prompt_tokens"] += int(value.get("prompt_tokens", 0) or 0)
            t["completion_tokens"] += int(value.get("completion_tokens", 0) or 0)

    @property
    def usage_totals(self) -> Dict[str, int]:
        """Model calls and tokens since the engine was created."""
        return self.__dict__.setdefault("_usage_totals", {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0})

    def get_last_usage(self) -> Dict[str, Any]:
        """Return token usage of the most recent inference request."""
        return self.last_usage

    def format_last_usage(self) -> str:
        """Format last token usage as a concise context string, e.g.: [Context: 1,185/4,096 tokens (28.9%) | in:1,050 out:135]"""
        usage = self.get_last_usage()
        if not usage or not usage.get("total_tokens"):
            return ""
        total = usage.get("total_tokens", 0)
        max_ctx = usage.get("context_window", 4096)
        pct = (total / max_ctx * 100) if max_ctx > 0 else 0
        prompt_t = usage.get("prompt_tokens", 0)
        comp_t = usage.get("completion_tokens", 0)
        return f"[Context: {total:,}/{max_ctx:,} tokens ({pct:.1f}%) | in:{prompt_t:,} out:{comp_t:,}]"
