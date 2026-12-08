import os
from typing import Any


class GeminiQueryProvider:
    """Shared Gemini Developer API client for query understanding and answers."""

    def __init__(self, client: Any, model: str):
        self.client = client
        self.model = model

    @classmethod
    def from_environment(cls):
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            return None
        try:
            from google import genai
        except ImportError as exc:
            raise RuntimeError("Gemini support is not installed; install with: pip install -e '.[gemini]'") from exc
        model = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
        return cls(genai.Client(api_key=api_key, vertexai=False), model)
