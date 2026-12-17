"""Gemini wrapper: answers and generic completions, with caching, pacing and retries."""
import hashlib
import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types

from indic_rag.config import ROOT

LANG_NAMES = {"en": "English", "hi": "Hindi", "te": "Telugu"}
SYSTEM = (
    "You answer questions using ONLY the numbered passages provided. "
    "If the passages do not contain the answer, say so briefly instead of guessing. "
    "Be concise: one to three sentences. Cite the passages you used like [1] or [2]."
)
CACHE = ROOT / "data" / "raw" / "llm_cache"


def build_prompt(question: str, passages: list[dict], lang: str) -> str:
    context = "\n\n".join(
        f"[{i}] ({p['title']}) {p['text']}" for i, p in enumerate(passages, start=1)
    )
    return (
        f"Passages:\n{context}\n\n"
        f"Question: {question}\n\n"
        f"Write the answer in {LANG_NAMES[lang]}."
    )


class Generator:
    def __init__(self, model: str | None = None) -> None:
        load_dotenv(ROOT / ".env")
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is missing. Add it to the .env file.")
        self.client = genai.Client(
            api_key=key, http_options=types.HttpOptions(timeout=60_000)
        )
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-flash-latest")
        self.min_interval = float(os.getenv("GEMINI_MIN_INTERVAL", "4"))
        self._last_call = 0.0

    def complete(self, prompt: str, system: str, use_cache: bool = True) -> str:
        CACHE.mkdir(parents=True, exist_ok=True)
        key = hashlib.md5(f"{self.model}\n{system}\n{prompt}".encode("utf-8")).hexdigest()
        cache_file = CACHE / f"{key}.txt"
        if use_cache and cache_file.exists():
            return cache_file.read_text(encoding="utf-8")

        config = types.GenerateContentConfig(system_instruction=system, temperature=0.0)
        for attempt in range(6):
            pause = self.min_interval - (time.time() - self._last_call)
            if pause > 0:
                time.sleep(pause)
            self._last_call = time.time()
            try:
                resp = self.client.models.generate_content(
                    model=self.model, contents=prompt, config=config
                )
                text = (resp.text or "").strip()
                if text:
                    cache_file.write_text(text, encoding="utf-8")
                return text
            except Exception as exc:
                msg = str(exc).lower()
                retryable = ("429", "500", "503", "resource_exhausted", "unavailable",
                             "timeout", "timed out", "deadline")
                if any(c in msg for c in retryable):
                    wait = 5 * 2**attempt
                    print(f"  Gemini busy, rate-limited or timed out, waiting {wait}s ...")
                    time.sleep(wait)
                    continue
                raise
        raise RuntimeError("Gemini kept failing (quota or outage). Run the same command again later.")

    def answer(self, question: str, passages: list[dict], lang: str) -> str:
        return self.complete(build_prompt(question, passages, lang), SYSTEM)