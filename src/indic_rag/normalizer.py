"""Query normalization: restore Hindi/Telugu typed in Latin letters to native script (LLM)."""
import json
import re

from indic_rag.utils import detect_script

SYSTEM = (
    "You are a query normalizer for a search system over English, Hindi and Telugu documents. "
    "Decide the language of the query: 'en' (English), 'hi' (Hindi) or 'te' (Telugu), including "
    "Hindi or Telugu typed in Latin letters. If the query is Hindi or Telugu typed in Latin letters, "
    "rewrite it in the native script of that language (Devanagari for Hindi, Telugu script for "
    "Telugu) with standard spelling, keeping the same words and meaning. Do NOT translate it. If the "
    "query is English, return it unchanged. Keep numbers, years and English words as they are. "
    "Return only JSON."
)
INDIC = re.compile(r"[\u0900-\u097f\u0c00-\u0c7f]")


class QueryNormalizer:
    def __init__(self, generator) -> None:
        self.generator = generator

    def normalize(self, query: str) -> tuple[str, str, bool]:
        """Return (text to search with, language code, whether the text was changed)."""
        if INDIC.search(query):
            return query, detect_script(query), False
        prompt = (
            f"Query: {query}\n\n"
            'Return ONLY JSON: {"lang": "en or hi or te", "text": "..."}'
        )
        try:
            raw = self.generator.complete(prompt, SYSTEM)
            data = json.loads(raw[raw.find("{") : raw.rfind("}") + 1])
            lang = str(data["lang"]).strip().lower()
            text = str(data["text"]).strip()
            if lang in ("en", "hi", "te") and text:
                return text, lang, text != query
        except Exception:
            pass
        return query, "en", False