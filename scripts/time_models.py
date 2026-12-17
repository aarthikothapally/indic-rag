import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types

from indic_rag.config import ROOT

SKIP = ("image", "tts", "live", "audio", "embedding", "robotics", "computer")


def main() -> None:
    load_dotenv(ROOT / ".env")
    client = genai.Client(
        api_key=os.getenv("GEMINI_API_KEY"), http_options=types.HttpOptions(timeout=40_000)
    )
    names = []
    for m in client.models.list():
        n = m.name.replace("models/", "")
        actions = getattr(m, "supported_actions", None) or []
        if "generateContent" in actions and "flash" in n and not any(s in n for s in SKIP):
            names.append(n)
    names.sort(key=lambda n: ("lite" not in n, n))

    print("seconds  model")
    for n in names[:6]:
        t = time.time()
        try:
            r = client.models.generate_content(model=n, contents="Reply with the single word: ok")
            print(f"{time.time() - t:6.1f}   {n}   -> {(r.text or '').strip()[:15]}")
        except Exception as exc:
            print(f"{time.time() - t:6.1f}   {n}   FAILED: {str(exc)[:70]}")


if __name__ == "__main__":
    main()