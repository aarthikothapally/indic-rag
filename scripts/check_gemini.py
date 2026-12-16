import os
import re

from dotenv import load_dotenv
from google import genai

from indic_rag.config import ROOT

_SKIP = ("image", "lite", "preview", "omni")
_PREFERRED = ("gemini-3.5-flash", "gemini-3.5-flash-lite")


def pick_model(configured: str, usable: list[str]) -> str:
    if configured in usable:
        return configured
    for name in _PREFERRED:
        if name in usable:
            return name
    plain = [name for name in usable if not any(part in name for part in _SKIP)]

    def version(name: str) -> tuple[int, int]:
        match = re.search(r"(\d+)\.(\d+)", name)
        return (int(match.group(1)), int(match.group(2))) if match else (0, 0)

    pool = plain or usable
    if not pool:
        raise SystemExit("No Flash model with generateContent is available for this key.")
    return max(pool, key=version)


def main() -> None:
    load_dotenv(ROOT / ".env")
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise SystemExit("GEMINI_API_KEY is missing in .env")
    client = genai.Client(api_key=key)

    usable: list[str] = []
    print("Flash models your key can use:")
    for m in client.models.list():
        actions = getattr(m, "supported_actions", None) or []
        name = m.name.replace("models/", "")
        if "generateContent" in actions and "flash" in name:
            usable.append(name)
            print("  ", name)

    configured = os.getenv("GEMINI_MODEL", "").strip()
    model = pick_model(configured, usable)
    if configured and configured != model:
        print(f"\n{configured} is not available for this key. Using {model} instead.")
    print(f"\nTesting model: {model}")
    resp = client.models.generate_content(
        model=model, contents="Say hello in Telugu, Hindi and English, on one line."
    )
    print(resp.text)


if __name__ == "__main__":
    main()