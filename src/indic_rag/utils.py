import unicodedata


def normalize(text: str) -> str:
    return unicodedata.normalize("NFC", text).strip()


def detect_script(text: str) -> str:
    te = sum(1 for c in text if "\u0c00" <= c <= "\u0c7f")
    hi = sum(1 for c in text if "\u0900" <= c <= "\u097f")
    if te > hi and te > 0:
        return "te"
    if hi > 0:
        return "hi"
    return "en"