from indic_rag.utils import detect_script, normalize


def test_detect_script():
    assert detect_script("తెలుగు భాష") == "te"
    assert detect_script("हिन्दी भाषा") == "hi"
    assert detect_script("plain english") == "en"


def test_normalize_strips():
    assert normalize("  hello ") == "hello"