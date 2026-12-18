from indic_rag.normalizer import QueryNormalizer


class FakeGen:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls = 0

    def complete(self, prompt: str, system: str, use_cache: bool = True) -> str:
        self.calls += 1
        return self.reply


def test_native_script_skips_the_llm():
    gen = FakeGen("")
    text, lang, changed = QueryNormalizer(gen).normalize("భారత రాజ్యాంగం ఎప్పుడు ఆమోదించారు?")
    assert lang == "te" and not changed and gen.calls == 0


def test_romanized_query_is_restored():
    gen = FakeGen('{"lang": "hi", "text": "भारत की राजधानी क्या है?"}')
    text, lang, changed = QueryNormalizer(gen).normalize("Bharat ki rajdhani kya hai?")
    assert lang == "hi" and changed and "राजधानी" in text


def test_bad_reply_falls_back_to_the_original_query():
    gen = FakeGen("not json")
    assert QueryNormalizer(gen).normalize("hello") == ("hello", "en", False)