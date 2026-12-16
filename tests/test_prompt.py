from indic_rag.generator import build_prompt


def test_build_prompt_mentions_language_and_numbers_sources():
    passages = [{"title": "A", "text": "text one"}, {"title": "B", "text": "text two"}]
    prompt = build_prompt("Q?", passages, "te")
    assert "Telugu" in prompt
    assert "[1]" in prompt and "[2]" in prompt