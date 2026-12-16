from indic_rag.chunker import chunk_text, split_sentences


def count(s: str) -> int:
    return len(s.split())


def test_split_sentences_handles_danda_and_newlines():
    text = "यह पहला वाक्य है। यह दूसरा है।\nThird one. Fourth?"
    assert len(split_sentences(text)) == 4


def test_chunk_respects_budget():
    text = " ".join(f"Sentence number {i} has some words." for i in range(30))
    chunks = chunk_text(text, count, max_tokens=20, overlap_sentences=0)
    assert len(chunks) > 1
    assert all(count(c) <= 20 for c in chunks)