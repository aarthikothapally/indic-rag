"""End-to-end RAG: detect language, retrieve, generate."""
from indic_rag.generator import Generator
from indic_rag.retriever import Retriever
from indic_rag.utils import detect_script, normalize


class RAGPipeline:
    def __init__(
        self,
        k: int = 5,
        retrieve_lang: str = "any",  # "any" = search all languages, "same" = question language only
        retriever: Retriever | None = None,
        generator: Generator | None = None,
    ) -> None:
        self.k = k
        self.retrieve_lang = retrieve_lang
        self.retriever = retriever or Retriever()
        self.generator = generator or Generator()

    def ask(self, question: str) -> dict:
        question = normalize(question)
        lang = detect_script(question)
        doc_lang = lang if self.retrieve_lang == "same" else None
        passages = self.retriever.search(question, k=self.k, doc_lang=doc_lang)
        answer = self.generator.answer(question, passages, lang)
        return {"question": question, "lang": lang, "answer": answer, "sources": passages}