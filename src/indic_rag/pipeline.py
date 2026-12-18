"""End-to-end RAG: normalize the query, detect language, retrieve, generate."""
from indic_rag.generator import Generator
from indic_rag.normalizer import QueryNormalizer
from indic_rag.retriever import Retriever
from indic_rag.utils import detect_script, normalize


class RAGPipeline:
    def __init__(
        self,
        k: int = 5,
        retrieve_lang: str = "any",  # "any" = search all languages, "same" = question language only
        normalize_queries: bool = False,  # the demo app turns this on
        retriever: Retriever | None = None,
        generator: Generator | None = None,
    ) -> None:
        self.k = k
        self.retrieve_lang = retrieve_lang
        self.normalize_queries = normalize_queries
        self.retriever = retriever or Retriever()
        self.generator = generator or Generator()
        self.normalizer = QueryNormalizer(self.generator)

    def ask(self, question: str) -> dict:
        question = normalize(question)
        if self.normalize_queries:
            search_query, lang, restored = self.normalizer.normalize(question)
        else:
            search_query, lang, restored = question, detect_script(question), False
        doc_lang = lang if self.retrieve_lang == "same" else None
        passages = self.retriever.search(search_query, k=self.k, doc_lang=doc_lang)
        answer = self.generator.answer(search_query, passages, lang)
        return {
            "question": question,
            "search_query": search_query,
            "lang": lang,
            "restored": restored,
            "answer": answer,
            "sources": passages,
        }