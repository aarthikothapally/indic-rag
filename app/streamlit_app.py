import streamlit as st

from indic_rag.pipeline import RAGPipeline

st.set_page_config(page_title="Indic RAG", page_icon="🔎", layout="wide")

LANG_NAMES = {"en": "English", "hi": "Hindi", "te": "Telugu"}
EXAMPLES = {
    "English": "When was the Constitution of India adopted?",
    "Hindi": "भारत का संविधान कब अपनाया गया?",
    "Telugu": "భారత రాజ్యాంగాన్ని ఎప్పుడు ఆమోదించారు?",
    "Hindi in English letters": "Bharat ka samvidhan kab apnaya gaya tha?",
    "Telugu in English letters": "Bharatha rajyangam ni eppudu amodincharu?",
}


@st.cache_resource(show_spinner="Loading the retrieval model (about 20 seconds the first time)...")
def get_pipeline() -> RAGPipeline:
    return RAGPipeline(normalize_queries=True)


pipe = get_pipeline()

with st.sidebar:
    st.header("Settings")
    pipe.normalize_queries = st.toggle(
        "Convert Hindi/Telugu typed in English letters to native script", value=True
    )
    mode = st.radio("Search in", ["All languages", "The question's language only"])
    pipe.retrieve_lang = "any" if mode == "All languages" else "same"
    pipe.k = st.slider("Passages used for the answer", 1, 8, 5)
    st.divider()
    st.caption(
        "Knowledge base: about 100 Wikipedia topics, each in English, Hindi and Telugu. "
        "Retrieval: bge-m3. Answers: Gemini, written only from the retrieved passages."
    )

st.title("Ask in Telugu, Hindi or English")
st.caption("You can also type Telugu or Hindi in English letters.")

example = st.selectbox("Try an example", ["(type your own)"] + list(EXAMPLES))
question = st.text_input("Your question", value=EXAMPLES.get(example, ""), key=f"q_{example}")

if st.button("Ask", type="primary") and question.strip():
    with st.spinner("Searching and writing the answer..."):
        try:
            out = pipe.ask(question)
        except Exception as exc:
            st.error(f"Could not get an answer: {exc}")
            st.stop()

    st.caption(f"Detected language: {LANG_NAMES[out['lang']]}")
    if out["restored"]:
        st.info(f"Typed in English letters. Searching with: {out['search_query']}")

    st.subheader("Answer")
    st.write(out["answer"] or "(no answer returned)")

    st.subheader("Sources")
    for i, s in enumerate(out["sources"], start=1):
        label = f"[{i}] {s['title']} ({LANG_NAMES[s['lang']]}), similarity {s['score']:.2f}"
        with st.expander(label):
            st.write(s["text"])
            st.markdown(f"[Open on Wikipedia]({s['url']})")