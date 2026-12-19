import html

import streamlit as st

from indic_rag.pipeline import RAGPipeline

st.set_page_config(page_title="Indic RAG", page_icon="🔎", layout="centered")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&family=Noto+Sans+Telugu:wght@400;600&family=Noto+Sans+Devanagari:wght@400;600&display=swap');

#MainMenu, footer { visibility: hidden; }
.block-container { max-width: 900px; padding-top: 2rem; padding-bottom: 4rem; }

.stMarkdown, .stMarkdown p, .stTextInput input, .stButton button,
.stFormSubmitButton button, [data-testid="stSidebar"] label {
    font-family: 'Inter', 'Noto Sans Telugu', 'Noto Sans Devanagari', system-ui, sans-serif;
}

.hero { text-align: center; padding: 1rem 0 0.4rem; }
.hero h1 {
    font-size: 2.7rem; font-weight: 800; letter-spacing: -0.02em; margin: 0;
    background: linear-gradient(90deg, #6366f1, #ec4899, #f59e0b);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.hero p { opacity: 0.75; font-size: 1.05rem; margin: 0.5rem 0 0; }
.chips { display: flex; gap: 0.5rem; justify-content: center; flex-wrap: wrap; margin-top: 1rem; }
.chip, .badge {
    padding: 0.25rem 0.8rem; border-radius: 999px; font-size: 0.85rem;
    border: 1px solid rgba(128,128,128,0.35); background: rgba(128,128,128,0.10);
}
.badges { display: flex; gap: 0.5rem; flex-wrap: wrap; margin: 1.2rem 0 0.8rem; }

.stButton > button, .stFormSubmitButton > button {
    width: 100%; border-radius: 12px; font-weight: 600; padding: 0.55rem 0.6rem;
}
.stFormSubmitButton > button[kind="primaryFormSubmit"],
[data-testid="stBaseButton-primaryFormSubmit"] {
    background: linear-gradient(90deg, #6366f1, #ec4899); border: none; color: white;
}
.stTextInput input { border-radius: 12px; padding: 0.8rem 1rem; font-size: 1.05rem; }

.card {
    border: 1px solid rgba(128,128,128,0.28); border-radius: 16px;
    padding: 1.1rem 1.4rem; margin: 0.6rem 0; background: rgba(128,128,128,0.07);
}
.card .label {
    font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.08em;
    opacity: 0.6; margin-bottom: 0.4rem; font-weight: 600;
}
.card.answer { border-left: 5px solid #6366f1; font-size: 1.2rem; line-height: 1.75; }
.card.restored { border-left: 5px solid #0ea5e9; }
.card.restored .qtext { font-size: 1.05rem; }

.bar { height: 6px; border-radius: 999px; background: rgba(128,128,128,0.25); margin-bottom: 0.8rem; }
.bar .fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #6366f1, #ec4899); }

.tip { text-align: center; opacity: 0.65; margin-top: 1.4rem; }
[data-testid="stExpander"] { border-radius: 12px; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

LANG_LABELS = {"en": "English", "hi": "हिन्दी · Hindi", "te": "తెలుగు · Telugu"}
LANG_SHORT = {"en": "English", "hi": "Hindi", "te": "Telugu"}
EXAMPLES = [
    ("English", "When was the Constitution of India adopted?"),
    ("हिन्दी", "भारत का संविधान कब अपनाया गया?"),
    ("తెలుగు", "భారత రాజ్యాంగాన్ని ఎప్పుడు ఆమోదించారు?"),
    ("Hindi (abc)", "Bharat ka samvidhan kab apnaya gaya tha?"),
    ("Telugu (abc)", "Bharatha rajyangam ni eppudu amodincharu?"),
]


@st.cache_resource(show_spinner="Loading the retrieval model (about 20 seconds the first time)...")
def get_pipeline() -> RAGPipeline:
    return RAGPipeline(normalize_queries=True)


def esc(text: str) -> str:
    return html.escape(text).replace("\n", "<br>")


def badge(text: str) -> str:
    return f'<span class="badge">{html.escape(text)}</span>'


def use_example(text: str) -> None:
    st.session_state["question"] = text
    st.session_state["auto_run"] = True


def render_result(out: dict) -> None:
    badges = [badge(f"Detected: {LANG_LABELS[out['lang']]}")]
    if out["restored"]:
        badges.append(badge("Typed in English letters"))
    badges.append(badge(out["mode_label"]))
    st.markdown('<div class="badges">' + "".join(badges) + "</div>", unsafe_allow_html=True)

    if out["restored"]:
        st.markdown(
            '<div class="card restored"><div class="label">Understood your question as</div>'
            f'<div class="qtext">{esc(out["search_query"])}</div></div>',
            unsafe_allow_html=True,
        )

    answer = out["answer"] or "(no answer returned)"
    st.markdown(
        f'<div class="card answer"><div class="label">Answer</div>{esc(answer)}</div>',
        unsafe_allow_html=True,
    )

    st.markdown("#### Sources")
    for i, s in enumerate(out["sources"], start=1):
        label = f"[{i}]  {s['title']}  ·  {LANG_SHORT[s['lang']]}  ·  {s['score']:.2f}"
        with st.expander(label):
            width = max(0, min(100, int(s["score"] * 100)))
            st.markdown(
                f'<div class="bar"><div class="fill" style="width:{width}%"></div></div>',
                unsafe_allow_html=True,
            )
            st.write(s["text"])
            st.markdown(f"[Open on Wikipedia]({s['url']})")

    st.caption(
        "Answers are written from Wikipedia passages and can be wrong, so check the sources. "
        "Questions are sent to Google's free Gemini API."
    )


pipe = get_pipeline()
st.session_state.setdefault("question", "")
st.session_state.setdefault("result", None)
st.session_state.setdefault("error", None)

with st.sidebar:
    st.markdown("### ⚙️ Settings")
    pipe.normalize_queries = st.toggle(
        "Fix Hindi/Telugu typed in English letters",
        value=True,
        help="An LLM rewrites such questions in native script before searching.",
    )
    mode = st.radio(
        "Search in",
        ["All languages", "Question's language only"],
        help="'All languages' lets English and Hindi passages help answer a Telugu question.",
    )
    pipe.retrieve_lang = "any" if mode == "All languages" else "same"
    pipe.k = st.slider("Passages used for the answer", 1, 8, 5)
    st.divider()
    st.markdown("### About")
    st.caption(
        "Knowledge base: 114 Wikipedia topics, each in English, Hindi and Telugu. "
        "Retrieval: bge-m3. Answers: Gemini, written only from the retrieved passages."
    )

st.markdown(
    '<div class="hero"><h1>Ask in Telugu, Hindi or English</h1>'
    "<p>A multilingual assistant that answers from Wikipedia and shows its sources.</p>"
    '<div class="chips"><span class="chip">తెలుగు</span><span class="chip">हिन्दी</span>'
    '<span class="chip">English</span><span class="chip">or typed in English letters</span></div></div>',
    unsafe_allow_html=True,
)

st.write("")
st.caption("Try an example (abc = typed in English letters):")
for col, (label, text) in zip(st.columns(len(EXAMPLES)), EXAMPLES):
    col.button(label, key=f"ex_{label}", on_click=use_example, args=(text,))

with st.form("ask_form"):
    st.text_input(
        "Your question",
        key="question",
        placeholder="Type your question here and press Enter...",
        label_visibility="collapsed",
    )
    submitted = st.form_submit_button("Ask  →", type="primary")

question = st.session_state["question"].strip()
if (submitted or st.session_state.pop("auto_run", False)) and question:
    with st.spinner("Searching Wikipedia and writing the answer..."):
        try:
            out = pipe.ask(question)
            out["mode_label"] = mode
            st.session_state["result"] = out
            st.session_state["error"] = None
        except Exception as exc:
            st.session_state["result"] = None
            st.session_state["error"] = str(exc)

if st.session_state["error"]:
    st.error(f"Could not get an answer: {st.session_state['error']}")
elif st.session_state["result"]:
    render_result(st.session_state["result"])
else:
    st.markdown(
        '<div class="tip">💡 Pick an example above, or type your own question. '
        "Telugu and Hindi typed in English letters work too.</div>",
        unsafe_allow_html=True,
    )