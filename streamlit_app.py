"""
Web page for the IRS tax RAG, made with Streamlit: one search bar, answers with sources.
It uses the same search + Claude chain as the terminal version (ask.py).

Run locally:   uv run streamlit run streamlit_app.py   (opens http://localhost:8501)
On Streamlit Community Cloud: put ANTHROPIC_API_KEY in the app's Secrets.

How Streamlit works: every time you type or click, it runs this whole file again from top to bottom.
That's why slow things (loading the model, calling Claude) are wrapped in st.cache_*:
the result is saved and reused instead of being redone on every run.
"""

import html
import os
import re

import streamlit as st

st.set_page_config(page_title="Taxes, explained", page_icon="🧾", layout="centered")

SUGGESTIONS = {
    "Standard deduction": "What is the standard deduction for a single filer?",
    "Filing deadline": "When is the tax filing deadline?",
    "Child Tax Credit": "Who qualifies for the Child Tax Credit?",
    "IRA limits": "How much can I contribute to an IRA?",
}

ACCENT = "#0f766e"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&display=swap');
#MainMenu, footer, header [data-testid="stToolbar"] {{ visibility: hidden; }}
.block-container {{ max-width: 680px; padding-top: 9vh; }}

.hero {{ text-align: center; margin-bottom: 26px; }}
.hero .badge {{ display: inline-flex; align-items: center; gap: 8px; font-size: .8rem; color: #64748b;
  border: 1px solid #e2e8f0; border-radius: 999px; padding: 4px 12px; margin-bottom: 16px; }}
.hero .dot {{ width: 7px; height: 7px; border-radius: 50%; background: {ACCENT}; }}
.hero h1 {{ font-family: 'Instrument Serif', Georgia, serif; font-weight: 400; font-size: 3.4rem;
  line-height: 1.05; margin: 0 0 10px; padding: 0; letter-spacing: -.01em; }}
.hero h1 em {{ color: {ACCENT}; }}
.hero p {{ color: #64748b; margin: 0; font-size: 1.02rem; }}

/* Center the suggestion pills */
[data-testid="stButtonGroup"] {{ justify-content: center; }}
div[data-testid="stPills"] > div {{ justify-content: center; }}

.cite {{ color: {ACCENT}; font-weight: 600; font-size: .7em; margin-left: 1px; }}
.sources {{ margin-top: 18px; padding-top: 14px; border-top: 1px solid #e2e8f0; }}
.sources .label {{ font-size: .75rem; text-transform: uppercase; letter-spacing: .06em; color: #64748b; margin-bottom: 6px; }}
.sources ul {{ list-style: none; padding: 0; margin: 0; }}
.sources li {{ display: flex; gap: 10px; padding: 4px 0; font-size: .92rem; margin: 0; }}
.sources .nums {{ flex: 0 0 56px; color: #64748b; }}
.sources a {{ color: {ACCENT}; text-decoration: none; }}
.sources a:hover {{ text-decoration: underline; }}
.note {{ text-align: center; font-size: .78rem; color: #94a3b8; margin-top: 40px; }}
</style>

<div class="hero">
  <div class="badge"><span class="dot"></span>Built from 25 official irs.gov sources · Tax years 2025–2027</div>
  <h1>Taxes, <em>explained</em>.</h1>
  <p>Plain-English answers from official IRS pages, with a source for every claim.</p>
</div>
""", unsafe_allow_html=True)

if not os.environ.get("ANTHROPIC_API_KEY"):
    st.error("ANTHROPIC_API_KEY is not set. Locally: `export ANTHROPIC_API_KEY=...`. "
             "On Streamlit Cloud: app Settings → Secrets.")
    st.stop()


@st.cache_resource(show_spinner="Loading the search index (first time only)…")
def load_rag():
    """Import ask.py once. It loads the embedding model, Chroma and BM25."""
    import ask
    return ask


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def get_answer(question):
    """Answer a question. The same question within 24 hours is served from cache (no new cost)."""
    text, docs, query = load_rag().answer_with_docs(question)
    return text, [(d.metadata["url"], d.metadata["title"]) for d in docs], query


def style_citations(text):
    """Turn [3] in the answer into a small superscript number."""
    return re.sub(r"\[(\d+)\]", r'<sup class="cite">\1</sup>', text)


def sources_html(sources):
    """One line per page. Chunks from the same page are grouped, so a link shows once."""
    pages = {}
    for n, (url, title) in enumerate(sources, start=1):
        pages.setdefault(url, {"title": title, "nums": []})["nums"].append(str(n))
    rows = "".join(
        f'<li><span class="nums">{", ".join(p["nums"])}</span>'
        f'<a href="{html.escape(url)}" target="_blank">{html.escape(p["title"])}</a></li>'
        for url, p in pages.items()
    )
    return f'<div class="sources"><div class="label">Sources</div><ul>{rows}</ul></div>'


load_rag()  # load now, so the first question is fast

# The search bar. Placed inside a container, st.chat_input sits here instead of at the page bottom.
with st.container():
    typed = st.chat_input("Ask a tax question…")
picked = st.pills("Suggestions", list(SUGGESTIONS), label_visibility="collapsed")

question = typed or (SUGGESTIONS[picked] if picked else None)

if question:
    asked = st.empty()  # filled in below, once we know the search query
    with st.spinner("Searching IRS pages…"):
        try:
            text, sources, query = get_answer(question)
        except Exception as err:  # e.g. bad API key or network problem
            st.error(f"Something went wrong: {err}")
            st.stop()
    asked.caption(f"**You asked:** {question}  ·  **Searched for:** {query}")
    st.markdown(style_citations(text), unsafe_allow_html=True)
    st.markdown(sources_html(sources), unsafe_allow_html=True)

st.markdown('<div class="note">Unofficial study project, not affiliated with the IRS. Not tax advice.</div>',
            unsafe_allow_html=True)
