"""
Step 3: Ask tax questions. Answers use only the IRS text we saved.
This step uses LangChain: a retriever, a prompt, and a chat model.

We search two ways and combine the results ("hybrid search"):
- Vector search in Chroma finds chunks with a similar MEANING.
- Keyword search (BM25) finds chunks with the same WORDS, which is great for
  exact terms like "standard deduction" or "Form W-4" and for tables of numbers.

Run one question:   uv run ask.py "What is the standard deduction for a single filer?"
Or chat in a loop:  uv run ask.py

Needs ANTHROPIC_API_KEY set in your environment.
To try another Claude model:  export LLM_MODEL="claude-haiku-5-5"
"""

import os
import re
import sys

from langchain_anthropic import ChatAnthropic
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from rank_bm25 import BM25Okapi

from build_index import CHROMA_DIR, COLLECTION, get_embeddings

TOP_K = 10       # how many chunks to give the model
SEARCH_K = 20    # how many chunks each search method returns before we combine them

# --- 1. Vector search: Chroma ---
store = Chroma(collection_name=COLLECTION, persist_directory=CHROMA_DIR, embedding_function=get_embeddings())
vector_retriever = store.as_retriever(search_kwargs={"k": SEARCH_K})

# --- 2. Keyword search: BM25 over the same chunks ---
saved = store.get(include=["documents", "metadatas"])
all_chunks = [Document(page_content=text, metadata=meta)
              for text, meta in zip(saved["documents"], saved["metadatas"])]


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


bm25 = BM25Okapi([tokenize(d.page_content) for d in all_chunks])


def keyword_search(question, k=SEARCH_K):
    scores = bm25.get_scores(tokenize(question))
    best = sorted(range(len(all_chunks)), key=lambda i: scores[i], reverse=True)[:k]
    return [all_chunks[i] for i in best]


def hybrid_search(question, k=TOP_K):
    """Combine both result lists with Reciprocal Rank Fusion:
    a chunk gets 1 / (60 + rank) points from each list it shows up in."""
    points = {}
    chunks_by_text = {}
    for results in (vector_retriever.invoke(question), keyword_search(question)):
        for rank, doc in enumerate(results):
            points[doc.page_content] = points.get(doc.page_content, 0) + 1 / (60 + rank)
            chunks_by_text[doc.page_content] = doc
    best = sorted(points, key=points.get, reverse=True)[:k]
    return [chunks_by_text[text] for text in best]


# --- 3. The prompt: use only the IRS excerpts and cite them ---
prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You answer US federal tax questions using ONLY the IRS excerpts you are given.\n"
     "Rules:\n"
     "- If the excerpts do not contain the answer, say you could not find it in the saved IRS pages.\n"
     "- Cite sources inline with their number, like [1] or [2][3].\n"
     "- Each excerpt shows its tax year. Always say which tax year a number is for.\n"
     "- If the question doesn't name a year and the excerpts cover several years, give the most\n"
     "  recent year first, then the earlier years.\n"
     "- Keep the answer short and in plain English.\n"
     "- Note that tax rules change each year and this is general information, not tax advice."),
    ("human", "IRS excerpts:\n\n{context}\n\nQuestion: {question}"),
])

# --- 4. The model: Claude, through LangChain's ChatAnthropic ---
# To try another Claude model without editing code:  export LLM_MODEL="claude-haiku-5-5"
MODEL = os.environ.get("LLM_MODEL", "claude-sonnet-5-5")

if not os.environ.get("ANTHROPIC_API_KEY"):
    sys.exit("ANTHROPIC_API_KEY is not set. Get a key at https://console.anthropic.com, then:\n"
             '  export ANTHROPIC_API_KEY="sk-ant-..."   (on Streamlit Cloud: add it under Settings → Secrets)')

llm = ChatAnthropic(model=MODEL, max_tokens=800)

# --- 5. The chain: prompt -> model -> plain text ---
chain = prompt | llm | StrOutputParser()

# --- 6. Query rewriting: turn the question into a clear search query BEFORE searching ---
# People type "what sd for 2027?". Neither search knows "sd" means "standard deduction",
# so the right chunk is never found. A small, cheap model rewrites the question first.
REWRITE_MODEL = os.environ.get("REWRITE_MODEL", "claude-haiku-5-5")
rewrite_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Rewrite the user's US federal tax question as a short search query for IRS documents.\n"
     "- Expand abbreviations, for example: sd = standard deduction, ctc = Child Tax Credit,\n"
     "  eitc = Earned Income Tax Credit, agi = adjusted gross income, mfj = married filing jointly,\n"
     "  hoh = head of household, ira = individual retirement arrangement, se tax = self-employment tax.\n"
     "- Fix typos. Keep every tax year and filing status mentioned.\n"
     "- Reply with the search query only, nothing else."),
    ("human", "{question}"),
])
rewriter = rewrite_prompt | ChatAnthropic(model=REWRITE_MODEL, max_tokens=60) | StrOutputParser()


def rewrite_query(question):
    """Return a clearer search query. If the rewrite fails, just search with the original question."""
    try:
        query = rewriter.invoke({"question": question}).strip()
        return query or question
    except Exception:
        return question


def format_docs(docs):
    """Number each chunk and show its URL, so the model can cite it."""
    return "\n\n".join(
        f"[{n}] URL: {doc.metadata['url']}\n{doc.page_content}" for n, doc in enumerate(docs, start=1)
    )


def answer_with_docs(question):
    """Return the answer, the chunks it was based on, and the search query used (the web app uses this).
    We SEARCH with the rewritten query, but Claude ANSWERS the original question."""
    query = rewrite_query(question)
    docs = hybrid_search(query)
    answer = chain.invoke({"context": format_docs(docs), "question": question})
    return answer, docs, query


def ask(question, show_chunks=False):
    answer, docs, query = answer_with_docs(question)
    if show_chunks:
        print(f"  searched for: {query}")
        for n, doc in enumerate(docs, start=1):
            print(f"  [{n}] {doc.metadata['url']}")

    sources = [f"[{n}] {d.metadata['title']}  {d.metadata['url']}" for n, d in enumerate(docs, start=1)]
    return answer + "\n\nSources:\n" + "\n".join(sources)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(ask(" ".join(sys.argv[1:]), show_chunks=True))
    else:
        print("Ask a tax question (or type 'quit').")
        while True:
            q = input("\n> ").strip()
            if q.lower() in ("quit", "exit", ""):
                break
            print(ask(q))
