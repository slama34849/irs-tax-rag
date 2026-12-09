# IRS Tax RAG (beginner project)

Ask US federal tax questions in your terminal or in a simple web page. The answers come only from IRS pages
you downloaded, and every answer lists the IRS links it used.

It is built with **LangChain**, **Chroma** (a free, open source vector database) and a free
Hugging Face embedding model. Claude writes the answers.

How it works, in 3 steps:

1. `fetch_irs.py` downloads a small list of IRS pages and PDFs and turns them into plain text.
   Long pages like Publication 17 are split by chapter, and PDFs are split by page, so every piece has a clear title.
2. `build_index.py` uses LangChain to cut the text into chunks, puts the page title and tax year at the top of each chunk,
   turns each chunk into a vector with the `BAAI/bge-small-en-v1.5` model, and saves everything in Chroma.
   Chroma runs inside Python and saves to the `data/chroma/` folder, so there is no server to set up.
3. `ask.py` first asks a small, cheap model (Claude Haiku) to rewrite your question into a clear search query
   (**query rewriting**: "what sd for 2027?" becomes "standard deduction tax year 2027").
   Then it searches two ways and combines the results (this is called **hybrid search**):
   - **Vector search** in Chroma finds chunks with a similar meaning.
   - **Keyword search** (BM25) finds chunks with the same words. This matters for tax questions,
     because the answer is often a number in a table, like "Single ... $15,750", and tables don't
     read like normal sentences.

   Then a LangChain chain (`prompt | llm | StrOutputParser()`) sends the best 10 chunks and your original
   question to Claude, which answers using only those chunks and cites them as [1], [2] and so on.

## How it fits together

There are two parts. **Building the index** runs once, on your computer. **Answering a question** runs every
time someone asks. The same embedding model is used in both, so questions and chunks are turned into vectors
the same way and can be compared.

```mermaid
flowchart TD
    subgraph BUILD["1 · Build the index (run once: fetch_irs.py, build_index.py)"]
        direction TB
        IRS["🌐 irs.gov<br/>pages and PDFs listed in sources.txt"]
        FETCH["fetch_irs.py<br/>download, respect robots.txt,<br/>extract plain text"]
        DOCS["📄 data/docs.json<br/>one entry per chapter or PDF page"]
        CHUNK["build_index.py<br/>split into chunks of about 1,200 characters,<br/>add title and tax year to each"]
        EMB1["🧮 Embedding model<br/>BAAI/bge-small-en-v1.5<br/>text → 384 numbers (a vector)"]
        DB[("🗄️ Chroma vector database<br/>data/chroma/<br/>chunks + vectors + source URLs")]
        IRS --> FETCH --> DOCS --> CHUNK --> EMB1 --> DB
    end

    subgraph ASK["2 · Answer a question (every time: ask.py, streamlit_app.py)"]
        direction TB
        USER["🙋 Your question<br/>web page (Streamlit) or terminal"]
        REWRITE["✏️ Query rewriting<br/>LLM: Claude Haiku<br/>'what sd for 2027?' → 'standard deduction tax year 2027'"]
        EMB2["🧮 Same embedding model<br/>query → vector"]
        VEC["🔎 Vector search<br/>finds chunks with similar MEANING"]
        BM25["🔤 Keyword search (BM25)<br/>finds chunks with the same WORDS"]
        FUSE["⚖️ Combine both lists<br/>Reciprocal Rank Fusion → best 10 chunks"]
        PROMPT["📝 Prompt<br/>rules + 10 numbered chunks + your question"]
        LLM["🤖 LLM: Claude Sonnet<br/>answers only from the chunks"]
        OUT["✅ Answer with citations [1] [2]<br/>+ list of irs.gov source links"]
        USER --> REWRITE
        REWRITE --> EMB2 --> VEC
        REWRITE --> BM25
        VEC --> FUSE
        BM25 --> FUSE
        FUSE --> PROMPT
        USER -. original question .-> PROMPT
        PROMPT --> LLM --> OUT
    end

    DB -. vectors .-> VEC
    DB -. chunk text .-> BM25
```

| Part | What it is | In this project |
|---|---|---|
| **RAG** | Retrieval-Augmented Generation: find relevant text first, then let the LLM answer from it | the whole "Answer a question" flow |
| **Embedding model** | Turns text into a list of numbers, so similar meanings get similar numbers | `BAAI/bge-small-en-v1.5`, free, runs on your computer |
| **Vector database** | Stores chunks with their vectors and finds the closest ones to a query | Chroma, saved in `data/chroma/` |
| **Keyword search** | Classic word-matching search, good for exact terms and numbers | BM25 (`rank-bm25`) |
| **LLM** | The language model that writes text | Claude Haiku rewrites the query, Claude Sonnet writes the answer |
| **LangChain** | Glue code that connects the prompt, the model and the output | `prompt \| llm \| StrOutputParser()` |

## Where the data comes from

Only **irs.gov**, the official IRS website. The full list is in `sources.txt`:

| What | URL |
|---|---|
| Publication 17, Your Federal Income Tax | https://www.irs.gov/publications/p17 |
| Publication 501, Dependents, Standard Deduction, and Filing Information (PDF) | https://www.irs.gov/pub/irs-pdf/p501.pdf |
| Tax Topic 301, When, how and where to file | https://www.irs.gov/taxtopics/tc301 |
| Tax Topic 303, Checklist of common errors | https://www.irs.gov/taxtopics/tc303 |
| Tax Topic 304, Extensions of time to file | https://www.irs.gov/taxtopics/tc304 |
| Tax Topic 152, Refund information | https://www.irs.gov/taxtopics/tc152 |
| Tax Topic 202, Tax payment options | https://www.irs.gov/taxtopics/tc202 |
| Tax Topic 409, Capital gains and losses | https://www.irs.gov/taxtopics/tc409 |
| Tax Topic 451, Individual retirement arrangements (IRAs) | https://www.irs.gov/taxtopics/tc451 |
| Tax Topic 501, Should I itemize? | https://www.irs.gov/taxtopics/tc501 |
| Tax Topic 503, Deductible taxes | https://www.irs.gov/taxtopics/tc503 |
| Tax Topic 505, Interest expense | https://www.irs.gov/taxtopics/tc505 |
| Tax Topic 506, Charitable contributions | https://www.irs.gov/taxtopics/tc506 |
| Tax Topic 551, Standard deduction | https://www.irs.gov/taxtopics/tc551 |
| Tax Topic 554, Self-employment tax | https://www.irs.gov/taxtopics/tc554 |
| Tax Topic 602, Child and dependent care credit | https://www.irs.gov/taxtopics/tc602 |
| Tax Topic 751, Social Security and Medicare withholding | https://www.irs.gov/taxtopics/tc751 |
| Tax Topic 753, Form W-4 | https://www.irs.gov/taxtopics/tc753 |
| Earned Income Tax Credit (EITC) | https://www.irs.gov/credits-deductions/individuals/earned-income-tax-credit-eitc |
| Child Tax Credit | https://www.irs.gov/credits-deductions/individuals/child-tax-credit |
| When to file | https://www.irs.gov/filing/individuals/when-to-file |
| Refunds | https://www.irs.gov/refunds |
| Inflation adjustments for tax year 2025 (news release) | https://www.irs.gov/newsroom/irs-releases-tax-inflation-adjustments-for-tax-year-2025 |
| Inflation adjustments for tax year 2026 (news release) | https://www.irs.gov/newsroom/irs-releases-tax-inflation-adjustments-for-tax-year-2026-including-amendments-from-the-one-big-beautiful-bill |
| Inflation adjustments for tax year 2027 (news release) | https://www.irs.gov/newsroom/irs-releases-tax-inflation-adjustments-for-tax-year-2027-taxpayers-continue-to-benefit-from-the-working-families-tax-cuts |

That is 25 downloads in total. The three news releases list each year's standard deduction amounts, tax brackets and other numbers that change with inflation. You can add or remove lines in `sources.txt`. If irs.gov's robots.txt ever blocks one of these URLs, the script skips it and prints a note, so you never fetch something the site asked bots to leave alone.

## Legal and fair use

- **Public domain.** Works made by US federal government employees as part of their job are not protected by copyright (17 U.S.C. 105). IRS publications and web pages fall under this, so you are free to download, copy and reuse the text. Source: https://www.copyright.gov/title17/92chap1.html#105
- **robots.txt is respected.** Before each download the script reads https://www.irs.gov/robots.txt and skips any URL the site asks bots not to visit. If robots.txt can't be read, it skips the site.
- **Polite speed.** It waits 3 seconds between downloads and saves every file in `data/raw/`, so running it again does not download anything twice. It sends a clear User-Agent that says what it is.
- **Small and focused.** It only fetches the URLs in `sources.txt`. It does not crawl or follow links.
- **No IRS logos or branding.** We only use the text. Don't present this tool as an official IRS product.
- **Not tax advice.** Answers are general information from IRS pages and can be wrong or out of date. Tax rules change every year. Check the linked IRS page or a tax professional before you act.
- **Your own use.** Keep it to study and personal use, and keep the download list small. If you ever want much more IRS data, use the IRS bulk downloads instead of scraping.

## Setup

You need [uv](https://docs.astral.sh/uv/) and an Anthropic API key from https://console.anthropic.com.

```bash
# install uv once, if you don't have it
curl -LsSf https://astral.sh/uv/install.sh | sh     # or: brew install uv

git clone https://github.com/<your-username>/irs-tax-rag.git
cd irs-tax-rag
uv sync                                  # makes .venv and installs everything from pyproject.toml
export ANTHROPIC_API_KEY="sk-ant-..."
```

uv picks a Python version that fits `requires-python` (3.11 or newer) and downloads it if needed.
The first time you build the index, it downloads the small `BAAI/bge-small-en-v1.5`
embedding model (about 130 MB) from Hugging Face. After that it works offline.

You may see `Warning: You are sending unauthenticated requests to the HF Hub`.
It's harmless. It only means downloads from Hugging Face are a bit slower without a free
account token. If you want, make a token at https://huggingface.co/settings/tokens and
`export HF_TOKEN="..."`.

## Run it

```bash
uv run fetch_irs.py      # about 1 to 2 minutes, writes data/docs.json
uv run build_index.py    # a few minutes the first time, writes data/chroma/
uv run ask.py "What is the standard deduction for a single filer?"
```

Or start a chat loop with just `uv run ask.py` and type `quit` to stop.

Example output looks like this:

```
The standard deduction for a single filer is ... [1][2]

Sources:
[1] Topic no. 551, Standard deduction  https://www.irs.gov/taxtopics/tc551
[2] 2025 Publication 501 (page 25)  https://www.irs.gov/pub/irs-pdf/p501.pdf#page=25
...
```

## Files

```
pyproject.toml    project settings and dependencies (used by uv)
sources.txt       the IRS URLs to download
fetch_irs.py      step 1: download and extract text
build_index.py    step 2: chunk and embed with LangChain, save to Chroma
ask.py            step 3: hybrid search (Chroma + BM25), then the AI model answers with citations
streamlit_app.py  web page (Streamlit), also used by Streamlit Community Cloud
.streamlit/       Streamlit theme (colors)
requirements.txt  package list for Streamlit Community Cloud (made by `uv export`)
data/raw/         downloaded HTML and PDF files (cache)
data/docs.json    clean text, one entry per page (PDFs: one per PDF page)
data/chroma/      the Chroma vector database (chunks, vectors, source URLs), committed to git
```

`data/raw/` and `data/docs.json` are not in git (see `.gitignore`). Run `fetch_irs.py` to make them.

## Web app (Streamlit)

`streamlit_app.py` puts a simple web page with one search bar in front of the same search and Claude chain:

```bash
uv run streamlit run streamlit_app.py     # opens http://localhost:8501
```

### Host it free on Streamlit Community Cloud

1. Push this repo to GitHub (it can be private). `data/chroma/` is committed on purpose: the app needs the index.
2. Go to https://share.streamlit.io, sign in with GitHub, click **Create app**, and pick this repo,
   branch `main`, and main file `streamlit_app.py`.
3. Open **Advanced settings**: choose Python **3.12**, and paste your key into **Secrets**:

   ```toml
   ANTHROPIC_API_KEY = "sk-ant-..."
   ```

4. Click **Deploy**. The first build takes a few minutes.
5. For personal use: in the app's **Settings → Sharing**, set who can view it to only you (or invited emails).

Streamlit Cloud installs packages from `requirements.txt`. On Linux it gets the small CPU-only PyTorch
(set up in `pyproject.toml`). After changing dependencies, update it with:

```bash
{ echo "--extra-index-url https://download.pytorch.org/whl/cpu"; \
  uv export --no-hashes --no-dev --no-emit-project --format requirements-txt -q; } > requirements.txt
```

After rebuilding the index, commit and push `data/chroma/`, and the app updates by itself.

Questions are paid from your Anthropic account, so set a monthly spend limit in the Anthropic Console.
Repeated questions are cached for 24 hours, so asking the same thing twice costs nothing extra.
Free apps go to sleep after some days without visitors; open the link and click to wake it up.

## Use a different AI model

The default is `claude-sonnet-5-5`. To try another Claude model without editing code:

```bash
export LLM_MODEL="claude-haiku-5-5"     # cheaper and faster
```

On Streamlit Cloud, add `LLM_MODEL = "..."` to the app's Secrets. To use another provider, change the `llm = ...` line
in `ask.py`. LangChain has chat classes for OpenAI, Google Gemini, OpenRouter, Ollama and others.

## If you get a wrong or "not found" answer

Run with a question in quotes, and `ask.py` prints which chunks it found. If the right page isn't in
the list:

- Make sure the page is in `sources.txt`, then run all three steps again.
- Raise `TOP_K` in `ask.py` so the model sees more chunks.
- Change `CHUNK_SIZE` in `build_index.py` and rebuild.

## Ideas for next steps

- Change `CHUNK_SIZE`, `TOP_K` and `SEARCH_K` and see how answers change.
- Add a reranker (a model that re-sorts the found chunks) for even better results.
- Add more Tax Topics or the Form 1040 instructions to `sources.txt`.
- Use Chroma's metadata filters, for example to only search one publication.
- Try a bigger embedding model such as `BAAI/bge-base-en-v1.5` (change `EMBED_MODEL`, then rebuild).
- Add a package with `uv add <name>`.
