"""
Step 1: Download IRS pages and turn them into plain text.

- Reads the URL list from sources.txt
- Checks robots.txt before every download
- Waits a few seconds between requests (be polite to irs.gov)
- Saves the raw files in data/raw/ so we never download the same thing twice
- Saves clean text in data/docs.json for the next step
  (if you change this file, just run it again: it uses the saved files and
  doesn't download anything new)

Run:  uv run fetch_irs.py
"""

import hashlib
import io
import json
import re
import time
import urllib.robotparser
from pathlib import Path
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader

SOURCES_FILE = Path("sources.txt")
RAW_DIR = Path("data/raw")
DOCS_FILE = Path("data/docs.json")

# Tell the site who we are. Change this if you like.
USER_AGENT = "irs-tax-rag-learning-project/0.1 (personal study, python-requests)"
DELAY_SECONDS = 3  # pause between downloads

_robots_cache = {}


def allowed_by_robots(url):
    """Return True if robots.txt for this site lets us fetch this URL."""
    parts = urlparse(url)
    root = f"{parts.scheme}://{parts.netloc}"
    if root not in _robots_cache:
        rp = urllib.robotparser.RobotFileParser()
        try:
            resp = requests.get(root + "/robots.txt", headers={"User-Agent": USER_AGENT}, timeout=30)
            rp.parse(resp.text.splitlines())
        except requests.RequestException:
            # If we cannot read robots.txt, play it safe and skip the site.
            print(f"  ! could not read {root}/robots.txt, skipping this site")
            rp.parse(["User-agent: *", "Disallow: /"])
        _robots_cache[root] = rp
    return _robots_cache[root].can_fetch(USER_AGENT, url)


def read_sources():
    urls = []
    for line in SOURCES_FILE.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            urls.append(line)
    return urls


def cache_path(url):
    """Each URL gets its own file name, based on a short hash of the URL."""
    name = hashlib.sha1(url.encode()).hexdigest()[:16]
    ext = ".pdf" if url.lower().endswith(".pdf") else ".html"
    return RAW_DIR / (name + ext)


def download(url):
    """Download a URL, or read it from data/raw/ if we already have it."""
    path = cache_path(url)
    if path.exists():
        print(f"  (cached) {url}")
        return path.read_bytes()

    if not allowed_by_robots(url):
        print(f"  ! robots.txt says no, skipping {url}")
        return None

    print(f"  downloading {url}")
    resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=60)
    time.sleep(DELAY_SECONDS)
    if resp.status_code != 200:
        print(f"  ! got HTTP {resp.status_code}, skipping")
        return None
    path.write_bytes(resp.content)
    return resp.content


def html_to_sections(html):
    """Keep the main article text and drop menus, scripts and footers.

    Long pages like Publication 17 are split at their big headings (<h2>), so
    each section becomes its own document with a clear title such as
    "Publication 17 (2025) - 2. Filing Status". Clear titles make search better.
    Returns a list of (title, text).
    """
    soup = BeautifulSoup(html, "html.parser")
    page_title = soup.title.get_text(strip=True) if soup.title else ""
    page_title = page_title.replace(" | Internal Revenue Service", "")

    main = soup.find("main") or soup.body or soup
    for tag in main.find_all(["script", "style", "nav", "header", "footer", "aside", "form", "noscript"]):
        tag.decompose()

    # Put a marker in front of every <h2>, then cut the text at the markers
    MARK = "@@SECTION@@"
    for h2 in main.find_all("h2"):
        h2.insert_before(f"\n{MARK} {h2.get_text(' ', strip=True)}\n")

    # One line per block of text, skip empty lines
    lines = [line.strip() for line in main.get_text("\n").splitlines()]
    text = "\n".join(line for line in lines if line)

    sections = []
    chapter = ""  # the last chapter heading we saw, like "2. Filing Status"
    for i, part in enumerate(text.split(MARK)):
        part = part.strip()
        if i == 0:
            title = page_title  # text before the first <h2>
        else:
            heading, _, part = part.partition("\n")
            if re.match(r"^(\d+\.|Part )", heading):  # a new chapter starts
                chapter = heading
                title = f"{page_title} - {heading}"
            elif chapter:
                title = f"{page_title} - {chapter}"  # stay in the same chapter
            else:
                title = f"{page_title} - {heading}"
        if len(part.split()) >= 20:  # skip tiny sections
            sections.append((title, part))
    return sections or [(page_title, text)]


def pdf_to_pages(pdf_bytes):
    """Return a list of (page_number, text) for a PDF."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append((i, text))
    title = (reader.metadata.title if reader.metadata and reader.metadata.title else "")
    return title, pages


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    docs = []  # each doc: {"url": ..., "title": ..., "text": ...}

    for url in read_sources():
        content = download(url)
        if content is None:
            continue

        if url.lower().endswith(".pdf"):
            title, pages = pdf_to_pages(content)
            if not title or title.lower() == "untitled":
                title = Path(urlparse(url).path).name  # e.g. p501.pdf
            # One doc per PDF page, so answers can point to the exact page
            for page_num, text in pages:
                docs.append({"url": f"{url}#page={page_num}", "title": f"{title} (page {page_num})", "text": text})
        else:
            for title, text in html_to_sections(content):
                docs.append({"url": url, "title": title, "text": text})

    DOCS_FILE.write_text(json.dumps(docs, indent=1))
    total_words = sum(len(d["text"].split()) for d in docs)
    print(f"\nSaved {len(docs)} documents ({total_words:,} words) to {DOCS_FILE}")


if __name__ == "__main__":
    main()
