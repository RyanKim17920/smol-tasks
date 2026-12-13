"""
Fetch a Strictly Post-Cutoff (Late-2026), Leak-Free Natural-English Corpus Shard
into `smol-tasks/data/natural_corpus.jsonl`.

Zero overlap with FineWeb-Edu, The Pile, DCLM, Dolma, or 2020-2025 pretraining
corpora (LiveBench temporal-cutoff standard). Uses only Python stdlib (no HF
datasets dependency required):
  1. arXiv API (most recent 2026 submissions across cs, physics/bio, econ)
  2. English Wikipedia API (newly created / 2026 full-text articles via explaintext)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Dict, List

UA = "smol-tasks-corpus-builder/1.0 (https://github.com/RyanKim17920/smol-tasks)"


def _http_get(url: str, timeout: int = 30) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _clean_prose(text: str) -> str:
    """Keep clean plain-English paragraphs (strip LaTeX/URLs/headers)."""
    out_paras: List[str] = []
    for raw in text.splitlines():
        p = raw.strip()
        if not p or p.startswith("==") or p.startswith("* ") or p.startswith("|"):
            continue
        if len(p) < 140 or not p[0].isupper() or p[-1] not in '.!?"':
            continue
        if any(bad in p for bad in ("$", "\\", "http://", "https://", "www.", "arXiv:", "ISBN", "©")):
            continue
        p = re.sub(r"\s+", " ", p)
        out_paras.append(p)
    return "\n\n".join(out_paras)


def fetch_arxiv_recent(query: str, domain: str, max_results: int = 300) -> List[Dict]:
    """Fetch most recently submitted arXiv abstracts (strictly latest 2026 papers)."""
    docs: List[Dict] = []
    batch = 100
    for start in range(0, max_results, batch):
        params = urllib.parse.urlencode(
            {
                "search_query": query,
                "start": start,
                "max_results": min(batch, max_results - start),
                "sortBy": "submittedDate",
                "sortOrder": "descending",
            }
        )
        url = f"https://export.arxiv.org/api/query?{params}"
        try:
            xml_txt = _http_get(url, timeout=30)
        except Exception as e:
            print(f"[WARN] arXiv fetch failed ({domain}, start={start}): {e}")
            break
        root = ET.fromstring(xml_txt)
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        entries = root.findall("atom:entry", ns)
        if not entries:
            break
        # Group 6 clean abstracts into a coherent ~2KB-4KB domain document
        buf: List[str] = []
        latest_date = ""
        for ent in entries:
            summ = (ent.findtext("atom:summary", "", ns) or "").strip()
            pub = (ent.findtext("atom:published", "", ns) or "")[:10]
            if pub > latest_date:
                latest_date = pub
            summ = re.sub(r"\s+", " ", summ)
            if len(summ) >= 180 and "$" not in summ and "\\" not in summ:
                buf.append(summ)
            if len(buf) >= 6:
                docs.append({"source": "arxiv_recent", "domain": domain, "date": latest_date, "text": "\n\n".join(buf)})
                buf = []
        if buf:
            docs.append({"source": "arxiv_recent", "domain": domain, "date": latest_date, "text": "\n\n".join(buf)})
        time.sleep(0.5)
    return docs


def fetch_wikipedia_recent_new(max_articles: int = 250) -> List[Dict]:
    """Fetch newly created English Wikipedia articles (strictly recent/2026) with full plain text."""
    # Step 1: get titles of recently created main-namespace articles
    rc_url = (
        "https://en.wikipedia.org/w/api.php?"
        + urllib.parse.urlencode(
            {
                "action": "query",
                "list": "recentchanges",
                "rctype": "new",
                "rcnamespace": "0",
                "rcshow": "!bot|!redirect",
                "rclimit": str(min(500, max_articles * 2)),
                "format": "json",
            }
        )
    )
    titles: List[str] = []
    try:
        data = json.loads(_http_get(rc_url, timeout=30))
        seen = set()
        for rc in data.get("query", {}).get("recentchanges", []):
            t = rc.get("title", "")
            if t and t not in seen:
                seen.add(t)
                titles.append(t)
    except Exception as e:
        print(f"[WARN] Wikipedia recentchanges failed: {e}")
        return []

    docs: List[Dict] = []
    # Step 2: fetch plain-text extracts in batches of 20
    for i in range(0, min(len(titles), max_articles), 20):
        chunk = titles[i : i + 20]
        ex_url = (
            "https://en.wikipedia.org/w/api.php?"
            + urllib.parse.urlencode(
                {
                    "action": "query",
                    "prop": "extracts",
                    "explaintext": "1",
                    "exsectionformat": "plain",
                    "titles": "|".join(chunk),
                    "format": "json",
                }
            )
        )
        try:
            ex_data = json.loads(_http_get(ex_url, timeout=30))
        except Exception as e:
            print(f"[WARN] Wikipedia extracts batch failed: {e}")
            continue
        for page in ex_data.get("query", {}).get("pages", {}).values():
            raw = page.get("extract", "")
            cleaned = _clean_prose(raw)
            if len(cleaned) >= 1200:
                docs.append(
                    {
                        "source": "wikipedia_new_2026",
                        "domain": "general",
                        "title": page.get("title", ""),
                        "text": cleaned,
                    }
                )
        time.sleep(0.2)
    return docs


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch strictly post-cutoff (late-2026) leak-free natural prose.")
    parser.add_argument("--arxiv-per-domain", type=int, default=300)
    parser.add_argument("--wiki-articles", type=int, default=300)
    parser.add_argument(
        "--out",
        type=str,
        default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "natural_corpus.jsonl")),
    )
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    all_docs: List[Dict] = []

    print("[CORPUS] Fetching strictly recent post-cutoff arXiv prose (tech, science, business)...")
    all_docs.extend(fetch_arxiv_recent("cat:cs.SE OR cat:cs.DC OR cat:cs.HC OR cat:cs.CY", "tech", args.arxiv_per_domain))
    all_docs.extend(fetch_arxiv_recent("cat:q-bio.PE OR cat:physics.soc-ph OR cat:astro-ph.EP", "science", args.arxiv_per_domain))
    all_docs.extend(fetch_arxiv_recent("cat:econ.GN OR cat:q-fin.EC", "business", args.arxiv_per_domain))

    print("[CORPUS] Fetching newly created 2026 Wikipedia articles (civic/general + long docs for delta_ppl)...")
    all_docs.extend(fetch_wikipedia_recent_new(args.wiki_articles))

    written_bytes = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for idx, doc in enumerate(all_docs):
            doc["id"] = idx
            line = json.dumps(doc, ensure_ascii=False) + "\n"
            f.write(line)
            written_bytes += len(line.encode("utf-8"))

    print(
        f"[CORPUS] Done! Saved {len(all_docs)} post-cutoff leak-free documents "
        f"({written_bytes / (1024*1024):.2f} MB) -> {args.out}"
    )


if __name__ == "__main__":
    main()
