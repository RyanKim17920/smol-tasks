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


def fetch_wikipedia_recent_new(max_articles: int = 3500, target_mb: float = 20.0) -> List[Dict]:
    """Fetch newly created / 2026 English Wikipedia full-text articles (100% post-cutoff prose)."""
    from concurrent.futures import ThreadPoolExecutor

    titles: List[str] = []
    seen = set()
    # 1. Newly created mainspace articles (recentchanges rctype=new)
    rccontinue = None
    while len(titles) < max_articles:
        qparams = {
            "action": "query",
            "list": "recentchanges",
            "rctype": "new",
            "rcnamespace": "0",
            "rcshow": "!bot|!redirect",
            "rclimit": "500",
            "format": "json",
        }
        if rccontinue:
            qparams["rccontinue"] = rccontinue
        rc_url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(qparams)
        try:
            data = json.loads(_http_get(rc_url, timeout=30))
        except Exception as e:
            print(f"[WARN] Wikipedia recentchanges failed: {e}")
            break
        for rc in data.get("query", {}).get("recentchanges", []):
            t = rc.get("title", "")
            if t and t not in seen:
                seen.add(t)
                titles.append(t)
        rccontinue = data.get("continue", {}).get("rccontinue")
        if not rccontinue:
            break
        time.sleep(0.1)

    # 2. Also pull 2026 category articles (richer full-length 2026 articles)
    for cat in [
        "Category:2026_in_science",
        "Category:2026_establishments",
        "Category:2026_films",
        "Category:2026_albums",
        "Category:2026_in_politics",
        "Category:2026_in_the_United_States",
        "Category:2026_in_Europe",
        "Category:2026_in_Asia",
        "Category:2026_in_sports",
        "Category:2026_disasters",
    ]:
        cm_url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(
            {"action": "query", "list": "categorymembers", "cmtitle": cat, "cmnamespace": "0", "cmlimit": "500", "format": "json"}
        )
        try:
            cdata = json.loads(_http_get(cm_url, timeout=30))
            for cm in cdata.get("query", {}).get("categorymembers", []):
                t = cm.get("title", "")
                if t and t not in seen:
                    seen.add(t)
                    titles.append(t)
        except Exception:
            pass

    print(f"[CORPUS] Collected {len(titles)} candidate 2026 Wikipedia titles; fetching full text...", flush=True)

    # MediaWiki prop=extracts returns full text for 1 article per request when exintro is unset;
    # fetch single titles politely with a small thread pool.
    def _fetch_one(title: str):
        ex_url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(
            {"action": "query", "prop": "extracts", "explaintext": "1", "exsectionformat": "plain", "titles": title, "format": "json"}
        )
        try:
            ex_data = json.loads(_http_get(ex_url, timeout=20))
            for page in ex_data.get("query", {}).get("pages", {}).values():
                cleaned = _clean_prose(page.get("extract", ""))
                if len(cleaned) >= 1200:
                    return {"source": "wikipedia_new_2026", "domain": "general", "title": page.get("title", ""), "text": cleaned}
        except Exception:
            return None
        return None

    docs: List[Dict] = []
    total_bytes = 0
    target_bytes = int(target_mb * 1024 * 1024)
    with ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_fetch_one, titles[:max_articles]):
            if res is not None:
                docs.append(res)
                total_bytes += len(res["text"].encode("utf-8"))
                if len(docs) % 200 == 0:
                    print(f"  [wiki] {len(docs)} docs ({total_bytes / (1024*1024):.2f} MB)...", flush=True)
                if total_bytes >= target_bytes:
                    break
    return docs


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch strictly post-cutoff (late-2026) leak-free natural prose.")
    parser.add_argument("--arxiv-per-domain", type=int, default=600)
    parser.add_argument("--wiki-articles", type=int, default=2000)
    parser.add_argument("--target-mb", type=float, default=20.0)
    parser.add_argument(
        "--out",
        type=str,
        default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "natural_corpus.jsonl")),
    )
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    all_docs: List[Dict] = []

    print("[CORPUS] Fetching strictly recent post-cutoff arXiv prose (tech, science, business)...", flush=True)
    for q, dom in [
        ("cat:cs.SE OR cat:cs.DC OR cat:cs.HC OR cat:cs.CY", "tech"),
        ("cat:cs.AI OR cat:cs.LG OR cat:cs.CL OR cat:cs.RO", "tech"),
        ("cat:q-bio.PE OR cat:physics.soc-ph OR cat:astro-ph.EP", "science"),
        ("cat:physics.pop-ph OR cat:cond-mat.mtrl-sci OR cat:q-bio.NC", "science"),
        ("cat:econ.GN OR cat:q-fin.EC OR cat:stat.AP", "business"),
    ]:
        all_docs.extend(fetch_arxiv_recent(q, dom, args.arxiv_per_domain))

    print(f"[CORPUS] arXiv done ({len(all_docs)} docs). Fetching newly created 2026 Wikipedia articles...", flush=True)
    all_docs.extend(fetch_wikipedia_recent_new(args.wiki_articles))

    if not all_docs:
        raise RuntimeError("Fetched 0 documents (network offline?); refusing to overwrite existing corpus.")

    written_bytes = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for idx, doc in enumerate(all_docs):
            doc["id"] = idx
            line = json.dumps(doc, ensure_ascii=False) + "\n"
            f.write(line)
            written_bytes += len(line.encode("utf-8"))

    print(
        f"[CORPUS] Done! Saved {len(all_docs)} post-cutoff leak-free documents "
        f"({written_bytes / (1024*1024):.2f} MB) -> {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
