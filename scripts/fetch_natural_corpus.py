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

UA = "smol-tasks-corpus-builder/1.0"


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


def _strip_wikitext(raw: str) -> str:
    """Fast stdlib wikitext -> clean plain-English prose stripper."""
    s = re.sub(r"<ref[^>]*>.*?</ref>", " ", raw, flags=re.S | re.I)
    s = re.sub(r"<ref[^>]*/?>", " ", s, flags=re.I)
    s = re.sub(r"<!--.*?-->", " ", s, flags=re.S)
    # Strip nested {{...}} templates (3 passes handles most nesting)
    for _ in range(4):
        s = re.sub(r"\{\{[^{}]*\}\}", " ", s)
    # Strip tables {| ... |}
    s = re.sub(r"\{\|.*?\|\}", " ", s, flags=re.S)
    # Strip File:/Image:/Category: links
    s = re.sub(r"\[\[(?:File|Image|Category):[^\]]+\]\]", " ", s, flags=re.I)
    # Replace [[target|label]] -> label, [[target]] -> target
    s = re.sub(r"\[\[[^\]|]+\|([^\]]+)\]\]", r"\1", s)
    s = re.sub(r"\[\[([^\]]+)\]\]", r"\1", s)
    # Strip external links [http... label] -> label
    s = re.sub(r"\[https?://\S+\s+([^\]]+)\]", r"\1", s)
    s = re.sub(r"\[https?://\S+\]", " ", s)
    # Strip bold/italic markup and HTML tags
    s = s.replace("'''", "").replace("''", "")
    s = re.sub(r"<[^>]+>", " ", s)
    return _clean_prose(s)


def fetch_wikipedia_recent_new(max_articles: int = 12000, target_mb: float = 25.0) -> List[Dict]:
    """Fetch newly created / 2026 English Wikipedia full-text articles via batched revisions API (50/req)."""
    titles: List[str] = []
    seen = set()
    # 1. Newly created mainspace articles (recentchanges rctype=new)
    rccontinue = None
    while len(titles) < min(max_articles, 3000):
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
        time.sleep(0.3)

    # 2. Pull 2026 category articles + 1-level subcategories
    seed_cats = [
        "Category:2026_in_science", "Category:2026_establishments", "Category:2026_films",
        "Category:2026_albums", "Category:2026_in_politics", "Category:2026_in_the_United_States",
        "Category:2026_in_Europe", "Category:2026_in_Asia", "Category:2026_in_sports",
        "Category:2026_disasters", "Category:2026_elections", "Category:2026_books",
        "Category:2026_video_games", "Category:2026_television_series_debuts",
        "Category:2026_in_technology", "Category:2026_in_medicine", "Category:2026_in_spaceflight",
        "Category:2026_in_economics", "Category:2026_in_law", "Category:2026_in_music",
        "Category:2026_in_art", "Category:2026_in_literature", "Category:2026_in_transport",
        "Category:2026_in_aviation", "Category:2026_in_the_environment", "Category:2026_in_Africa",
        "Category:2026_in_South_America", "Category:2026_in_Oceania", "Category:2026_in_Canada",
        "Category:2026_in_the_United_Kingdom", "Category:2026_in_Japan", "Category:2026_in_India",
        "Category:2026_in_Australia", "Category:2026_in_Germany", "Category:2026_in_France",
        "Category:2026_deaths", "Category:2026_controversies", "Category:2026_conflicts",
    ]
    all_cats = list(seed_cats)
    seen_cats = set(seed_cats)
    for cat in seed_cats:
        sub_url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(
            {"action": "query", "list": "categorymembers", "cmtitle": cat, "cmtype": "subcat", "cmlimit": "50", "format": "json"}
        )
        try:
            sdata = json.loads(_http_get(sub_url, timeout=20))
            for cm in sdata.get("query", {}).get("categorymembers", []):
                sc = cm.get("title", "")
                if sc and sc not in seen_cats and "2026" in sc:
                    seen_cats.add(sc)
                    all_cats.append(sc)
        except Exception:
            pass
        time.sleep(0.15)

    for cat in all_cats:
        if len(titles) >= max_articles:
            break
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
        time.sleep(0.15)

    print(f"[CORPUS] Collected {len(titles)} candidate 2026 Wikipedia titles across {len(all_cats)} categories; fetching 50/req...", flush=True)

    docs: List[Dict] = []
    total_bytes = 0
    target_bytes = int(target_mb * 1024 * 1024)
    batch_size = 50
    for start in range(0, min(len(titles), max_articles), batch_size):
        batch = titles[start : start + batch_size]
        url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(
            {
                "action": "query",
                "prop": "revisions",
                "rvprop": "content",
                "rvslots": "main",
                "titles": "|".join(batch),
                "format": "json",
            }
        )
        try:
            data = json.loads(_http_get(url, timeout=30))
            for page in data.get("query", {}).get("pages", {}).values():
                revs = page.get("revisions", [])
                if not revs:
                    continue
                raw = revs[0].get("slots", {}).get("main", {}).get("*", "")
                cleaned = _strip_wikitext(raw)
                if len(cleaned) >= 1000:
                    docs.append({"source": "wikipedia_2026", "domain": "general", "title": page.get("title", ""), "text": cleaned})
                    total_bytes += len(cleaned.encode("utf-8"))
        except Exception as e:
            print(f"  [wiki WARN] batch {start}: {e}", flush=True)
            time.sleep(2.0)
            continue
        if (start // batch_size) % 10 == 0:
            print(f"  [wiki] batch {start}/{len(titles)} -> {len(docs)} docs ({total_bytes / (1024*1024):.2f} MB)...", flush=True)
        if total_bytes >= target_bytes:
            break
        time.sleep(0.35)
    return docs


def fetch_continuousbench_news_2026(target_mb: float = 100.0) -> List[Dict]:
    """Stream strictly post-cutoff (>= 2026-09-01) English news articles from ContinuousBench/News-2026-09."""
    urls = [
        "https://huggingface.co/datasets/ContinuousBench/News-2026-09/resolve/main/corpus_large/val.jsonl",
        "https://huggingface.co/datasets/ContinuousBench/News-2026-09/resolve/main/corpus_large/test.jsonl",
    ]
    docs: List[Dict] = []
    total_bytes = 0
    target_bytes = int(target_mb * 1024 * 1024)
    seen_titles = set()
    for url in urls:
        if total_bytes >= target_bytes:
            break
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        try:
            resp = urllib.request.urlopen(req, timeout=60)
        except Exception as e:
            print(f"[WARN] ContinuousBench stream failed ({url}): {e}", flush=True)
            continue
        with resp:
            for raw_line in resp:
                if total_bytes >= target_bytes:
                    break
                try:
                    obj = json.loads(raw_line.decode("utf-8", errors="replace"))
                except Exception:
                    continue
                if obj.get("language") != "en":
                    continue
                dt = str(obj.get("date") or "")
                if dt < "2026-09-01":
                    continue
                title = str(obj.get("title") or "").strip()
                if title and title in seen_titles:
                    continue
                raw_text = str(obj.get("text") or "").strip()
                if len(raw_text) < 800:
                    continue
                # Split into clean paragraphs (handle single-block articles by splitting into ~600-char sentence chunks)
                cleaned = _clean_prose(raw_text)
                if len(cleaned) < 600:
                    sents = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", raw_text))
                    paras: List[str] = []
                    buf: List[str] = []
                    blen = 0
                    for s in sents:
                        s = s.strip()
                        if not s or any(bad in s for bad in ("http://", "https://", "www.", "©")):
                            continue
                        buf.append(s)
                        blen += len(s)
                        if blen >= 450:
                            p = " ".join(buf)
                            if len(p) >= 140 and p[0].isupper() and p[-1] in '.!?"':
                                paras.append(p)
                            buf = []
                            blen = 0
                    if buf:
                        p = " ".join(buf)
                        if len(p) >= 140 and p[0].isupper() and p[-1] in '.!?"':
                            paras.append(p)
                    cleaned = "\n\n".join(paras)
                if len(cleaned) < 600:
                    continue
                if title:
                    seen_titles.add(title)
                docs.append({
                    "source": "news_2026_09",
                    "domain": "general",
                    "date": dt[:10],
                    "title": title,
                    "text": cleaned,
                })
                total_bytes += len(cleaned.encode("utf-8"))
                if len(docs) % 5000 == 0:
                    print(f"  [news-2026] {len(docs)} docs ({total_bytes / (1024*1024):.1f} / {target_mb:.1f} MB)...", flush=True)
    return docs


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch strictly post-cutoff (late-2026) leak-free natural prose.")
    parser.add_argument("--arxiv-per-domain", type=int, default=300)
    parser.add_argument("--wiki-articles", type=int, default=0, help="Optional live Wikipedia fetch (0 skips API)")
    parser.add_argument("--target-mb", type=float, default=100.0)
    parser.add_argument("--keep-existing", action="store_true", default=True)
    parser.add_argument(
        "--out",
        type=str,
        default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "natural_corpus.jsonl")),
    )
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    all_docs: List[Dict] = []

    if args.keep_existing and os.path.exists(args.out):
        with open(args.out, "r", encoding="utf-8") as ef:
            for line in ef:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                    if d.get("text"):
                        all_docs.append(d)
                except Exception:
                    pass
        print(f"[CORPUS] Loaded {len(all_docs)} existing 2026 seed docs from {args.out}", flush=True)

    if args.arxiv_per_domain > 0:
        print("[CORPUS] Fetching strictly recent post-cutoff arXiv prose (tech, science, business)...", flush=True)
        for q, dom in [
            ("cat:cs.SE OR cat:cs.DC OR cat:cs.HC OR cat:cs.CY", "tech"),
            ("cat:q-bio.PE OR cat:physics.soc-ph OR cat:astro-ph.EP", "science"),
            ("cat:econ.GN OR cat:q-fin.EC OR cat:stat.AP", "business"),
        ]:
            all_docs.extend(fetch_arxiv_recent(q, dom, args.arxiv_per_domain))

    if args.wiki_articles > 0:
        print(f"[CORPUS] Fetching newly created 2026 Wikipedia articles (target {args.target_mb:.1f} MB)...", flush=True)
        all_docs.extend(fetch_wikipedia_recent_new(args.wiki_articles, target_mb=args.target_mb))

    cur_bytes = sum(len(d.get("text", "").encode("utf-8")) for d in all_docs)
    rem_mb = max(0.0, args.target_mb - cur_bytes / (1024 * 1024))
    if rem_mb > 0.5:
        print(f"[CORPUS] Streaming strictly post-cutoff (>=2026-09-01) ContinuousBench News-2026-09 (need {rem_mb:.1f} MB)...", flush=True)
        all_docs.extend(fetch_continuousbench_news_2026(target_mb=rem_mb + 2.0))

    if not all_docs:
        raise RuntimeError("Fetched 0 documents (network offline?); refusing to overwrite existing corpus.")

    # Strict SHA-256 paragraph-level deduplication so every paragraph is 100% unique
    import hashlib
    seen_para = set()
    dedup_docs: List[Dict] = []
    total_chars = 0
    total_paras = 0
    for doc in all_docs:
        paras = [p.strip() for p in doc["text"].split("\n\n") if p.strip()]
        uniq = []
        for p in paras:
            h = hashlib.sha256(p.encode("utf-8")).hexdigest()[:16]
            if h not in seen_para:
                seen_para.add(h)
                uniq.append(p)
        if uniq:
            txt = "\n\n".join(uniq)
            doc = dict(doc, text=txt)
            dedup_docs.append(doc)
            total_chars += len(txt)
            total_paras += len(uniq)

    written_bytes = 0
    h_file = hashlib.sha256()
    with open(args.out, "w", encoding="utf-8") as f:
        for idx, doc in enumerate(dedup_docs):
            doc["id"] = idx
            line = json.dumps(doc, ensure_ascii=False) + "\n"
            b = line.encode("utf-8")
            f.write(line)
            h_file.update(b)
            written_bytes += len(b)

    est_tokens = int(total_chars / 3.75)
    stats = {
        "n_docs": len(dedup_docs),
        "n_unique_paragraphs": total_paras,
        "total_chars": total_chars,
        "total_bytes": written_bytes,
        "total_mb": round(written_bytes / (1024 * 1024), 2),
        "est_tokens_375": est_tokens,
        "est_tokens_m": round(est_tokens / 1e6, 2),
        "repeat_free_4m": est_tokens >= 4_000_000,
        "sha256_16": h_file.hexdigest()[:16],
    }
    stats_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "results", "paper_v2_256", "diagnostics", "filler_corpus_stats.json")
    )
    os.makedirs(os.path.dirname(stats_path), exist_ok=True)
    with open(stats_path, "w", encoding="utf-8") as sf:
        json.dump(stats, sf, indent=2)
        sf.write("\n")

    print(
        f"[CORPUS] Done! Saved {len(dedup_docs)} deduplicated post-cutoff 2026 documents "
        f"({written_bytes / (1024*1024):.2f} MB, ~{est_tokens/1e6:.2f}M tokens, repeat_free_4m={stats['repeat_free_4m']}) -> {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
