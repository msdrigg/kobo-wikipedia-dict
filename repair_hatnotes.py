#!/usr/bin/env python3
"""
Repair hatnote-only articles in work_2026/wiki2026.sqlite by fetching clean
official lead extracts from Wikipedia's batch MediaWiki Action API
(20 titles per request).
"""

import argparse
import concurrent.futures
import html
import json
import re
import sqlite3
import time
import urllib.parse
import urllib.request
from pathlib import Path

RE_P_TAG = re.compile(r"<p>(.*?)</p>", re.DOTALL)
RE_EXTRA_HAT = re.compile(
    r"^(?:"
    r"\"[^\"]{1,120}\"\s+redirects?\s+here\.|"
    r"\"[^\"]{1,120}\"\s+and\s+\"[^\"]{1,120}\"\s+redirect\s+here\.|"
    r"Several\s+terms\s+redirect\s+here|"
    r"This\s+article\s+is\s+about\s+|"
    r"This\s+article\s+is\s+part\s+of\s+a\s+series|"
    r"For\s+(?:other\s+uses|the\s+|similar|further|additional|a\s+list|more\s+information|a\s+non-technical)|"
    r"Not\s+to\s+be\s+confused\s+with\s+|"
    r"Look\s+up\s+.{1,120}\s+in\s+Wiktionary|"
    r"See\s+also:|"
    r"Main\s+articles?:|"
    r"Use\s+of\s+this\s+term|"
    r"In\s+this\s+(?:Japanese|Chinese|Korean|Spanish|Portuguese|Icelandic|Hungarian|Burmese|Arabic|Eastern|Western)\s+name,|"
    r"Coordinates:\s+"
    r")",
    re.IGNORECASE,
)
RE_WS = re.compile(r"[ \t\r]+")
RE_EMPTY_PARENS = re.compile(r"\(\s*[;,]\s*|\(\s*\)")


def clean_extract_to_html(text: str, max_chars: int = 1400) -> str:
    if not text:
        return ""
    paras = [RE_WS.sub(" ", p).strip() for p in re.split(r"\n+", text.strip())]
    paras = [p for p in paras if p]
    if not paras:
        return ""
    kept = []
    total = 0
    for p in paras:
        # Clean empty pronunciation parens like "(; DNA)" -> "(DNA)" or "()" -> ""
        p = re.sub(r"\(\s*;\s*", "(", p)
        p = re.sub(r"\(\s*\)\s*", "", p)
        p = RE_WS.sub(" ", p).strip()
        if not p:
            continue
        if not kept:
            if len(p) > max_chars:
                cut = p[:max_chars]
                last_dot = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
                p = cut[: last_dot + 1] if last_dot > max_chars // 2 else cut.rstrip() + "…"
            kept.append(p)
            total += len(p)
        elif total + len(p) <= max_chars and len(kept) < 3:
            kept.append(p)
            total += len(p)
        else:
            break
    return "".join(f"<p>{html.escape(p, quote=False)}</p>" for p in kept)


def fetch_batch(titles: list[str]) -> dict[str, str]:
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "prop": "extracts",
            "exintro": "1",
            "explaintext": "1",
            "exlimit": str(len(titles)),
            "redirects": "1",
            "format": "json",
            "titles": "|".join(titles),
        }
    )
    url = f"https://en.wikipedia.org/w/api.php?{params}"
    for attempt in range(6):
        try:
            time.sleep(0.08)
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "KoboOfflineWikiBuilder/1.0 (https://github.com/msdrigg/kobo-wikipedia-dict)"},
            )
            with urllib.request.urlopen(req, timeout=25) as r:
                data = json.loads(r.read().decode("utf-8"))
            q = data.get("query", {})
            norm_map = {x["to"]: x["from"] for x in q.get("normalized", [])}
            redir_map = {x["to"]: x["from"] for x in q.get("redirects", [])}
            out = {}
            for page in q.get("pages", {}).values():
                t = page.get("title")
                ext = page.get("extract", "")
                if t and ext:
                    out[t] = ext
                    if t in redir_map:
                        orig = redir_map[t]
                        out[orig] = ext
                        if orig in norm_map:
                            out[norm_map[orig]] = ext
                    if t in norm_map:
                        out[norm_map[t]] = ext
            return out
        except Exception:
            if attempt == 4:
                return {}
            time.sleep(1.5 * (attempt + 1))
    return {}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", type=Path, default=Path("work_2026/wiki2026.sqlite"))
    ap.add_argument("--limit", type=int, default=10000, help="Repair the N most-clicked hatnote-only articles")
    args = ap.parse_args()

    conn = sqlite3.connect(str(args.db))
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")

    t0 = time.time()
    print("[Repair] Scanning wiki2026.sqlite for hatnote-only articles ...", flush=True)
    broken = []  # (clicks, id, title)
    cur = conn.execute("SELECT id, title, clicks, intro_html FROM articles")
    while True:
        rows = cur.fetchmany(100000)
        if not rows:
            break
        for art_id, title, clicks, ih in rows:
            ps = RE_P_TAG.findall(ih)
            non_hat = [p for p in ps if not RE_EXTRA_HAT.search(p)]
            if not non_hat:
                broken.append((clicks, art_id, title))

    broken.sort(reverse=True)
    # Repair top 10,000 highest-traffic hatnote-only articles (covers every major topic down to ~2.5k monthly clicks)
    to_fix = broken[: args.limit]
    print(
        f"[Repair] Found {len(broken):,} hatnote-only articles; repairing top {len(to_fix):,} "
        f"(min clicks={to_fix[-1][0] if to_fix else 0:,}) via Wikipedia batch API (polite 2 workers) ...",
        flush=True,
    )

    batches = [to_fix[i : i + 20] for i in range(0, len(to_fix), 20)]
    fixed = 0
    done_batches = 0
    updates = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        fut_to_batch = {}
        for b in batches:
            fut_to_batch[ex.submit(fetch_batch, [t for _, _, t in b])] = b
        for fut in concurrent.futures.as_completed(fut_to_batch):
            b = fut_to_batch[fut]
            res = fut.result()
            for _, art_id, title in b:
                ext = res.get(title)
                if ext:
                    new_html = clean_extract_to_html(ext)
                    if len(new_html) >= 30:
                        updates.append((new_html, art_id))
                        fixed += 1
            done_batches += 1
            if len(updates) >= 1000:
                conn.executemany("UPDATE articles SET intro_html = ? WHERE id = ?", updates)
                conn.commit()
                updates.clear()
            if done_batches % 50 == 0 or done_batches == len(batches):
                print(
                    f"         Batches: {done_batches}/{len(batches)} | "
                    f"Repaired: {fixed:,}/{len(to_fix):,} [{time.time()-t0:.1f}s]",
                    flush=True,
                )

    if updates:
        conn.executemany("UPDATE articles SET intro_html = ? WHERE id = ?", updates)
        conn.commit()
    conn.close()
    print(f"[Repair] Done! Repaired {fixed:,} articles in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
