#!/usr/bin/env python3
"""
Stream-download June 2026 English Wikipedia (Ada0220/wikipedia-en-nopic-2026-06-clean),
extract clean intro/lead paragraphs + redirects/aliases, rank all ~7.15M articles by
October 2026 Wikimedia clickstream popularity + full-article length, and pack into a
native Kobo dicthtml-wp.zip right up to the 2.0 GB limit.
"""

import argparse
import collections
import concurrent.futures
import gzip
import html
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
import unicodedata
import urllib.request
import zipfile
import zlib
from pathlib import Path

import marisa_trie
import pyarrow.parquet as pq


HF_TREE_URL = "https://huggingface.co/api/datasets/Ada0220/wikipedia-en-nopic-2026-06-clean/tree/main/wiki_parquet_clean"
HF_RAW_BASE = "https://huggingface.co/datasets/Ada0220/wikipedia-en-nopic-2026-06-clean/resolve/main/"


# --- Exact Kobo dicthtml v2 WordPrefix algorithm (verified 100% against dictutil v0.3.2) ---

def is_cyrillic(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x0400 <= cp <= 0x052F
        or 0x1C80 <= cp <= 0x1C8F
        or cp in (0x1D2B, 0x1D78)
        or 0x2DE0 <= cp <= 0x2DFF
        or 0xA640 <= cp <= 0xA69F
        or 0xFE2E <= cp <= 0xFE2F
    )


def is_letter(ch: str) -> bool:
    return unicodedata.category(ch).startswith("L")


def word_prefix(word: str) -> str:
    pfx = []
    for i, c in enumerate(word):
        if i >= 2 or c == "\x00":
            break
        pfx.append(c.lower()[0])
    s = "".join(pfx).strip()
    if not s:
        return "11"
    if not is_cyrillic(s[0]):
        while len(s) < 2:
            s += "a"
        if not is_letter(s[0]) or not is_letter(s[1]):
            return "11"
    return s


# --- Text cleaning & intro extraction ---

RE_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
RE_WS = re.compile(r"[ \t\r]+")
RE_PAREN_DISAMBIG = re.compile(r"^(.+?)\s+\([^()]+\)$")
RE_SKIP_NAMESPACE = re.compile(
    r"^(Category|Template|Portal|Wikipedia|File|Image|Help|Draft|Module|MediaWiki|Talk|User|Special):",
    re.IGNORECASE,
)
RE_LOW_PRIORITY = re.compile(
    r"^(List of |Index of |Outline of |Timeline of )|\(disambiguation\)$",
    re.IGNORECASE,
)
RE_COMMON_HEADINGS = re.compile(
    r"^(History|Background|Overview|Biography|Early life|Career|Plot|Synopsis|Premise|"
    r"Description|Characteristics|Taxonomy|Distribution|Habitat|Ecology|Behavior|Behaviour|"
    r"Geography|Demographics|Economy|Government|Politics|Culture|Education|Transport|Climate|"
    r"Production|Release|Reception|Legacy|Awards|Track listing|Personnel|Cast|Episodes|"
    r"Function|Structure|Mechanism|Clinical significance|Side effects|Pharmacology|"
    r"Etymology|Definition|Properties|Applications|Uses|Types|Examples|Design|Development|"
    r"Gameplay|Features|Specifications|Architecture|Operations|Service history|Battle|"
    r"Winners|Results|Standings|Season|Statistics|Honours|Honors|Works|Bibliography|"
    r"Filmography|Discography|Personal life|Death|See also|References|Notes|External links|"
    r"Further reading|Sources|Gallery|Members|Notable people|Organisations|Organizations|"
    r"People|Places|Science|Arts|Other uses|Media|Sports|Music|Film|Television|Literature)$",
    re.IGNORECASE,
)


def clean_headword(title: str) -> str:
    if not title:
        return ""
    s = RE_CTRL.sub("", title)
    s = s.replace("\n", " ").replace("\r", " ").replace("\t", " ")
    s = RE_WS.sub(" ", s).strip()
    if '"' in s:
        s = s.replace('"', "'")
    return s


def looks_like_heading(p: str) -> bool:
    if not p or len(p) > 65:
        return False
    if RE_COMMON_HEADINGS.match(p):
        return True
    # Headings don't end with sentence punctuation or colons
    if p[-1] in ".!?:;,)":
        return False
    # Typically 1 to 6 words, starts with capital or digit
    words = p.split()
    if 1 <= len(words) <= 6 and (p[0].isupper() or p[0].isdigit()):
        # Avoid mistaking a short fragment with a verb like "is a..."
        lower_words = {w.lower() for w in words}
        if not (lower_words & {"is", "was", "are", "were", "has", "have", "had"}):
            return True
    return False


def extract_intro_html(title: str, raw_text: str, max_chars: int = 1400) -> str:
    """Extract clean lead/intro paragraphs from plain-text Wikipedia article."""
    if not raw_text:
        return ""
    text = RE_CTRL.sub("", raw_text).strip()
    if not text:
        return ""

    raw_paras = [RE_WS.sub(" ", p).strip() for p in re.split(r"\n{2,}", text)]
    raw_paras = [p for p in raw_paras if p]
    if not raw_paras:
        return ""

    # Drop leading repeated title line
    if raw_paras[0].lower() == title.lower():
        raw_paras = raw_paras[1:]
    if not raw_paras:
        return ""

    # Rejoin mid-sentence broken paragraphs (dataset artifact from inline links)
    merged: list[str] = []
    for p in raw_paras:
        if (
            merged
            and merged[-1][-1] not in ".!?:;\"')»]"
            and p[0].islower()
            and len(merged[-1]) < 1200
        ):
            merged[-1] = merged[-1] + " " + p
        else:
            merged.append(p)

    # Check if disambiguation page ("X may refer to:")
    is_disambig = "may refer to:" in merged[0][:120].lower() or "can refer to:" in merged[0][:120].lower()

    kept: list[str] = []
    total = 0
    char_limit = 700 if is_disambig else max_chars

    for idx, p in enumerate(merged):
        # Stop at first section heading once we have lead text (except disambig lists)
        if idx > 0 and not is_disambig and looks_like_heading(p):
            break
        if is_disambig and RE_COMMON_HEADINGS.match(p) and p.lower() in ("see also", "references", "external links"):
            break

        if not kept:
            if len(p) > char_limit:
                cut = p[:char_limit]
                last_dot = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
                if last_dot > char_limit // 2:
                    p = cut[: last_dot + 1]
                else:
                    p = cut.rstrip() + "…"
            kept.append(p)
            total += len(p)
        else:
            if total + len(p) <= char_limit:
                kept.append(p)
                total += len(p)
                if not is_disambig and len(kept) >= 3:
                    break
            else:
                # Try fitting first sentence if we still have plenty of room (<55% used)
                if not is_disambig and total < char_limit * 0.55:
                    rem = char_limit - total
                    cut = p[:rem]
                    last_dot = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
                    if last_dot > 120:
                        kept.append(cut[: last_dot + 1])
                break

    if not kept:
        return ""
    if is_disambig and len(kept) > 1:
        # Compact disambiguation list
        lead = html.escape(kept[0], quote=False)
        items = " · ".join(html.escape(x, quote=False) for x in kept[1:12])
        return f"<p>{lead}</p><p>{items}</p>"
    return "".join(f"<p>{html.escape(p, quote=False)}</p>" for p in kept)


def format_kobo_entry(headword: str, variants: list[str], intro_html: str) -> str:
    """Emit exact Kobo dicthtml v2 <w> block (no newlines, exact tag spacing)."""
    hw_attr = html.escape(headword, quote=True)
    hw_disp = html.escape(headword, quote=False)
    var_tags = "".join(
        f'<variant name="{html.escape(v, quote=True)}"/>'
        for v in variants
    )
    var_block = f"<var>{var_tags}</var>" if var_tags else ""
    return f'<w><p><a name="{hw_attr}" /><b>{hw_disp}</b></p>{var_block}{intro_html}</w>'


# --- Step 1: Load clickstream popularity metric ---

def load_clickstream(path: Path) -> dict[str, int]:
    print(f"[1/4] Loading clickstream popularity from {path} ...", flush=True)
    t0 = time.time()
    clicks: dict[str, int] = collections.defaultdict(int)
    rows = 0
    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            curr = parts[1].replace("_", " ")
            try:
                n = int(parts[3])
            except ValueError:
                continue
            clicks[curr] += n
            rows += 1
    print(
        f"      Loaded {len(clicks):,} ranked titles from {rows:,} clickstream edges "
        f"in {time.time() - t0:.1f}s",
        flush=True,
    )
    return clicks


# --- Step 2: Stream-download 286 shards, extract intros, delete raw shard ---

def fetch_shard_list() -> list[tuple[str, int]]:
    req = urllib.request.Request(HF_TREE_URL, headers={"User-Agent": "kobo-wiki-builder/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        items = json.loads(r.read().decode("utf-8"))
    shards = [(x["path"], x.get("size", 0)) for x in items if x["path"].endswith(".parquet")]
    shards.sort()
    return shards


def download_shard(rel_path: str, dest: Path, expected_size: int) -> Path:
    url = HF_RAW_BASE + rel_path
    tmp = dest.with_suffix(".parquet.part")
    for attempt in range(40):
        try:
            res = subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--connect-timeout",
                    "20",
                    "--max-time",
                    "300",
                    "-C",
                    "-",
                    url,
                    "-o",
                    str(tmp),
                ],
                capture_output=True,
                text=True,
            )
            if res.returncode != 0:
                raise IOError(f"curl rc={res.returncode}: {res.stderr.strip()[:200]}")
            if expected_size and tmp.stat().st_size != expected_size:
                if tmp.stat().st_size > expected_size:
                    tmp.unlink(missing_ok=True)
                raise IOError(f"Size mismatch for {rel_path}: {tmp.stat().st_size} != {expected_size}")
            tmp.rename(dest)
            return dest
        except Exception as e:
            if attempt == 39:
                raise
            time.sleep(min(15, 2 * (attempt + 1)))
    raise RuntimeError(f"Failed to download {rel_path}")


def extract_shard_rows(parquet_file: Path, clicks: dict[str, int], max_intro_chars: int):
    table = pq.read_table(str(parquet_file), columns=["title", "aliases", "text"])
    titles = table["title"].to_pylist()
    aliases_col = table["aliases"].to_pylist()
    texts = table["text"].to_pylist()

    out = []
    matched = 0
    for raw_title, raw_aliases, raw_text in zip(titles, aliases_col, texts):
        hw = clean_headword(raw_title)
        if not hw or len(hw) > 160 or RE_SKIP_NAMESPACE.match(hw):
            continue
        intro_html = extract_intro_html(hw, raw_text, max_chars=max_intro_chars)
        if len(intro_html) < 25:
            continue

        c = clicks.get(hw, 0)
        if c > 0:
            matched += 1
        prio = 0 if RE_LOW_PRIORITY.search(hw) else 1
        full_len = len(raw_text) if raw_text else 0

        # Filter useful concise aliases
        clean_aliases = []
        if raw_aliases:
            for a in raw_aliases:
                ca = clean_headword(a)
                if (
                    ca
                    and 2 <= len(ca) <= 80
                    and ca.lower() != hw.lower()
                    and not RE_LOW_PRIORITY.search(ca)
                    and not RE_SKIP_NAMESPACE.match(ca)
                ):
                    clean_aliases.append(ca)
            # Prefer shorter aliases (better for single-word Kobo taps!)
            clean_aliases.sort(key=lambda s: (s.count(" "), len(s)))
            clean_aliases = clean_aliases[:6]

        alias_str = "\t".join(clean_aliases)
        out.append((hw, intro_html, alias_str, c, prio, full_len))
    return out, matched


def init_db(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA temp_store=MEMORY;")
    conn.execute("PRAGMA cache_size=-262144;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS done_shards (
            path TEXT PRIMARY KEY
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS articles (
            id INTEGER PRIMARY KEY,
            title TEXT NOT NULL,
            intro_html TEXT NOT NULL,
            aliases TEXT NOT NULL,
            clicks INTEGER NOT NULL,
            priority INTEGER NOT NULL,
            full_len INTEGER NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def stream_download_and_stage(
    conn: sqlite3.Connection,
    clicks: dict[str, int],
    dl_dir: Path,
    max_intro_chars: int,
    workers: int = 4,
):
    shards = fetch_shard_list()
    done = {row[0] for row in conn.execute("SELECT path FROM done_shards")}
    todo = [(p, sz) for p, sz in shards if p not in done]

    total_shards = len(shards)
    already_done = len(done)
    total_gb = sum(sz for _, sz in shards) / 1e9
    rem_gb = sum(sz for _, sz in todo) / 1e9
    print(
        f"[2/4] Streaming {len(todo)}/{total_shards} shards ({rem_gb:.2f} GB remaining of {total_gb:.2f} GB) "
        f"with {workers} workers ...",
        flush=True,
    )

    if not todo:
        cnt = conn.execute("SELECT COUNT(*) FROM articles").fetchone()[0]
        print(f"      All {total_shards} shards already staged ({cnt:,} articles)!", flush=True)
        return cnt

    dl_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    bytes_dl = 0
    completed = already_done
    total_inserted = conn.execute("SELECT COUNT(*) FROM articles").fetchone()[0]
    total_matched = 0

    # Keep bounded in-flight downloads so disk never grows beyond ~250 MB
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        in_flight: dict[concurrent.futures.Future, tuple[str, int, Path]] = {}
        it = iter(todo)

        def submit_next():
            try:
                rel_p, sz = next(it)
            except StopIteration:
                return False
            dest = dl_dir / Path(rel_p).name
            fut = ex.submit(download_shard, rel_p, dest, sz)
            in_flight[fut] = (rel_p, sz, dest)
            return True

        for _ in range(min(workers + 2, len(todo))):
            submit_next()

        while in_flight:
            done_futs, _ = concurrent.futures.wait(
                in_flight.keys(), return_when=concurrent.futures.FIRST_COMPLETED
            )
            for fut in done_futs:
                rel_p, sz, dest = in_flight.pop(fut)
                submit_next()  # keep pipeline saturated

                fpath = fut.result()
                rows, matched = extract_shard_rows(fpath, clicks, max_intro_chars)
                fpath.unlink(missing_ok=True)  # free disk space immediately

                conn.executemany(
                    "INSERT INTO articles (title, intro_html, aliases, clicks, priority, full_len) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    rows,
                )
                conn.execute("INSERT OR REPLACE INTO done_shards (path) VALUES (?)", (rel_p,))
                conn.commit()

                completed += 1
                bytes_dl += sz
                total_inserted += len(rows)
                total_matched += matched

                if completed % 2 == 0 or completed == total_shards:
                    elapsed = time.time() - t0
                    mbps = (bytes_dl / 1e6) / max(elapsed, 0.1)
                    rem_bytes = sum(s for p, s in todo) - bytes_dl
                    eta_min = (rem_bytes / max(bytes_dl / max(elapsed, 0.1), 1.0)) / 60.0
                    print(
                        f"      Shards: {completed}/{total_shards} ({completed*100/total_shards:.1f}%) | "
                        f"Articles: {total_inserted:,} | Speed: {mbps:.2f} MB/s | "
                        f"ETA: {eta_min:.1f} min",
                        flush=True,
                    )

    print("      Building rank index on (clicks DESC, priority DESC, full_len DESC) ...", flush=True)
    t_idx = time.time()
    conn.execute("CREATE INDEX IF NOT EXISTS idx_rank ON articles (clicks DESC, priority DESC, full_len DESC);")
    conn.commit()
    print(f"      Rank index built in {time.time() - t_idx:.1f}s ({total_inserted:,} total articles)", flush=True)
    return total_inserted


# --- Step 3 & 4: Pack ranked articles up to 2.0 GB into Kobo dicthtml-wp.zip ---

def build_kobo_zip(
    conn: sqlite3.Connection,
    total_articles: int,
    output_zip: Path,
    target_bytes: int,
    work_dir: Path,
):
    print(f"[3/4] Selecting top-ranked articles up to {target_bytes / 1e9:.2f} GB limit ...", flush=True)
    t0 = time.time()

    existing_lower: set[str] = set()
    compressors: dict[str, object] = {}
    shard_comp_bytes: dict[str, int] = collections.defaultdict(int)
    total_comp_html_bytes = 0
    total_words_count = 0
    selected_count = 0
    last_clicks_included = 0
    last_full_len = 0

    def est_total_zip_bytes() -> int:
        # Live compressed HTML + flush margin + compressed MARISA trie (~10 bytes/word) + zip headers
        return int(total_comp_html_bytes * 1.015) + total_words_count * 11 + len(compressors) * 160 + 4_000_000

    cursor = conn.execute(
        "SELECT title, intro_html, aliases, clicks, full_len "
        "FROM articles ORDER BY clicks DESC, priority DESC, full_len DESC"
    )

    def make_variants(hw: str, alias_str: str, rank_idx: int) -> list[str]:
        hw_low = hw.lower()
        hw_pfx = word_prefix(hw)
        variants = []
        seen_v = {hw_low}

        # Mixed-case titles (e.g. "United States", "iPhone", "World War II") need lowercase variant
        if hw != hw_low and hw != (hw_low[0].upper() + hw_low[1:] if hw_low else hw_low):
            variants.append(hw_low)

        # Bare name for parenthetical disambiguators like "Mercury (planet)" if not already taken
        m = RE_PAREN_DISAMBIG.match(hw)
        if m:
            bare = m.group(1).strip().lower()
            if bare and len(bare) >= 2 and bare not in existing_lower and bare not in seen_v:
                variants.append(bare)
                seen_v.add(bare)
                existing_lower.add(bare)

        # Add high-value Wikipedia redirect aliases
        if alias_str:
            cross_added = 0
            for a in alias_str.split("\t"):
                al = a.lower()
                if not al or al in seen_v or al in existing_lower:
                    continue
                apfx = word_prefix(al)
                if apfx == hw_pfx:
                    # Same shard = almost zero byte cost
                    variants.append(al)
                    seen_v.add(al)
                    existing_lower.add(al)
                elif rank_idx < 250_000 and cross_added < 2 and len(al) <= 35:
                    # Cross-shard redirects for top 250k most popular articles (e.g., "einstein" -> "Albert Einstein")
                    variants.append(al)
                    seen_v.add(al)
                    existing_lower.add(al)
                    cross_added += 1
                if len(variants) >= 6:
                    break
        return variants

    while True:
        rows = cursor.fetchmany(25000)
        if not rows:
            break
        hit_limit = False
        for hw, intro_html, alias_str, c, flen in rows:
            hw_low = hw.lower()
            if hw_low in existing_lower:
                # Skip duplicate title across shards if any
                continue
            existing_lower.add(hw_low)

            variants = make_variants(hw, alias_str, selected_count)
            entry_bytes = format_kobo_entry(hw, variants, intro_html).encode("utf-8")

            prefixes = {word_prefix(hw)}
            for v in variants:
                prefixes.add(word_prefix(v))

            for pfx in prefixes:
                co = compressors.get(pfx)
                if co is None:
                    co = zlib.compressobj(level=6, method=zlib.DEFLATED, wbits=16 + zlib.MAX_WBITS)
                    compressors[pfx] = co
                chunk = co.compress(entry_bytes)
                if chunk:
                    total_comp_html_bytes += len(chunk)
                    shard_comp_bytes[pfx] += len(chunk)

            total_words_count += 1 + len(variants)
            selected_count += 1
            last_clicks_included = c
            last_full_len = flen

            if est_total_zip_bytes() >= target_bytes:
                hit_limit = True
                break

        if selected_count % 500000 == 0 or hit_limit:
            print(
                f"      Selected {selected_count:,}/{total_articles:,} articles | "
                f"est zip: {est_total_zip_bytes()/1e9:.3f} GB | "
                f"last clicks: {last_clicks_included:,} | last len: {last_full_len:,} [{time.time()-t0:.1f}s]",
                flush=True,
            )
        if hit_limit:
            break

    for pfx, co in compressors.items():
        tail = co.flush()
        total_comp_html_bytes += len(tail)
        shard_comp_bytes[pfx] += len(tail)
    compressors.clear()

    print(
        f"      Cutoff decided: {selected_count:,} articles (of {total_articles:,}), "
        f"est HTML compressed: {total_comp_html_bytes/1e9:.3f} GB, "
        f"indexed words: {total_words_count:,}, shards: {len(shard_comp_bytes):,}",
        flush=True,
    )

    # Pass B: Materialize sorted shards and build final Kobo dicthtml-wp.zip
    print(f"[4/4] Building final Kobo dicthtml zip at {output_zip} ...", flush=True)
    t1 = time.time()

    shard_dir = work_dir / "shards_tmp"
    if shard_dir.exists():
        shutil.rmtree(shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)

    pfx_to_path: dict[str, Path] = {}
    open_handles: dict[str, object] = {}
    MAX_OPEN = 128

    def write_to_shard(pfx: str, hw: str, entry_str: str):
        p = pfx_to_path.get(pfx)
        if p is None:
            p = shard_dir / (pfx.encode("utf-8").hex() + ".tsv")
            pfx_to_path[pfx] = p
        fh = open_handles.get(pfx)
        if fh is None:
            if len(open_handles) >= MAX_OPEN:
                old_k = next(iter(open_handles))
                open_handles.pop(old_k).close()
            fh = open(p, "a", encoding="utf-8")
            open_handles[pfx] = fh
        fh.write(f"{hw}\t{entry_str}\n")

    existing_lower.clear()
    all_words: set[str] = set()
    cursor = conn.execute(
        "SELECT title, intro_html, aliases "
        "FROM articles ORDER BY clicks DESC, priority DESC, full_len DESC"
    )

    written = 0
    while written < selected_count:
        rows = cursor.fetchmany(25000)
        if not rows:
            break
        for hw, intro_html, alias_str in rows:
            hw_low = hw.lower()
            if hw_low in existing_lower:
                continue
            existing_lower.add(hw_low)

            variants = make_variants(hw, alias_str, written)
            entry_str = format_kobo_entry(hw, variants, intro_html)
            all_words.add(hw)
            prefixes = {word_prefix(hw)}
            for v in variants:
                all_words.add(v)
                prefixes.add(word_prefix(v))

            for pfx in prefixes:
                write_to_shard(pfx, hw, entry_str)

            written += 1
            if written % 1000000 == 0:
                print(f"      Sharded {written:,}/{selected_count:,} articles [{time.time()-t1:.1f}s]", flush=True)
            if written >= selected_count:
                break

    for fh in open_handles.values():
        fh.close()
    open_handles.clear()
    existing_lower.clear()

    print(f"      Sharding done ({len(pfx_to_path):,} prefix shards). Packing & gzipping into zip ...", flush=True)

    tmp_zip = output_zip.with_suffix(".zip.tmp")
    largest_shard = ("", 0, 0)

    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_STORED, allowZip64=False) as zf:
        for idx, pfx in enumerate(sorted(pfx_to_path.keys()), 1):
            p = pfx_to_path[pfx]
            entries = []
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    hw_k, ent = line.rstrip("\n").split("\t", 1)
                    entries.append((hw_k, ent))
            entries.sort(key=lambda x: x[0])
            raw_html = ("<html>" + "".join(e for _, e in entries) + "</html>").encode("utf-8")
            gz_html = gzip.compress(raw_html, compresslevel=6, mtime=0)

            if len(gz_html) > largest_shard[1]:
                largest_shard = (pfx, len(gz_html), len(raw_html))

            zf.writestr(f"{pfx}.html", gz_html, compress_type=zipfile.ZIP_STORED)
            p.unlink()

            if idx % 200 == 0:
                print(f"      Packed {idx:,}/{len(pfx_to_path):,} shards [{time.time()-t1:.1f}s]", flush=True)

        print(f"      Building MARISA trie for {len(all_words):,} headwords + variants ...", flush=True)
        trie = marisa_trie.Trie(all_words)
        trie_bytes = trie.tobytes()
        print(f"      MARISA trie raw size: {len(trie_bytes)/1e6:.2f} MB", flush=True)
        zf.writestr("words", trie_bytes, compress_type=zipfile.ZIP_DEFLATED)

    shutil.rmtree(shard_dir, ignore_errors=True)
    tmp_zip.rename(output_zip)

    final_size = output_zip.stat().st_size
    print("\n================ BUILD COMPLETE ================")
    print(f"Output file:      {output_zip}")
    print(f"Final zip size:   {final_size:,} bytes ({final_size / 1e9:.3f} GB / {final_size / (1024**3):.3f} GiB)")
    print(f"Articles packed:  {written:,} / {total_articles:,}")
    print(f"Indexed words:    {len(all_words):,} (headwords + aliases/variants)")
    print(f"Prefix shards:    {len(pfx_to_path):,}")
    print(
        f"Largest shard:    {largest_shard[0]}.html "
        f"({largest_shard[1]/1e6:.2f} MB gzipped / {largest_shard[2]/1e6:.2f} MB uncompressed)"
    )
    print(f"Last rank clicks: {last_clicks_included:,} monthly clicks (Oct 2026)")
    print(f"Last rank length: {last_full_len:,} chars full article")
    print(f"Total build time: {time.time() - t0:.1f}s")
    print("================================================", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clickstream", type=Path, required=True)
    ap.add_argument("--output", type=Path, default=Path("dicthtml-wp.zip"))
    ap.add_argument("--work-dir", type=Path, default=Path("./work_2026"))
    ap.add_argument("--target-gb", type=float, default=1.97, help="Target max zip size in decimal GB")
    ap.add_argument("--max-intro-chars", type=int, default=1400)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument(
        "--stage-only",
        action="store_true",
        help="Only download & stage articles into SQLite (then run repair_hatnotes.py and pack_kobo_wiki.py)",
    )
    args = ap.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    clicks = load_clickstream(args.clickstream)
    db_path = args.work_dir / "wiki2026.sqlite"
    conn = init_db(db_path)

    total_articles = stream_download_and_stage(
        conn, clicks, args.work_dir / "dl_tmp", args.max_intro_chars, workers=args.workers
    )
    clicks.clear()

    if args.stage_only:
        print(f"Staged {total_articles:,} articles into {db_path}", flush=True)
        conn.close()
        return

    target_bytes = int(args.target_gb * 1_000_000_000)
    build_kobo_zip(conn, total_articles, args.output, target_bytes, args.work_dir)
    conn.close()


if __name__ == "__main__":
    main()
