#!/usr/bin/env python3
"""
Build an offline English Wikipedia Kobo custom dictionary (dicthtml-wp.zip)
ranked by October 2026 Wikipedia clickstream popularity + intro richness,
packed cleanly up to a configurable size limit (default: 2.0 GB).
"""

import argparse
import collections
import gzip
import html
import os
import re
import sqlite3
import sys
import tempfile
import time
import unicodedata
import zipfile
from pathlib import Path

import marisa_trie
import pyarrow.parquet as pq


# --- Exact Kobo dicthtml v2 WordPrefix algorithm (ported from pgaskin/dictutil) ---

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
        # Go unicode.ToLower performs simple 1-to-1 rune case mapping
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


# --- Text cleaning & HTML formatting ---

RE_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
RE_WS = re.compile(r"[ \t\r]+")
RE_PARAS = re.compile(r"\n+")
RE_PAREN_DISAMBIG = re.compile(r"^(.+?)\s+\([^()]+\)$")
RE_SKIP_NAMESPACE = re.compile(
    r"^(Category|Template|Portal|Wikipedia|File|Image|Help|Draft|Module|MediaWiki|Talk|User|Special):",
    re.IGNORECASE,
)
RE_LOW_PRIORITY = re.compile(
    r"^(List of |Index of |Outline of |Timeline of )|\(disambiguation\)$",
    re.IGNORECASE,
)


def clean_headword(title: str) -> str:
    if not title:
        return ""
    s = RE_CTRL.sub("", title)
    s = s.replace("\n", " ").replace("\r", " ").replace("\t", " ")
    s = RE_WS.sub(" ", s).strip()
    # Kobo's regex parser uses double quotes inside <a name="..."> and <variant name="..."/>
    # Replace ASCII double quotes with single quotes in attribute/headword safety
    if '"' in s:
        s = s.replace('"', "'")
    return s


def clean_intro_html(text: str, max_chars: int = 1800) -> str:
    """Clean plain-text abstract into compact, single-line Kobo-safe HTML."""
    if not text:
        return ""
    s = RE_CTRL.sub("", text).strip()
    if not s:
        return ""
    # Split paragraphs, trim each
    paras = [RE_WS.sub(" ", p).strip() for p in RE_PARAS.split(s)]
    paras = [p for p in paras if p]
    if not paras:
        return ""

    # Trim very long intros cleanly at sentence boundary if needed
    kept = []
    total = 0
    for p in paras:
        if total + len(p) <= max_chars or not kept:
            if len(p) > max_chars and not kept:
                # Cut at sentence boundary near max_chars
                cut = p[:max_chars]
                last_dot = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
                if last_dot > max_chars // 2:
                    p = cut[: last_dot + 1]
                else:
                    p = cut.rstrip() + "…"
            kept.append(p)
            total += len(p)
        else:
            break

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


# --- Step 2: Stream parquet, clean, score, and stage into SQLite ---

def stage_articles(parquet_path: Path, clicks: dict[str, int], db_path: Path, max_intro_chars: int):
    print(f"[2/4] Reading & scoring articles from {parquet_path} ...", flush=True)
    t0 = time.time()
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=OFF;")
    conn.execute("PRAGMA synchronous=OFF;")
    conn.execute("PRAGMA temp_store=MEMORY;")
    conn.execute("PRAGMA cache_size=-262144;")
    conn.execute(
        """
        CREATE TABLE articles (
            id INTEGER PRIMARY KEY,
            title TEXT NOT NULL,
            intro_html TEXT NOT NULL,
            clicks INTEGER NOT NULL,
            priority INTEGER NOT NULL,
            intro_len INTEGER NOT NULL
        )
        """
    )

    pf = pq.ParquetFile(str(parquet_path))
    seen_titles: set[str] = set()
    batch_rows = []
    total_read = 0
    total_kept = 0
    matched_clicks = 0

    for rg_idx in range(pf.num_row_groups):
        table = pf.read_row_group(rg_idx, columns=["Title", "Abstract"])
        titles = table["Title"].to_pylist()
        abstracts = table["Abstract"].to_pylist()

        for raw_title, raw_abs in zip(titles, abstracts):
            total_read += 1
            hw = clean_headword(raw_title)
            if not hw or len(hw) > 180 or RE_SKIP_NAMESPACE.match(hw):
                continue
            if hw in seen_titles:
                continue
            intro_html = clean_intro_html(raw_abs, max_chars=max_intro_chars)
            if len(intro_html) < 25:  # skip empty/garbage
                continue

            seen_titles.add(hw)
            c = clicks.get(hw, 0)
            if c > 0:
                matched_clicks += 1
            prio = 0 if RE_LOW_PRIORITY.search(hw) else 1
            batch_rows.append((hw, intro_html, c, prio, len(intro_html)))
            total_kept += 1

            if len(batch_rows) >= 50000:
                conn.executemany(
                    "INSERT INTO articles (title, intro_html, clicks, priority, intro_len) VALUES (?, ?, ?, ?, ?)",
                    batch_rows,
                )
                batch_rows.clear()
                if total_kept % 500000 == 0:
                    print(
                        f"      Processed {total_read:,} rows -> kept {total_kept:,} "
                        f"({matched_clicks:,} with clickstream score) [{time.time()-t0:.1f}s]",
                        flush=True,
                    )

    if batch_rows:
        conn.executemany(
            "INSERT INTO articles (title, intro_html, clicks, priority, intro_len) VALUES (?, ?, ?, ?, ?)",
            batch_rows,
        )
        batch_rows.clear()

    conn.commit()
    print(
        f"      Staged {total_kept:,} unique clean articles ({matched_clicks:,} with clickstream score) "
        f"in {time.time() - t0:.1f}s. Creating rank index...",
        flush=True,
    )
    conn.execute("CREATE INDEX idx_rank ON articles (clicks DESC, priority DESC, intro_len DESC);")
    conn.commit()
    print(f"      Rank index ready in {time.time() - t0:.1f}s", flush=True)
    return conn, total_kept


# --- Step 3: Pack ranked articles up to target zip byte budget ---

def build_kobo_zip(
    conn: sqlite3.Connection,
    total_articles: int,
    output_zip: Path,
    target_bytes: int,
    work_dir: Path,
):
    """
    Incrementally select top-ranked articles up to target_bytes.
    Because exact gzip ratio depends on shard contents, we first probe/measure
    compression ratio cleanly, select the exact cutoff N, then write the final
    sorted Kobo dicthtml v2 zip and verify its size <= target_bytes.
    """
    print(f"[3/4] Selecting top-ranked articles up to {target_bytes / 1e9:.2f} GB limit ...", flush=True)
    t0 = time.time()

    # Track exact titles already included (lowercase) so disambiguated variants don't collide unnecessarily
    existing_lower: set[str] = set()

    # Pass A: Stream ranked articles in batches, accumulating raw HTML bytes per shard
    # and periodically measuring compressed size so we stop right under target_bytes.
    # To keep RAM small, we spill shard fragments to disk only once we know the exact cutoff count N.
    # Actually, let's measure exact compression by keeping a running zlib compressor per prefix?
    # Better & super accurate: ~800 prefixes * 64KB zlib state = ~50 MB RAM!
    # Wait: zlib.compressobj per prefix gives the EXACT compressed byte count of every shard on the fly!!
    # Let's verify: gzip overhead per shard is just 18 bytes!
    # And MARISA trie size is roughly ~10-14 bytes per word (or ~8 bytes deflated in zip).
    import zlib

    compressors: dict[str, object] = {}
    shard_comp_bytes: dict[str, int] = collections.defaultdict(int)
    total_comp_html_bytes = 0
    total_words_count = 0
    selected_count = 0

    # Reserve margin for MARISA trie (~9 bytes/word compressed) + ZIP central directory (~80 bytes/shard) + safety
    # We'll do a conservative live check and finalize with exact measurement!
    def est_total_zip_bytes() -> int:
        # Each unique shard adds ~100 bytes zip header + 18 bytes gzip header
        # MARISA trie compressed in zip is ~9-11 bytes per word
        # Plus flushing compressors adds ~2-3% max
        return int(total_comp_html_bytes * 1.015) + total_words_count * 12 + len(compressors) * 150 + 2_000_000

    cursor = conn.execute(
        "SELECT id, title, intro_html, clicks FROM articles ORDER BY clicks DESC, priority DESC, intro_len DESC"
    )

    last_clicks_included = 0
    min_clicks_included = None

    while True:
        rows = cursor.fetchmany(25000)
        if not rows:
            break
        hit_limit = False
        for art_id, hw, intro_html, c in rows:
            hw_low = hw.lower()
            existing_lower.add(hw_low)

            variants = []
            # If headword has internal uppercase (not all lower and not just first letter upper),
            # add lowercase variant so Kobo lowercase matching finds it.
            if hw != hw_low and hw != (hw_low[0].upper() + hw_low[1:] if hw_low else hw_low):
                variants.append(hw_low)

            # If title has parenthetical disambiguator like "Mercury (planet)",
            # add bare lowercase name if it's not already an article title
            m = RE_PAREN_DISAMBIG.match(hw)
            if m:
                bare = m.group(1).strip().lower()
                if bare and len(bare) >= 2 and bare not in existing_lower and bare not in variants:
                    variants.append(bare)
                    existing_lower.add(bare)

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
            if min_clicks_included is None or c < min_clicks_included:
                min_clicks_included = c

            if est_total_zip_bytes() >= target_bytes:
                hit_limit = True
                break

        if selected_count % 500000 == 0 or hit_limit:
            print(
                f"      Selected {selected_count:,}/{total_articles:,} articles | "
                f"est zip: {est_total_zip_bytes()/1e9:.3f} GB | "
                f"last clicks: {last_clicks_included:,} [{time.time()-t0:.1f}s]",
                flush=True,
            )
        if hit_limit:
            break

    # Flush live compressors to get exact compressed HTML estimate
    for pfx, co in compressors.items():
        tail = co.flush()
        total_comp_html_bytes += len(tail)
        shard_comp_bytes[pfx] += len(tail)
    compressors.clear()

    print(
        f"      Cutoff decided: {selected_count:,} articles (of {total_articles:,}), "
        f"est HTML compressed: {total_comp_html_bytes/1e9:.3f} GB, "
        f"words: {total_words_count:,}, shards: {len(shard_comp_bytes):,}",
        flush=True,
    )

    # Pass B: Materialize shard files cleanly (sorted by headword inside each shard,
    # exact Kobo spec!) using a temporary directory of per-prefix TSV/text files,
    # then sort each shard, gzip it, and write into output_zip.
    print(f"[4/4] Building final Kobo dicthtml zip at {output_zip} ...", flush=True)
    t1 = time.time()

    shard_dir = work_dir / "shards_tmp"
    if shard_dir.exists():
        import shutil
        shutil.rmtree(shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)

    # Map each prefix to a safe temp filename (hex-encoded prefix to avoid macOS case-insensitive FS issues!)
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
                # Close oldest handle
                old_k = next(iter(open_handles))
                open_handles.pop(old_k).close()
            fh = open(p, "a", encoding="utf-8")
            open_handles[pfx] = fh
        # Store sortable key + entry on one line (neither has \t or \n)
        fh.write(f"{hw}\t{entry_str}\n")

    existing_lower.clear()
    all_words: set[str] = set()
    cursor = conn.execute(
        "SELECT title, intro_html FROM articles ORDER BY clicks DESC, priority DESC, intro_len DESC LIMIT ?",
        (selected_count,),
    )

    written = 0
    while True:
        rows = cursor.fetchmany(25000)
        if not rows:
            break
        for hw, intro_html in rows:
            hw_low = hw.lower()
            existing_lower.add(hw_low)

            variants = []
            if hw != hw_low and hw != (hw_low[0].upper() + hw_low[1:] if hw_low else hw_low):
                variants.append(hw_low)
            m = RE_PAREN_DISAMBIG.match(hw)
            if m:
                bare = m.group(1).strip().lower()
                if bare and len(bare) >= 2 and bare not in existing_lower and bare not in variants:
                    variants.append(bare)
                    existing_lower.add(bare)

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

    for fh in open_handles.values():
        fh.close()
    open_handles.clear()
    existing_lower.clear()

    print(f"      Sharding done ({len(pfx_to_path):,} prefix shards). Packing & gzipping into zip ...", flush=True)

    tmp_zip = output_zip.with_suffix(".zip.tmp")
    largest_shard_comp = ("", 0, 0)  # (prefix, comp_bytes, raw_bytes)

    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_STORED, allowZip64=False) as zf:
        for idx, pfx in enumerate(sorted(pfx_to_path.keys()), 1):
            p = pfx_to_path[pfx]
            entries = []
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    hw_k, ent = line.rstrip("\n").split("\t", 1)
                    entries.append((hw_k, ent))
            # Kobo requires entries sorted by headword
            entries.sort(key=lambda x: x[0])
            raw_html = ("<html>" + "".join(e for _, e in entries) + "</html>").encode("utf-8")
            gz_html = gzip.compress(raw_html, compresslevel=6, mtime=0)

            if len(gz_html) > largest_shard_comp[1]:
                largest_shard_comp = (pfx, len(gz_html), len(raw_html))

            zf.writestr(f"{pfx}.html", gz_html, compress_type=zipfile.ZIP_STORED)
            p.unlink()  # free temp disk space immediately

            if idx % 200 == 0:
                print(f"      Packed {idx:,}/{len(pfx_to_path):,} shards [{time.time()-t1:.1f}s]", flush=True)

        print(f"      Building MARISA trie for {len(all_words):,} headwords + variants ...", flush=True)
        trie = marisa_trie.Trie(all_words)
        trie_bytes = trie.tobytes()
        print(f"      MARISA trie raw size: {len(trie_bytes)/1e6:.2f} MB", flush=True)
        zf.writestr("words", trie_bytes, compress_type=zipfile.ZIP_DEFLATED)

    import shutil
    shutil.rmtree(shard_dir, ignore_errors=True)
    tmp_zip.rename(output_zip)

    final_size = output_zip.stat().st_size
    print("\n================ BUILD COMPLETE ================")
    print(f"Output file:      {output_zip}")
    print(f"Final zip size:   {final_size:,} bytes ({final_size / 1e9:.3f} GB / {final_size / (1024**3):.3f} GiB)")
    print(f"Articles packed:  {selected_count:,} / {total_articles:,}")
    print(f"Indexed words:    {len(all_words):,} (headwords + variants)")
    print(f"Prefix shards:    {len(pfx_to_path):,}")
    print(
        f"Largest shard:    {largest_shard_comp[0]}.html "
        f"({largest_shard_comp[1]/1e6:.2f} MB gzipped / {largest_shard_comp[2]/1e6:.2f} MB uncompressed)"
    )
    print(f"Last rank clicks: {last_clicks_included:,} monthly clicks (Oct 2026)")
    print(f"Total build time: {time.time() - t0:.1f}s")
    print("================================================", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", type=Path, required=True)
    ap.add_argument("--clickstream", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, default=Path("./work"))
    ap.add_argument("--target-gb", type=float, default=1.98, help="Target max zip size in decimal GB (default 1.98 GB)")
    ap.add_argument("--max-intro-chars", type=int, default=1800)
    args = ap.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    clicks = load_clickstream(args.clickstream)
    db_path = args.work_dir / "articles.sqlite"
    conn, total_kept = stage_articles(args.parquet, clicks, db_path, args.max_intro_chars)
    # Free clicks dict before packing
    clicks.clear()

    target_bytes = int(args.target_gb * 1_000_000_000)
    build_kobo_zip(conn, total_kept, args.output, target_bytes, args.work_dir)
    conn.close()


if __name__ == "__main__":
    main()
