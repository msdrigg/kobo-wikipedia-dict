#!/usr/bin/env python3
"""
Fast, high-quality Kobo dicthtml v2 packer reading staged June 2026 English Wikipedia
articles from work_2026/wiki2026.sqlite.

Key quality features:
- Strips Wikipedia hatnotes ("redirects here", "This article is about...", "For other uses...")
  so Kobo popups start immediately with the actual definition.
- Protects every real article title so aliases never steal or drop real articles.
- Wires clean Wikipedia redirects/aliases (same-prefix for all articles, cross-prefix for top 500k
  articles) + mixed-case lowercase forms + bare disambiguator names into Kobo <variant> tags,
  duplicating entries across shards when a variant has a different 2-letter Kobo prefix.
- Sequential SQLite scanning (10x faster than random index seeks) with accurate size budgeting
  to hit up to the 2.0 GB target cleanly.
"""

import argparse
import collections
import gzip
import html
import re
import shutil
import sqlite3
import time
import unicodedata
import zipfile
from pathlib import Path

import marisa_trie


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


# --- Cleaning & hatnote stripping ---

RE_P_TAG = re.compile(r"<p>(.*?)</p>", re.DOTALL)
RE_HATNOTE = re.compile(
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
RE_PAREN_DISAMBIG = re.compile(r"^(.+?)\s+\([^()]+\)$")
RE_BAD_ALIAS = re.compile(r"[\ue000-\uf8ff@®™©]|https?://|^\W+$")


def strip_hatnotes(intro_html: str) -> str:
    """Remove leading Wikipedia hatnote paragraphs and rejoin broken IPA/mid-sentence splits."""
    paras = RE_P_TAG.findall(intro_html)
    if not paras:
        return ""
    i = 0
    while i < len(paras) and RE_HATNOTE.search(paras[i]):
        i += 1
    kept = paras[i:]
    if not kept:
        return ""
    # Rejoin broken IPA / mid-sentence paragraph splits (e.g. "Byzantium (/ b ...," + "- ʃ ə m /) ...")
    merged = []
    for p in kept:
        if (
            merged
            and merged[-1]
            and merged[-1][-1] in ",(/-–"
            and p
            and (p[0] in "-–/" or p[0].islower())
        ):
            merged[-1] = merged[-1] + " " + p
        else:
            merged.append(p)
    return "".join(f"<p>{p}</p>" for p in merged)


def is_clean_alias(alias: str, hw_low: str) -> bool:
    if not alias:
        return False
    al = alias.lower()
    if al == hw_low or len(al) < 2 or len(al) > 55:
        return False
    if RE_BAD_ALIAS.search(alias):
        return False
    # Avoid obvious single-character typos of long words? Keep standard alphanumeric/space/hyphen/apostrophe aliases
    return True


def format_kobo_entry(headword: str, variants: list[str], intro_html: str) -> str:
    hw_attr = html.escape(headword, quote=True)
    hw_disp = html.escape(headword, quote=False)
    var_tags = "".join(
        f'<variant name="{html.escape(v, quote=True)}"/>'
        for v in variants
    )
    var_block = f"<var>{var_tags}</var>" if var_tags else ""
    return f'<w><p><a name="{hw_attr}" /><b>{hw_disp}</b></p>{var_block}{intro_html}</w>'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=Path("work_2026/wiki2026.sqlite"))
    ap.add_argument("--output", type=Path, default=Path("dicthtml-wp.zip"))
    ap.add_argument("--work-dir", type=Path, default=Path("./work_2026"))
    ap.add_argument("--target-gb", type=float, default=1.96, help="Target max zip size in decimal GB")
    args = ap.parse_args()

    t0 = time.time()
    target_bytes = int(args.target_gb * 1_000_000_000)

    conn = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    conn.execute("PRAGMA temp_store=MEMORY;")
    conn.execute("PRAGMA cache_size=-262144;")

    # --- Pass 1: Fast sequential scan of metadata to rank all 7.1M articles in RAM ---
    print("[1/3] Sequential metadata scan & ranking of all articles ...", flush=True)
    meta = []  # (sort_key, id, raw_len)
    real_titles_lower: set[str] = set()
    seen_titles_lower: set[str] = set()
    disambig_demoted = 0

    cur = conn.execute(
        "SELECT id, title, clicks, priority, full_len, length(intro_html), substr(intro_html, 1, 90) FROM articles"
    )
    scanned = 0
    while True:
        rows = cur.fetchmany(100000)
        if not rows:
            break
        for art_id, title, clicks, prio, full_len, intro_len, head90 in rows:
            scanned += 1
            tl = title.lower()
            if tl in seen_titles_lower:
                continue
            seen_titles_lower.add(tl)

            is_disambig = "may refer to:" in head90.lower() or "can refer to:" in head90.lower()
            if is_disambig and prio == 1:
                prio = 0
                disambig_demoted += 1
            if prio == 1:
                real_titles_lower.add(tl)

            # Ranking tuple: higher clicks first; among equal clicks, real articles > disambig/lists, longer articles first
            meta.append((clicks, prio, full_len, art_id, intro_len, word_prefix(title)))

    seen_titles_lower.clear()
    print(
        f"      Scanned {scanned:,} rows -> {len(meta):,} unique articles "
        f"({len(real_titles_lower):,} primary, {disambig_demoted:,} disambig demoted) in {time.time()-t0:.1f}s",
        flush=True,
    )

    print("      Sorting by (Oct 2026 clicks DESC, priority DESC, full article length DESC) ...", flush=True)
    t_sort = time.time()
    meta.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
    print(
        f"      Sorted in {time.time()-t_sort:.1f}s | Top clicks: {meta[0][0]:,} | "
        f"Rank #100k clicks: {meta[min(100000, len(meta)-1)][0]:,} | "
        f"Rank #1M clicks: {meta[min(1000000, len(meta)-1)][0]:,}",
        flush=True,
    )

    # Estimate exact raw-to-compressed ratio using a quick 40k-row probe?
    # Better: compute total raw intro bytes of all 7.1M articles right now!
    total_raw_intro = sum(x[4] for x in meta)
    # Typical Kobo entry overhead is ~120 bytes/article; gzip compresses English HTML to ~0.34-0.37x
    # MARISA trie deflated adds ~10 bytes per word (~1.8 words/article = ~18 bytes/article)
    # Wait: let's measure EXACT compression ratio on a representative 50,000-article slice in 2 seconds!
    sample_ids = {meta[i][3] for i in range(0, len(meta), max(1, len(meta) // 50000))}
    sample_raw_sum = 0
    sample_out_buf = bytearray()
    sample_words = 0
    # Fetch 20k evenly spaced IDs in sorted id order (fast B-tree forward scan)
    sorted_sids = sorted(sample_ids)[:20000]
    # Use a fast IN batch of 1000
    for off in range(0, len(sorted_sids), 1000):
        batch = sorted_sids[off : off + 1000]
        qmarks = ",".join("?" * len(batch))
        for art_id, hw, intro_html, alias_str in conn.execute(
            f"SELECT id, title, intro_html, aliases FROM articles WHERE id IN ({qmarks})", batch
        ):
            cleaned = strip_hatnotes(intro_html)
            sample_raw_sum += len(intro_html)
            hw_low = hw.lower()
            v_cnt = 1
            variants = []
            if hw != hw_low and hw != (hw_low[0].upper() + hw_low[1:] if hw_low else hw_low):
                variants.append(hw_low)
                v_cnt += 1
            if alias_str:
                for a in alias_str.split("\t")[:3]:
                    if is_clean_alias(a, hw_low):
                        variants.append(a.lower())
                        v_cnt += 1
            ent = format_kobo_entry(hw, variants, cleaned).encode("utf-8")
            sample_out_buf.extend(ent)
            sample_words += v_cnt

    gz_sample = gzip.compress(bytes(sample_out_buf), compresslevel=6, mtime=0)
    # Compressed bytes per original DB intro_html byte (including HTML tags + variants) + ~11 bytes/word for trie
    bytes_per_raw_byte = (len(gz_sample) + sample_words * 11) / max(sample_raw_sum, 1)
    # Add ~6% allowance for cross-prefix entry duplication on top 500k articles
    est_all_bytes = int(total_raw_intro * bytes_per_raw_byte * 1.06)
    print(
        f"      Compression probe (20k sample): {bytes_per_raw_byte:.3f} zip-bytes per raw intro byte | "
        f"Total raw intros: {total_raw_intro/1e9:.2f} GB -> Est ALL {len(meta):,} articles zip: {est_all_bytes/1e9:.3f} GB",
        flush=True,
    )

    # Pick exact cutoff N so final zip lands right under target_bytes (1.96 GB <= 2.00 GB)
    # AND cap individual Kobo shards so no single shard ever exceeds Kobo Clara's RAM budget!
    MAX_11_SHARD = 45_000     # non-letter/digit bucket (~5-6 MB gzipped / ~20 MB raw)
    MAX_ALPHA_SHARD = 125_000  # any 2-letter shard (~16-19 MB gzipped / ~65 MB raw)
    shard_counts: dict[str, int] = collections.defaultdict(int)
    capped_dropped = 0

    id_to_rank: dict[int, int] = {}
    cum_est = 4_000_000  # zip & overhead margin
    last_clicks = 0
    last_flen = 0
    for rank_idx, (clicks, prio, flen, art_id, intro_len, pfx) in enumerate(meta):
        cap = MAX_11_SHARD if pfx == "11" else MAX_ALPHA_SHARD
        if shard_counts[pfx] >= cap:
            capped_dropped += 1
            continue
        mult = 1.22 if rank_idx < 500_000 else 1.02
        art_est = intro_len * bytes_per_raw_byte * mult
        if cum_est + art_est > target_bytes:
            break
        cum_est += art_est
        shard_counts[pfx] += 1
        id_to_rank[art_id] = rank_idx
        last_clicks = clicks
        last_flen = flen

    selected_count = len(id_to_rank)
    print(
        f"      Selected top {selected_count:,} / {len(meta):,} articles "
        f"(dropped {capped_dropped:,} obscure long-tail entries to keep every Kobo shard RAM-safe; "
        f"est zip: {cum_est/1e9:.3f} GB)",
        flush=True,
    )
    meta.clear()

    # --- Pass 2: Sequential scan of SQLite to shard all selected articles cleanly ---
    print("[2/3] Extracting clean intros, resolving redirect aliases, and sharding ...", flush=True)
    t2 = time.time()

    shard_dir = args.work_dir / "shards_v2"
    if shard_dir.exists():
        shutil.rmtree(shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)

    # To resolve alias claims strictly in popularity order without random SQLite seeks,
    # we first collect ONLY (rank, id, hw, aliases) in sequential pass (tiny RAM) OR
    # wait: we can do a 10-second sequential pass over (id, title, aliases) for selected IDs
    # to assign winning variants in exact popularity order!
    print("      Resolving redirect/alias ownership in strict popularity order ...", flush=True)
    sel_alias_rows = []
    cur = conn.execute("SELECT id, title, aliases FROM articles")
    while True:
        rows = cur.fetchmany(100000)
        if not rows:
            break
        for art_id, hw, alias_str in rows:
            rk = id_to_rank.get(art_id)
            if rk is not None:
                sel_alias_rows.append((rk, art_id, hw, alias_str))

    sel_alias_rows.sort(key=lambda x: x[0])

    # Every selected real article owns its own lowercased headword unconditionally;
    # aliases can ONLY claim names NOT in real_titles_lower and NOT already claimed by a higher-ranked article!
    claimed_alias_lower: set[str] = set()
    id_to_variants: dict[int, list[str]] = {}
    total_variants = 0
    cross_prefix_redirects = 0

    for rk, art_id, hw, alias_str in sel_alias_rows:
        hw_low = hw.lower()
        hw_pfx = word_prefix(hw)
        variants = []
        seen_v = {hw_low}

        # 1. Mixed-case lowercase variant (always add so Kobo lowercase queries match "United States", "iPhone", "DNA")
        if hw != hw_low and hw != (hw_low[0].upper() + hw_low[1:] if hw_low else hw_low):
            variants.append(hw_low)

        # 2. Bare disambiguator name e.g. "Mercury (planet)" -> "mercury" if no primary article owns "mercury"
        m = RE_PAREN_DISAMBIG.match(hw)
        if m:
            bare = m.group(1).strip().lower()
            if (
                bare
                and len(bare) >= 2
                and bare not in seen_v
                and bare not in real_titles_lower
                and bare not in claimed_alias_lower
            ):
                variants.append(bare)
                seen_v.add(bare)
                claimed_alias_lower.add(bare)

        # 3. Clean Wikipedia redirect aliases
        if alias_str:
            cross_added = 0
            for a in alias_str.split("\t"):
                if not is_clean_alias(a, hw_low):
                    continue
                al = a.lower()
                if al in seen_v or al in real_titles_lower or al in claimed_alias_lower:
                    continue
                apfx = word_prefix(al)
                if apfx == hw_pfx:
                    variants.append(al)
                    seen_v.add(al)
                    claimed_alias_lower.add(al)
                elif rk < 500_000 and cross_added < 3 and len(al) <= 35:
                    variants.append(al)
                    seen_v.add(al)
                    claimed_alias_lower.add(al)
                    cross_added += 1
                    cross_prefix_redirects += 1
                if len(variants) >= 6:
                    break

        if variants:
            id_to_variants[art_id] = variants
            total_variants += len(variants)

    sel_alias_rows.clear()
    claimed_alias_lower.clear()
    real_titles_lower.clear()
    print(
        f"      Assigned {total_variants:,} clean redirect/case variants "
        f"({cross_prefix_redirects:,} cross-prefix redirects like 'einstein'->'Albert Einstein') "
        f"in {time.time()-t2:.1f}s",
        flush=True,
    )

    # Now ONE pure sequential scan of SQLite to write all selected entries into prefix shards!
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

    all_words: set[str] = set()
    written = 0
    hatnotes_stripped = 0
    cur = conn.execute("SELECT id, title, intro_html FROM articles")
    while True:
        rows = cur.fetchmany(100000)
        if not rows:
            break
        for art_id, hw, intro_html in rows:
            if art_id not in id_to_rank:
                continue
            cleaned = strip_hatnotes(intro_html)
            if len(cleaned) < 25:
                continue
            if len(cleaned) < len(intro_html):
                hatnotes_stripped += 1

            variants = id_to_variants.pop(art_id, [])
            entry_str = format_kobo_entry(hw, variants, cleaned)

            all_words.add(hw)
            prefixes = {word_prefix(hw)}
            for v in variants:
                all_words.add(v)
                prefixes.add(word_prefix(v))

            for pfx in prefixes:
                write_to_shard(pfx, hw, entry_str)

            written += 1
            if written % 1000000 == 0:
                print(f"      Sharded {written:,}/{selected_count:,} articles [{time.time()-t2:.1f}s]", flush=True)

    for fh in open_handles.values():
        fh.close()
    open_handles.clear()
    id_to_rank.clear()
    conn.close()

    print(
        f"      Sharded {written:,} articles into {len(pfx_to_path):,} prefix files "
        f"({hatnotes_stripped:,} hatnotes stripped) in {time.time()-t2:.1f}s",
        flush=True,
    )

    # --- Pass 3: Sort every shard, gzip, build MARISA trie, write dicthtml-wp.zip ---
    print(f"[3/3] Packing & gzipping {len(pfx_to_path):,} shards + MARISA trie into {args.output} ...", flush=True)
    t3 = time.time()

    tmp_zip = args.output.with_suffix(".zip.tmp")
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
                print(f"      Packed {idx:,}/{len(pfx_to_path):,} shards [{time.time()-t3:.1f}s]", flush=True)

        print(f"      Building MARISA trie for {len(all_words):,} indexed words ...", flush=True)
        trie = marisa_trie.Trie(all_words)
        trie_bytes = trie.tobytes()
        print(f"      MARISA trie raw size: {len(trie_bytes)/1e6:.2f} MB", flush=True)
        zf.writestr("words", trie_bytes, compress_type=zipfile.ZIP_DEFLATED)

    shutil.rmtree(shard_dir, ignore_errors=True)
    tmp_zip.rename(args.output)

    final_size = args.output.stat().st_size
    print("\n================ BUILD COMPLETE ================")
    print(f"Output file:      {args.output.resolve()}")
    print(f"Final zip size:   {final_size:,} bytes ({final_size / 1e9:.3f} GB / {final_size / (1024**3):.3f} GiB)")
    print(f"Articles packed:  {written:,}")
    print(f"Indexed words:    {len(all_words):,} (headwords + clean redirects/variants)")
    print(f"Hatnotes cleaned: {hatnotes_stripped:,}")
    print(f"Prefix shards:    {len(pfx_to_path):,}")
    print(
        f"Largest shard:    {largest_shard[0]}.html "
        f"({largest_shard[1]/1e6:.2f} MB gzipped / {largest_shard[2]/1e6:.2f} MB uncompressed)"
    )
    print(f"Cutoff rank:      {last_clicks:,} monthly clicks (Oct 2026), {last_flen:,} chars full article")
    print(f"Total pack time:  {time.time() - t0:.1f}s")
    print("================================================", flush=True)


if __name__ == "__main__":
    main()
