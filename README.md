# kobo-wikipedia-dict

Build an **offline English Wikipedia dictionary for Kobo e-readers**. Long-press any word or
name while reading and get the lead paragraphs of its Wikipedia article in the dictionary popup,
with no Wi-Fi needed.

The output is a native Kobo `dicthtml` (v2) dictionary zip. Articles are ranked by real reader
traffic ([Wikimedia clickstream](https://dumps.wikimedia.org/other/clickstream/)), and the most
popular ones are packed in until the zip reaches a size budget (default ~1.96 GB, just under the
2 GB that a non-ZIP64 zip can hold).

## Features

- **Popularity-ranked**: articles are sorted by monthly clickstream views, then by article
  length, so the budget goes to the topics people actually look up.
- **Clean lead text**: section headings, hatnotes ("For other uses…", "X redirects here…") and
  broken mid-sentence splits are stripped, so the popup opens on the definition itself.
- **Redirect aliases**: Wikipedia redirects become Kobo `<variant>` entries, so `einstein` finds
  *Albert Einstein*. Bare disambiguated names work too (`mercury` finds *Mercury (planet)*) when
  no real article already owns that name.
- **Exact Kobo format**: a Python port of the Kobo v2 word-prefix sharding algorithm from
  [pgaskin/dictutil](https://github.com/pgaskin/dictutil) (checked against dictutil v0.3.2),
  gzipped prefix shards and a MARISA trie word index.
- **RAM-safe shards**: each prefix shard has an article cap, so lookups stay fast on devices
  with little memory.
- **Resumable**: downloads are tracked per shard in SQLite, so an interrupted build picks up
  where it stopped.

## Requirements

- Python 3.10+
- ~4 GB free disk for the staging database, plus ~2 GB for the output
- `curl`
- Optional: [dictutil](https://github.com/pgaskin/dictutil/releases) for installing and
  checking the dictionary

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Building

### 1. Download the clickstream data

Any month works. The scripts were developed with October 2026:

```sh
mkdir -p data
curl -L -o data/clickstream-enwiki-2026-10.tsv.gz \
  https://dumps.wikimedia.org/other/clickstream/2026-10/clickstream-enwiki-2026-10.tsv.gz
```

### 2. Download and stage the articles

This streams the ~286 parquet shards of the cleaned June 2026 English Wikipedia dump
([`Ada0220/wikipedia-en-nopic-2026-06-clean`](https://huggingface.co/datasets/Ada0220/wikipedia-en-nopic-2026-06-clean))
from Hugging Face. It extracts each article's lead and aliases into
`work_2026/wiki2026.sqlite` and deletes each raw shard once it has been processed.

```sh
./build_kobo_wiki_2026.py --clickstream data/clickstream-enwiki-2026-10.tsv.gz --stage-only
```

Without `--stage-only` the script also writes a first-pass dictionary. The packer in step 4
gives better results.

### 3. (Optional) Repair hatnote-only articles

Some popular articles come through the dump with nothing but hatnotes. This step fetches their
clean intros from the Wikipedia API, a few requests at a time:

```sh
./repair_hatnotes.py --limit 10000
```

### 4. Pack the dictionary

```sh
./pack_kobo_wiki.py --output dicthtml-wp.zip --target-gb 1.96
```

## Installing on a Kobo

Using dictutil, with the Kobo connected over USB:

```sh
dictutil install dicthtml-wp.zip
```

Or copy it by hand to `.kobo/custom-dict/dicthtml-wp.zip` on the device (firmware 4.24+).
Then pick it in the dictionary list of the lookup popup.

## Scripts

| Script | Purpose |
| --- | --- |
| `build_kobo_wiki_2026.py` | Loads the clickstream, downloads and stages articles into SQLite, and can do a first-pass pack |
| `repair_hatnotes.py` | Replaces hatnote-only intros with clean extracts from the Wikipedia API |
| `pack_kobo_wiki.py` | The final packer: ranks articles, assigns aliases, strips hatnotes, writes the zip |
| `legacy/build_from_abstracts.py` | Older builder for a parquet with `Title` and `Abstract` columns |

## Licensing

The code in this repository is MIT-licensed (see [LICENSE](LICENSE)).

The dictionaries it **generates** contain Wikipedia text, which is licensed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). If you share a built
dictionary, credit Wikipedia's contributors and share it under the same license. This
repository does not distribute any built dictionaries.

Not affiliated with Kobo, Rakuten or the Wikimedia Foundation.
