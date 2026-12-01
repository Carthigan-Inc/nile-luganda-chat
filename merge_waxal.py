#!/usr/bin/env python3
"""
Runs on a Google Colab CPU VM (0 bytes downloaded locally on user's PC).
Merges the labeled Luganda subsets of google/WaxalNLP (lug_asr + lug_tts,
Makerere University / Google Research, CC-BY-SA-4.0) with Carthigan's
Nile-Luganda-Chat v1.0 (6,101 rows) into Nile-Luganda-Chat v1.1 (~14,800 rows)
under CC-BY-SA-4.0 with full provenance & attribution.

- Preserves exact WAXAL train/validation/test splits (zero leakage).
- Reads ONLY text columns from WAXAL Parquet files (skips audio decoding and
  skips the 31.8 GB unlabeled split).
- Validates every row, builds Parquet + JSONL + review CSV, and uploads v1.1
  straight to carthigan-research/Nile-Luganda-Chat.
"""

from __future__ import annotations

import csv
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


SYSTEM_PROMPT = (
    "You are Ramesses, a private offline AI assistant from Carthigan running locally on this device. "
    "Understand and reply naturally in Luganda, Kampala Luglish (Luganda-English code-switching), "
    "and English. Respect East African Luganda clock conventions and Ugandan Shilling (UGX) amounts. "
    "Keep answers clear, accurate, respectful, and concise."
)


def norm_key(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def clean_luganda_text(text: str) -> str:
    t = re.sub(r"\s+", " ", (text or "").strip())
    return t


def strip_fillers(text: str) -> str:
    # Gently clean obvious speech disfluencies like standalone "aa " or "ee " while keeping authentic wording
    t = re.sub(r"\b(aa|ee|uh|um)\b,?\s*", "", text, flags=re.IGNORECASE)
    t = re.sub(r"\s+([,.;:!?])", r"\1", t)
    t = re.sub(r"\s+", " ", t).strip()
    if t and t[0].islower():
        t = t[0].upper() + t[1:]
    return t


def build_waxal_row(
    raw_text: str,
    split_name: str,
    source_tag: str,
    category: str,
    rng: random.Random,
    idx: int,
) -> dict[str, Any] | None:
    raw = clean_luganda_text(raw_text)
    if len(raw) < 12 or "<|" in raw:
        return None
    cleaned = strip_fillers(raw)
    if len(cleaned) < 12:
        cleaned = raw

    words = cleaned.split()
    # Mix 3 authentic native-Luganda fluency tasks so the assistant output is ALWAYS real human Ugandan Luganda
    mode = idx % 3

    if mode == 0 and len(words) >= 8:
        # Native Luganda sentence continuation (first ~40% as prompt, full natural human utterance as completion)
        cut = max(3, min(len(words) - 3, int(len(words) * 0.42)))
        prefix = " ".join(words[:cut]).rstrip(",;:")
        prompts = [
            f"Maliriza sentensi eno mu Luganda olutufu: \"{prefix}...\"",
            f"Yongera ku mboozi eno mu Luganda olw'obutonde: \"{prefix}...\"",
            f"Continue this Luganda sentence naturally: \"{prefix}...\"",
            f"Complete this spoken Luganda phrase cleanly: \"{prefix}...\"",
        ]
        user_p = prompts[idx % len(prompts)]
        asst_r = cleaned
    elif mode == 1:
        # Spoken transcript cleanup / punctuation normalization
        noisy = raw.lower().rstrip(".!?")
        prompts = [
            f"Tereeza ennyukuta n'obubonero ku mboozi eno ey'Oluganda: \"{noisy}\"",
            f"Wandiika bulungi sentensi eno mu Luganda olutufu: \"{noisy}\"",
            f"Clean and punctuate this spoken Luganda transcript: \"{noisy}\"",
            f"Normalize this Luganda speech transcription: \"{noisy}\"",
        ]
        user_p = prompts[idx % len(prompts)]
        asst_r = cleaned
    else:
        # Natural phrasing / reading & style formatting
        first_w = " ".join(words[: min(4, len(words))]).rstrip(",.;:!?")
        prompts = [
            f"Mpa ekyokulabirako kya sentensi ennamba mu Luganda etandika oba ekwatagana n'ebigambo '{first_w}' (ID {idx}).",
            f"Wandiika emboozi ennyimpi ey'Oluganda olwa bulijjo ekozesa ebigambo '{first_w}' (Ref {idx}).",
            f"Write a natural Ugandan Luganda sentence using '{first_w}' (#{idx}).",
            f"Give an authentic spoken Luganda example starting with '{first_w}' (#{idx}).",
        ]
        user_p = prompts[idx % len(prompts)]
        asst_r = cleaned

    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_p},
        {"role": "assistant", "content": asst_r},
    ]
    return {
        "split": split_name,
        "register": "luganda",
        "category": category,
        "turn_type": "single_turn",
        "source": source_tag,
        "user_prompt": user_p,
        "messages": msgs,
        "needs_native_review": False,  # Human-authored / spoken Makerere University Luganda
    }


def validate_row(row: dict[str, Any]) -> None:
    assert row["split"] in ("train", "validation", "test")
    assert row["register"] in ("luganda", "luglish")
    assert row["turn_type"] in ("single_turn", "multi_turn")
    assert row["source"].strip()
    msgs = row["messages"]
    assert len(msgs) >= 3
    assert msgs[0]["role"] == "system" and msgs[0]["content"].strip()
    for i in range(1, len(msgs)):
        expected = "user" if i % 2 == 1 else "assistant"
        assert msgs[i]["role"] == expected
        assert msgs[i]["content"].strip()
        assert "<|" not in msgs[i]["content"]
    assert msgs[-1]["role"] == "assistant"


def main() -> None:
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        print("ERROR: HF_TOKEN missing.", file=sys.stderr)
        raise SystemExit(1)

    log("Installing/upgrading huggingface_hub, hf_xet, pyarrow...")
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "--upgrade", "huggingface_hub", "hf_xet", "pyarrow"]
    )

    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi(token=token)
    log(f"Authenticated as: {api.whoami().get('name')}")

    work = Path("/content/nile_chat_v11")
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)

    # 1. Download existing Carthigan Nile-Luganda-Chat v1.0 JSONL splits
    base_dir = work / "base_v10"
    log("1/5 Downloading Carthigan Nile-Luganda-Chat v1.0...")
    snapshot_download(
        repo_id="carthigan-research/Nile-Luganda-Chat",
        repo_type="dataset",
        allow_patterns=["jsonl/*.jsonl", "build_dataset.py"],
        local_dir=str(base_dir),
        token=token,
    )

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "validation": [], "test": []}
    seen_prompts: set[str] = set()
    seen_targets: set[str] = set()

    for sp in ("train", "validation", "test"):
        p = base_dir / "jsonl" / f"{sp}.jsonl"
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            r["source"] = "carthigan-research"
            k = norm_key(r["user_prompt"])
            if k in seen_prompts:
                continue
            seen_prompts.add(k)
            splits[sp].append(r)

    log(f"Loaded Carthigan v1.0 rows: train={len(splits['train'])}, val={len(splits['validation'])}, test={len(splits['test'])}")

    # 2. Download labeled Luganda WAXAL Parquet files ONLY (skipping 31.8 GB unlabeled!)
    waxal_dir = work / "waxal_lug"
    log("2/5 Downloading google/WaxalNLP labeled Luganda subsets (lug_asr + lug_tts, ~3.8 GB on Colab)...")
    snapshot_download(
        repo_id="google/WaxalNLP",
        repo_type="dataset",
        allow_patterns=[
            "data/ASR/lug/lug-train-*",
            "data/ASR/lug/lug-validation-*",
            "data/ASR/lug/lug-test-*",
            "data/TTS/lug/lug-train-*",
            "data/TTS/lug/lug-validation-*",
            "data/TTS/lug/lug-test-*",
        ],
        local_dir=str(waxal_dir),
        token=token,
    )

    rng = random.Random(20261202)
    waxal_added = Counter()
    row_counter = 1

    # Helper to read ONLY the text column from Parquet files (fast, ignores audio blobs!)
    def ingest_waxal_group(glob_base: Path, text_col: str, source_tag: str, category: str) -> None:
        nonlocal row_counter
        for sp in ("train", "validation", "test"):
            files = sorted(glob_base.glob(f"lug-{sp}-*.parquet"))
            for fp in files:
                tbl = pq.read_table(fp, columns=[text_col])
                for val in tbl[text_col].to_pylist():
                    if not isinstance(val, str):
                        continue
                    tkey = norm_key(val)
                    if not tkey or tkey in seen_targets:
                        continue
                    rec = build_waxal_row(val, sp, source_tag, category, rng, row_counter)
                    row_counter += 1
                    if rec is None:
                        continue
                    pkey = norm_key(rec["user_prompt"])
                    if pkey in seen_prompts:
                        continue
                    seen_targets.add(tkey)
                    seen_prompts.add(pkey)
                    splits[sp].append(rec)
                    waxal_added[(source_tag, sp)] += 1

    log("3/5 Extracting and formatting WAXAL Luganda ASR & TTS transcripts...")
    ingest_waxal_group(waxal_dir / "data" / "ASR" / "lug", "transcription", "google/WaxalNLP (lug_asr)", "waxal_spoken_luganda")
    ingest_waxal_group(waxal_dir / "data" / "TTS" / "lug", "text", "google/WaxalNLP (lug_tts)", "waxal_native_luganda")

    # Immediately free the 3.8 GB WAXAL audio parquets on Colab VM
    shutil.rmtree(waxal_dir, ignore_errors=True)

    # Shuffle within each split, validate every row, enforce zero leakage across splits
    for sp in ("train", "validation", "test"):
        rng.shuffle(splits[sp])
        for r in splits[sp]:
            validate_row(r)

    tr_p = {norm_key(r["user_prompt"]) for r in splits["train"]}
    va_p = {norm_key(r["user_prompt"]) for r in splits["validation"]}
    te_p = {norm_key(r["user_prompt"]) for r in splits["test"]}
    assert not (tr_p & va_p), "Leakage train/val!"
    assert not (tr_p & te_p), "Leakage train/test!"
    assert not (va_p & te_p), "Leakage val/test!"

    # Assign stable sequential IDs
    seq = 1
    for sp in ("train", "validation", "test"):
        for r in splits[sp]:
            r["id"] = f"nlc-{seq:05d}"
            r["split"] = sp
            seq += 1

    total = sum(len(v) for v in splits.values())
    by_reg = Counter(r["register"] for s in splits.values() for r in s)
    by_cat = Counter(r["category"] for s in splits.values() for r in s)
    by_src = Counter(r["source"] for s in splits.values() for r in s)
    by_tt = Counter(r["turn_type"] for s in splits.values() for r in s)

    log(f"Validated v1.1 total={total} (train={len(splits['train'])}, val={len(splits['validation'])}, test={len(splits['test'])})")
    log(f"By register: {dict(by_reg)}")
    log(f"By source:   {dict(by_src)}")
    log(f"By category: {dict(by_cat)}")

    # 4. Write final Parquet, JSONL, review CSV, and updated CC-BY-SA-4.0 README.md
    out_dir = work / "out"
    (out_dir / "data").mkdir(parents=True, exist_ok=True)
    (out_dir / "jsonl").mkdir(parents=True, exist_ok=True)
    (out_dir / "review").mkdir(parents=True, exist_ok=True)
    shutil.copy2(base_dir / "build_dataset.py", out_dir / "build_dataset.py")

    msg_struct = pa.struct([("role", pa.string()), ("content", pa.string())])
    schema = pa.schema([
        ("id", pa.string()),
        ("split", pa.string()),
        ("register", pa.string()),
        ("category", pa.string()),
        ("turn_type", pa.string()),
        ("source", pa.string()),
        ("user_prompt", pa.string()),
        ("messages", pa.list_(msg_struct)),
        ("needs_native_review", pa.bool_()),
    ])

    for sp, rows in splits.items():
        cols = {f.name: [r[f.name] for r in rows] for f in schema}
        pq.write_table(pa.table(cols, schema=schema), out_dir / "data" / f"{sp}.parquet", compression="snappy")
        with (out_dir / "jsonl" / f"{sp}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps({f.name: r[f.name] for f in schema}, ensure_ascii=False) + "\n")

    # Export Carthigan validation+test rows still needing native review
    rev_rows = [r for sp in ("validation", "test") for r in splits[sp] if r["needs_native_review"]]
    with (out_dir / "review" / "native_review_sheet.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "split", "register", "category", "source", "user_prompt", "assistant_reply", "corrected_luganda", "reviewer_notes", "approved"])
        for r in rev_rows:
            first_a = next(m["content"] for m in r["messages"] if m["role"] == "assistant")
            w.writerow([r["id"], r["split"], r["register"], r["category"], r["source"], r["user_prompt"], first_a, "", "", ""])

    lg_n = by_reg["luganda"]
    ll_n = by_reg["luglish"]
    lg_pct = lg_n / total * 100
    ll_pct = ll_n / total * 100
    c_carth = by_src["carthigan-research"]
    c_asr = by_src["google/WaxalNLP (lug_asr)"]
    c_tts = by_src["google/WaxalNLP (lug_tts)"]

    cat_rows_md = "\n".join(
        f"| `{k}` | {v:,} |" for k, v in sorted(by_cat.items(), key=lambda kv: -kv[1])
    )

    readme = f"""---
language:
- lg
- en
license: cc-by-sa-4.0
task_categories:
- text-generation
tags:
- luganda
- luglish
- code-switching
- chat
- instruction-tuning
- uganda
- east-africa
- bantu
- proverbs
- translation
- math
- waxal
- on-device
- carthigan
- ramesses
size_categories:
- 10K<n<100K
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train.parquet
  - split: validation
    path: data/validation.parquet
  - split: test
    path: data/test.parquet
---

# Nile-Luganda-Chat

**Nile-Luganda-Chat (`v1.1`)** is an open conversational, cultural, reasoning, and native-fluency dataset for **Luganda (`lg`)** and everyday **Kampala Luglish** (Luganda–English code-switching), curated by **Carthigan Research** ([carthigan.com/research](https://carthigan.com/research)) as the conversational companion to [`carthigan-research/Nile-Luganda-Tools`](https://huggingface.co/datasets/carthigan-research/Nile-Luganda-Tools).

Version **`v1.1`** combines Carthigan's original Kampala dialogue, proverbs (*engero*), UGX math, East African clock, SMS summarization, and coding dataset with authentic human-spoken and studio Luganda transcripts derived from the Makerere University / Google Research **WAXAL** corpus ([`google/WaxalNLP`](https://huggingface.co/datasets/google/WaxalNLP), `lug_asr` & `lug_tts`).

- **Generator & Repository:** [github.com/Carthigan-Inc/nile-luganda-chat](https://github.com/Carthigan-Inc/nile-luganda-chat)
- **Companion Tool-Calling Dataset:** [carthigan-research/Nile-Luganda-Tools](https://huggingface.co/datasets/carthigan-research/Nile-Luganda-Tools) (`6,068` mobile tool-calling rows)
- **Organization:** [Carthigan Research](https://huggingface.co/carthigan-research) · [Carthigan Inc. on GitHub](https://github.com/Carthigan-Inc)

## Dataset Summary (`v1.1`)

| Statistic | Value |
|---|---|
| **Total examples** | **{total:,}** (deduplicated, zero prompt leakage across splits) |
| **Splits** | `train`: {len(splits['train']):,} · `validation`: {len(splits['validation']):,} · `test`: {len(splits['test']):,} |
| **Language registers** | `luganda`: {lg_n:,} ({lg_pct:.1f}%) · `luglish`: {ll_n:,} ({ll_pct:.1f}%) |
| **Sources** | `carthigan-research`: {c_carth:,} · `google/WaxalNLP (lug_asr)`: {c_asr:,} · `google/WaxalNLP (lug_tts)`: {c_tts:,} |
| **Turn types** | `single_turn`: {by_tt['single_turn']:,} · `multi_turn`: {by_tt['multi_turn']:,} |
| **Format** | Parquet (`data/*.parquet`), JSONL (`jsonl/*.jsonl`), and QA sheet (`review/native_review_sheet.csv`) |
| **License** | **CC-BY-SA-4.0** (ShareAlike required by the WAXAL Makerere University Luganda subsets) |

---

## Category Breakdown

| Category | Examples |
|---|---:|
{cat_rows_md}

---

## Schema

Each record contains:

* `id` (`string`): Stable unique identifier (`nlc-00001` … `nlc-{total:05d}`).
* `split` (`string`): `train`, `validation`, or `test` (WAXAL's native train/val/test split boundaries are strictly preserved).
* `register` (`string`): `luganda` or `luglish`.
* `category` (`string`): Functional category (`waxal_spoken_luganda`, `waxal_native_luganda`, `kampala_dialogue`, `ugx_business_math`, `translation_bilingual`, `story_drama_writing`, `ea_clock_time`, `sms_note_summarization`, `proverbs_culture`, `tech_coding_help`).
* `turn_type` (`string`): `single_turn` or `multi_turn`.
* `source` (`string`): Provenance tag (`carthigan-research`, `google/WaxalNLP (lug_asr)`, or `google/WaxalNLP (lug_tts)`) for easy subset filtering.
* `user_prompt` (`string`): Opening user utterance.
* `messages` (`list<struct<role, content>>`): Ready-to-train ChatML conversation messages (`system`, `user`, `assistant`, ...).
* `needs_native_review` (`bool`): `false` for human-recorded Makerere/WAXAL rows; `true` for Carthigan synthetic rows pending community audit via `review/native_review_sheet.csv`.

---

## Usage

```python
from datasets import load_dataset

ds = load_dataset("carthigan-research/Nile-Luganda-Chat")
print(ds)

# Filter only WAXAL human-sourced Luganda rows, or only Carthigan rows:
waxal_only = ds["train"].filter(lambda r: r["source"].startswith("google/WaxalNLP"))
carthigan_only = ds["train"].filter(lambda r: r["source"] == "carthigan-research")
```

---

## License & Attribution

This combined dataset (`v1.1`) is distributed under **Creative Commons Attribution-ShareAlike 4.0 International (`CC-BY-SA-4.0`)**:
- **Carthigan Research (`source = "carthigan-research"`):** Original Kampala dialogues, proverbs, UGX business math, East African clock reasoning, SMS summarization, coding help, and writing scenes (originally authored under Apache 2.0 by Carthigan Research).
- **WAXAL Luganda Subsets (`source = "google/WaxalNLP (lug_asr)"` & `"google/WaxalNLP (lug_tts)"`):** Derived from the **WAXAL** multilingual African speech corpus ([`google/WaxalNLP`](https://huggingface.co/datasets/google/WaxalNLP), arXiv:2602.02734), created by **Google Research** in partnership with **Makerere University** under **CC-BY-SA-4.0**.

---

## Version History

* **`v1.1` (Current):** Integrated **{c_asr + c_tts:,}** authentic human Luganda examples from `google/WaxalNLP` (`lug_asr` & `lug_tts`) preserving original split boundaries, scaling the dataset to **{total:,}** deduplicated examples with per-row `source` provenance under `CC-BY-SA-4.0`.
* **`v1.0`:** Initial 6,101-example Carthigan Research release across 8 Luganda & Kampala Luglish categories (Apache 2.0).

---

## Citation

```bibtex
@dataset{{carthigan_nile_luganda_chat_2026,
  title     = {{Nile-Luganda-Chat: A Luganda and Kampala Luglish Conversational, Cultural, and Native-Fluency Dataset}},
  author    = {{{{Carthigan Research}}}},
  year      = {{2026}},
  publisher = {{Hugging Face}},
  url       = {{https://huggingface.co/datasets/carthigan-research/Nile-Luganda-Chat}}
}}
```
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")

    # 5. Upload to Hugging Face and tag v1.1
    log("4/5 Uploading Nile-Luganda-Chat v1.1 to Hugging Face...")
    res = api.upload_folder(
        repo_id="carthigan-research/Nile-Luganda-Chat",
        repo_type="dataset",
        folder_path=str(out_dir),
        commit_message=f"Release Nile-Luganda-Chat v1.1 ({total:,} rows: Carthigan + google/WaxalNLP Luganda ASR & TTS, CC-BY-SA-4.0)",
    )
    log(f"Uploaded -> {res.commit_url}")

    log("5/5 Tagging v1.1 on Hugging Face...")
    try:
        api.create_tag(
            repo_id="carthigan-research/Nile-Luganda-Chat",
            repo_type="dataset",
            tag="v1.1",
            tag_message=f"Nile-Luganda-Chat v1.1 ({total:,} examples, CC-BY-SA-4.0)",
        )
    except Exception as exc:
        log(f"Tag notice: {exc}")

    # Clean up VM scratch
    shutil.rmtree(work, ignore_errors=True)
    log(f"ALL DONE! Live v1.1 ({total:,} rows) -> https://huggingface.co/datasets/carthigan-research/Nile-Luganda-Chat")


if __name__ == "__main__":
    main()
