# Nile-Luganda-Chat

[![Dataset on Hugging Face](https://img.shields.io/badge/Hugging%20Face-carthigan--research%2FNile--Luganda--Chat-2A2A2A)](https://huggingface.co/datasets/carthigan-research/Nile-Luganda-Chat)
[![License: CC BY-SA 4.0](https://img.shields.io/badge/License-CC%20BY--SA%204.0-2A2A2A)](https://creativecommons.org/licenses/by-sa/4.0/)

Reproducible dataset builder, WAXAL merger, and strict validator for **Nile-Luganda-Chat** (`v1.1`)—an open **14,862-example** conversational, cultural, reasoning, and native-fluency dataset for **Luganda (`lg`)** and everyday **Kampala Luglish**, curated by **Carthigan Research** ([carthigan.com/research](https://carthigan.com/research)).

Compiled Parquet (`data/*.parquet`), JSONL (`jsonl/*.jsonl`), and native QA review sheets are hosted on Hugging Face:
**[huggingface.co/datasets/carthigan-research/Nile-Luganda-Chat](https://huggingface.co/datasets/carthigan-research/Nile-Luganda-Chat)**

Companion tool-calling dataset: **[Carthigan-Inc/nile-luganda-tools](https://github.com/Carthigan-Inc/nile-luganda-tools)** (`6,068` mobile tool-calling examples, Apache 2.0).

---

## Dataset Summary (`v1.1`)

| Statistic | Value |
|---|---|
| **Total examples** | **14,862** (deduplicated, zero prompt leakage across splits) |
| **Splits** | `train`: 11,932 · `validation`: 1,480 · `test`: 1,450 |
| **Sources** | `google/WaxalNLP (lug_asr)`: 6,752 · `carthigan-research`: 6,101 · `google/WaxalNLP (lug_tts)`: 2,009 |
| **Registers** | `luganda`: 11,816 (79.5%) · `luglish`: 3,046 (20.5%) |
| **Categories** | 10 (`waxal_spoken_luganda`, `waxal_native_luganda`, `kampala_dialogue`, `ugx_business_math`, `translation_bilingual`, `story_drama_writing`, `ea_clock_time`, `sms_note_summarization`, `proverbs_culture`, `tech_coding_help`) |
| **License** | **CC-BY-SA-4.0** (combined dataset); Carthigan generator code under Apache 2.0 |

## Quickstart

```python
from datasets import load_dataset

ds = load_dataset("carthigan-research/Nile-Luganda-Chat")
print(ds["train"][0])
```

## License & Attribution

- **Carthigan Research (`source = "carthigan-research"`):** 6,101 original Kampala dialogues, proverbs, UGX business math, East African clock reasoning, SMS summarization, coding help, and writing scenes.
- **WAXAL Luganda (`source = "google/WaxalNLP (lug_asr)"` & `"google/WaxalNLP (lug_tts)"`):** 8,761 native Luganda examples derived from [`google/WaxalNLP`](https://huggingface.co/datasets/google/WaxalNLP) (Google Research & Makerere University, **CC-BY-SA-4.0**), preserving original split boundaries.
