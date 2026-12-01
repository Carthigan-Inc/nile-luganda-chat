# Nile-Luganda-Chat

[![Dataset on Hugging Face](https://img.shields.io/badge/Hugging%20Face-carthigan--research%2FNile--Luganda--Chat-2A2A2A)](https://huggingface.co/datasets/carthigan-research/Nile-Luganda-Chat)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-2A2A2A)](LICENSE)

Reproducible dataset builder and strict validator for **Nile-Luganda-Chat** (`v1.0`)—an open Apache 2.0 conversational, cultural, reasoning, and writing dataset for **Luganda (`lg`)** and everyday **Kampala Luglish**, created by **Carthigan Research** ([carthigan.com/research](https://carthigan.com/research)).

Compiled Parquet (`data/*.parquet`), JSONL (`jsonl/*.jsonl`), and native QA review sheets are hosted on Hugging Face:
**[huggingface.co/datasets/carthigan-research/Nile-Luganda-Chat](https://huggingface.co/datasets/carthigan-research/Nile-Luganda-Chat)**

Companion tool-calling dataset: **[Carthigan-Inc/nile-luganda-tools](https://github.com/Carthigan-Inc/nile-luganda-tools)** (`6,068` mobile tool-calling examples).

---

## Dataset Summary (`v1.0`)

| Statistic | Value |
|---|---|
| **Total examples** | **6,101** (deduplicated, zero prompt leakage across splits) |
| **Splits** | `train`: 4,881 · `validation`: 610 · `test`: 610 |
| **Registers** | `luganda`: 3,055 (50.1%) · `luglish`: 3,046 (49.9%) |
| **Turn types** | `single_turn`: 5,199 · `multi_turn`: 902 |
| **Categories** | 8 (`kampala_dialogue`, `ugx_business_math`, `translation_bilingual`, `story_drama_writing`, `ea_clock_time`, `sms_note_summarization`, `proverbs_culture`, `tech_coding_help`) |
| **License** | Apache 2.0 |

## Quickstart

### Load from Hugging Face
```python
from datasets import load_dataset

ds = load_dataset("carthigan-research/Nile-Luganda-Chat")
print(ds["train"][0])
```

### Reproduce locally from source
```bash
uv run --with pyarrow python build_dataset.py
```

## Citation

```bibtex
@dataset{carthigan_nile_luganda_chat_2026,
  title     = {Nile-Luganda-Chat: A Luganda and Kampala Luglish Conversational, Cultural, and Reasoning Dataset},
  author    = {{Carthigan Research}},
  year      = {2026},
  publisher = {Hugging Face},
  url       = {https://huggingface.co/datasets/carthigan-research/Nile-Luganda-Chat}
}
```
