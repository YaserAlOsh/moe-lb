# Data

No corpus is stored in this repository. `scripts/prepare_data.py` downloads and tokenises it (needs internet,
`datasets` and `transformers`; about 10-20 minutes):

```bash
python scripts/prepare_data.py --out data --fw-tokens 60e6
python scripts/data_checksums.py --data data --write      # data/SHA256SUMS
```

| File | Source (Hugging Face Hub) | Split / selection | Use |
|---|---|---|---|
| `data/fw_train.bin` | `HuggingFaceFW/fineweb-edu`, config `sample-10BT` | first 60M GPT-2 tokens of the `train` split in streaming order | training |
| `data/fw_val.bin` | same stream | the next 2M tokens (held out) | in-distribution eval (`final_fw_ppl`) |
| `data/wiki_train.bin` | `Salesforce/wikitext`, config `wikitext-103-raw-v1` | `train`, raw text, empty lines dropped | training segment of the distribution-shift schedule |
| `data/wiki_val.bin` | same | `validation` | out-of-domain eval (`final_wiki_ppl`) |
| `data/meta.json` | written by the script | token counts, tokenizer, revisions | provenance |

- **Tokenizer:** GPT-2 BPE (`gpt2` on the Hub, vocabulary 50257), EOS appended after each document; stored as `uint16`.
  Perplexity is per GPT-2 token, not word-level, so it is not comparable with word-level WikiText numbers in papers.
- **Sampling during training:** batches of 32 x 256 tokens drawn at random offsets with a seeded generator
  (`moe_lb/data.py`), so every controller sees the identical token stream for a given seed. Evaluation uses fixed
  contiguous windows from the start of each validation split.
- **Schedules:** `fw` = FineWeb-Edu only; `fw:0.4,wiki:0.3,fw:0.3` = distribution shift (40% FineWeb, 30% WikiText,
  30% FineWeb, by training tokens).
- **Budget:** 25M training tokens per run (3051 steps), equal for every controller.
- **Licences:** FineWeb-Edu is released under ODC-By 1.0; WikiText-103 under CC BY-SA 3.0 (and GFDL); the GPT-2
  tokenizer under MIT. Check the dataset cards before redistributing derived data.

## Revisions
The reported runs used the latest Hub revisions at the time (November 2026); the commit hashes were not recorded.
`prepare_data.py` now accepts `--fw-revision`, `--wiki-revision` and `--tok-revision` and writes them to `meta.json`.
If the original `data/` folder still exists, commit its checksums as `DATA_SHA256SUMS` so others can verify a rebuild:
`python scripts/data_checksums.py --data data --check DATA_SHA256SUMS`.
