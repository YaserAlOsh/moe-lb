#!/usr/bin/env python3
"""Tokenise a fixed FineWeb-Edu subset and WikiText-103 with the GPT-2 BPE -> uint16 .bin (needs internet; run on your PC).

  python scripts/prepare_data.py --out data --fw-tokens 60e6          # ~10-20 min, ~120 MB per 60M tokens
Outputs: data/{fw,wiki}_{train,val}.bin and data/meta.json (token counts, tokenizer, dataset ids).
FineWeb-Edu: first N tokens of HuggingFaceFW/fineweb-edu 'sample-10BT' (streaming, deterministic order) for train; the next
2M tokens are held out as val. WikiText: Salesforce/wikitext 'wikitext-103-raw-v1' train / validation (raw text).
Perplexity in this repo is per GPT-2 token (NOT comparable to word-level WikiText numbers in papers).
"""
import argparse, json, os
import numpy as np


def tokenize_stream(texts, tok, limit):
    eos, buf, n = tok.eos_token_id, [], 0
    chunk = []
    for t in texts:
        chunk.append(t)
        if len(chunk) == 256:
            for ids in tok(chunk, add_special_tokens=False)["input_ids"]:
                buf.append(np.array(ids + [eos], dtype=np.uint16)); n += len(ids) + 1
            chunk = []
            if n >= limit:
                break
    if chunk and n < limit:
        for ids in tok(chunk, add_special_tokens=False)["input_ids"]:
            buf.append(np.array(ids + [eos], dtype=np.uint16))
    return np.concatenate(buf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--fw-tokens", type=float, default=60e6)
    ap.add_argument("--fw-val", type=float, default=2e6)
    # Optional Hugging Face Hub revisions (commit hashes) for exact provenance. Default None = latest, which is what the
    # reported runs used (the revisions were not recorded at the time; see DATA.md). The values are written to meta.json.
    ap.add_argument("--fw-revision", default=None)
    ap.add_argument("--wiki-revision", default=None)
    ap.add_argument("--tok-revision", default=None)
    a = ap.parse_args()
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2", revision=a.tok_revision)
    os.makedirs(a.out, exist_ok=True)
    meta = dict(tokenizer="gpt2", vocab=tok.vocab_size, revisions=dict(fw=a.fw_revision, wiki=a.wiki_revision, tokenizer=a.tok_revision))
    ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True, revision=a.fw_revision)
    allfw = tokenize_stream((r["text"] for r in ds), tok, a.fw_tokens + a.fw_val)
    n_tr = int(a.fw_tokens)
    allfw[:n_tr].tofile(os.path.join(a.out, "fw_train.bin")); allfw[n_tr:n_tr + int(a.fw_val)].tofile(os.path.join(a.out, "fw_val.bin"))
    meta["fw_train"], meta["fw_val"] = n_tr, int(len(allfw) - n_tr)
    for split, fn in (("train", "wiki_train.bin"), ("validation", "wiki_val.bin")):
        w = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split=split, revision=a.wiki_revision)
        t = tokenize_stream((r["text"] for r in w if r["text"].strip()), tok, 1e12)
        t.tofile(os.path.join(a.out, fn)); meta[fn] = int(len(t))
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print(meta)


if __name__ == "__main__":
    main()
