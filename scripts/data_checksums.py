#!/usr/bin/env python3
"""Write or verify SHA-256 checksums of the tokenised corpora (data/*.bin) so others can confirm they rebuilt the same data.

  python scripts/data_checksums.py --data data --write      -> data/SHA256SUMS (commit a copy as DATA_SHA256SUMS)
  python scripts/data_checksums.py --data data --check DATA_SHA256SUMS
"""
import argparse, glob, hashlib, os, sys


def sha256(path, bs=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(bs), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--check", default=None, help="checksum file to verify against")
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.data, "*.bin")))
    if not files:
        sys.exit(f"no .bin files in {a.data}; run scripts/prepare_data.py first")
    lines = [f"{sha256(p)}  {os.path.basename(p)}  {os.path.getsize(p)}" for p in files]
    if a.write:
        open(os.path.join(a.data, "SHA256SUMS"), "w").write("\n".join(lines) + "\n")
    if a.check:
        want = {l.split()[1]: l.split()[0] for l in open(a.check) if l.strip() and not l.startswith("#")}
        got = {l.split()[1]: l.split()[0] for l in lines}
        bad = [k for k in want if got.get(k) != want[k]]
        print("OK" if not bad else f"MISMATCH: {bad}")
        sys.exit(1 if bad else 0)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
