import os, sys, glob
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pytest

from moe_lb import bridge as B


def test_lru_hand_example():
    c = B.Cache(E=4, S=2)
    assert c.access([0, 1]) == 2          # cold
    assert c.access([0, 1]) == 0          # hits
    assert c.access([2, 3]) == 2          # evicts 0,1 (protected set is the new active experts)
    assert c.access([0, 3]) == 1


def test_miss_rate_monotone_in_slots_and_zero_when_all_fit():
    rng = np.random.default_rng(0)
    ids = np.stack([rng.permuted(np.tile(np.arange(8), (500, 1)), axis=1)[:, :2] for _ in range(2)])
    r = [B.miss_rate(ids, 8, S, warmup=100) for S in (2, 4, 6, 8)]
    assert r[-1] == 0.0 and all(r[i] >= r[i + 1] - 1e-9 for i in range(3))


def test_locality_extremes():
    same = np.tile(np.array([[0, 1]]), (1, 64, 1))
    assert B.locality(same, 8)["reuse_prev"] == 1.0 and B.locality(same, 8)["distinct_w16"] == 2.0


def test_matches_project03_slotbook_if_available():
    # Optional cross-check against the Project 3 expert-offload code (a separate repository). Point PROJECT03_DIR at a
    # checkout of it, or place it next to this repository as ../project03; otherwise the test is skipped.
    env = os.environ.get("PROJECT03_DIR")
    cands = ([env] if env and os.path.isdir(env) else []) + glob.glob(os.path.join(os.path.dirname(__file__), "..", "..", "project03"))
    if not cands:
        pytest.skip("project03 not present")
    sys.path.insert(0, cands[0])
    try:
        from moe_offload.policy import SlotBook
    except Exception as e:
        pytest.skip(f"cannot import project03 SlotBook: {e}")
    rng = np.random.default_rng(1)
    E, S = 16, 6
    ids = np.stack([rng.integers(0, E, size=(300, 2)) for _ in range(1)])
    ids[..., 1] = (ids[..., 0] + 1 + rng.integers(0, E - 1, size=300)) % E          # distinct pair
    for ev in ("lru", "lfu"):
        bk, miss = SlotBook(E, S, ev), 0
        for t in range(300):
            act = ids[0, t].tolist()
            needed = [e for e in act if e in bk.slot_of] + [e for e in act if e not in bk.slot_of]
            prot = set(act)
            for e in needed:
                miss += bk.access(e, prot)[1] == "miss"
        assert miss / 600 == pytest.approx(B.miss_rate(ids, E, S, ev, warmup=0))
