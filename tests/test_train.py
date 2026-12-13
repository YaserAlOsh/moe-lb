import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pytest

from moe_lb.train import Args, run
from moe_lb.data import parse_schedule, domain_at, load_corpora


def go(tmp_path, ctrl, delay=0, sched="fw", tokens=16 * 64 * 150, seed=0, **kw):
    a = Args(ctrl=ctrl, delay=delay, schedule=sched, preset="tiny", synthetic=True, tokens=tokens, batch=16,
             eval_every=50, eval_windows=16, out=str(tmp_path / (ctrl.replace(":", "_").replace("=", "").replace(",", "-") + f"_{delay}_{seed}")), seed=seed, **kw)
    return run(a, log=lambda *_: None), a.out


def test_schedule_parsing():
    s = parse_schedule("fw:0.5,wiki:0.25,fw:0.25", 100)
    assert s == [("fw", 0, 50), ("wiki", 50, 75), ("fw", 75, 100)]
    assert domain_at(s, 49) == "fw" and domain_at(s, 50) == "wiki" and domain_at(s, 99) == "fw"
    assert parse_schedule("wiki", 10) == [("wiki", 0, 10)]


def test_equal_tokens_and_logging(tmp_path):
    s1, o1 = go(tmp_path, "fixed:u=0.002")
    s2, o2 = go(tmp_path, "aux:alpha=0.01")
    assert s1["tokens"] == s2["tokens"] == 16 * 64 * 150
    h = np.load(o1 + "/hist.npz")
    assert h["load"].shape == (150, 2, 8) and np.allclose(h["load"].sum(-1), 1.0, atol=1e-6)
    assert os.path.exists(o1 + "/steps.csv") and os.path.exists(o1 + "/evals.csv")


def test_delay_line(tmp_path):
    d = 3
    _, o = go(tmp_path, "fixed:u=0.01", delay=d, tokens=16 * 64 * 12)
    b = np.load(o + "/hist.npz")["bias"]
    assert np.all(b[: d + 1] == 0)            # first update uses the load of step 0, applied after step d
    assert np.abs(b[d + 1]).max() > 0


def test_bias_not_used_by_aux_or_none(tmp_path):
    _, o = go(tmp_path, "aux:alpha=0.01", tokens=16 * 64 * 20)
    assert np.all(np.load(o + "/hist.npz")["bias"] == 0)


def test_determinism(tmp_path):
    a, _ = go(tmp_path, "fixed:u=0.002", seed=3, tokens=16 * 64 * 30)
    b, _ = go(tmp_path / "again", "fixed:u=0.002", seed=3, tokens=16 * 64 * 30)
    assert a["final_fw_loss"] == b["final_fw_loss"] and a["mean_maxvio"] == b["mean_maxvio"]


def test_training_learns_and_controller_balances(tmp_path):
    base, _ = go(tmp_path, "none", tokens=16 * 64 * 250)
    fx, _ = go(tmp_path, "fixed:u=0.003", tokens=16 * 64 * 250)
    da, _ = go(tmp_path, "delayaware", tokens=16 * 64 * 250)
    assert base["final_fw_loss"] < np.log(512) - 0.3                 # it learns the synthetic domain
    assert fx["tail_maxvio"] < base["tail_maxvio"]
    assert da["tail_maxvio"] < base["tail_maxvio"]


def test_shift_and_trace(tmp_path):
    s, o = go(tmp_path, "delayaware", delay=2, sched="fw:0.5,wiki:0.5", tokens=16 * 64 * 80, trace_tokens=2048)
    t = np.load(o + "/trace_wiki_val.npz")
    assert t["ids"].shape[0] == 2 and t["ids"].shape[2] == 2 and t["ids"].max() < 8
    assert len(json.loads(s["settle_after_shift"])) == 1
    g = np.load(o + "/hist.npz")["g"]
    assert g.shape[1] == 2 and (g > 0).all()