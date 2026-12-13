"""Training loop: MoE LM + load-balancing controller with delayed load feedback + distribution-shift schedule."""
from __future__ import annotations

import collections
import csv
import dataclasses
import json
import math
import os
import time

import numpy as np
import torch

from . import controllers as C, metrics as M, model as MM
from .data import domain_at, load_corpora, parse_schedule
from .delay import DelayLine


@dataclasses.dataclass
class Args:
    ctrl: str = "fixed:u=0.001"          # none | aux:alpha=0.01 | fixed:u=.. | fixeddecay:.. | bounded:.. | delayaware:..
    delay: int = 0                        # measurement delay d (steps) imposed on the load signal
    d_hat: int = -1                       # delay the delay-aware rule ASSUMES (-1 = true delay)
    delay_mode: str = "fixed"             # fixed | jitter | loaddep  (moe_lb/delay.py; `delay` is then the MEAN delay)
    delay_cv: float = 0.5                 # jitter: coefficient of variation of the delay
    schedule: str = "fw"                  # e.g. fw:0.5,wiki:0.5
    preset: str = "small"
    tokens: float = 25e6                  # equal-token budget (tokens seen in training)
    batch: int = 32
    seq: int = 0                          # 0 -> preset default
    lr: float = 1e-3
    warmup: int = 100
    wd: float = 0.1
    seed: int = 0
    eval_every: int = 500
    eval_windows: int = 1024              # windows (x seq tokens) per validation corpus
    capacity_factor: float = 1.25         # measure-only drop accounting
    gain_every: int = 20                  # delay-aware: plant-gain re-estimation period (steps)
    synthetic: bool = False
    data_dir: str = "data"
    device: str = "auto"
    out: str = "results/run"
    trace_tokens: int = 0                 # record top-k routing of the final model on wiki-val (serving bridge)
    profile: bool = False
    max_steps: int = 0                    # cap (smoke tests)
    n_expert: int = 0                     # 0 -> preset (overrides, e.g. 64 with a smaller d_ff)
    d_ff: int = 0
    top_k: int = 0

    def name(self):
        s = self.ctrl.replace(":", "_").replace(",", "_").replace("=", "")
        e = f"__E{self.n_expert}k{self.top_k}f{self.d_ff}" if self.n_expert else ""   # default-shape names unchanged
        m = "" if self.delay_mode == "fixed" else f"__{self.delay_mode}"              # (fixed-delay names unchanged)
        return f"{s}__d{self.delay}{m}__{self.schedule.replace(':', '').replace(',', '-')}{e}__s{self.seed}"


def _lr(step, total, a):
    if step < a.warmup:
        return a.lr * (step + 1) / a.warmup
    p = (step - a.warmup) / max(1, total - a.warmup)
    return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))


@torch.no_grad()
def evaluate(model, corpus, S, n_windows, dev, bs=32):
    model.eval()
    x, y = corpus.windows(n_windows, S)
    tot, n, cnt = 0.0, 0, 0
    for i in range(0, len(x), bs):
        xb, yb = x[i:i + bs].to(dev), y[i:i + bs].to(dev)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=(dev == "cuda")):
            _, loss, _, c = model(xb, yb)
        tot += loss.item() * xb.numel()
        n += xb.numel()
        cnt = cnt + c.double().cpu().numpy()
    model.train()
    lf = cnt / cnt.sum(-1, keepdims=True)
    return tot / n, lf


@torch.no_grad()
def record_trace(model, corpus, S, n_tokens, dev):
    """Top-k expert ids per layer per token for held-out text, in text order (teacher forcing == decode routing)."""
    model.eval()
    for m in model.moes():
        m.keep_topi = True
    x, _ = corpus.windows(max(1, n_tokens // S), S)
    ids = []
    for i in range(0, len(x), 16):
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=(dev == "cuda")):
            model(x[i:i + 16].to(dev))
        t = torch.stack([m.last_topi.view(-1, S, m.k) for m in model.moes()])      # [L, b, S, k]
        ids.append(t.flatten(1, 2).cpu().numpy().astype(np.uint8))
    for m in model.moes():
        m.keep_topi = False
    model.train()
    return np.concatenate(ids, 1)                                                  # [L, N, k]


def run(a: Args, corpora=None, log=print):
    dev = "cuda" if (a.device == "auto" and torch.cuda.is_available()) else ("cpu" if a.device == "auto" else a.device)
    if dev == "cpu" and not os.environ.get("MOE_LB_THREADS"):
        torch.set_num_threads(1)                   # CPU path is for tests/smoke; avoids oversubscription stalls
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    aux_alpha = 0.0
    spec = a.ctrl
    if spec.startswith("aux"):
        aux_alpha = float(spec.split("alpha=")[1]) if "alpha=" in spec else 0.01
        spec = "none"
    cfg = MM.make_cfg(a.preset, seq=a.seq or None, aux_alpha=aux_alpha, n_expert=a.n_expert or None,
                      d_ff=a.d_ff or None, top_k=a.top_k or None)
    if a.preset == "tiny" and a.synthetic:
        pass
    model = MM.MoELM(cfg).to(dev)
    L, E, S = cfg.n_layer, cfg.n_expert, cfg.seq
    tok_per_step = a.batch * S
    steps = int(a.tokens // tok_per_step)
    if a.max_steps:
        steps = min(steps, a.max_steps)
    sched = parse_schedule(a.schedule, steps)
    bounds = sorted({0, steps, *[s for _, s, _ in sched]})
    corp = corpora or load_corpora(a.data_dir, cfg.vocab, a.synthetic, a.seed)
    gen = torch.Generator().manual_seed(a.seed)
    d_hat = a.delay if a.d_hat < 0 else a.d_hat
    ctrl = C.make(spec, (L, E), d_hat=d_hat, g_hat=10.0)
    is_da = isinstance(ctrl, C.DelayAware)
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2]
    nodecay = [p for n, p in model.named_parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=a.wd), dict(params=nodecay, weight_decay=0.0)],
                            lr=a.lr, betas=(0.9, 0.95), fused=(dev == "cuda"))
    os.makedirs(a.out, exist_ok=True)
    pc = MM.param_counts(cfg)
    log(f"[{a.name()}] dev={dev} steps={steps} tok/step={tok_per_step} params={pc['total']/1e6:.1f}M "
        f"active={pc['active']/1e6:.1f}M segs={bounds}")

    load_h = np.zeros((steps, L, E), np.float32)
    bias_h = np.zeros((steps, L, E), np.float32)
    rows, evals, g_log = [], [], []
    q = collections.deque()
    dline = None if a.delay_mode == "fixed" else DelayLine(a.delay, a.delay_mode, a.delay_cv, a.seed)
    prof = None
    t_start = time.perf_counter()
    for step in range(steps):
        dom = domain_at(sched, step)
        x, y = corp[dom][0].batch(a.batch, S, gen)
        x, y = x.to(dev), y.to(dev)
        for g_ in opt.param_groups:
            g_["lr"] = _lr(step, steps, a)
        probe = is_da and step % a.gain_every == 0
        for m in model.moes():
            m.keep_scores = probe
        if dev == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        if a.profile and step == 20:
            prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
                                          if dev == "cuda" else [torch.profiler.ProfilerActivity.CPU])
            prof.__enter__()
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=(dev == "cuda")):
            _, lm, aux, counts = model(x, y)
        (lm + aux).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        bias_used = ctrl.b.copy()
        lf = counts.double().cpu().numpy()                      # host sync (also closes the step for timing)
        lf = lf / lf.sum(-1, keepdims=True)
        if probe:
            gg = np.array([m.probe_gain() for m in model.moes()])
            gg = np.clip(gg, 1.0, 500.0)
            ctrl.set_gain(gg[:, None])
            g_log.append((step, gg))
        if dline is None:                                       # constant delay d: FIFO queue (original setting)
            q.append(lf)
            if len(q) > a.delay:
                ctrl.update(q.popleft())
                model.set_bias(ctrl.b)
        else:                                                   # variable delay: every arrived measurement, oldest first
            dline.push(step, lf)
            arrived = dline.pop(step)
            for m_ in arrived:
                ctrl.update(m_)
            if arrived:
                model.set_bias(ctrl.b)
        if dev == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        if prof is not None and step == 25:
            prof.__exit__(None, None, None)
            prof.export_chrome_trace(os.path.join(a.out, "profile_trace.json"))
            prof = None
        load_h[step], bias_h[step] = lf, bias_used
        mv = M.maxvio(lf)
        rows.append(dict(step=step, domain=dom, lm_loss=lm.detach().item(), aux=float(aux.detach()), maxvio=float(mv.mean()),
                         maxvio_max=float(mv.max()), cv=float(M.cv(lf).mean()),
                         drop=float(M.drop_frac(lf, a.capacity_factor).mean()), step_ms=dt * 1e3))
        if (step + 1) % a.eval_every == 0 or step == steps - 1:
            ev = dict(step=step + 1, tokens=(step + 1) * tok_per_step)
            for name in ("fw", "wiki"):
                vl, vlf = evaluate(model, corp[name][1], S, a.eval_windows, dev)
                ev[f"{name}_loss"], ev[f"{name}_ppl"] = vl, math.exp(vl)
                ev[f"{name}_maxvio"] = float(M.maxvio(vlf).mean())
            evals.append(ev)
            log(f"  step {step+1}/{steps} loss={np.mean([r['lm_loss'] for r in rows[-50:]]):.3f} "
                f"maxvio={np.mean([r['maxvio'] for r in rows[-50:]]):.3f} fw_ppl={ev['fw_ppl']:.1f} "
                f"wiki_ppl={ev['wiki_ppl']:.1f} {np.mean([r['step_ms'] for r in rows[-50:]]):.0f}ms/step")
            np.savez_compressed(os.path.join(a.out, "hist.npz"), load=load_h[:step + 1], bias=bias_h[:step + 1],
                                bounds=np.array(bounds), g_steps=np.array([s for s, _ in g_log], dtype=np.int64),
                                g=np.array([g for _, g in g_log]).reshape(len(g_log), L))
    wall = time.perf_counter() - t_start
    for fn, rr in (("steps.csv", rows), ("evals.csv", evals)):
        with open(os.path.join(a.out, fn), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rr[0]))
            w.writeheader()
            w.writerows(rr)
    if a.trace_tokens:
        tr = record_trace(model, corp["wiki"][1], S, a.trace_tokens, dev)
        np.savez_compressed(os.path.join(a.out, "trace_wiki_val.npz"), ids=tr, E=E)
    warm = rows[20:] if len(rows) > 40 else rows
    ms = float(np.mean([r["step_ms"] for r in warm]))
    segs = M.segment_summary(load_h, bias_h, bounds, thr=0.25, tail=0.3, capacity_factor=a.capacity_factor)
    fin = evals[-1]
    summ = dict(name=a.name(), ctrl=a.ctrl, delay=a.delay, d_hat=d_hat, schedule=a.schedule, seed=a.seed,
                preset=a.preset, tokens=steps * tok_per_step, steps=steps, params_total=pc["total"],
                params_active=pc["active"], final_fw_ppl=fin["fw_ppl"], final_wiki_ppl=fin["wiki_ppl"],
                final_fw_loss=fin["fw_loss"], final_wiki_loss=fin["wiki_loss"],
                mean_maxvio=float(np.mean([r["maxvio"] for r in rows])),
                tail_maxvio=float(np.mean([r["maxvio"] for r in rows[-max(1, steps // 5):]])),
                mean_cv=float(np.mean([r["cv"] for r in rows])), mean_drop=float(np.mean([r["drop"] for r in rows])),
                max_maxvio_max=float(max(r["maxvio_max"] for r in rows)),
                eval_maxvio_wiki=fin["wiki_maxvio"], eval_maxvio_fw=fin["fw_maxvio"],
                flip=M.sign_flip_rate(bias_h[steps // 2:]) if steps > 10 else float("nan"),
                jitter=M.jitter(bias_h[steps // 2:]) if steps > 10 else float("nan"),
                bias_rms=float(np.sqrt((bias_h[-1] ** 2).mean())),
                settle_after_shift=json.dumps([s["settle"] for s in segs[1:]]),
                step_ms=ms, tokens_per_s=tok_per_step / (ms / 1e3), wall_s=wall,
                peak_mem_gb=(torch.cuda.max_memory_allocated() / 2 ** 30 if dev == "cuda" else float("nan")),
                device=dev, torch=torch.__version__, capacity_factor=a.capacity_factor,
                n_expert=E, top_k=cfg.top_k, d_ff=cfg.d_ff)
    if dline is not None:                                       # realised staleness of the applied measurements
        summ.update(delay_mode=a.delay_mode, delay_cv=a.delay_cv, **dline.stats())
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summ, f, indent=1)
    log(f"[{a.name()}] done: fw_ppl={summ['final_fw_ppl']:.2f} wiki_ppl={summ['final_wiki_ppl']:.2f} "
        f"maxvio={summ['mean_maxvio']:.3f} {summ['tokens_per_s']:.0f} tok/s")
    return summ
