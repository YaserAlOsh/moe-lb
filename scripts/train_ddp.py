"""Multi-GPU (data-parallel) MoE training with REAL, MEASURED telemetry staleness.   [H200 / multi-GPU extension]

Kept separate from the single-GPU experiments: own script, own output dir (results/h200*), original code untouched.

What is real here
  Each rank routes its own micro-batch and counts tokens per expert.  The GLOBAL load (what the controller needs) must be
  summed across ranks with an all-reduce.  How stale that signal is when the controller uses it is what we measure.

--telemetry
  sync     blocking all-reduce of the counts every step, controller applies it at once        -> staleness 0 (baseline)
  async    non-blocking all-reduce every step on a SEPARATE process group (own stream); the controller applies each result
           as soon as it has COMPLETED and is at least --min-lag steps old (min-lag = injected latency floor).
           --ballast-mb enqueues a big dummy all-reduce on the telemetry group before each counts op, so the counts
           genuinely queue behind other traffic (as telemetry does on a busy fabric).
           Staleness = (step the update is applied) - (step the load was measured); logged per update, NOT assumed.
  sampled  the global load is refreshed only every --period steps (periodic/amortised telemetry, as in EPLB-style
           systems); between refreshes the controller keeps using the last snapshot.  Staleness is a sawtooth 0..period-1.
           (This mode emulates a sampling policy; sync/async measure real communication.)

Parameters stay identical on all ranks (gradients are averaged by a manual flat all-reduce; no DDP, because an expert that
receives no tokens has no grad).  Global batch = --batch sequences (split over ranks) so the number of steps equals the
single-GPU runs at equal tokens and "delay in steps" stays comparable.

Launch:  torchrun --nproc_per_node=2 scripts/train_ddp.py --ctrl fixed:u=0.001 --telemetry sampled --period 16 --out results/h200/...
CPU test (no GPU needed):  torchrun --nproc_per_node=2 scripts/train_ddp.py --preset tiny --synthetic --device cpu --tokens 2e5 ...
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime
import json
import math
import os
import platform
import sys
import time

import numpy as np
import torch
import torch.distributed as dist

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from moe_lb import controllers as C, metrics as M, model as MM                      # noqa: E402
from moe_lb.data import domain_at, load_corpora, parse_schedule                      # noqa: E402
from moe_lb.delay import DelayLine                                                    # noqa: E402
from moe_lb.train import _lr, evaluate, Args                                         # noqa: E402


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctrl", default="fixed:u=0.001")
    ap.add_argument("--d-hat", type=int, default=0, help="delay the delay-aware rule ASSUMES (steps)")
    ap.add_argument("--telemetry", choices=["sync", "async", "sampled"], default="sync")
    ap.add_argument("--period", type=int, default=16, help="sampled: refresh period")
    ap.add_argument("--min-lag", type=int, default=0, help="async: injected minimum age (steps) before applying")
    ap.add_argument("--ballast-mb", type=float, default=0.0, help="async: dummy all-reduce size queued before counts")
    ap.add_argument("--delay-mode", choices=["fixed", "jitter", "loaddep"], default="fixed",
                    help="async: fixed = exactly --min-lag; jitter / loaddep = variable lag with MEAN --min-lag (moe_lb/delay.py)")
    ap.add_argument("--delay-cv", type=float, default=0.5, help="jitter: coefficient of variation of the lag")
    ap.add_argument("--schedule", default="fw")
    ap.add_argument("--preset", default="small")
    ap.add_argument("--d", type=int, default=0, help="model width override (scale-up)")
    ap.add_argument("--n-layer", type=int, default=0)
    ap.add_argument("--n-head", type=int, default=0)
    ap.add_argument("--n-expert", type=int, default=0)
    ap.add_argument("--d-ff", type=int, default=0)
    ap.add_argument("--tokens", type=float, default=25e6)
    ap.add_argument("--batch", type=int, default=32, help="GLOBAL sequences per step (split across ranks)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-windows", type=int, default=1024)
    ap.add_argument("--capacity-factor", type=float, default=1.25)
    ap.add_argument("--gain-every", type=int, default=20)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--out", required=True)
    return ap.parse_args()


def main():
    a = parse()
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    use_cuda = (a.device == "auto" and torch.cuda.is_available()) or a.device == "cuda"
    dev = "cuda" if use_cuda else "cpu"
    if use_cuda:
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
        dev = f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}"
    elif not os.environ.get("MOE_LB_THREADS"):
        torch.set_num_threads(1)
    tmo = datetime.timedelta(minutes=60)
    dist.init_process_group("nccl" if use_cuda else "gloo", timeout=tmo)
    tgrp = dist.new_group(backend="nccl" if use_cuda else "gloo", timeout=tmo)       # telemetry group (own stream)
    log = (lambda *s: print(*s, flush=True)) if rank == 0 else (lambda *s: None)

    torch.manual_seed(a.seed)                    # identical init on all ranks
    np.random.seed(a.seed)
    aux_alpha, spec = 0.0, a.ctrl
    if spec.startswith("aux"):
        aux_alpha = float(spec.split("alpha=")[1]) if "alpha=" in spec else 0.01
        spec = "none"
    cfg = MM.make_cfg(a.preset, aux_alpha=aux_alpha, d=a.d or None, n_layer=a.n_layer or None, n_head=a.n_head or None,
                      n_expert=a.n_expert or None, d_ff=a.d_ff or None)
    model = MM.MoELM(cfg).to(dev)
    L, E, S = cfg.n_layer, cfg.n_expert, cfg.seq
    assert a.batch % world == 0, "global batch must divide by world size"
    bpr = a.batch // world
    tok_per_step = a.batch * S                                                       # GLOBAL tokens per step
    steps = int(a.tokens // tok_per_step)
    if a.max_steps:
        steps = min(steps, a.max_steps)
    sched = parse_schedule(a.schedule, steps)
    bounds = sorted({0, steps, *[s for _, s, _ in sched]})
    corp = load_corpora(a.data_dir, cfg.vocab, a.synthetic, a.seed)
    gen = torch.Generator().manual_seed(a.seed * 1000 + rank)                        # different data per rank
    ctrl = C.make(spec, (L, E), d_hat=a.d_hat, g_hat=10.0)
    is_da = isinstance(ctrl, C.DelayAware)
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2]
    nodecay = [p for n, p in model.named_parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=a.wd), dict(params=nodecay, weight_decay=0.0)],
                            lr=a.lr, betas=(0.9, 0.95), fused=use_cuda)
    params = [p for p in model.parameters()]
    for p in params:                                                                 # make sure init is identical
        dist.broadcast(p.data, 0)
    pc = MM.param_counts(cfg)
    name = (f"{a.ctrl.replace(':', '_').replace(',', '_').replace('=', '')}__{a.telemetry}"
            f"{a.period if a.telemetry == 'sampled' else ''}{'_lag%d' % a.min_lag if a.min_lag else ''}"
            f"{'_bal%g' % a.ballast_mb if a.ballast_mb else ''}{'_' + a.delay_mode if a.delay_mode != 'fixed' else ''}"
            f"__dh{a.d_hat}__{a.schedule.replace(':', '').replace(',', '-')}"
            f"__w{world}__s{a.seed}")
    log(f"[{name}] dev={dev} world={world} steps={steps} global_tok/step={tok_per_step} params={pc['total']/1e6:.1f}M "
        f"active={pc['active']/1e6:.1f}M telemetry={a.telemetry}")
    if rank == 0:
        os.makedirs(a.out, exist_ok=True)

    ballast = torch.zeros(int(a.ballast_mb * 2 ** 20 / 4), device=dev) if a.ballast_mb > 0 else None
    load_h = np.full((steps, L, E), np.nan, np.float32)          # GLOBAL load measured at each step (filled when ready)
    bias_h = np.zeros((steps, L, E), np.float32)
    rows, evals, stale_rows = [], [], []
    pending = collections.deque()          # async: (step_measured, work, buf, t_launch)
    # async with variable lag: [step_measured, work, buf, t_launch, required_lag]. Same rank-independent RNG seed on
    # every rank, and loaddep uses the GLOBAL counts, so all ranks apply the same measurements at the same step.
    dline = DelayLine(a.min_lag, a.delay_mode, a.delay_cv, a.seed) if a.delay_mode != "fixed" else None
    # Element [4] is the ARRIVAL step, in-order like NCCL: max(step_measured + lag, previous arrival) (moe_lb/delay.py).
    vpending, last_origin, n_discarded, last_arr = [], -1, 0, -1
    last_snap, last_snap_step = None, -1   # sampled
    log_pending = collections.deque()      # global counts waiting to be read for the load log
    t_win, ms_hist = time.perf_counter(), []
    t_start = time.perf_counter()

    def apply(lf, measured_step, step, lat_ms=float("nan")):
        ctrl.update(lf)
        model.set_bias(ctrl.b)
        stale_rows.append(dict(step=step, measured_step=measured_step, staleness=step - measured_step, comm_ms=lat_ms))

    def flush_log(upto_ready_only=True):
        while log_pending:
            s_, work_, buf_ = log_pending[0]
            if upto_ready_only and not work_.is_completed():
                break
            work_.wait()
            f = buf_.double().cpu().numpy()
            load_h[s_] = f / f.sum(-1, keepdims=True)
            log_pending.popleft()

    for step in range(steps):
        dom = domain_at(sched, step)
        x, y = corp[dom][0].batch(bpr, S, gen)
        x, y = x.to(dev), y.to(dev)
        for g_ in opt.param_groups:
            g_["lr"] = _lr(step, steps, Args(lr=a.lr, warmup=a.warmup))
        probe = is_da and step % a.gain_every == 0
        for m in model.moes():
            m.keep_scores = probe
        with torch.autocast("cuda" if use_cuda else "cpu", dtype=torch.bfloat16, enabled=use_cuda):
            _, lm, aux, counts = model(x, y)
        (lm + aux).backward()
        flat = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in params])
        dist.all_reduce(flat)
        flat /= world
        i = 0
        for p in params:
            n = p.numel()
            p.grad = flat[i:i + n].view_as(p).clone()
            i += n
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        bias_h[step] = ctrl.b

        if probe:                                                                     # local gain, averaged over ranks
            gg = torch.tensor([np.clip(m.probe_gain(), 1.0, 500.0) for m in model.moes()], device=dev, dtype=torch.float32)
            dist.all_reduce(gg)
            gg = (gg / world).cpu().numpy()
            ctrl.set_gain(gg[:, None])

        # ---- telemetry: global expert counts ------------------------------------------------------------------
        buf = counts.detach().to(torch.float32).clone()
        if a.telemetry == "sync":
            dist.all_reduce(buf)
            f = buf.double().cpu().numpy()
            lf = f / f.sum(-1, keepdims=True)
            load_h[step] = lf
            t0 = time.perf_counter()
            apply(lf, step, step, 0.0)
        else:
            if ballast is not None:
                dist.all_reduce(ballast, group=tgrp, async_op=True)
            t_launch = time.perf_counter()
            work = dist.all_reduce(buf, group=tgrp, async_op=True)
            log_pending.append((step, work, buf))
            if a.telemetry == "async" and dline is not None:
                vpending.append([step, work, buf, t_launch, None])
                for p in vpending:                            # in order of measurement step
                    if p[4] is None and (a.delay_mode == "jitter" or step > p[0]):
                        if a.delay_mode == "jitter":
                            lag = dline.lag()
                        else:                                 # loaddep: lag from the GLOBAL imbalance (lag >= 1 step)
                            p[1].wait()
                            f = p[2].double().cpu().numpy()
                            lag = dline.lag(float(M.maxvio(f / f.sum(-1, keepdims=True)).mean()))
                        p[4] = last_arr = max(p[0] + lag, last_arr)
                ready = [p for p in vpending if p[4] is not None and step >= p[4]]
                vpending = [p for p in vpending if not (p[4] is not None and step >= p[4])]
                for s_, w_, b_, tl, _ in ready:
                    w_.wait()
                    if s_ < last_origin:                      # older than what was already applied -> discard
                        n_discarded += 1
                        continue
                    last_origin = s_
                    f = b_.double().cpu().numpy()
                    apply(f / f.sum(-1, keepdims=True), s_, step, (time.perf_counter() - tl) * 1e3)
            elif a.telemetry == "async":
                pending.append((step, work, buf, t_launch))
                while pending and pending[0][1].is_completed() and step - pending[0][0] >= a.min_lag:
                    s_, w_, b_, tl = pending.popleft()
                    w_.wait()
                    f = b_.double().cpu().numpy()
                    apply(f / f.sum(-1, keepdims=True), s_, step, (time.perf_counter() - tl) * 1e3)
            else:                                                                      # sampled
                if step % a.period == 0:
                    work.wait()
                    f = buf.double().cpu().numpy()
                    last_snap, last_snap_step = f / f.sum(-1, keepdims=True), step
                if last_snap is not None:
                    apply(last_snap, last_snap_step, step)
            flush_log()

        if step % 10 == 0 or step == steps - 1:                                        # host syncs only every 10 steps
            lm_v = float(lm.detach())
            rows.append(dict(step=step, domain=dom, lm_loss=lm_v))
        if (step + 1) % 50 == 0:
            if use_cuda:
                torch.cuda.synchronize()
            now = time.perf_counter()
            ms_hist.append((now - t_win) * 1e3 / 50)
            t_win = now
        if (step + 1) % a.eval_every == 0 or step == steps - 1:
            flush_log(False)
            dist.barrier()
            if rank == 0:
                ev = dict(step=step + 1, tokens=(step + 1) * tok_per_step)
                for nm in ("fw", "wiki"):
                    vl, vlf = evaluate(model, corp[nm][1], S, a.eval_windows, dev)
                    ev[f"{nm}_loss"], ev[f"{nm}_ppl"] = vl, math.exp(vl)
                    ev[f"{nm}_maxvio"] = float(M.maxvio(vlf).mean())
                evals.append(ev)
                ld = load_h[:step + 1]
                mv = np.nanmean([M.maxvio(l).mean() for l in ld[-50:] if not np.isnan(l).any()])
                log(f"  step {step+1}/{steps} loss={np.mean([r['lm_loss'] for r in rows[-5:]]):.3f} maxvio={mv:.3f} "
                    f"fw_ppl={ev['fw_ppl']:.1f} wiki_ppl={ev['wiki_ppl']:.1f} "
                    f"{(np.mean(ms_hist[-5:]) if ms_hist else float('nan')):.0f}ms/step")
            dist.barrier()
    flush_log(False)
    wall = time.perf_counter() - t_start

    # ---- bias consistency across ranks (async makes apply-times rank-dependent) ----
    b0 = torch.tensor(ctrl.b, device=dev, dtype=torch.float32)
    bs = [torch.zeros_like(b0) for _ in range(world)]
    dist.all_gather(bs, b0)
    bias_div = float(max((bs[0] - b).abs().max() for b in bs[1:])) if world > 1 else 0.0

    if rank == 0:
        ok = ~np.isnan(load_h[:, 0, 0])
        mvs = np.array([M.maxvio(l).mean() if k else np.nan for l, k in zip(load_h, ok)])
        st = np.array([r["staleness"] for r in stale_rows], float) if stale_rows else np.array([np.nan])
        cm = np.array([r["comm_ms"] for r in stale_rows], float) if stale_rows else np.array([np.nan])
        segs = M.segment_summary(np.nan_to_num(load_h, nan=1.0 / E), bias_h, bounds, thr=0.25, tail=0.3,
                                 capacity_factor=a.capacity_factor)
        warm = ms_hist[1:] if len(ms_hist) > 2 else ms_hist
        ms = float(np.mean(warm)) if warm else float("nan")
        fin = evals[-1]
        drops = [M.drop_frac(l, a.capacity_factor).mean() for l, k in zip(load_h, ok) if k]
        summ = dict(name=name, ctrl=a.ctrl, telemetry=a.telemetry, period=a.period, min_lag=a.min_lag,
                    ballast_mb=a.ballast_mb, d_hat=a.d_hat, schedule=a.schedule, seed=a.seed, world=world, preset=a.preset,
                    tokens=steps * tok_per_step, steps=steps, params_total=pc["total"], params_active=pc["active"],
                    final_fw_ppl=fin["fw_ppl"], final_wiki_ppl=fin["wiki_ppl"],
                    mean_maxvio=float(np.nanmean(mvs)), tail_maxvio=float(np.nanmean(mvs[-max(1, steps // 5):])),
                    mean_drop=float(np.mean(drops)), max_maxvio_max=float(np.nanmax([M.maxvio(l).max() for l in load_h[ok]])),
                    flip=M.sign_flip_rate(bias_h[steps // 2:]) if steps > 10 else float("nan"),
                    jitter=M.jitter(bias_h[steps // 2:]) if steps > 10 else float("nan"),
                    settle_after_shift=json.dumps([s["settle"] for s in segs[1:]]),
                    staleness_mean=float(np.nanmean(st)), staleness_median=float(np.nanmedian(st)),
                    staleness_p95=float(np.nanpercentile(st, 95)), staleness_max=float(np.nanmax(st)),
                    comm_ms_median=float(np.nanmedian(cm)), comm_ms_p95=float(np.nanpercentile(cm, 95)),
                    n_updates=len(stale_rows), bias_divergence_across_ranks=bias_div,
                    delay_mode=a.delay_mode, delay_cv=a.delay_cv, n_discarded=n_discarded,
                    step_ms=ms, tokens_per_s=tok_per_step / (ms / 1e3) if ms == ms else float("nan"), wall_s=wall,
                    peak_mem_gb=(torch.cuda.max_memory_allocated() / 2 ** 30 if use_cuda else float("nan")),
                    gpu=(torch.cuda.get_device_name(0) if use_cuda else "cpu"), torch=torch.__version__,
                    nccl=(".".join(map(str, torch.cuda.nccl.version())) if use_cuda else "gloo"),
                    host=platform.node(), capacity_factor=a.capacity_factor, d_model=cfg.d, n_layer=L, n_expert=E)
        for fn, rr in (("stale.csv", stale_rows), ("evals.csv", evals), ("steps.csv", rows)):
            if rr:
                with open(os.path.join(a.out, fn), "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rr[0]))
                    w.writeheader()
                    w.writerows(rr)
        np.savez_compressed(os.path.join(a.out, "hist.npz"), load=load_h, bias=bias_h, bounds=np.array(bounds))
        with open(os.path.join(a.out, "summary.json"), "w") as f:
            json.dump(summ, f, indent=1)
        log(f"[{name}] done: fw_ppl={summ['final_fw_ppl']:.2f} tail_maxvio={summ['tail_maxvio']:.3f} "
            f"staleness mean/med/p95/max={summ['staleness_mean']:.1f}/{summ['staleness_median']:.0f}/"
            f"{summ['staleness_p95']:.0f}/{summ['staleness_max']:.0f} comm_ms_med={summ['comm_ms_median']:.2f} "
            f"{summ['step_ms']:.0f}ms/step bias_div={bias_div:.2e}")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
