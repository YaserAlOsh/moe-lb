"""Freeze every number used in the report. Reads result CSVs only (no training). Seeds 0-2 only; seed 10 = tuning;
runs shorter than the full 3051 steps (smoke tests) are dropped."""
import json, sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = sys.argv[1].rstrip('/') + '/results/'; OUT = sys.argv[2].rstrip('/') + '/'
N = {}
def load(f):
    d = pd.read_csv(R + f); return d[d.seed.isin([0, 1, 2]) & (d.steps == 3051)].copy()
def ms(x): return float(np.mean(x)), float(np.std(x, ddof=1))
def cell(d, **kw):
    m = np.ones(len(d), bool)
    for k, v in kw.items(): m &= (d[k] == v).values
    s = d[m].sort_values('seed'); assert len(s) == 3 and list(s.seed) == [0, 1, 2], (kw, list(s.seed)); return s
def fmt(m, s, nd=3): return f"{m:.{nd}f}$\\pm${s:.{nd}f}"
main, e64, jit = load('main/summary.csv'), load('e64/summary.csv'), load('jitter/summary.csv')
h2, hj = load('h200_2node/h200_summary.csv'), load('h200_jitter/h200_summary.csv')
CT = {'fixed': 'fixed:u=0.001', 'fixed3e-4': 'fixed:u=0.0003', 'da': 'delayaware:umax=0.001',
      'pidi16': 'pidi:k=0.003', 'idbal16': 'idbal:ki=0.001,kd=0.001', 'pidi64': 'pidi:k=0.001',
      'idbal64': 'idbal:ki=0.003,kd=0.003', 'aux': 'aux:alpha=0.01'}
# ---------- Table II: E=16 and E=64 comparison, schedule fw ----------
rows = [('Fixed rate $u{=}10^{-3}$ [DeepSeek]', 'fixed', 'fixed'), ('PID(I) [Hou]', 'pidi16', 'pidi64'),
        ('ID Balancing [Jin]', 'idbal16', 'idbal64'), ('Delay-aware (ours)', 'da', 'da')]
t2 = []
for lab, k16, k64 in rows:
    line = [lab]
    for d in (0, 4, 16):
        s = cell(main, ctrl=CT[k16], delay=d, schedule='fw'); m, sd = ms(s.tail_maxvio)
        p, ps = ms(s.final_fw_ppl); N[f'e16_{k16}_d{d}'] = dict(tail=[m, sd], ppl=[p, ps], drop=ms(s.mean_drop), seeds=list(s.tail_maxvio))
        line.append(fmt(m, sd)); 
    p, ps = N[f'e16_{k16}_d16']['ppl']; line.append(f"{p:.1f}$\\pm${ps:.1f}")
    for d in (0, 16):
        s = cell(e64, ctrl=CT[k64], delay=d, schedule='fw'); m, sd = ms(s.tail_maxvio); p, ps = ms(s.final_fw_ppl)
        N[f'e64_{k64}_d{d}'] = dict(tail=[m, sd], ppl=[p, ps], seeds=list(s.tail_maxvio)); line.append(fmt(m, sd))
    p, ps = N[f'e64_{k64}_d16']['ppl']; line.append(f"{p:.1f}$\\pm${ps:.1f}")
    t2.append(' & '.join(line) + r' \\')
open(OUT + 'tab_compare.tex', 'w').write('\n'.join(t2) + '\n')
# extra E=16 cells
for k, c, d, sch in [('fixed3e-4', CT['fixed3e-4'], 4, 'fw'), ('fixed3e-4', CT['fixed3e-4'], 16, 'fw'), ('aux', CT['aux'], 0, 'fw')]:
    s = cell(main, ctrl=c, delay=d, schedule=sch); N[f'e16_{k}_d{d}'] = dict(tail=ms(s.tail_maxvio), ppl=ms(s.final_fw_ppl), drop=ms(s.mean_drop))
s = cell(e64, ctrl=CT['aux'], delay=0, schedule='fw'); N['e64_aux_d0'] = dict(tail=ms(s.tail_maxvio), ppl=ms(s.final_fw_ppl))
N['e16_delay_penalty_fixed'] = N['e16_fixed_d16']['tail'][0] - N['e16_fixed_d0']['tail'][0]
N['e64_delay_penalty_fixed'] = N['e64_fixed_d16']['tail'][0] - N['e64_fixed_d0']['tail'][0]
N['e16_delay_penalty_da'] = N['e16_da_d16']['tail'][0] - N['e16_da_d0']['tail'][0]
N['e64_delay_penalty_da'] = N['e64_da_d16']['tail'][0] - N['e64_da_d0']['tail'][0]
# paired (same seed) differences
def paired(d, a, b, **kw):
    x, y = cell(d, ctrl=a, **kw), cell(d, ctrl=b, **kw); return [float(v) for v in (x.tail_maxvio.values - y.tail_maxvio.values)]
N['paired_e16_d16_da_minus_fixed'] = paired(main, CT['da'], CT['fixed'], delay=16, schedule='fw')
N['paired_e16_d16_da_minus_idbal'] = paired(main, CT['da'], CT['idbal16'], delay=16, schedule='fw')
N['paired_e64_d16_da_minus_fixed'] = paired(e64, CT['da'], CT['fixed'], delay=16, schedule='fw')
N['paired_e64_d16_da_minus_idbal'] = paired(e64, CT['da'], CT['idbal64'], delay=16, schedule='fw')
# ---------- shift schedule ----------
SH = 'fw:0.4,wiki:0.3,fw:0.3'; t5 = []
for lab, k in [('Fixed $10^{-3}$', 'fixed'), ('Fixed $3{\\cdot}10^{-4}$', 'fixed3e-4'), ('PID(I)', 'pidi16'), ('ID Bal.', 'idbal16'), ('Delay-aware', 'da')]:
    s = cell(main, ctrl=CT[k], delay=16, schedule=SH); m, sd = ms(s.tail_maxvio)
    ev = [json.loads(v) for v in s.settle_after_shift]; settled = sum(x is not None for e in ev for x in e)
    N[f'shift_d16_{k}'] = dict(tail=[m, sd], settled=settled, events=6, settle=ev)
    t5.append(f"{lab} & {fmt(m, sd)} & {settled}/6 \\\\")
open(OUT + 'tab_shift.tex', 'w').write('\n'.join(t5) + '\n')
# ---------- ablations, E=16 d=16 fw ----------
ab = [('Delay-aware, bound $10^{-3}$ (final)', 'delayaware:umax=0.001'), ('\\quad no deadband', 'delayaware:umax=0.001,hi=0.0,lo=0.0'),
      ('\\quad $\\eta=0.25$', 'delayaware:umax=0.001,eta=0.25'), ('\\quad $\\eta=0.9$', 'delayaware:umax=0.001,eta=0.9'),
      ('\\quad bound $3{\\cdot}10^{-4}$', 'delayaware:umax=0.0003'), ('\\quad bound $3{\\cdot}10^{-3}$', 'delayaware:umax=0.003'),
      ('\\quad bound $5{\\cdot}10^{-3}$ (first version)', 'delayaware'), ('\\quad bound $5{\\cdot}10^{-3}$, no Smith', 'delayaware:smith=false'),
      ('Fixed $u=3{\\cdot}10^{-4}$', 'fixed:u=0.0003'), ('Fixed $u=10^{-3}$', 'fixed:u=0.001'), ('Fixed $u=3{\\cdot}10^{-3}$', 'fixed:u=0.003'), ('Fixed $u=10^{-2}$', 'fixed:u=0.01')]
t4 = []
for lab, c in ab:
    s = cell(main, ctrl=c, delay=16, schedule='fw'); m, sd = ms(s.tail_maxvio); j = s.jitter.mean() * 1e4; dr = s.mean_drop.mean() * 100
    N[f'abl_{c}'] = dict(tail=[m, sd], jitter_e4=float(j), drop_pct=float(dr), ppl=ms(s.final_fw_ppl))
    t4.append(f"{lab} & {fmt(m, sd)} & {j:.1f} & {dr:.1f} \\\\")
open(OUT + 'tab_ablation.tex', 'w').write('\n'.join(t4) + '\n')
# ---------- Table I: H200 telemetry modes ----------
t1 = []
spec = [('sync', 'fixed:u=0.001', None, 'Fixed $10^{-3}$'), ('sync', 'delayaware:umax=0.001', None, 'Delay-aware'),
        ('async', 'fixed:u=0.001', None, 'Fixed $10^{-3}$'), ('async', 'delayaware:umax=0.001', None, 'Delay-aware ($\\hat d{=}8$)'),
        ('sampled', 'fixed:u=0.0003', 0, 'Fixed $3{\\cdot}10^{-4}$'), ('sampled', 'fixed:u=0.001', 0, 'Fixed $10^{-3}$'),
        ('sampled', 'delayaware:umax=0.001', 0, 'Delay-aware ($\\hat d{=}0$)'), ('sampled', 'delayaware:umax=0.001', 8, 'Delay-aware ($\\hat d{=}8$)')]
modename = {'sync': 'Sync', 'async': 'Async, lag 8', 'sampled': 'Sampled /16'}
for mode, c, dh, lab in spec:
    kw = dict(telemetry=mode, ctrl=c)
    if dh is not None: kw['d_hat'] = dh
    s = cell(h2, **kw); m, sd = ms(s.tail_maxvio); p, ps = ms(s.final_fw_ppl); st = s.staleness_mean.mean(); sm, ss = ms(s.step_ms)
    key = f'h200_{mode}_{c}_{dh}'; N[key] = dict(tail=[m, sd], ppl=[p, ps], stale_mean=float(st), stale_p95=float(s.staleness_p95.mean()), step_ms=[sm, ss], seeds=list(s.tail_maxvio))
    t1.append(f"{modename[mode]} & {lab} & {fmt(m, sd)} & {p:.1f}$\\pm${ps:.1f} & {st:.1f} & {sm:.1f}$\\pm${ss:.1f} \\\\")
open(OUT + 'tab_h200.tex', 'w').write('\n'.join(t1) + '\n')
N['paired_h200_async_da_minus_fixed'] = paired(h2, 'delayaware:umax=0.001', 'fixed:u=0.001', telemetry='async')
N['paired_h200_sync_da_minus_fixed'] = paired(h2, 'delayaware:umax=0.001', 'fixed:u=0.001', telemetry='sync')
sy = h2[h2.telemetry == 'sync'].step_ms; asy = h2[h2.telemetry == 'async'].step_ms
N['h200_step_sync_all'] = ms(sy); N['h200_step_async_all'] = ms(asy)
sm_ = pd.read_csv(R + 'h200_2node/h200_summary.csv'); sm_ = sm_[sm_.steps < 3051]
N['h200_smoke'] = sm_[['telemetry', 'steps', 'staleness_mean', 'staleness_p95', 'staleness_max', 'comm_ms_median', 'step_ms']].to_dict('records')
# ---------- Table III: variable delay ----------
t3 = []; SIM = pd.read_csv(R + 'jitter_sim/delay_sim.csv')
N['sim_cols'] = list(SIM.columns)
for lab, df, dm, dmean in [('2$\\times$H200', hj, 'jitter', 8), ('2$\\times$H200', hj, 'loaddep', 8), ('2$\\times$H200', h2, 'fixed', 8),
                           ('5070 Ti', jit, 'jitter', 16), ('5070 Ti', jit, 'loaddep', 16), ('5070 Ti', main, 'fixed', 16)]:
    vals = []; ages = []
    for k, c in [('fixed', 'fixed:u=0.001'), ('da', 'delayaware:umax=0.001'), ('idbal', 'idbal:ki=0.001,kd=0.001')]:
        if df is hj:
            s = cell(hj, ctrl=c, delay_mode=dm) if dm != 'fixed' else None
        elif df is h2:
            s = cell(hj, ctrl=c, delay_mode='fixed') if k == 'idbal' else cell(h2, ctrl=c, telemetry='async')
        elif df is jit:
            s = cell(jit, ctrl=c, delay_mode=dm)
        else:
            s = cell(main, ctrl=c, delay=16, schedule='fw')
        m, sd = ms(s.tail_maxvio); vals.append(fmt(m, sd))
        a = s['staleness_mean'] if 'staleness_mean' in s else (s['age_mean'] if 'age_mean' in s and dm != 'fixed' else pd.Series([dmean] * 3))
        ages.append(float(a.mean())); N[f'var_{lab[:3]}_{dm}_{k}'] = dict(tail=[m, sd], age_mean=float(a.mean()), ppl=ms(s.final_fw_ppl))
    agestr = '/'.join(f'{x:.0f}' for x in ages) if max(ages) - min(ages) >= 0.5 else f'{ages[0]:.1f}'
    t3.append(f"{lab} & {dm} & {dmean} & {agestr} & " + ' & '.join(vals) + r' \\')
open(OUT + 'tab_vardelay.tex', 'w').write('\n'.join(t3) + '\n')
json.dump(N, open(OUT + 'report_numbers.json', 'w'), indent=1, default=float)
# ---------- Figure: delay sweep (E=16) + E=64 ----------
plt.rcParams.update({'font.size': 7, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.9), gridspec_kw=dict(width_ratios=[3, 2]))
col = {'fixed': '#d55e00', 'pidi': '#999999', 'idbal': '#009e73', 'da': '#0072b2', 'fixed3e-4': '#e69f00'}
lab = {'fixed': 'fixed $10^{-3}$', 'fixed3e-4': 'fixed $3{\\cdot}10^{-4}$', 'pidi': 'PID(I)', 'idbal': 'ID Bal.', 'da': 'delay-aware'}
for k, k16, mk in [('fixed', 'fixed', 'o'), ('pidi', 'pidi16', 'v'), ('idbal', 'idbal16', 's'), ('da', 'da', 'D')]:
    m = [N[f'e16_{k16}_d{d}']['tail'][0] for d in (0, 4, 16)]; s = [N[f'e16_{k16}_d{d}']['tail'][1] for d in (0, 4, 16)]
    ax[0].errorbar([0, 4, 16], m, s, color=col[k], marker=mk, ms=3, lw=1, capsize=2, label=lab[k])
ax[0].set_xticks([0, 4, 16]); ax[0].set_xlabel('imposed delay $d$ (steps)'); ax[0].set_ylabel('tail MaxVio'); ax[0].set_title('E=16, RTX 5070 Ti', fontsize=7)
ax[0].set_ylim(0.12, 0.42); ax[0].legend(fontsize=5.5, frameon=False, loc='upper left')
for k, k64, mk in [('fixed', 'fixed', 'o'), ('pidi', 'pidi64', 'v'), ('idbal', 'idbal64', 's'), ('da', 'da', 'D')]:
    m = [N[f'e64_{k64}_d{d}']['tail'][0] for d in (0, 16)]; s = [N[f'e64_{k64}_d{d}']['tail'][1] for d in (0, 16)]
    ax[1].errorbar([0, 16], m, s, color=col[k], marker=mk, ms=3, lw=1, capsize=2)
ax[1].set_xticks([0, 16]); ax[1].set_xlabel('imposed delay $d$'); ax[1].set_title('E=64, H200', fontsize=7); ax[1].set_ylim(0.20, 0.30)
for a in ax: a.grid(alpha=.25, lw=.4)
fig.tight_layout(pad=0.3); fig.savefig(OUT + 'fig_sweep.pdf'); print('ok')
# ---------- compact shift table (4-page version): d=0 and d=16, FW + Wiki PPL ----------
t6 = []
SHR = [('Aux loss', 'aux', 0), ('Fixed $10^{-3}$', 'fixed', 0), ('ID Bal.', 'idbal16', 0), ('Delay-aware', 'da', 0),
       ('Fixed $10^{-3}$', 'fixed', 16), ('Fixed $3{\\cdot}10^{-4}$', 'fixed3e-4', 16), ('PID(I)', 'pidi16', 16), ('ID Bal.', 'idbal16', 16), ('Delay-aware', 'da', 16)]
for lab, k, d in SHR:
    s = cell(main, ctrl=CT[k], delay=d, schedule=SH); m, sd = ms(s.tail_maxvio)
    ev = [json.loads(v) for v in s.settle_after_shift]; settled = sum(x is not None for e in ev for x in e)
    fp, _ = ms(s.final_fw_ppl); wp, _ = ms(s.final_wiki_ppl)
    N[f'shift2_d{d}_{k}'] = dict(tail=[m, sd], settled=settled, fw_ppl=fp, wiki_ppl=wp)
    t6.append(f"{d} & {lab} & {fmt(m, sd)} & {settled}/6 & {fp:.1f} & {wp:.1f} \\\\")
open(OUT + 'tab_shift2.tex', 'w').write('\n'.join(t6) + '\n')
sh = main[main.schedule == SH]; N['shift_suite_step_ms'] = [float(sh.step_ms.min()), float(sh.step_ms.max())]
N['shift_suite_step_by_ctrl'] = sh.groupby('ctrl').step_ms.mean().round(1).to_dict()
json.dump(N, open(OUT + 'report_numbers.json', 'w'), indent=1, default=float)
