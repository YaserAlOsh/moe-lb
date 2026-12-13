import json, sys, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
d = json.load(open(sys.argv[1])); out = sys.argv[2]
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})
r = d['results']; b = np.array([x['bytes'] for x in r]); t = np.array([x['t_med'] for x in r]) * 1e3
lo = np.array([x['t_p10'] for x in r]) * 1e3; hi = np.array([x['t_p90'] for x in r]) * 1e3
a, be = d['alpha_s'], d['beta_Bps']
fig, ax = plt.subplots(figsize=(3.5, 2.2))
ax.fill_between(b, lo, hi, color='#0072b2', alpha=.15, lw=0)
ax.loglog(b, t, 'o', ms=3, color='#0072b2', label='measured (median)')
xx = np.logspace(np.log10(b.min()), np.log10(b.max()), 200)
ax.loglog(xx, (a + xx / be) * 1e3, '-', lw=1, color='#d55e00', label=r'$\alpha$=29 µs, $\beta$=16 GB/s')
ax.axhline(d['step_ms'], ls='--', lw=.8, color='gray'); ax.text(b.min(), d['step_ms'] * 1.25, 'one training step (63 ms)', fontsize=7, color='gray')
for lab, x in [('telemetry\n384 B', 384), ('gradients\n318 MB', 318062592)]:
    y = (a + x / be) * 1e3; ax.plot(x, y, 'ks', ms=5, mfc='none'); ax.annotate(lab.replace('\n', ': ') + (' (29 µs)' if x < 1e4 else ' (19.9 ms)'), (x, y), xytext=(4, 8) if x < 1e4 else (-8, 2), textcoords='offset points', fontsize=7, ha='left' if x < 1e4 else 'right', va='bottom')
ax.set_xlabel('all-reduce message size (bytes)'); ax.set_ylabel('time (ms)'); ax.set_ylim(0.01, 200)
ax.legend(fontsize=7, frameon=False, loc='lower right'); ax.grid(alpha=.25, lw=.4)
fig.tight_layout(pad=0.2); fig.savefig(out)
