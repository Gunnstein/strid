# -*- coding: utf-8 -*-
"""Output-only modal identification with strid.

Simulates the accelerations of a shear frame under random loading, identifies
the modes from the noisy measurements with covariance driven stochastic
subspace identification, and compares them with the exact solution. The figure
is saved as `example.png` (the one shown in the README).
"""
import numpy as np
import matplotlib.pyplot as plt
import strid

rng = np.random.default_rng(1)

# Shear frame with 5 storeys and 2 % damping in the first and last mode
frame = strid.utils.ShearFrame(5, 1e3, 1e6)
r = np.arange(1, frame.n + 1)
w_true = np.array([frame.get_natural_frequency(i) for i in r])
frame.set_rayleigh_damping_matrix(w_true[[0, -1]], [.02, .02])
xi_true = np.array([frame.get_rayleigh_damping_ratio(i) for i in r])
f_true = strid.w2f(w_true)

# Measured accelerations at each floor, with 10 % measurement noise
fs = 30.
t = np.arange(0., 1200., 1/fs)
acc, _, _ = frame.simulate(t, rng.normal(size=(frame.n, t.size)))
y = acc + .1 * acc.std() * rng.normal(size=acc.shape)

# Identify the modes for a range of model orders
ssi = strid.CovarianceDrivenStochasticSID(y, fs)
modes = {}
for order in range(2, 41):
    A, C, G, R0 = ssi.perform(order, 20)
    modes[order] = strid.Mode.find_modes_from_ss(A, C, fs)

# The stabilization diagram tells the stable modes from the spurious ones.
# Click on the poles in the diagram to pick modes, the picked modes are
# available from `stabdiag.picked_modes`.
stabdiag = strid.StabilizationDiagram()
stabdiag.plot(modes)
physical = stabdiag.filter_modes(modes)
stable = stabdiag.find_stable_modes(physical)

# Here, the modes are picked without user interaction: group the stable poles
# with similar frequency, and take the median pole of the groups that are
# stable for more than half of the model orders.
poles = sorted((m for ms in stable.values() for m in ms), key=lambda m: m.f)
splits = np.flatnonzero(np.diff([m.f for m in poles]) > .1) + 1
groups = [poles[i:j] for i, j in zip([0, *splits], [*splits, len(poles)])]
picked = [sorted(g, key=lambda m: m.xi)[len(g)//2]
          for g in groups if len(g) > len(modes) / 2]

for m in picked:
    print(f"f = {m.f:.2f} Hz, xi = {m.xi:.2%}, MPC = {m.mpc:.1%}")

# Figure
ink, accent, muted = "#111111", "#e4572e", "#bbbbbb"
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 9,
    "axes.edgecolor": "#888888",
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6,
    "xtick.color": "#555555",
    "ytick.color": "#555555",
    "legend.frameon": False,
})

fig = plt.figure(figsize=(9., 6.4), layout="constrained")
gs = fig.add_gridspec(2, 2, height_ratios=[1.3, 1.], width_ratios=[1., 1.3])

# Stabilization diagram on top of the power spectral density
ax = fig.add_subplot(gs[0, :])
f, psd = ssi.psdy(return_trace=True, nperseg=2**10)
ax_psd = ax.twinx()
ax_psd.semilogy(f[1:], np.abs(psd[1:]), color=muted, lw=1.)
ax_psd.set_axis_off()
ax.set_zorder(ax_psd.get_zorder() + 1)
ax.patch.set_visible(False)
ax.plot([], [], color=muted, lw=1., label="PSD of the measurements")
for label, color, select in [
        ("Unstable pole", muted, lambda m, n: m not in stable[n]),
        ("Stable pole", accent, lambda m, n: m in stable[n])]:
    xy = [(m.f, n) for n, ms in physical.items() for m in ms if select(m, n)]
    ax.plot(*np.transpose(xy), "o", ms=3., mew=0., color=color, label=label)
ax.set(title="Stabilization diagram", xlabel="Frequency [Hz]",
       ylabel="Model order", xlim=(0., fs/2), ylim=(0., 42.))
ax.legend(loc="lower right", bbox_to_anchor=(1., 1.), ncols=3, borderaxespad=0.)

# Identified and exact frequency and damping
ax = fig.add_subplot(gs[1, 0])
ax.plot(f_true, xi_true*100, "o", ms=8., mfc="none", mec=ink, mew=1.2,
        label="Exact")
ax.plot([m.f for m in picked], [m.xi*100 for m in picked], "o", ms=4.,
        color=accent, label="Identified")
ax.set(title="Frequency and damping", xlabel="Frequency [Hz]",
       ylabel="Damping ratio [%]", ylim=(0., 3.))
ax.legend(loc="lower right")

# Identified and exact mode shapes, side by side
ax = fig.add_subplot(gs[1, 1])
floors = np.arange(frame.n + 1)
for i, m in enumerate(picked):
    q = frame.get_mode_shape(r[np.argmin(np.abs(f_true - m.f))])
    v = strid.modal_scale_factor(m.v, q) * m.v
    ax.axvline(i, color=muted, lw=1., ls="--")
    ax.plot(i + .6*np.r_[0., q], floors, color=ink, lw=1.6,
            label="Exact" if i == 0 else None)
    ax.plot(i + .6*np.r_[0., v.real], floors, "o", ms=4.5, color=accent,
            label="Identified" if i == 0 else None)
ax.set(title="Mode shapes", ylabel="Floor",
       xticks=range(len(picked)),
       xticklabels=[f"{m.f:.2f} Hz" for m in picked])
ax.grid(False)
ax.legend(loc="lower right", bbox_to_anchor=(1., 1.), ncols=2, borderaxespad=0.)

fig.savefig("example.png", dpi=150)
plt.show()
