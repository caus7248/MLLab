"""Periodic heat flow with a tied, residual local-attention head."""
import numpy as np


def attention_step(u, r):
    # Equal logits on the two neighbours, all other positions masked.
    # Gather only those values instead of allocating an N x N attention map.
    attended = (np.roll(u, 1, axis=-1) + np.roll(u, -1, axis=-1)) / 2
    return u + 2 * r * (attended - u)


def fit_gain(n, r):
    """Fit one shared residual coefficient to exact PDE steps on modes 1–4."""
    theta = 2 * np.pi * np.arange(1, 5)[:, None] / n
    u = np.cos(theta * np.arange(n))
    feature = attention_step(u, 1.0) - u
    target = np.expm1(-r * theta**2) * u
    return float(np.sum(feature * target) / np.sum(feature**2))


def run(grid, ratio, steps, mode):
    """Probe an unseen Fourier mode on an even grid, including Nyquist."""
    import matplotlib.pyplot as plt

    n, r = int(grid), ratio
    k = n // 2 if mode == "nyquist" else int(mode)
    theta = 2 * np.pi * k / n
    initial = np.cos(theta * np.arange(n))
    fitted = fit_gain(n, r)
    fd = fixed = learned = initial
    amplitudes = []
    for t in range(steps + 1):
        amplitudes.append([np.dot(v, initial) / np.dot(initial, initial)
                           for v in (fixed, learned)])
        if t == steps:
            break
        fd = (1 - 2*r) * fd + r * (np.roll(fd, 1) + np.roll(fd, -1))
        fixed = attention_step(fixed, r)
        learned = attention_step(learned, fitted)

    angles = np.linspace(0, np.pi, 257)
    times = np.arange(steps + 1)
    fig, (spectrum, trace) = plt.subplots(2, 1, figsize=(7, 6), constrained_layout=True)
    spectrum.plot(angles / np.pi, np.exp(-r * angles**2), 'k:', label="Exact PDE")
    trace.plot(times, np.exp(-r * theta**2 * times), 'k:', label="Exact PDE")
    rows = []
    metrics = {"fitted_ratio": fitted, "mode": k,
               "fd_max_difference": float(np.max(np.abs(fixed - fd)))}
    for i, (name, gain, state) in enumerate([("Fixed", r, fixed), ("Fitted", fitted, learned)]):
        symbol = 1 - 4 * gain * np.sin(angles / 2)**2
        radius = max(1., abs(1 - 4 * gain))
        error = float(np.max(np.abs(state - np.exp(-r * theta**2 * steps) * initial)))
        spectrum.plot(angles / np.pi, symbol, label=name)
        trace.plot(times, np.array(amplitudes)[:, i], label=name)
        metrics[name.lower()] = dict(radius=radius, max_error=error)
        rows.append([name, f"{gain:.6g}", f"{radius:.6g}",
                     "Stable" if radius <= 1 else "Unstable", f"{error:.3g}"])
    spectrum.axhline(-1, color="gray", linestyle="--")
    spectrum.axvline(theta / np.pi, color="gray", alpha=.5)
    spectrum.set(xlabel="Frequency θ / π", ylabel="One-step gain")
    trace.set(xlabel="Step", ylabel=f"Signed amplitude · mode {k}", yscale="symlog")
    for ax in (spectrum, trace):
        ax.legend(ncol=3, fontsize=8)
        ax.grid(alpha=.2)
    return {
        "summary": f"Fixed {rows[0][3].lower()} · fitted {rows[1][3].lower()} · "
                   f"fixed vs FD max difference {metrics['fd_max_difference']:.2e}",
        "metrics": metrics,
        "table": {"headers": ["Block", "Effective r", "Spectral radius", "Stability",
                              "Final max PDE error"], "rows": rows},
        "alt": "Fourier gains and signed mode amplitudes for exact, fixed and fitted heat steps",
    }, fig
