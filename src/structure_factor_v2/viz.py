"""plot (point sets) and plot_structure_factor."""

from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from .config import configurable, get_config
from .structurefactor import certify_no_bragg, structure_factor_and_average


def _show_or_return(fig, axes, return_fig: bool):
    plt.tight_layout()
    if return_fig:
        return fig, axes
    plt.show()
    return None


@configurable
def plot(
    points: NDArray,
    auto_zoom: bool = False,
    max_points: int = 30_000,
    ax: plt.Axes | None = None,
    return_fig: bool = False,
    **scatter_kw,
) -> tuple[plt.Figure, plt.Axes] | None:
    """
    Scatter plot of a point set (N, D), or (N, K, D) flattened. Only the first 3 coordinates
    are shown (a 3D plot if D >= 3).

    auto_zoom : show a random sub-box holding aboutmax_points points.
    ax : existing axes (with projection="3d" for 3D data). Otherwise a new figure of
         config.plot.figsize.
    return_fig : return (fig, ax) instead of calling plt.show().
    **scatter_kw : forwarded to ax.scatter (color, s, alpha...).
    
    cfg : Config or None. Settings for this call instead of the global `config` (see `config`).
    """
    pts = np.asarray(points).reshape(-1, np.asarray(points).shape[-1])
    D = min(pts.shape[-1], 3)
    pts = pts[:, :D]

    if auto_zoom and len(pts) > max_points:
        # keep a random sub-box holding ~max_points points
        unit = (pts - pts.min()) / (pts.max() - pts.min())
        zoom = (max_points / len(pts)) ** (1.0 / D)
        lo = (1 - zoom) * np.random.rand(D)
        pts = pts[((lo <= unit) & (unit <= lo + zoom)).all(axis=1)]

    kw = dict(s=30_000 / len(pts), color="black")
    kw.update(scatter_kw)

    if ax is None:
        fig = plt.figure(figsize=get_config().plot.figsize)
        if D == 2:
            ax = fig.add_subplot(111)
        else:
            ax = fig.add_subplot(111, projection="3d")
    else:
        fig = ax.get_figure()

    if D == 2:
        ax.scatter(pts[:, 0], pts[:, 1], **kw)
    else:
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], **kw)

    ax.set_axis_off()
    return _show_or_return(fig, ax, return_fig)


@configurable
def plot_structure_factor(
    points: NDArray,
    trust_boundary: bool | str = True,
    detect_peaks: str = "partial",
    ax: plt.Axes | None = None,
    return_fig: bool = False,
    title: str = None,
    **plot_kw,
) -> tuple[plt.Figure, plt.Axes] | None:
    """
    Log-log plot of the radially averaged structure factor S(k) of points in [0, 1)^D.

    S is estimated by the scattering intensity on the integer wave vectors up to 2 N^(1/D);
    k is normalised so that k = 1 is the inter-particle wave number N^(1/D). Raw values are
    shown in grey, their smoothed radial average as a curve. Every mode of the cube
    |n|_inf <= N^(1/D) is computed, then the even modes up to 2 N^(1/D),
    and so on (see `structure_factor`). For an order-alpha hyperuniform
    pattern S(k) ~ k^alpha at small k.

    Parameters
    ----------
    points : (N, D) array in the unit cube.
    trust_boundary : True, False or "both".
        True: plain estimate on the full cube, for eg patterns that are periodic.
        False: The estimate is debiased with a Kaiser taper.
                Compensate potential boundary effects.
        "both": plot both plain estimator and kaiser-tapered one.
    detect_peaks : "off", "partial" or "full", whether to add the bragg peak-detector layer:
        S >= threshold * local_S get grey, S >= threshold get red (config.bragg.threshold).
        "partial" is instant (just visualy highlights the peaks among the already computed modes),
        "full" may be slow in high D but will find any bragg peak in the exhaustive
        cube |n|_inf <= N^(1/D).
    ax, return_fig : draw on existing axes; return (fig, ax) instead of showing.
    title : default depends on trust_boundary.
    **plot_kw : forwarded to ``ax.loglog``.

    cfg : Config or None. Settings for this call instead of the global `config` (see `config`).
    """
    pts = np.asarray(points).reshape(-1, np.asarray(points).shape[-1])
    N, D = pts.shape

    if detect_peaks not in ("off", "partial", "full"):
        raise ValueError(f"detect_peaks must be 'off', 'partial' or 'full', got {detect_peaks!r}")


    if isinstance(trust_boundary, str):
        if trust_boundary != "both":
            raise ValueError("trust_boundary must be True, False or 'both'")
        modes = [True, False]
        both = True
    else:
        modes = [bool(trust_boundary)]
        both = False

    # --- Axes setup ---
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(7, 5))
    else:
        fig = ax.get_figure()

    ax.set_axisbelow(True)
    ax.grid(True, which="both", alpha=0.4, zorder=0)
    ax.set_xscale("log")
    ax.set_yscale("log")

    for trust in modes:
        # --- Compute structure factor and averages ---
        k, S, kgroup, Sgroup, bigS, braggS = structure_factor_and_average(pts, trust)
        S = S.clip(min=Sgroup.min()) #very small values would artificially distort the log log plot

        # --- Scatter (raw values) ---
        # single mode: neutral grays; 'both': same hue as the smoothed curve,
        # bluish gray (trusted, tab:blue) / orangish gray (tapered, tab:orange)
        if not both:
            c_light, c_dark = "lightgray", "lightgray"
        elif trust:
            c_light, c_dark = "#b8c4d0", "#b8c4d0"
        else:
            c_light, c_dark = "#d8c7b6", "#d8c7b6"
        # display only: at most config.plot.max_display raw values, every peak kept
        peak = bigS | braggS
        rest = np.flatnonzero(~peak)
        n_rest = max(0, get_config().plot.max_display - int(peak.sum()))
        if len(rest) > n_rest:
            rest = np.random.default_rng(0).choice(rest, n_rest, replace=False)
        shown = np.zeros(len(k), dtype=bool)
        shown[rest] = True
        shown |= peak
        ax.scatter(k[shown], S[shown], s=5, color=c_light, alpha=0.6, zorder=2)
        if detect_peaks in ("partial", "full"):
            ax.scatter(k[bigS], S[bigS], s=10, color=c_dark, alpha=1.0, zorder=2)
            if np.any(braggS):
                ax.scatter(k[braggS], S[braggS], s=30, color="red", alpha=1.0, zorder=2, label = f"S >= {get_config().bragg.threshold:g}")

        # --- Smoothed curve ---
        curve_kw = {"color": "tab:blue", "zorder": 3, "label": None,
                    "marker": "o", "markersize": 2, "linewidth": 2}
        curve_kw.update(plot_kw)
        if both:
            curve_kw["label"] = "boundary trusted" if trust else "Kaiser taper"
            if not trust:
                curve_kw["color"] = "tab:orange"
                curve_kw["zorder"] = 4
        ax.loglog(kgroup, Sgroup, **curve_kw)

    # --- Full Bragg detection on |n|_inf <= N^(1/D), when the orbits only sample it ---
    # (D <= max_exhaustive_D: every mode of the cube is already computed above)
    if detect_peaks == "full" and D > get_config().wave_vectors.max_exhaustive_D:
        if get_config().bragg.full_warning and N >= 50_000 and D >= 7:
            warnings.warn("plot_structure_factor: full detect_peaks activated, might be slow. "
                          "Silence with config.bragg.full_warning = False.",
                          RuntimeWarning, stacklevel=3)
        _, _, kint, S_exact = certify_no_bragg(pts)
        peak = S_exact >= get_config().bragg.threshold
        if np.any(peak):
            ax.scatter(np.sqrt((kint[peak] ** 2).sum(axis=1)) / N ** (1.0 / D), S_exact[peak],
                       s=30, color="red", alpha=1.0, zorder=2,
                       label=f"S >= {get_config().bragg.threshold:g}")

    if ax.get_legend_handles_labels()[1]:
        ax.legend(loc="upper left")   # loc="best" is slow with many points

    # --- Reference lines and axis limits (only when we own the figure) ---
    if own_fig:
        ax.axvline(1, color="green", linewidth=2, alpha=0.2, zorder=1)
        ax.axhline(1, color="green", linewidth=2, alpha=0.2, zorder=1)
        ax.set_xlim(right=get_config().plot.k_right)
        ax.set_xlabel(r"$k$")
        ax.set_ylabel(r"$S(k)$")

    if both:
        default_title = "Structure factor (log-log): boundary trusted vs Kaiser taper"
    elif not modes[0]:
        default_title = "Structure factor (log-log, Kaiser taper)"
    else:
        default_title = "Structure factor (log-log, scattering intensity)"
    ax.set_title(title or default_title)
    return _show_or_return(fig, ax, return_fig)