"""Schémas annotés (coupe + vue en plan) qui suivent les valeurs saisies."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon

CONC, WATER, DARK = "#b8b8b8", "#7fb8e6", "#1f5f99"


def _dim(ax, x, z0, z1, text, color="k", side=1, fs=9):
    """Flèche de cote verticale avec étiquette."""
    ax.annotate("", xy=(x, z1), xytext=(x, z0), arrowprops=dict(arrowstyle="<->", color=color, lw=1.2))
    ax.text(x + side * 0.4, (z0 + z1) / 2, text, color=color, fontsize=fs, va="center",
            ha="left" if side > 0 else "right", bbox=dict(fc="white", ec="none", alpha=.8, pad=1))


def _level(ax, x0, x1, z, text, color="k", ha="left"):
    ax.plot([x0, x1], [z, z], color=color, lw=1, ls="--")
    ax.text(x0 if ha == "left" else x1, z, " " + text + " ", color=color, fontsize=9, va="bottom", ha=ha)


def spillway_figure(Zc, Zdam, Zt, Hd, H, nb, bay, blocked):
    level = Zc + H
    fig, (ax, ap) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw=dict(width_ratios=[2.3, 1]))
    # --- coupe : profil Creager y = 0.5 x^1.85 / Hd^0.85
    xs = np.linspace(0, Hd * 1.53, 40)
    zs = Zc - 0.5 * xs ** 1.85 / Hd ** 0.85
    xe = xs[-1] + (zs[-1] - Zt) / 1.33
    prof = list(zip(xs, zs)) + [(xe, Zt)]
    base = Zt - 0.12 * (Zdam - Zt)
    body = [(-9, base), (-9, Zdam), (-4, Zdam), (-4, Zc), (0, Zc)] + prof[1:] + [(xe + 6, Zt), (xe + 6, base)]
    ax.add_patch(Polygon(body, fc=CONC, ec="k", lw=1.2, zorder=3))
    ax.add_patch(Rectangle((-24, Zt - 0.12 * (Zdam - Zt)), 15, level - base, fc=WATER, ec="none", zorder=1))
    ax.add_patch(Rectangle((-4, Zc), 4, level - Zc, fc=WATER, ec="none", zorder=1))
    ax.plot([-24, -9], [level, level], color=DARK, lw=2, zorder=4)
    ax.plot([-4, 0], [level, level], color=DARK, lw=2, zorder=4)
    ax.text(-23.5, level - 0.05 * (Zdam - Zt), f"niveau retenue = {level:.1f}", color=DARK, fontsize=9, va="top")
    ax.set_xlim(-25, xe + 7)
    ax.set_ylim(base - 0.03 * (Zdam - Zt), max(Zdam, level) + 0.18 * (Zdam - Zt))
    _level(ax, -9, xe + 6, Zdam, f"Zdam = {Zdam:.1f}", "k", "right")
    _level(ax, -4, xe + 6, Zc, f"Zc crête = {Zc:.1f}", "k", "right")
    _level(ax, xe, xe + 6, Zt, f"Zt = {Zt:.1f}", "k", "right")
    _dim(ax, 0.8, Zc, level, f"H = {H:.2f} m", DARK)
    _dim(ax, -6.5, min(level, Zdam), max(level, Zdam), "", "green" if Zdam > level else "red")
    ax.text(-6.5, Zdam + 0.03 * (Zdam - Zt), f"revanche = {Zdam - level:.2f} m", ha="center", va="bottom", fontsize=9,
            color="green" if Zdam > level else "red")
    _dim(ax, xe + 4, Zt, Zc, "chute\n(Zc − Zt)", "gray", side=-1)
    ax.text(Hd * 1.6, Zc - 0.9 * Hd - 0.12 * (Zdam - Zt), "profil Creager (forme selon Hd)", fontsize=8, color="dimgray", rotation=-35)
    ax.annotate("Hd = " + f"{Hd:.1f} m", xy=(0, Zc), xytext=(-22, Zc - 0.35 * (Zdam - Zt)), fontsize=9,
                arrowprops=dict(arrowstyle="->", color="gray"), color="dimgray")
    ax.set_title("Coupe en travers du déversoir"); ax.set_ylabel("Cote (m NGF)")
    ax.set_xticks([]); ax.grid(axis="y", alpha=.2)
    # --- vue en plan : travées / piles
    pier = 0.12 * bay
    W = nb * bay + (nb - 1) * pier
    for i in range(nb):
        x0 = i * (bay + pier)
        bad = i >= nb - blocked
        ap.add_patch(Rectangle((x0, 0), bay, 10, fc="#f4b6b6" if bad else WATER, ec="k", hatch="///" if bad else None))
        ap.text(x0 + bay / 2, 5, "bloquée" if bad else "ouverte", rotation=90, ha="center", va="center", fontsize=8)
        if i < nb - 1:
            ap.add_patch(Rectangle((x0 + bay, 0), pier, 10, fc=CONC, ec="k"))
    ap.annotate("", xy=(0, -1.5), xytext=(bay, -1.5), arrowprops=dict(arrowstyle="<->"))
    ap.text(bay / 2, -3.2, f"{bay:.0f} m", ha="center", fontsize=9)
    ap.annotate("", xy=(0, 11.5), xytext=(W, 11.5), arrowprops=dict(arrowstyle="<->"))
    ap.text(W / 2, 12.3, f"L ouverte = {(nb - blocked) * bay:.0f} m", ha="center", fontsize=9)
    ap.set_xlim(-2, W + 2); ap.set_ylim(-5, 15); ap.set_aspect("equal"); ap.axis("off")
    ap.set_title("Vue en plan (travées et piles)")
    fig.tight_layout()
    return fig


def gate_figure(a, b, Zs, Zup, Zdn, y1, Cc=0.61):
    h0, hd = Zup - Zs, max(Zdn - Zs, 0)
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    top = Zup + 0.25 * h0
    ax.add_patch(Rectangle((-14, Zs - 0.12 * h0), 34, 0.12 * h0, fc=CONC, ec="k", zorder=3))  # radier
    ax.add_patch(Rectangle((-14, Zs), 14, h0, fc=WATER, ec="none", zorder=1))  # amont
    L = 4 + 2.5 * a
    jet = [(0, Zs), (0, Zs + a), (L, Zs + y1), (L, Zs)]
    ax.add_patch(Polygon(jet, fc=DARK, ec="none", zorder=2, alpha=.85))
    if hd > 0:
        ax.add_patch(Rectangle((L, Zs), 20 - L, hd, fc=WATER, ec="none", zorder=1, alpha=.8))
    ax.add_patch(Rectangle((-0.3, Zs + a), 0.3, top - Zs - a, fc="#555", ec="k", zorder=4))  # vanne
    ax.plot([-14, 0], [Zup, Zup], color=DARK, lw=2, zorder=4)
    if hd > 0:
        ax.plot([L, 20], [Zdn, Zdn], color=DARK, lw=2, zorder=4)
    ax.set_xlim(-14, 20); ax.set_ylim(Zs - 0.12 * h0, top)
    _level(ax, -14, -1, Zs, f"Zs seuil = {Zs:.1f}", "k", "left")
    _dim(ax, -12.3, Zs, Zup, f"h0 = {h0:.2f} m\n(Zup = {Zup:.1f})", DARK, side=1)
    box = dict(fc="white", ec="darkred", alpha=.95, pad=2)
    ax.annotate(f"a = {a:.2f} m (ouverture)", xy=(0.0, Zs + a / 2), xytext=(1.5, Zs + 0.22 * h0), fontsize=9,
                color="k", bbox=dict(fc="white", ec="k", pad=2), arrowprops=dict(arrowstyle="->", color="k"))
    ax.annotate(f"y1 = Cc·a = {y1:.2f} m\n(jet contracté)", xy=(L, Zs + y1 / 2), xytext=(5.5, Zs + 0.12 * h0 + 0.02),
                fontsize=9, color="darkred", bbox=box, arrowprops=dict(arrowstyle="->", color="darkred"))
    if hd > 0:
        _dim(ax, 17, Zs, Zdn, f"hd = {hd:.2f} m\n(Zdn = {Zdn:.1f})", DARK, side=-1)
    ax.text(0.5, top - 0.03 * h0, f"vanne plane, largeur b = {b:.1f} m", va="top", fontsize=9, color="#333", zorder=5)
    ax.set_title("Coupe longitudinale sous la vanne"); ax.set_ylabel("Cote (m NGF)"); ax.set_xticks([])
    fig.tight_layout()
    return fig
