"""Analytical hydraulics: Creager spillway rating curve, gate flow, toe depth."""
import numpy as np
from scipy.optimize import brentq

G = 9.81


def spillway_Q(H, L_open, n_piers, Hd, C0=2.2, Kp=0.01, Ka=0.1):
    """Q = C * Le * H^1.5, with C varying with H/Hd and pier contraction on Le."""
    H = np.maximum(H, 1e-6)
    C = C0 * (H / Hd) ** 0.12
    Le = np.maximum(L_open - 2 * (n_piers * Kp + Ka) * H, 0.0)
    return C * Le * H ** 1.5


def head_for_Q(Q, L_open, n_piers, Hd, **kw):
    """Charge H telle que Q(H) = Q. Q(H) n'est monotone que jusqu'à H = 0,6·L/k
    (au-delà, la contraction latérale annule la longueur utile) : on borne la recherche."""
    k = 2 * (n_piers * kw.get("Kp", 0.01) + kw.get("Ka", 0.1))
    Hmax = min(60.0, 0.6 * L_open / k) if k > 0 else 60.0
    f = lambda H: spillway_Q(H, L_open, n_piers, Hd, **kw) - Q
    if f(Hmax) < 0:
        raise ValueError("La capacité maximale du déversoir est inférieure au débit demandé.")
    return brentq(f, 1e-3, Hmax)


def toe_depth(q, E):
    """Supercritical depth h1 at the toe from energy: q = h*sqrt(2g(E-h))."""
    hc = (q ** 2 / G) ** (1 / 3)
    if E < 1.5 * hc:
        return None
    return brentq(lambda h: h * np.sqrt(2 * G * (E - h)) - q, 1e-4, hc)


def gate_flow(a, b, h0, hd, Cc=0.61):
    """Flow under a vertical gate. Returns Q, regime, y1 (vena contracta), Fr1, y2."""
    y1 = Cc * a
    if y1 >= h0:
        return 0.0, "ouverte (pas de contrôle)", y1, 0.0, 0.0
    Q_free = Cc * a * b * np.sqrt(2 * G * (h0 - y1))
    v1 = Q_free / (b * y1)
    fr1 = v1 / np.sqrt(G * y1)
    y2 = 0.5 * y1 * (np.sqrt(1 + 8 * fr1 ** 2) - 1)
    if hd > y2 and h0 > hd:
        Q = Cc * a * b * np.sqrt(2 * G * (h0 - hd))
        return Q, "noyé", y1, fr1, y2
    return Q_free, "libre", y1, fr1, y2


def jump_position_1d(q, h1, h_tail, n=0.015, xmax=500.0):
    """Position théorique du ressaut dans un canal rectangulaire large et horizontal.
    Profil torrentiel h(x) (écoulement graduellement varié, frottement de Manning) intégré depuis h1,
    jusqu'à ce que la hauteur conjuguée de Bélanger de h(x) égale le tirant d'eau aval.
    Retourne (x_j, statut) avec statut 'noye', 'dans_le_bassin' ou 'repousse'."""
    from scipy.integrate import solve_ivp
    conj = lambda h: 0.5 * h * (np.sqrt(1 + 8 * q ** 2 / (G * h ** 3)) - 1)
    if h_tail >= conj(h1):
        return 0.0, "noye"
    rhs = lambda x, y: [n ** 2 * q ** 2 / y[0] ** (10 / 3) / (q ** 2 / (G * y[0] ** 3) - 1)]
    ev = lambda x, y: conj(y[0]) - h_tail
    ev.terminal = True
    s = solve_ivp(rhs, [0, xmax], [h1], events=ev, max_step=0.25)
    if len(s.t_events[0]):
        return float(s.t_events[0][0]), "dans_le_bassin"
    return None, "repousse"
