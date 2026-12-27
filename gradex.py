"""Méthode du Gradex : de la pluie à la crue pour différentes périodes de retour T.

Idée de la méthode (Guillot et Duband, 1967) :
  1. On ajuste une loi de Gumbel aux pluies maximales annuelles ; sa pente s'appelle le GRADEX (a, en mm).
  2. Jusqu'au "point pivot" (période de retour T0, souvent 10 ans), on ajuste les débits observés.
  3. Au-delà de T0, le sol est saturé : toute pluie supplémentaire ruisselle. La droite des débits devient
     parallèle à celle des pluies : la pente vaut  r · k · abattement · a · S / (3,6 · D)  (m³/s par unité de u).
"""
import re
import numpy as np
from scipy import stats

EULER = 0.5772156649015329
T_LISTE = [2, 5, 10, 20, 50, 100, 200, 500, 1000, 5000, 10000]   # périodes de retour du tableau

# Données FICTIVES de démonstration (30 années) : pluies max annuelles (mm) et débits de pointe (m³/s)
EXEMPLE_PLUIES = [44.0, 58.2, 39.9, 47.3, 84.7, 30.3, 44.6, 43.5, 79.8, 57.7, 61.5, 35.6, 49.5, 41.8, 58.0,
                  70.3, 53.2, 90.8, 41.5, 50.0, 44.7, 62.4, 31.1, 37.9, 43.9, 73.0, 57.0, 96.6, 76.8, 47.9]
EXEMPLE_DEBITS = [226.0, 204.0, 147.0, 162.0, 309.0, 159.0, 171.0, 149.0, 259.0, 229.0, 243.0, 160.0, 172.0, 171.0,
                  217.0, 256.0, 221.0, 318.0, 181.0, 192.0, 181.0, 243.0, 97.0, 146.0, 160.0, 243.0, 204.0, 367.0,
                  249.0, 208.0]


def reduced_variate(T):
    """Variable réduite de Gumbel : u = -ln(-ln(1 - 1/T))."""
    T = np.asarray(T, dtype=float)
    return -np.log(-np.log(1.0 - 1.0 / T))


def return_period(u):
    """Opération inverse : période de retour T associée à une variable réduite u."""
    return 1.0 / (1.0 - np.exp(-np.exp(-np.asarray(u, dtype=float))))


def parse_series(text):
    """Transforme un texte copié-collé en liste de nombres (séparateurs : espace, tabulation, ; ou retour à la ligne).
    La virgule est lue comme virgule décimale ; si cela échoue, elle est lue comme séparateur."""
    for pattern in (r"[;\s]+", r"[,;\s]+"):
        tokens = [t for t in re.split(pattern, text.strip()) if t]
        try:
            return [float(t.replace(",", ".")) for t in tokens]
        except ValueError:
            continue
    raise ValueError("Impossible de lire la série : vérifiez qu'elle ne contient que des nombres.")


def plotting_positions(n, method="Hazen"):
    """Fréquences empiriques F_i des valeurs triées par ordre croissant (i = 1..n)."""
    i = np.arange(1, n + 1, dtype=float)
    if method == "Weibull":
        return i / (n + 1.0)
    if method == "Gringorten":
        return (i - 0.44) / (n + 0.12)
    return (i - 0.5) / n                      # Hazen


def gumbel_fit(x, method="Moments"):
    """Ajuste une loi de Gumbel x = x0 + a·u. Renvoie (x0, a)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 5:
        raise ValueError("Il faut au moins 5 valeurs pour ajuster une loi de Gumbel.")
    if method == "Maximum de vraisemblance":
        x0, a = stats.gumbel_r.fit(x)
    elif method == "L-moments":
        xs = np.sort(x)
        b0 = xs.mean()
        b1 = np.sum((np.arange(n) / (n - 1.0)) * xs) / n
        a = (2 * b1 - b0) / np.log(2.0)
        x0 = b0 - EULER * a
    else:                                      # méthode des moments
        a = x.std(ddof=1) * np.sqrt(6.0) / np.pi
        x0 = x.mean() - EULER * a
    return float(x0), float(a)


def analyse(pluies, debits, S, D, T0=10.0, r=1.0, k=1.0, abattement=1.0, methode="Moments",
            positions="Hazen", Q0_manuel=None, T_liste=T_LISTE):
    """Calcule le Gradex et les crues pour les périodes de retour T_liste.
    pluies : pluies max annuelles (mm) pour la durée D ; debits : débits max annuels (m³/s) ou None ;
    S : surface du bassin (km²) ; D : durée (h) ; T0 : période de retour du point pivot (ans) ;
    r : coefficient de pointe (Q de pointe / Q moyen sur D) ; k : coefficient d'écoulement après saturation ;
    Q0_manuel : débit au point pivot (m³/s) si aucune série de débits n'est fournie."""
    res = {"T": np.asarray(T_liste, dtype=float)}
    res["u"] = reduced_variate(res["T"])
    # --- pluies : droite de Gumbel et gradex
    x0p, ap = gumbel_fit(pluies, methode)
    res.update(x0p=x0p, a_pluie=ap, n_pluies=len(pluies), pluies=np.sort(np.asarray(pluies, float)))
    res["u_pluies"] = reduced_variate(1.0 / (1.0 - plotting_positions(len(pluies), positions)))
    res["P_T"] = x0p + ap * res["u"]
    # --- pente de la droite du Gradex en débit (m³/s par unité de u)
    pente = r * k * abattement * ap * S / (3.6 * D)
    res["pente_Q"] = pente
    # --- débits observés : ajustement de Gumbel jusqu'au pivot
    u0 = float(reduced_variate(T0))
    res["u0"], res["T0"] = u0, float(T0)
    if debits is not None and len(debits) >= 5:
        x0q, aq = gumbel_fit(debits, methode)
        res.update(x0q=x0q, a_debit=aq, n_debits=len(debits), debits=np.sort(np.asarray(debits, float)))
        res["u_debits"] = reduced_variate(1.0 / (1.0 - plotting_positions(len(debits), positions)))
        res["Q_gumbel"] = x0q + aq * res["u"]
        Q0 = x0q + aq * u0
    else:
        res["Q_gumbel"] = None
        Q0 = Q0_manuel
    res["Q0"] = Q0
    # --- crue : Gumbel des débits avant le pivot, droite du Gradex après
    if Q0 is None:
        res["Q"] = np.full(len(res["T"]), np.nan)
        res["methode_T"] = ["-"] * len(res["T"])
    else:
        gradex_q = Q0 + pente * (res["u"] - u0)
        if res["Q_gumbel"] is not None:
            res["Q"] = np.where(res["T"] <= T0, res["Q_gumbel"], gradex_q)
            res["methode_T"] = ["Gumbel (débits)" if t <= T0 else "Gradex" for t in res["T"]]
        else:
            res["Q"] = np.where(res["T"] >= T0, gradex_q, np.nan)
            res["methode_T"] = ["Gradex" if t >= T0 else "-" for t in res["T"]]
    return res


def crue_pour_T(res, T):
    """Débit de la crue pour une période de retour T quelconque (m³/s), ou None si non calculable."""
    if res["Q0"] is None:
        return None
    u, T0 = float(reduced_variate(T)), res["T0"]
    if T > T0 or res["Q_gumbel"] is None:
        if T < T0:
            return None
        return float(res["Q0"] + res["pente_Q"] * (u - res["u0"]))
    return float(res["x0q"] + res["a_debit"] * u)


def load_table(fichier, nom, titres=True, feuille=None):
    """Lit un fichier Excel (.xlsx, .xls) ou CSV/TXT et renvoie (DataFrame, liste des feuilles).
    Les virgules décimales sont acceptées. Les colonnes sont converties en nombres quand c'est possible."""
    import pandas as pd
    if hasattr(fichier, "seek"):
        fichier.seek(0)
    header = 0 if titres else None
    feuilles = []
    if nom.lower().endswith((".xlsx", ".xlsm", ".xls")):
        import importlib
        module = "xlrd" if nom.lower().endswith(".xls") else "openpyxl"
        try:
            importlib.import_module(module)
        except ImportError:
            raise ValueError(f"Pour lire un fichier Excel, il faut installer la bibliothèque « {module} ». "
                             f"Ouvrez un terminal et tapez : pip install {module}  puis relancez l'application "
                             "(commande streamlit run app.py). En attendant, enregistrez le fichier au format CSV "
                             "ou copiez-collez les séries.")
        xl = pd.ExcelFile(fichier)
        feuilles = xl.sheet_names
        df = xl.parse(feuille or feuilles[0], header=header, dtype=object)
    else:
        df = pd.read_csv(fichier, sep=None, engine="python", header=header, dtype=str)
    df.columns = [str(c) if titres else f"Colonne {i + 1}" for i, c in enumerate(df.columns)]
    for c in df.columns:
        conv = pd.to_numeric(df[c].astype(str).str.replace(",", ".").str.strip(), errors="coerce")
        if conv.notna().sum() >= max(3, 0.5 * df[c].notna().sum()):
            df[c] = conv
    return df, feuilles


def figure_gradex(res, T_proj=None, Q_proj=None):
    """Deux graphiques sur papier de Gumbel : (gauche) pluies et gradex ; (droite) débits et droite du Gradex."""
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.7))
    uT = reduced_variate(T_LISTE)
    uu = np.linspace(-1.3, uT[-1] + 0.3, 200)
    # ---------- (a) pluies : droite de Gumbel, la pente est le gradex
    a1.plot(res["u_pluies"], res["pluies"], "o", color="tab:blue", label="pluies observées")
    a1.plot(uu, res["x0p"] + res["a_pluie"] * uu, "b-",
            label=f"droite de Gumbel des pluies\n(pente = gradex a = {res['a_pluie']:.1f} mm)")
    y1 = res["x0p"] + res["a_pluie"] * 1.5
    a1.plot([1.5, 2.5], [y1, y1], "k--", lw=0.8)
    a1.plot([2.5, 2.5], [y1, y1 + res["a_pluie"]], "k--", lw=0.8)
    a1.text(2.6, y1 + res["a_pluie"] / 2, "a", fontsize=11, va="center")
    a1.set_ylabel("Pluie maximale annuelle (mm)")
    a1.set_title("Pluies : droite de Gumbel et gradex", fontsize=10)
    # ---------- (b) débits : Gumbel jusqu'au pivot, droite du Gradex ensuite
    if res.get("Q_gumbel") is not None:
        a2.plot(res["u_debits"], res["debits"], "o", color="tab:blue", label="débits observés")
        m = uu <= res["u0"]
        a2.plot(uu[m], res["x0q"] + res["a_debit"] * uu[m], "b-", label="droite de Gumbel des débits")
        a2.plot(uu[~m], res["x0q"] + res["a_debit"] * uu[~m], ":", color="gray", label="prolongement de Gumbel (non retenu)")
    if res["Q0"] is not None:
        m2 = uu >= res["u0"]
        a2.plot(uu[m2], res["Q0"] + res["pente_Q"] * (uu[m2] - res["u0"]), "-", color="red", lw=2.4,
                label=f"droite du Gradex\n(pente = {res['pente_Q']:.1f} m³/s par unité de u)")
        a2.plot([res["u0"]], [res["Q0"]], "k*", ms=13, label=f"point pivot (T0 = {res['T0']:.0f} ans)")
        a2.axvline(res["u0"], color="k", ls=":", lw=0.8)
        qs = res["Q"]
        a2.plot(reduced_variate(T_LISTE), qs, ".", color="darkred", ms=5)
    if T_proj and Q_proj is not None:
        a2.plot([reduced_variate(T_proj)], [Q_proj], "D", color="orange", mec="k", ms=9, zorder=5, label=f"T = {T_proj:g} ans : Q = {Q_proj:.0f} m³/s")
    a2.set_ylabel("Débit (m³/s)")
    a2.set_title("Débits : Gumbel jusqu'au pivot, puis droite du Gradex", fontsize=10)
    for a in (a1, a2):
        a.set_xticks(uT)
        a.set_xticklabels([str(t) for t in T_LISTE], fontsize=8, rotation=45)
        a.set_xlabel("Période de retour T (ans), échelle de Gumbel")
        a.grid(alpha=0.3)
        a.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    return fig
