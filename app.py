import base64
from pathlib import Path
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd
from swe2d import Basin, conjugate_depth, jump_energy_loss
from schematics import spillway_figure, gate_figure
from hydraulics import spillway_Q, head_for_Q, toe_depth, gate_flow, jump_position_1d
from gradex import (analyse, crue_pour_T, figure_gradex, load_table, parse_series, T_LISTE,
                    EXEMPLE_PLUIES, EXEMPLE_DEBITS)

G = 9.81
st.set_page_config(page_title="Évacuateur de crue & bassin de dissipation", layout="wide")
HERE = Path(__file__).parent

FOND_OPACITE = 0.82   # opacité du voile sombre posé sur la photo : 0 = photo bien visible, 1 = photo invisible

# Quand le PC du visiteur est en mode clair, Streamlit affiche des couleurs claires : ce style les remplace
# par les couleurs du thème sombre, pour que l'interface soit toujours sombre.
STYLE_FORCE_SOMBRE = """
html, body, .stApp { color-scheme: dark; }
.stApp, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp li, .stApp label, .stApp span,
[data-testid="stMarkdownContainer"] *, [data-testid="stWidgetLabel"] *, [data-testid="stCaptionContainer"] *,
[data-testid="stMetric"] *, [data-testid="stExpander"] summary *, [data-baseweb="tab"] *, [data-testid="stSidebar"] *,
[data-testid="stRadio"] *, [data-testid="stCheckbox"] *, [data-testid="stHeader"] * { color: #fafafa !important; }
input, textarea, [data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="textarea"],
[data-baseweb="select"] > div, [data-testid="stNumberInput"] button, [data-testid="stFileUploader"] section,
.stButton button, .stDownloadButton button { background-color: #262730 !important; color: #fafafa !important;
                                              border-color: rgba(250,250,250,0.2) !important; }
[data-testid="stExpander"] { background-color: rgba(38,39,48,0.6) !important; border-color: rgba(250,250,250,0.2) !important; }
[data-testid="stAlert"] { background-color: rgba(38,39,48,0.92) !important; }
"""


@st.cache_data
def lire_image_base64(chemin):
    """Lit une image et la convertit en texte (base64) pour l'intégrer dans le style de la page."""
    return base64.b64encode(Path(chemin).read_bytes()).decode()


def theme_actuel():
    """Thème du visiteur : 'light', 'dark', ou None si Streamlit ne le dit pas (version ancienne)."""
    try:
        return st.context.theme.type
    except Exception:
        return None


def mettre_fond():
    """Photo de barrage en arrière-plan, sous un voile sombre semi-transparent. L'interface est toujours sombre,
    que le PC du visiteur soit en mode clair ou sombre."""
    for p in (HERE / "assets" / "fond_barrage.jpg", HERE / "fond_barrage.jpg"):
        if p.exists():
            img = lire_image_base64(str(p))
            theme = theme_actuel()
            if theme == "dark":
                force = ""                                                  # déjà sombre : rien à corriger
            elif theme == "light":
                force = STYLE_FORCE_SOMBRE                                  # clair : on force les couleurs sombres
            else:
                force = "@media (prefers-color-scheme: light) { %s }" % STYLE_FORCE_SOMBRE   # inconnu : on suit le PC
            st.markdown(f"""<style>
            .stApp {{ --voile: rgba(14,17,23,{FOND_OPACITE}); --lateral: rgba(14,17,23,0.85); --panneau: rgba(14,17,23,0.45);
                      background-image: linear-gradient(var(--voile), var(--voile)), url("data:image/jpeg;base64,{img}");
                      background-size: cover; background-position: center; background-attachment: fixed; }}
            [data-testid="stHeader"] {{ background: transparent; }}
            [data-testid="stSidebar"] {{ background-color: var(--lateral); }}
            .block-container, [data-testid="stMainBlockContainer"] {{ background-color: var(--panneau); border-radius: 12px; }}
            {force}
            </style>""", unsafe_allow_html=True)
            return


mettre_fond()   # photo de barrage en arrière-plan (semi-transparente)


def find_logo():
    """Cherche le logo dans assets/ puis à côté de app.py ; renvoie None s'il est introuvable."""
    for p in (HERE / "assets" / "logo_emsi.png", HERE / "logo_emsi.png"):
        if p.exists():
            return str(p)
    return None


LOGO = find_logo()
with st.sidebar:
    if LOGO:
        st.image(LOGO, width=280)
    st.markdown("### Projet CFD")
    st.markdown("*Dans le cadre du module « Ouvrages hydrauliques et GIRE »*")
    st.markdown("**Évacuateur de crue, vannes et bassin de dissipation**")
    st.markdown("**Réalisé par**  \nIZIKI Youness  \nANEJJAR Faissal  \nAIT BEN OUAHMAN Nouh  \nBOUHOUCH Marwa  \nZOUBAIRI Yassir")
    st.markdown("**Encadré par**  \nPr. Dr. MORABBI Ali")
    st.caption("EMSI Marrakech · Année universitaire 2026/2027")
    st.caption("Image de fond : barrage de Shasta (Californie)")
hl, hr = st.columns([1, 4])
if LOGO:
    hl.image(LOGO, width=200)
hr.title("Évacuateur de crue, vannes et bassin de dissipation")
hr.caption("Application de calcul et de simulation 2D (Saint-Venant, volumes finis, solveur HLL) · Dans le cadre du module « Ouvrages hydrauliques et GIRE »")
ss = st.session_state
ss.setdefault("report", {})
ss.setdefault("flow", {})


def gradex_tab():
    """Onglet 0 : crue de projet par la méthode du Gradex (séries copiées-collées, fichier Excel/CSV ou exemple)."""
    st.subheader("Crue de projet : méthode du Gradex")
    with st.expander("Comment fonctionne la méthode ? (explication simple)"):
        st.markdown(
            "1. On ajuste une **droite de Gumbel** aux pluies maximales annuelles. Sa pente est le **gradex** *a* (en mm).\n"
            "2. Jusqu'au **point pivot** (période de retour T0, souvent 10 ans), on utilise les **débits observés** (droite de Gumbel des débits).\n"
            "3. Au-delà de T0, le sol est saturé : toute pluie en plus devient du ruissellement. La droite des débits devient "
            "**parallèle** à celle des pluies. Sa pente vaut **r · k · abattement · a · S / (3,6 · D)** (en m³/s par unité de la variable de Gumbel).\n"
            "4. On lit sur cette droite le débit de la crue pour la période de retour voulue (100, 1000, 10 000 ans...).")
    c1, c2, c3 = st.columns(3)
    S = c1.number_input("Surface du bassin versant S (km²)", 1.0, 200000.0, 300.0, 10.0, key="gx_S")
    D = c1.number_input("Durée de référence D (h)", 0.5, 240.0, 24.0, 0.5, key="gx_D",
                        help="Durée des pluies de la série (souvent 24 h, ou le temps de concentration du bassin).")
    T0 = c2.number_input("Période de retour du point pivot T0 (ans)", 2.0, 100.0, 10.0, 1.0, key="gx_T0",
                         help="Période de retour à partir de laquelle le sol est supposé saturé (10 ans en général).")
    r = c2.number_input("Coefficient de pointe r", 1.0, 5.0, 1.0, 0.05, key="gx_r",
                        help="r = débit de pointe / débit moyen sur la durée D. Mettre 1 si les débits de la série sont déjà des débits moyens sur D.")
    k = c3.number_input("Coefficient d'écoulement k", 0.1, 1.0, 1.0, 0.05, key="gx_k",
                        help="Part de la pluie supplémentaire qui ruisselle après saturation (1 = tout).")
    kab = c3.number_input("Coefficient d'abattement", 0.3, 1.0, 1.0, 0.05, key="gx_kab",
                          help="Réduction de la pluie ponctuelle sur la surface du bassin (1 si les pluies sont déjà des pluies de bassin).")
    st.markdown("**1. Séries de données** (une valeur par année)")
    mode = st.radio("Comment fournir les séries ?", ["Copier-coller", "Fichier Excel / CSV", "Exemple de démonstration (données fictives)"],
                    horizontal=True, key="gx_mode")
    pluies, debits = None, None
    try:
        if mode == "Copier-coller":
            ca, cb = st.columns(2)
            txt_p = ca.text_area("Pluies maximales annuelles (mm)", height=170, key="gx_txt_p", placeholder="44,0\n58,2\n39,9\n...")
            txt_q = cb.text_area("Débits maximaux annuels (m³/s), facultatif", height=170, key="gx_txt_q", placeholder="226\n204\n147\n...")
            pluies = parse_series(txt_p) if txt_p.strip() else None
            debits = parse_series(txt_q) if txt_q.strip() else None
        elif mode == "Fichier Excel / CSV":
            up = st.file_uploader("Fichier .xlsx, .xls, .csv ou .txt", type=["xlsx", "xlsm", "xls", "csv", "txt"], key="gx_file")
            if up is None:
                st.info("Choisissez un fichier : une colonne de pluies (et, si possible, une colonne de débits), une ligne par année.")
                return
            titres = st.checkbox("La première ligne contient des titres de colonnes", True, key="gx_titres")
            df, feuilles = load_table(up, up.name, titres)
            if len(feuilles) > 1:
                feuille = st.selectbox("Feuille du classeur", feuilles, key="gx_feuille")
                df, _ = load_table(up, up.name, titres, feuille)
            st.dataframe(df.head(8))
            cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
            if not cols:
                st.error("Aucune colonne numérique trouvée dans ce fichier.")
                return
            cc1, cc2 = st.columns(2)
            col_p = cc1.selectbox("Colonne des pluies (mm)", cols, key="gx_col_p")
            col_q = cc2.selectbox("Colonne des débits (m³/s), facultatif", ["(aucune)"] + cols, key="gx_col_q")
            pluies = df[col_p].dropna().tolist()
            debits = df[col_q].dropna().tolist() if col_q != "(aucune)" else None
        else:
            st.warning("Données FICTIVES de démonstration (30 ans) : elles servent uniquement à tester l'outil.")
            pluies, debits = EXEMPLE_PLUIES, EXEMPLE_DEBITS
    except ValueError as e:
        st.error(str(e))
        return
    except Exception as e:                      # fichier illisible, format inattendu...
        st.error(f"Lecture impossible : {e}")
        return
    if not pluies or len(pluies) < 5:
        st.info("Fournissez au moins 5 valeurs de pluies maximales annuelles pour lancer le calcul.")
        return
    cm1, cm2 = st.columns(2)
    methode = cm1.selectbox("Méthode d'ajustement de la loi de Gumbel", ["Moments", "Maximum de vraisemblance", "L-moments"], key="gx_meth")
    positions = cm2.selectbox("Formule des fréquences empiriques (points observés)", ["Hazen", "Weibull", "Gringorten"], key="gx_pos")
    Q0 = None
    if debits is None or len(debits) < 5:
        st.info("Pas de série de débits (au moins 5 valeurs) : le débit au point pivot doit être donné à la main.")
        Q0 = st.number_input("Débit au point pivot Q(T0) (m³/s)", 1.0, 1e7, 300.0, 10.0, key="gx_Q0")
        debits = None
    try:
        res = analyse(pluies, debits, S, D, T0, r, k, kab, methode, positions, Q0)
    except ValueError as e:
        st.error(str(e))
        return
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Gradex des pluies a", f"{res['a_pluie']:.2f} mm")
    m2.metric("Années de pluie", res["n_pluies"])
    m3.metric(f"Débit au pivot (T = {T0:g} ans)", f"{res['Q0']:.0f} m³/s")
    m4.metric("Pente de la droite du Gradex", f"{res['pente_Q']:.1f} m³/s")
    st.markdown("**2. Crue de projet**")
    cp1, cp2 = st.columns([1, 2])
    T_proj = cp1.number_input("Période de retour de projet T (ans)", 2.0, 1e6, 1000.0, 50.0, key="gx_Tproj")
    Q_proj = crue_pour_T(res, T_proj)
    if Q_proj is None:
        cp2.warning("Sans série de débits, la crue n'est calculable qu'à partir du point pivot (T >= T0).")
    else:
        cp2.metric(f"Crue de période de retour {T_proj:g} ans", f"{Q_proj:.0f} m³/s")

        def utiliser():
            ss["Qd"] = float(round(Q_proj))
            ss["Qd_gradex"] = ss["Qd"]
            ss["Qd_source"] = f"Valeur issue du Gradex : T = {T_proj:g} ans"
        cp2.button("Utiliser cette crue comme crue de projet (onglet Déversoir)", on_click=utiliser, key="gx_use")
        ss.report["flood"] = dict(T=float(T_proj), Q=float(Q_proj))
    st.markdown("**3. Droite du Gradex**")
    fg = figure_gradex(res, T_proj if Q_proj is not None else None, Q_proj)
    st.pyplot(fg)
    plt.close(fg)
    tab = pd.DataFrame({"T (ans)": res["T"].astype(int), "u (Gumbel)": np.round(res["u"], 3), "Pluie P(T) (mm)": np.round(res["P_T"], 1),
                        "Gumbel des débits (m³/s)": np.round(res["Q_gumbel"], 0) if res["Q_gumbel"] is not None else np.nan,
                        "Crue retenue (m³/s)": np.round(res["Q"], 0), "Méthode": res["methode_T"]})
    st.markdown("**4. Tableau des crues**")
    st.dataframe(tab, hide_index=True)
    st.download_button("Télécharger le tableau (CSV)", tab.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
                       file_name="crues_gradex.csv", mime="text/csv", key="gx_dl")
    st.caption("Les valeurs au-delà de la période de retour des observations sont des extrapolations : à interpréter avec prudence.")

t0, t1, t2, t3, t4 = st.tabs(["0. Crue de projet (Gradex)", "1. Déversoir", "2. Vannes", "3. Bassin 2D", "4. Rapport de sécurité"])

# ---------------------------------------------------------------- 1. Spillway
with t0:
    gradex_tab()

with t1:
    st.subheader("Déversoir à profil Creager : courbe de tarage et crue de projet")
    left, right = st.columns([1, 1.7])
    with left:
        st.markdown("**Géométrie** (les schémas suivent vos valeurs)")
        Zc = st.number_input("Cote de crête du déversoir (m NGF)", value=100.0)
        Zdam = st.number_input("Cote de crête du barrage (m NGF)", value=106.0)
        Zt = st.number_input("Cote du pied du coursier (m NGF)", value=60.0)
    with left:
        nb = st.number_input("Nombre de travées", 1, 12, 4)
        bay = st.number_input("Largeur d'une travée (m)", 3.0, 30.0, 12.0)
        blocked = st.number_input("Travées bloquées (panne de vanne)", 0, int(nb) - 1, 0)
    with left:
        Hd = st.number_input("Charge de projet Hd (m)", 1.0, 15.0, 5.0)
        ss.setdefault("Qd", 1200.0)
        Qd = st.number_input("Crue de projet (m³/s)", 10.0, 500000.0, step=50.0, key="Qd")
        if ss.get("Qd_gradex") == Qd:
            st.caption(ss["Qd_source"])
    n_open = int(nb) - int(blocked)
    L_open = n_open * bay
    n_piers = max(n_open - 1, 0)
    try:
        H = head_for_Q(Qd, L_open, n_piers, Hd)
    except ValueError as e:
        st.error(str(e) + " Augmentez le nombre ou la largeur des travées.")
        st.stop()
    level = Zc + H
    free = Zdam - level
    with right:
        fg = spillway_figure(Zc, Zdam, Zt, Hd, H, int(nb), bay, int(blocked)); st.pyplot(fg); plt.close(fg)
    Hs = np.linspace(0.05, max(Zdam - Zc + 2, 1.3 * H), 200)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(spillway_Q(Hs, int(nb) * bay, max(int(nb) - 1, 0), Hd), Hs + Zc, label="toutes travées")
    if blocked:
        ax.plot(spillway_Q(Hs, L_open, n_piers, Hd), Hs + Zc, "--", label=f"{blocked} travée(s) bloquée(s)")
    ax.axvline(Qd, c="r", ls=":", label="crue de projet")
    ax.axhline(Zdam, c="k", label="crête du barrage")
    ax.set_xlabel("Q (m³/s)"); ax.set_ylabel("Niveau retenue (m NGF)"); ax.grid(alpha=.3); ax.legend()
    st.pyplot(fig)
    m1, m2, m3 = st.columns(3)
    m1.metric("Charge H nécessaire", f"{H:.2f} m", f"H/Hd = {H / Hd:.2f}", delta_color="off")
    m2.metric("Niveau max retenue", f"{level:.2f} m NGF")
    m3.metric("Revanche", f"{free:.2f} m")
    if free < 0:
        st.error("DÉVERSEMENT PAR-DESSUS LE BARRAGE : capacité insuffisante.")
    elif free < 1.0:
        st.warning("Revanche inférieure à 1 m (valeur indicative).")
    else:
        st.success("Capacité suffisante pour la crue de projet.")
    if H > 1.5 * Hd:
        st.info("H > 1,5·Hd : pressions négatives sur le profil Creager, risque de cavitation.")
    qs = Qd / L_open
    h1 = toe_depth(qs, level - Zt)
    if h1:
        st.write(f"Au pied du coursier (sans pertes) : q = {qs:.1f} m²/s, h1 = {h1:.2f} m, "
                 f"V1 = {qs / h1:.1f} m/s, Fr1 = {qs / h1 / np.sqrt(G * h1):.1f}")
        ss.flow["spillway"] = (qs, h1)
    ss.report["spillway"] = dict(free=free, H_Hd=H / Hd, blocked=int(blocked))

# ---------------------------------------------------------------- 2. Gates
with t2:
    st.subheader("Écoulement sous une vanne plane")
    left, right = st.columns([1, 1.7])
    with left:
        bw = st.number_input("Largeur de la vanne (m)", 1.0, 30.0, 8.0)
        ap = st.number_input("Ouverture a (m)", 0.05, 10.0, 1.0, 0.05)
        Zs = st.number_input("Cote du seuil de la vanne (m NGF)", value=80.0)
    with left:
        Zup = st.number_input("Niveau amont (m NGF)", value=100.0)
        Zdn = st.number_input("Niveau aval (m NGF)", value=82.0)
    h0, hd = Zup - Zs, max(Zdn - Zs, 0.0)
    Q, reg, y1, fr1, y2 = gate_flow(ap, bw, h0, hd)
    with right:
        fg = gate_figure(ap, bw, Zs, Zup, Zdn, y1); st.pyplot(fg); plt.close(fg)
    m = st.columns(5)
    m[0].metric("Débit Q", f"{Q:.1f} m³/s"); m[1].metric("Régime", reg)
    m[2].metric("y1 (vena contracta)", f"{y1:.2f} m"); m[3].metric("Fr1", f"{fr1:.2f}")
    m[4].metric("y2 conjugué", f"{y2:.2f} m")
    aa = np.linspace(0.05, min(0.9 * h0, 8), 80)
    Qa = [gate_flow(x, bw, h0, hd)[0] for x in aa]
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.plot(aa, Qa); ax.axvline(ap, c="r", ls=":")
    ax.set_xlabel("Ouverture a (m)"); ax.set_ylabel("Q (m³/s)"); ax.grid(alpha=.3)
    st.pyplot(fig)
    if reg == "noyé":
        st.warning("Ressaut noyé derrière la vanne : risque de vibrations et capacité réduite.")
    if Q > 0 and fr1 > 1:
        ss.flow["gate"] = (Q / bw, y1)
    ss.report["gate"] = dict(regime=reg, fr1=fr1)

# ---------------------------------------------------------------- 3. Basin 2D
with t3:
    st.subheader("Bassin de dissipation : simulation 2D en plan")
    src = st.radio("Source de l'écoulement entrant", ["Manuel", "Depuis le déversoir", "Depuis la vanne"],
                   horizontal=True)
    cc = st.columns(4)
    if src == "Depuis le déversoir" and "spillway" in ss.flow:
        q, h1 = ss.flow["spillway"]
    elif src == "Depuis la vanne" and "gate" in ss.flow:
        q, h1 = ss.flow["gate"]
    else:
        h1 = cc[0].number_input("h1 (m)", 0.3, 4.0, 1.0, 0.1)
        q = cc[1].number_input("q (m²/s)", 2.0, 40.0, 12.0, 0.5)
    fr1 = q / h1 / np.sqrt(G * h1)
    h2 = conjugate_depth(h1, fr1)
    st.write(f"**Entrée :** q = {q:.1f} m²/s, h1 = {h1:.2f} m, Fr1 = {fr1:.2f} | "
             f"**h2 (Bélanger) = {h2:.2f} m**, perte d'énergie = {jump_energy_loss(h1, h2):.2f} m")
    if fr1 <= 1.7:
        st.error("Fr1 trop faible (≤ 1,7) : pas de vrai ressaut dissipateur.")
        st.stop()
    a, b, c = st.columns(3)
    with a:
        Lx = st.slider("Longueur du bassin (m)", 30, 100, int(np.clip(6 * h2, 30, 100)), 5)
        Ly = st.slider("Largeur du bassin (m)", 10, 40, 20, 2)
        b_in = st.slider("Largeur de l'entrée (m)", 4, int(Ly), min(10, int(Ly)), 1)
        ratio = st.slider("Tirant d'eau aval / h2", 0.5, 1.3, 1.1, 0.05)
    with b:
        sill = st.slider("Hauteur du seuil terminal (m)", 0.0, 2.0, 0.0, 0.1)
        sfe = st.slider("Seuil : distance à la sortie (m)", 2.0, 10.0, 4.0, 0.5)
        bh = st.slider("Hauteur des blocs chicanes (m)", 0.0, 2.0, 0.0, 0.1)
        nbk = st.slider("Nombre d'emplacements de blocs", 0, 12, 6)
    with c:
        bx = st.slider("Position des blocs (m)", 4.0, 30.0, 10.0, 1.0)
        n = st.number_input("Manning n", 0.010, 0.040, 0.015, 0.001, format="%.3f")
        T = st.slider("Durée simulée (s)", 10, 400, 150, 10,
                      help="Le régime établi demande souvent 150 à 300 s simulées (voir le contrôle de débit ci-dessous).")
        res = st.select_slider("Résolution (cellules/m)", [1, 2, 3], value=2)
    if st.button("Lancer la simulation", type="primary"):
        bs = Basin(Lx=Lx, Ly=Ly, nx=int(Lx * res), ny=int(Ly * res), h_in=h1, q_in=q,
                   inlet_width=b_in, h_tail=ratio * h2, manning=n, sill_h=sill, sill_from_end=sfe,
                   block_h=bh, block_x=bx, n_blocks=nbk)
        bar = st.progress(0.0)
        bs.run(T, progress=bar.progress)
        h, u, v, fr = bs.fields()
        X, Y = np.meshgrid(bs.x, bs.y)
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
        mm = ax[0].pcolormesh(X, Y, h + bs.z, shading="auto", cmap="Blues")
        ax[0].quiver(X[::3, ::4], Y[::3, ::4], u[::3, ::4], v[::3, ::4], scale=150, width=0.002)
        ax[0].contour(X, Y, bs.z, levels=[0.01], colors="saddlebrown")
        fig.colorbar(mm, ax=ax[0], label="Niveau d'eau h+z (m)")
        ax[0].set_title("Surface libre et vitesses (marron : seuil et blocs)")
        m2 = ax[1].pcolormesh(X, Y, fr, shading="auto", cmap="RdBu_r", vmin=0, vmax=max(2, min(fr.max(), 6)))
        ax[1].contour(X, Y, fr, levels=[1], colors="k")
        fig.colorbar(m2, ax=ax[1], label="Froude"); ax[1].set_title("Froude (contour noir : Fr = 1)")
        for A in ax:
            A.set_xlabel("x (m)"); A.set_ylabel("y (m)"); A.set_aspect("equal")
        st.pyplot(fig)
        mid = bs.ny // 2
        fig2, a2 = plt.subplots(figsize=(13, 3))
        a2.fill_between(bs.x, 0, bs.z[mid], color="saddlebrown", label="fond")
        a2.plot(bs.x, h[mid] + bs.z[mid], label="surface libre (axe)")
        a2.axhline(h1, ls="--", c="g", label="h1"); a2.axhline(h2, ls="--", c="r", label="h2 (Bélanger)")
        a2.set_xlabel("x (m)"); a2.set_ylabel("m"); a2.legend(); a2.grid(alpha=.3)
        st.pyplot(fig2)
        sub = np.where(fr[mid] < 1)[0]
        xj = bs.x[sub[0]] if len(sub) else None
        tail = (bs.x > Lx - 6) & (bs.x < Lx - 1)
        v_out = float(np.sqrt(u[:, tail] ** 2 + v[:, tail] ** 2).max())
        # Verdict : théorie 1D (indépendante de la durée simulée) ; la simulation illustre la structure 2D
        xt, stt = jump_position_1d(q / 1.0, h1, ratio * h2, n)
        if stt == "noye":
            verdict = "Ressaut noyé : le tirant d'eau aval dépasse h2, le ressaut est collé au pied du coursier."
            st.warning(verdict)
        elif stt == "repousse" or (xt is not None and xt > 0.8 * Lx):
            verdict = "Ressaut repoussé hors du bassin : tirant d'eau aval insuffisant, bassin sous-dimensionné."
            st.error(verdict)
        else:
            verdict = "Ressaut contenu dans le bassin."
            st.success(verdict)
        st.write(f"**Théorie 1D (Bélanger + écoulement graduellement varié)** : position du ressaut "
                 f"{'hors domaine' if xt is None else f'x ≈ {xt:.1f} m'} sur {Lx} m (largeur d'écoulement supposée constante, sans seuil ni blocs).")
        st.write(f"**Simulation 2D à t = {bs.t:.0f} s** : Fr passe sous 1 sur l'axe à "
                 f"{'-' if xj is None else f'x ≈ {xj:.1f} m'} | vitesse max près de la sortie : {v_out:.1f} m/s")
        fr_ratio = bs.flux_ratio()
        if not (0.95 <= fr_ratio <= 1.05):
            st.info(f"Débit sortant / entrant = {fr_ratio:.2f} : le régime n'est pas encore établi (ou l'entrée est noyée). "
                    "Augmentez la durée simulée avant d'interpréter la position du ressaut simulé.")
        if v_out > 3.0:
            st.error("Vitesse de sortie > 3 m/s (seuil indicatif) : risque d'affouillement.")
        ss.report["basin"] = dict(verdict=verdict, xj=xj, v_out=v_out, Lx=Lx)

# ---------------------------------------------------------------- 4. Report
with t4:
    st.subheader("Rapport de sécurité")
    r = ss.report
    if not r:
        st.info("Remplissez les onglets précédents.")
    if "flood" in r:
        st.write(f"**Crue de projet (Gradex)** : T = {r['flood']['T']:g} ans, Q = {r['flood']['Q']:.0f} m³/s.")
    if "spillway" in r:
        s = r["spillway"]
        st.write(f"**Déversoir** : revanche {s['free']:.2f} m, H/Hd = {s['H_Hd']:.2f}, "
                 f"{s['blocked']} travée(s) bloquée(s).")
        if s["free"] < 0: st.error("Déversement : capacité insuffisante.")
        if s["H_Hd"] > 1.5: st.warning("Cavitation possible (H > 1,5 Hd).")
    if "gate" in r:
        st.write(f"**Vanne** : régime {r['gate']['regime']}, Fr1 = {r['gate']['fr1']:.2f}.")
    if "basin" in r:
        bb = r["basin"]
        st.write(f"**Bassin** : {bb['verdict']} Vitesse de sortie {bb['v_out']:.1f} m/s.")
        if bb["v_out"] > 3: st.error("Risque d'affouillement à l'aval.")
