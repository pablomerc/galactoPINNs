#!/usr/bin/env python
"""PDF report of the clean-data recovery run: every figure with what it shows, how to read it,
what it finds, and the caveats. All numbers are computed from the shards at build time.

    python make_report.py [--out report/clean_data_report.pdf]

Needs reportlab (not in the project venvs): run with any venv that has numpy/pandas/matplotlib/scipy,
plus reportlab on PYTHONPATH. Run plots.py first so figs/*.png are current. If results_long/ exists
(slurm/long.sbatch), the 10,000-epoch diagnostic (Figures 6-7, Table 3) is included.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import plots as P  # noqa: E402

from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_LEFT  # noqa: E402
from reportlab.lib.pagesizes import letter  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import inch  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont  # noqa: E402
from reportlab.platypus import (Image, KeepTogether, ListFlowable, ListItem, Paragraph,  # noqa: E402
                                SimpleDocTemplate, Spacer, Table, TableStyle)

import matplotlib  # noqa: E402

# DejaVu Sans has the Greek letters and the solar symbol; reportlab's built-in fonts do not
_TTF = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
for name, f in (("DV", "DejaVuSans.ttf"), ("DV-B", "DejaVuSans-Bold.ttf"),
                ("DV-I", "DejaVuSans-Oblique.ttf"), ("DV-BI", "DejaVuSans-BoldOblique.ttf"),
                ("DVM", "DejaVuSansMono.ttf")):
    pdfmetrics.registerFont(TTFont(name, str(_TTF / f)))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-BI")

SS = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=SS["BodyText"], fontName="DV", fontSize=9.5, leading=13.5,
                      alignment=TA_LEFT, spaceAfter=5)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=8, leading=10.5, textColor=colors.HexColor("#444444"))
H2 = ParagraphStyle("h2", parent=SS["Heading2"], fontName="DV-B", fontSize=11.5, leading=15, spaceBefore=10,
                    spaceAfter=5)
TITLE = ParagraphStyle("title", parent=SS["Heading1"], fontName="DV-B", fontSize=19, leading=24, spaceAfter=4)
CAP = ParagraphStyle("cap", parent=BODY, fontSize=8.3, leading=11, textColor=colors.HexColor("#333333"),
                     spaceBefore=3, spaceAfter=8)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=7.6, leading=9.4, spaceAfter=0)
INK = colors.HexColor("#1a1a1a")
RHO, SUN = "ρ", "⊙"
DENS = "M<sub>⊙</sub>&nbsp;pc<super>−3</super>"          # non-breaking units
ACC = "mm&nbsp;s<super>−1</super>&nbsp;yr<super>−1</super>"


def p(text, style=BODY):
    return Paragraph(text, style)


def bullets(items, style=BODY):
    return ListFlowable([ListItem(p(t, style), leftIndent=10, value="•") for t in items],
                        bulletType="bullet", start="•", leftIndent=12, bulletFontName="DV")


def fig(name, width, caption, heading=None):
    """Figure + caption, kept on one page together with its section heading if given."""
    path = C.FIGS / f"{name}.png"
    from PIL import Image as PILImage  # matplotlib depends on pillow
    w, h = PILImage.open(path).size
    img = Image(str(path), width=width * inch, height=width * inch * h / w)
    return KeepTogether(([p(heading, H2)] if heading else []) + [img, p(caption, CAP)])


def table(rows, col_widths, header_rows=1):
    t = Table([[p(str(c), CELL) for c in r] for r in rows], colWidths=[w * inch for w in col_widths],
              repeatRows=header_rows)
    t.setStyle(TableStyle([
        ("LINEABOVE", (0, 0), (-1, 0), 0.8, INK), ("LINEBELOW", (0, header_rows - 1), (-1, header_rows - 1), 0.5, INK),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, INK), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("BACKGROUND", (0, 0), (-1, header_rows - 1), colors.HexColor("#f2f2f2")),
        ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]))
    return t


def q(v, lo=5, hi=95):
    v = np.asarray(v, dtype=float)
    return np.nanmedian(v), np.nanpercentile(v, lo), np.nanpercentile(v, hi)


def r0(x, d):
    return round(float(x), d) + 0.0                     # + 0.0: never print "-0"


def fmt(v, signed=False, d=1):
    m, a, b = (r0(x, d) for x in v)
    s = "+" if signed else ""
    return f"{m:{s}.{d}f} [{a:{s}.{d}f}, {b:{s}.{d}f}]"


def sg(x, d=0):
    """Signed number without '-0'."""
    return f"{r0(x, d):+.{d}f}"


# ---------------------------------------------------------------------------
# numbers
# ---------------------------------------------------------------------------

def numbers(res, res_long):
    mem, ens = res["members"], res["ensembles"]
    e10 = ens[ens.K == 10]
    N = sorted(mem.n.unique())
    S = dict(N=N, ind={}, ens={})
    for n in N:
        for tag, df in (("ind", mem), ("ens", e10)):
            d = df[df.n == n]
            S[tag][n] = {c: q(100 * d[c]) for c in ("gacc", "acc", "rho2", "rhodm2")}
            S[tag][n]["sun_off"] = q(d["sun_off"])
    S["ens_gain"] = {n: 1 - S["ens"][n]["gacc"][0] / S["ind"][n]["gacc"][0] for n in N}
    S["dm_range"] = {n: (S["ind"][n]["rhodm2"][2] - S["ind"][n]["rhodm2"][1],
                         S["ens"][n]["rhodm2"][2] - S["ens"][n]["rhodm2"][1]) for n in N}
    # ensembles: the per-catalog mean is K-invariant for linear metrics; the median can still move
    S["ens_median_shift"] = {n: S["ens"][n]["rhodm2"][0] - S["ind"][n]["rhodm2"][0] for n in N}
    t = res["truth"]
    R = t["ring_R"]
    S["vc"] = {}
    for kind in ("vc", "vc_sun"):
        for n in N:
            for tag, arr in (("ind", res["curves"][n][kind]), ("ens", res["ens_curves"][n][10][kind])):
                rel = 100 * (arr / t[kind][None] - 1)
                S["vc"][(kind, n, tag)] = {r: q(rel[:, np.argmin(abs(R - r))]) for r in (4.0, 6.0, 7.5, 8.0, 8.5,
                                                                                         10.0, 12.0, 15.0)}
    inside = R < P.R_S
    med2000 = np.nanmedian(100 * (res["curves"][N[-1]]["vc"] / t["vc"][None] - 1), axis=0)
    S["vc_full_max_n1"] = float(np.max(med2000[inside & (R < 15.0)]))
    S["vc_out"] = {n: float(np.mean(np.isnan(res["curves"][n]["vc"][:, ~inside]))) for n in N}
    S["vc_in"] = {n: float(np.mean(np.isnan(res["curves"][n]["vc"][:, inside]))) for n in N}
    v = res["curves"][N[-1]]["vc"]
    i0, i1 = np.argmin(abs(R - 15.5)), np.argmin(abs(R - 16.0))
    S["jump"] = (np.nanmedian(v[:, i0]), np.nanmedian(v[:, i1]), t["vc"][i0], t["vc"][i1])
    # local curve: worst |median error| within the central 90% of the pulsars' galactocentric R
    worst, span = 0.0, {}
    for n in N:
        lo, hi = np.percentile(res["R_gal"][n], (5, 95))
        span[n] = (lo, hi)
        m = (R >= lo) & (R <= hi)
        med = np.nanmedian(100 * (res["curves"][n]["vc_sun"] / t["vc_sun"][None] - 1), axis=0)
        worst = max(worst, float(np.max(np.abs(med[m]))))
    S["vcsun_worst"], S["span"] = worst, span
    j75, j85 = np.argmin(abs(R - 7.5)), np.argmin(abs(R - 8.5))
    S["wiggle"] = {n: float(np.nanmedian(res["curves"][n]["vc_sun"][:, j75])
                            - np.nanmedian(res["curves"][n]["vc_sun"][:, j85])) for n in N}
    S["wiggle_truth"] = float(t["vc_sun"][j75] - t["vc_sun"][j85])
    nf = 100 * (res["nfw_curves"]["vc"][inside] / t["vc"][inside] - 1)
    S["nfw_vc"] = (float(nf.min()), float(nf.max()))
    # line spheres
    lr = t["line_rho"]
    LR = np.round(t["line_R"], 1)
    S["line"], S["line_inrange"], S["line_neg"] = {}, {}, {}
    for n in N:
        a = res["curves"][n]["line_rho"]
        tot = 100 * (a / lr["total"][None, :, 0] - 1)
        dm = 100 * (a - lr["baryons"][None, :, 0] - lr["dark"][None, :, 0]) / lr["dark"][None, :, 0]
        S["line"][n] = {r: (q(tot[:, i]), q(dm[:, i])) for i, r in enumerate(LR)}
        lo, hi = span[n]
        m = (LR >= lo) & (LR <= hi)
        med = np.median(tot, axis=0)
        S["line_inrange"][n] = (float(med[m].min()), float(LR[m][np.argmin(med[m])]), float(med[m].max()),
                                float(LR[m][np.argmax(med[m])]), float(np.median(np.abs(med[m]))))
        neg = np.mean(a <= 0, axis=0)
        S["line_neg"][n] = (float(np.mean(a <= 0)), float(neg.max()), float(LR[np.argmax(neg)]))
    S["spike"] = {r: (lr["gas"][list(LR).index(r), 0], lr["star"][list(LR).index(r), 0]) for r in (6.6, 7.1)}
    # convergence of the production run (every 50 epochs)
    cols, conv = res["hist_cols"], res["conv"]
    rt = t["rho"][2.0]
    S["conv"] = {}
    for n in N:
        h, ep = res["hist"][n], res["hist_ep"][n] + 1
        g = 100 * np.median(h[:, :, cols.index("gacc_b2")], axis=1)
        rho = h[:, :, cols.index("flux_b2")] * conv["flux_to_rho_sun"][1]
        dm = 100 * np.median((rho - rt["baryons"] - rt["dark"]) / rt["dark"], axis=1)
        at = lambda arr, e: float(arr[np.argmin(abs(ep - e))])  # noqa: E731
        S["conv"][n] = dict(g1000=at(g, 1000), g2000=at(g, 2000), g2250=at(g, 2250), g2500=at(g, 2500),
                            gmin=float(g.min()), gmin_ep=int(ep[np.argmin(g)]), dm1000=at(dm, 1000),
                            dm2000=at(dm, 2000), dm2500=at(dm, 2500))
    S["var"] = P.variance_table(res)
    S["nfw"] = res["nfw"]
    S["gpu_h"] = sum(res["seconds"].values()) / 3600
    S["truth"] = t
    S["acc_norm"] = (np.mean(np.linalg.norm(t["bub_a"], axis=1)) * C.KPCMYR2_TO_MMSYR,
                     np.mean(np.linalg.norm(t["bub_a"] - t["a_obs"], axis=1)) * C.KPCMYR2_TO_MMSYR)
    from scipy.spatial import cKDTree
    phi = (np.arange(360) + 0.5) * np.pi / 180
    ring8 = np.stack([8.0 * np.cos(phi), 8.0 * np.sin(phi), np.zeros_like(phi)], 1)
    S["ring_far"] = {}
    for n in (N[0], N[-1]):
        z = np.load(C.RESULTS / "shards" / f"n{n:04d}_c000-009.npz")
        d = np.stack([cKDTree(xc).query(ring8)[0] for xc in z["x_cat"]])          # (10, 360)
        S["ring_far"][n] = (float(np.mean(d > 3.0)), float(np.median(d.max(1))))
    halo = abs(100 * res["nfw"]["rhohalo2"])
    S["dm_beat"] = next((n for n in N if abs(S["ind"][n]["rhodm2"][0]) < halo), None)
    S["a_sun"] = float(np.linalg.norm(t["a_obs"]) * C.KPCMYR2_TO_MMSYR)
    S["anchor_ens"] = {n: float(np.median(e10[e10.n == n].sun_off)) for n in N}
    # noisy reference (fire_sims_v2/results_summary_nfw/table.md: hetW noise, chi-stop, 6 trials, medians)
    S["noisy"] = {50: (10.4, 11, 33), 2000: (4.5, 3, 10)}
    # 10,000-epoch diagnostic
    if res_long is not None:
        st = P.stopping_table(res_long)
        S["st"] = st
        big = st.index >= 200
        S["b"] = {k: P.slope(st.index[big], st[f"gacc_{k}"][big]) for k in ("2500", "10000", "best")}
        S["over10k"] = {n: 100 * (st.loc[n, "gacc_10000"] / st.loc[n, "gacc_best"] - 1) for n in st.index}
        L = {}
        for n in st.index:
            h, ep = res_long["hist"][n], res_long["hist_ep"][n] + 1
            g = 100 * np.median(h[:, :, cols.index("gacc_b2")], axis=1)
            rho = h[:, :, res_long["hist_cols"].index("flux_b2")] * res_long["conv"]["flux_to_rho_sun"][1]
            dm = 100 * np.median((rho - rt["baryons"] - rt["dark"]) / rt["dark"], axis=1)
            at = lambda arr, e: float(arr[np.argmin(abs(ep - e))])  # noqa: E731
            L[n] = dict(g2500=at(g, 2500), g5000=at(g, 5000), g10000=float(g[-1]), dm2500=at(dm, 2500),
                        dm5000=at(dm, 5000), dm10000=float(dm[-1]))
        S["L"] = L
        S["sub_vs_prod"] = {n: (L[n]["g2500"] - S["conv"][n]["g2500"], L[n]["dm2500"], S["conv"][n]["dm2500"])
                            for n in st.index}
    return S


# ---------------------------------------------------------------------------
# document
# ---------------------------------------------------------------------------

def build(res, res_long, out, audit_text):
    S = numbers(res, res_long)
    N, ind, ens = S["N"], S["ind"], S["ens"]
    n0, n1 = N[0], N[-1]
    nfw, t = S["nfw"], S["truth"]
    rt = t["rho"][2.0]
    st = S.get("st")
    vci = S["vc"]
    story = []
    A = story.append

    A(p("Clean-data recovery vs number of pulsars", TITLE))
    A(p(f"galactoPINNs · FIRE m12i · PINN IV on a fixed NFW baseline · noise-free mock catalogs · "
        f"report built {time.strftime('%Y-%m-%d %H:%M')} from <font name='DVM'>fire_sims_v2/clean_data/results</font> "
        f"(110 shards, {len(res['members']):,} models)", SMALL))
    A(Spacer(1, 8))

    # ---------------- summary
    A(p("Summary", H2))
    caveat1 = ("<b>Two caveats that affect the paper.</b> (1) For the acceleration error the fixed 2500-epoch budget is "
               "near-optimal for small catalogs but too short for large ones, so the error-vs-n curve is too flat")
    if st is not None:
        caveat1 += (f". In a 100-model test, training to 10,000 epochs takes the n = {n1} median acceleration error from "
                    f"{st.loc[n1, 'gacc_2500']:.2f}% to {st.loc[n1, 'gacc_10000']:.2f}% and the {RHO}<sub>DM</sub> bias from "
                    f"{sg(st.loc[n1, 'rhodm_2500'], 1)}% to {sg(st.loc[n1, 'rhodm_10000'], 1)}%. At n = {n0} the acceleration "
                    f"error over-trains ({st.loc[n0, 'gacc_2500']:.2f}% → {st.loc[n0, 'gacc_10000']:.2f}%) while its median "
                    f"{RHO}<sub>DM</sub> bias still falls ({sg(st.loc[n0, 'rhodm_2500'])}% → {sg(st.loc[n0, 'rhodm_10000'])}%). "
                    "The best stopping point depends on both n and the metric; this is the main open decision")
    caveat1 += (". (2) Beyond R = r<sub>s</sub> = 15.6 kpc the network's input features switch form and v<sub>c</sub> "
                "collapses; the rotation-curve figures stop at r<sub>s</sub>.")
    A(bullets([
        f"<b>What was run.</b> {len(N)} catalog sizes n = {n0}–{n1}. At each n, 100 independent noise-free mock pulsar "
        f"catalogs × 10 networks per catalog (different initialization and collocation points): 1,000 models per n, "
        f"11,000 in total, {S['gpu_h']:.1f} GPU-hours on L40S.",
        f"<b>Acceleration (Sun-relative, 2-kpc bubble).</b> Median error {ind[n0]['gacc'][0]:.1f}% at n = {n0} → "
        f"{ind[n1]['gacc'][0]:.1f}% at n = {n1} for individual models; 10-member ensembles "
        f"{ens[n0]['gacc'][0]:.1f}% → {ens[n1]['gacc'][0]:.1f}%. The fixed NFW alone gives {100 * nfw['gacc']:.1f}%.",
        f"<b>Total density (Gauss law, 2-kpc sphere).</b> Median {sg(ind[n0]['rho2'][0], 1)}% (90% of models in "
        f"[{sg(ind[n0]['rho2'][1])}, {sg(ind[n0]['rho2'][2])}]%) at n = {n0} → {sg(ind[n1]['rho2'][0], 1)}% "
        f"[{sg(ind[n1]['rho2'][1], 1)}, {sg(ind[n1]['rho2'][2], 1)}]% at n = {n1}.",
        f"<b>Dark-matter density</b> (true mean baryon density subtracted). Median {sg(ind[n0]['rhodm2'][0])}% "
        f"[{sg(ind[n0]['rhodm2'][1])}, {sg(ind[n0]['rhodm2'][2])}]% at n = {n0} → {sg(ind[n1]['rhodm2'][0], 1)}% "
        f"[{sg(ind[n1]['rhodm2'][1], 1)}, {sg(ind[n1]['rhodm2'][2], 1)}]% at n = {n1}. DM is only "
        f"{100 * rt['dark'] / rt['total']:.0f}% of the total there, so this is the total-density error × "
        f"{rt['total'] / rt['dark']:.2f}.",
        "<b>The densities are biased high at every n</b> at the 2500-epoch budget (median > 0 for individual models "
        "and ensembles); the bias shrinks with n but does not vanish by n = 2000"
        + (f" (with 10,000 epochs it falls to {sg(st.loc[n1, 'rhodm_10000'], 1)}% in the 100-model test)." if st is not None
           else "."),
        f"<b>Ensembles</b> mostly reduce the scatter at large n: at n = {n1} the 90% range of the {RHO}<sub>DM</sub> "
        f"error shrinks from {S['dm_range'][n1][0]:.0f} to {S['dm_range'][n1][1]:.0f} percentage points, but at n = {n0} "
        f"only from {S['dm_range'][n0][0]:.0f} to {S['dm_range'][n0][1]:.0f}. At small n the scatter comes from the catalog "
        "itself, which an ensemble trained on the same catalog cannot average out. Ensembles do not remove the bias.",
        f"<b>Rotation curve.</b> Near the Sun's azimuth the median model is within {S['vcsun_worst']:.1f}% of the truth "
        f"over the central 90% of the pulsars' galactocentric radii (R ≈ {S['span'][n1][0]:.1f}–{S['span'][n1][1]:.1f} kpc), "
        "at every n. Averaged over full rings (the definition in methods.tex) it is mostly extrapolation and biased low "
        f"inside the solar circle ({sg(vci[('vc', n1, 'ind')][4.0][0])}% at R = 4 kpc, "
        f"{sg(vci[('vc', n1, 'ind')][8.0][0])}% at 8 kpc for n = {n1}).",
        caveat1,
    ]))

    # ---------------- setup
    A(p("Setup", H2))
    A(p("<b>Data.</b> FIRE-2 m12i at z = 0, observer at (−8.1, 0, 0) kpc in the host disk frame. Mock pulsars are "
        "old (>1 Gyr) star particles within 5 kpc of the observer, rejection-sampled with the catalog's distance and "
        "declination selection S(r)S(δ) (data.tex). Each of the 100 catalogs is drawn from its own independently "
        "rejection-sampled pool (3,047–3,276 stars per pool). Any two pools share ~12% of their stars (10.7–14.7% across "
        "pairs) because the distance selection concentrates the acceptance probability on the ~7,100 stars within 1 kpc "
        "of the observer (p ≈ 0.1–0.6, maximum 0.92), so the same nearby stars keep turning up. Labels are the exact "
        "particle-truth Sun-relative line-of-sight accelerations: no measurement noise (mock family s0)."))
    A(p("<b>Model and training.</b> PINN IV: a 6×128 GELU MLP on the 5-D spherical inputs, NFW scaling, plus the fixed "
        "MW-tuned NFW halo (m = 5.4×10<super>11</super>&nbsp;M<sub>⊙</sub>, r<sub>s</sub> = 15.62 kpc) as analytic "
        "baseline. Loss: L1 on the Sun-relative line-of-sight acceleration (uniform weights), the exact Sun acceleration "
        "as a soft L1 anchor (λ = 1, averaged together with the n data terms, so its relative weight is 3/(n+3)), and the "
        "ρ&nbsp;≥&nbsp;0 hinge on 512 collocation points (λ = 1). Full-batch Adam, lr 10<super>−3</super>, 2500 epochs, "
        "last epoch kept (the noise-free protocol of methods.tex). Identical to the paper's LOS+Sun+ρ arm with the NFW "
        "baseline, apart from the noise."))
    A(p("<b>Design.</b> Member k of catalog c uses initialization seed 10000+10c+k and collocation seed 20000+10c+k "
        "at every n, so curves across n are paired. <i>Individual-model</i> statistics use all 1,000 models per n. "
        "An <i>ensemble</i> is the mean of the raw predictions (accelerations, Gauss fluxes, ring-averaged radial "
        "acceleration, Laplacian) of members of one catalog. Every stored quantity is linear in the potential, so "
        "this is exactly the prediction of the ensemble-mean potential. The headline uses the 10-member ensemble "
        "(100 per n); the ensemble-size figure uses all disjoint K-subsets."))
    A(p("<b>Metrics</b> (all against FIRE particle truth never used in training):"))
    A(bullets([
        f"Acceleration error: mean over 2,048 uniform-in-volume points in the 2-kpc Sun bubble of "
        f"|δ(<b>a</b> − <b>a</b><sub>{SUN}</sub>)| / |<b>a</b>|, i.e. the error of the Sun-relative field (what the "
        f"data constrain), normalized by the true absolute acceleration (mean {S['acc_norm'][0]:.1f} {ACC}; the "
        f"Sun-relative signal itself averages only {S['acc_norm'][1]:.1f}, so relative to it the errors would be "
        f"~{S['acc_norm'][0] / S['acc_norm'][1]:.1f}× larger).",
        f"⟨{RHO}<sub>tot</sub>⟩ error: Gauss's law, ⟨{RHO}⟩ = −3⟨<b>a</b>·<b>n</b>⟩/(4πGR) on 2,048 Fibonacci points "
        f"of the R = 2 kpc sphere around the Sun, vs the particle mass inside (truth {rt['total']:.4f}&nbsp;{DENS}). Signed.",
        f"⟨{RHO}<sub>DM</sub>⟩ error: (⟨{RHO}<sub>tot</sub>⟩<sub>pred</sub> − ⟨{RHO}<sub>b</sub>⟩<sub>true</sub> − "
        f"⟨{RHO}<sub>DM</sub>⟩<sub>true</sub>) / ⟨{RHO}<sub>DM</sub>⟩<sub>true</sub>, with "
        f"⟨{RHO}<sub>b</sub>⟩ = {rt['baryons']:.4f} and ⟨{RHO}<sub>DM</sub>⟩ = {rt['dark']:.4f}&nbsp;{DENS}: perfect "
        "knowledge of the mean baryon density.",
        "Rotation curve: v<sub>c</sub>(R) = √(R ⟨−a<sub>R</sub>⟩<sub>φ</sub>) on midplane rings R = 2–20 kpc (360 "
        "azimuths), against tree-code accelerations at the same points; and the same restricted to the 20° wedge "
        "centred on the Sun's azimuth.",
        f"⟨{RHO}⟩ in 0.5-kpc spheres centred in the midplane on the Sun–Galactic-centre line, R = 4.1–12.1 kpc.",
    ]))
    A(p("<b>Validation.</b> Over the first 100 epochs the batched trainer reproduces the existing single-model trainer "
        "(loo_vs_chi.make_full_fn) to ≤10<super>−5</super> in the loss and ≤3×10<super>−5</super> in the periodic "
        "metrics (the Sun offset compared relative to |<b>a</b><sub>⊙</sub>|); on identical parameters its "
        "final-evaluation code reproduces the reference metrics to ≤2×10<super>−6</super>. Individual trajectories are not "
        "bit-reproducible later on (float summation order): by epoch 2500 the same member's acceleration error is 4.4% "
        "(batched) vs 4.9% (single) at n = 50 and 2.55% vs 2.59% at n = 2000; distributions over 1,000 models are what "
        "matters. NFW alone reproduces the published 23.1% / −69% / −216%; the new 100-trial pool reproduces the old "
        "10-trial pool exactly; the new truth reproduces the frozen truth to 10<super>−16</super>. An independent "
        "five-lens audit recomputed the metrics of sampled models (to ≤10<super>−9</super>) and all entries of Table 1 "
        "from the raw shards (end of report). Against the earlier noisy runs (hetW noise, χ-stop, 6 trials; "
        f"results_summary_nfw) the clean acceleration error is lower at every n ({ind[n0]['gacc'][0]:.1f}% vs "
        f"{S['noisy'][50][0]}% at n = 50, {ind[n1]['gacc'][0]:.1f}% vs {S['noisy'][2000][0]}% at n = 2000); at n = 50 the "
        f"clean density medians ({sg(ind[n0]['rho2'][0])}% / {sg(ind[n0]['rhodm2'][0])}%) match the noisy ones "
        f"(+{S['noisy'][50][1]}% / +{S['noisy'][50][2]}%) within the noise of a 6-trial median.", SMALL))

    # ---------------- figure 1 + table 1
    A(fig("clean_error_vs_n", 6.9, heading="Figure 1 — Errors in the 2-kpc Sun sphere vs n (headline)", caption=
          "<b>Figure 1</b> (clean_error_vs_n.pdf). Blue: individual models (median line; 50% and 90% of the 1,000 "
          "models shaded). Orange: 10-member ensembles (median; 50% range dotted, 90% range dashed; 100 ensembles). "
          "Grey: references (left: NFW potential alone; middle: NFW alone taken as the total mass, off scale; right: "
          "the NFW halo's own density compared with the FIRE dark matter). The right panel is the middle panel "
          f"multiplied by ⟨{RHO}<sub>tot</sub>⟩/⟨{RHO}<sub>DM</sub>⟩<sub>true</sub> = {rt['total'] / rt['dark']:.2f}: "
          "with the true baryons subtracted, the DM error is a rescaling of the total-density error, not an "
          "independent measurement."))
    A(p("<b>How to read it.</b> Each point on the x-axis is a catalog size. The bands are over catalogs and "
        "initializations together, so they are the spread a single analysis of a catalog of that size would face. "
        "Left panel log scale; density panels are signed, so a band away from zero is a bias."))
    dm_txt = ""
    if st is not None:
        bigs = [n for n in st.index if n >= 500]
        dm_txt = (" Much of the large-n residual is set by the 2500-epoch budget: in the 100-model 10,000-epoch test "
                  f"(Figure 6, Table 3) the median {RHO}<sub>DM</sub> error goes "
                  + " / ".join(sg(st.loc[n, 'rhodm_2500'], 1) for n in bigs) + "% → "
                  + " / ".join(sg(st.loc[n, 'rhodm_10000'], 1) for n in bigs) + "% at n = "
                  + " / ".join(str(n) for n in bigs) + ". Longer training also lowers the bias at small n, less "
                  f"cleanly (n = 200: {sg(st.loc[200, 'rhodm_2500'], 1)}% → {sg(st.loc[200, 'rhodm_10000'], 1)}%).")
    A(bullets([
        f"The acceleration error falls steadily with n, roughly halving from n = {n0} to {n1}; the fixed NFW alone "
        f"({100 * nfw['gacc']:.1f}%) is beaten by every model at every n. Ensembles cut the median by "
        f"{100 * S['ens_gain'][n0]:.0f}% at n = {n0} and {100 * S['ens_gain'][n1]:.0f}% at n = {n1}.",
        f"Both densities are overestimated (median > 0) at every n. The bias drops quickly up to n ≈ 200 "
        f"({sg(ind[200]['rho2'][0], 1)}% total, {sg(ind[200]['rhodm2'][0])}% DM) and slowly after "
        f"({sg(ind[n1]['rho2'][0], 1)}% / {sg(ind[n1]['rhodm2'][0], 1)}% at n = {n1})." + dm_txt,
        f"At small n the distribution is wide and skewed: at n = {n0}, 5% of models are off by more than "
        f"{sg(ind[n0]['rhodm2'][2])}% in {RHO}<sub>DM</sub>. Ensembling a single catalog barely helps there "
        "(the orange 90% range is almost as wide as the blue one).",
        f"For reference, the fixed MW-tuned NFW halo by itself happens to sit only {sg(100 * nfw['rhohalo2'], 1)}% from "
        f"the FIRE dark-matter density at 2 kpc (a coincidence of m12i's halo). The median PINN {RHO}<sub>DM</sub> error "
        f"is smaller than that only at n = {S['dm_beat']}" + (" and above." if S['dm_beat'] != n1 else ".") +
        " Unlike the NFW guess, the PINN is fitted to the data and does not inherit the NFW's total-mass error "
        f"({sg(100 * nfw['rho2'])}% in {RHO}<sub>tot</sub>); it is still built on this fixed NFW, whose r<sub>s</sub> "
        "also sets the switch point of the network's input features.",
    ]))
    rows = [["n", "models", "acceleration error", f"{RHO}<sub>tot</sub> error", f"{RHO}<sub>DM</sub> error"]]
    for n in N:
        rows.append([n, "individual", fmt(ind[n]["gacc"], d=2), fmt(ind[n]["rho2"], True), fmt(ind[n]["rhodm2"], True)])
        rows.append(["", "ensemble", fmt(ens[n]["gacc"], d=2), fmt(ens[n]["rho2"], True), fmt(ens[n]["rhodm2"], True)])
    A(KeepTogether([
        p("<b>Table 1.</b> Median [5th, 95th percentile] in %, individual models (1,000 per n) and 10-member ensembles "
          "(100 per n). Acceleration error: Sun-relative, 2-kpc bubble; "
          f"{RHO}<sub>tot</sub>, {RHO}<sub>DM</sub>: signed errors in the 2-kpc Sun sphere.", CAP),
        table(rows, [0.55, 0.8, 1.65, 1.75, 2.0])]))

    # ---------------- figures 2 + 3
    A(fig("clean_rotation_curve", 6.9, heading="Figures 2 and 3 — Rotation curve", caption=
          "<b>Figure 2</b> (clean_rotation_curve.pdf): full-ring average. Top: v<sub>c</sub>(R); bottom: fractional "
          "error. Columns: n = 50, 200, 2000. Black: FIRE truth at the same ring points. Dotted: the Sun. Curves stop at "
          "r<sub>s</sub> = 15.6 kpc. No pulsar-range shading: even within the pulsars' radial range a ring is covered "
          "by data over only about ±20° of azimuth."))
    A(p("<b>What is plotted.</b> v<sub>c</sub>(R) = √(R⟨−a<sub>R</sub>⟩<sub>φ</sub>) with the average over all 360 "
        "azimuths of the midplane ring of radius R, exactly as methods.tex defines it. A ring at R = 8 kpc passes "
        f"through the far side of the galaxy: for the first ten catalogs, {100 * S['ring_far'][n0][0]:.0f}% (n = {n0}) to "
        f"{100 * S['ring_far'][n1][0]:.0f}% (n = {n1}) of the R = 8 kpc ring is more than 3 kpc from every pulsar, and its "
        f"farthest point is typically {S['ring_far'][n1][1]:.0f} (n = {n1}) to {S['ring_far'][n0][1]:.0f} kpc (n = {n0}) "
        "from the nearest one. This figure mostly measures extrapolation."))
    A(p("<b>What it shows.</b> " +
        f"At n = 50 the median model is {sg(vci[('vc', 50, 'ind')][4.0][0])}% at 4 kpc, "
        f"{sg(vci[('vc', 50, 'ind')][8.0][0])}% at 8 kpc and {sg(vci[('vc', 50, 'ind')][15.0][0])}% at 15 kpc, with a "
        f"90% range at 15 kpc of [{sg(vci[('vc', 50, 'ind')][15.0][1])}, {sg(vci[('vc', 50, 'ind')][15.0][2])}]%: "
        "small catalogs only pin down the field near the Sun, and the extrapolated ring average wanders. With more "
        "pulsars the curve tightens, but around a biased answer: from about 4 kpc outward the median moves down as n "
        f"grows (at 8 kpc: {sg(vci[('vc', 50, 'ind')][8.0][0])}%, {sg(vci[('vc', 200, 'ind')][8.0][0])}%, "
        f"{sg(vci[('vc', n1, 'ind')][8.0][0])}% at n = 50, 200, {n1}). At n = {n1} the median is below the truth at "
        f"every radius below 15 kpc (at most {sg(S['vc_full_max_n1'])}%): {sg(vci[('vc', n1, 'ind')][4.0][0])}% at 4 kpc, "
        f"{sg(vci[('vc', n1, 'ind')][8.0][0])}% at 8 kpc and {sg(vci[('vc', n1, 'ind')][12.0][0])}% at 12 kpc, and the "
        f"90% range of its ensembles at 8 kpc, [{sg(vci[('vc', n1, 'ens')][8.0][1])}, {sg(vci[('vc', n1, 'ens')][8.0][2])}]%, "
        "excludes zero. The inner Galaxy is never sampled, so the fit there is an extrapolation (the NFW baseline alone "
        f"is {sg(S['nfw_vc'][0])}% to {sg(S['nfw_vc'][1])}% off over R = 2–15.5 kpc)."))
    A(fig("clean_rotation_curve_sun", 6.9, caption=
          "<b>Figure 3</b> (clean_rotation_curve_sun.pdf): the same, but averaging a<sub>R</sub> only over the 20° wedge "
          "centred on the Sun's azimuth (φ = 170°–190°), i.e. along the Sun–Galactic-centre direction, using the "
          "observer-referenced field <b>â</b> − <b>â</b>(x<sub>⊙</sub>) + <b>a</b><sub>⊙</sub> as in the acceleration "
          "metric. Grey band: central 90% of the training pulsars' galactocentric R."))
    A(p("<b>What is plotted, and why there are two versions.</b> The full ring mixes the region the data constrain "
        "with regions 10+ kpc from any pulsar. The wedge keeps only the part of each ring along the Sun's direction, so "
        "within the grey band it is the locally measured rotation curve. The truth curve is bumpier here because a 20° "
        "wedge does not average over the spiral arms. Unlike a full ring, a wedge does not average out a constant "
        "acceleration offset, so it uses the observer-referenced field (the model's own Sun acceleration replaced by "
        "the true one, the convention of the acceleration error); otherwise the soft anchor's drift at large n would "
        "leak in (−1.9% at 8 kpc for n = 2000)."))
    w = S["wiggle"]
    A(p("<b>What it shows.</b> " +
        f"Within the pulsar range the median local rotation curve is within {S['vcsun_worst']:.1f}% of the truth at "
        f"every n (at 8 kpc: {sg(vci[('vc_sun', 50, 'ind')][8.0][0], 1)}% for n = 50 and "
        f"{sg(vci[('vc_sun', n1, 'ind')][8.0][0], 1)}% for n = {n1}; 90% range at n = {n1}: "
        f"[{sg(vci[('vc_sun', n1, 'ind')][8.0][1], 1)}, {sg(vci[('vc_sun', n1, 'ind')][8.0][2], 1)}]%). The models smooth "
        f"over the truth's small-scale wiggles: the truth drops {S['wiggle_truth']:.0f} km/s from R = 7.5 to 8.5 kpc, the "
        f"median model only {w[50]:.1f} km/s at n = 50 and {w[n1]:.1f} km/s at n = {n1}. Outside the pulsar range the "
        "errors grow, but differently from Figure 2. Inward the median stays close to the truth down to R = 4 kpc "
        f"({sg(vci[('vc_sun', 50, 'ind')][4.0][0])}% at n = 50, {sg(vci[('vc_sun', n1, 'ind')][4.0][0])}% at n = {n1}; "
        f"the full ring is {sg(vci[('vc', n1, 'ind')][4.0][0])}% there) although the spread widens (n = 50, 90% range at "
        f"4 kpc: [{sg(vci[('vc_sun', 50, 'ind')][4.0][1])}, {sg(vci[('vc_sun', 50, 'ind')][4.0][2])}]%). Outward it is "
        f"biased high at every n ({sg(vci[('vc_sun', 50, 'ind')][15.0][0])}% at 15 kpc for n = 50, "
        f"{sg(vci[('vc_sun', n1, 'ind')][15.0][0])}% for n = {n1}). The contrast between Figures 2 and 3 is the "
        "useful message: the pulsars constrain the field locally, and the azimuthally averaged rotation curve is an "
        "extrapolation."))
    A(p("<b>Caveat: the r<sub>s</sub> discontinuity.</b> " +
        "The network's 5-D spherical inputs (clip(r), clip(1/r) with r<sub>0</sub> = r<sub>s</sub>) switch from their "
        "interior to their exterior form at r<sub>s</sub> = 15.62 kpc. The potential stays continuous, but its radial "
        f"derivative jumps: at n = {n1} the median v<sub>c</sub> drops from {S['jump'][0]:.0f} to {S['jump'][1]:.0f} km/s "
        f"between R = 15.5 and 16 kpc (truth {S['jump'][2]:.0f} → {S['jump'][3]:.0f}), and at n = {n0} the ring-averaged "
        f"a<sub>R</sub> points outward (no circular orbit) for {100 * S['vc_out'][n0]:.0f}% of the model–radius pairs "
        f"beyond r<sub>s</sub> (vs {100 * S['vc_in'][n0]:.2f}% inside). The figures therefore stop at r<sub>s</sub>. This "
        "is an architectural property (methods.tex already notes the switch), worth an ablation (r<sub>0</sub> → larger) "
        "if the paper shows the outer rotation curve."))

    # ---------------- figure 4
    li, ln, neg = S["line_inrange"], S["line"], S["line_neg"]
    A(fig("clean_density_vs_R", 6.9, heading="Figure 4 — Density in 0.5-kpc spheres along the Sun–Galactic-centre line",
          caption=
          "<b>Figure 4</b> (clean_density_vs_R.pdf). Top: ⟨ρ<sub>tot</sub>⟩ in 0.5-kpc spheres centred at (−R, 0, 0), log "
          "scale. Bottom: ⟨ρ<sub>DM</sub>⟩ = ⟨ρ<sub>tot</sub>⟩<sub>pred</sub> − ⟨ρ<sub>b</sub>⟩<sub>true</sub> in the same "
          "spheres. Black: particle truth with its ±1σ shot noise; grey dashed: NFW alone (top) and the NFW halo's own "
          "density (bottom). Grey band: central 90% of the pulsars' galactocentric R; dotted: the Sun. Each top-panel "
          "title gives the fraction of negative model values, which a log axis cannot show; they are included in the "
          f"quantiles. They sit at the ends of the range (up to {100 * neg[n0][1]:.0f}% of models at R = {neg[n0][2]:.1f} "
          f"kpc for n = {n0}), where the 5th percentile is negative and the band runs off the bottom of the axis."))
    A(p("<b>What is plotted.</b> 17 spheres of radius 0.5 kpc in the midplane on the line through the Sun and the "
        "Galactic centre, from R = 4.1 to 12.1 kpc (R = 8.1 is the sphere around the Sun). The model value is the "
        "Gauss-law mean density from 1,024 surface points; the DM estimate subtracts the true baryon mass in each "
        "sphere. A 0.5-kpc sphere holds only ~150 dark-matter particles near the Sun, so the truth itself has ~8% "
        "shot noise in ρ<sub>DM</sub> (2–3% in ρ<sub>tot</sub>)."))
    A(p("<b>What it shows.</b> " +
        "On the log axis the total density follows the truth's overall decline, but sphere by sphere the median errors "
        f"are far larger than the truth's shot noise: within the pulsar range they run from {sg(li[n0][0])}% "
        f"(R = {li[n0][1]:.1f} kpc) to {sg(li[n0][2])}% (R = {li[n0][3]:.1f} kpc) at n = {n0}, and from {sg(li[n1][0])}% "
        f"(R = {li[n1][1]:.1f}) to {sg(li[n1][2])}% (R = {li[n1][3]:.1f}) at n = {n1}; the typical in-range error does not "
        f"shrink with n (median |error| {li[n0][4]:.0f}% at n = {n0}, {li[n1][4]:.0f}% at n = {n1}). At the Sun sphere it "
        f"is {sg(ln[n0][8.1][0][0])}% at n = {n0}, {sg(ln[300][8.1][0][0])}% at n = 300, {sg(ln[500][8.1][0][0])}% at "
        f"n = 500 and {sg(ln[n1][8.1][0][0])}% at n = {n1}. Inward of the Sun the model is smoother than the truth at "
        f"every n: FIRE's baryons have strong structure at this scale (the sphere at R = 7.1 kpc holds "
        f"{S['spike'][7.1][0]:.3f}&nbsp;{DENS} of gas and {S['spike'][7.1][1]:.3f} of stars, vs {S['spike'][6.6][0]:.3f} and "
        f"{S['spike'][6.6][1]:.3f} half a kiloparsec inward), which the model does not resolve (median ρ<sub>tot</sub> "
        f"error at 7.1 kpc: {sg(ln[n0][7.1][0][0])}% at n = {n0}, {sg(ln[n1][7.1][0][0])}% at n = {n1}). Because "
        "ρ<sub>DM</sub> is a small residual of two large numbers, this baryonic structure appears directly as spikes in "
        f"the DM row (median ρ<sub>DM</sub> error at 7.1 kpc: {sg(ln[n1][7.1][1][0])}% at n = {n1}; at the Sun sphere: "
        f"{sg(ln[n1][8.1][1][0])}%). Local (0.5-kpc) dark-matter estimates are therefore dominated by how well the "
        "small-scale baryons are known and resolved; the 2-kpc sphere of Figure 1 averages this out (earlier work, nb04, "
        "already recommended R ≥ 2 kpc)."))

    # ---------------- figure 5 + table 2
    cv = S["conv"]
    small = [n for n in N if n <= 150]
    rising = [n for n in small if cv[n]["g2500"] > cv[n]["g2250"] * 1.01]
    A(fig("clean_convergence", 6.9, heading="Figure 5 — Convergence with training", caption=
          "<b>Figure 5</b> (clean_convergence.pdf). Median over the 1,000 models at each n of the acceleration error "
          "(left), the ρ<sub>DM</sub> error (middle) and the training loss (right), every 50 epochs. "
          "Light to dark: n = 50 → 2000."))
    A(p("<b>What it shows.</b> " +
        "For n ≤ 150 the acceleration error changes little after ~1,000 epochs (between epochs 1000 and 2500: "
        + ", ".join(f"{sg(100 * (cv[n]['g2500'] / cv[n]['g1000'] - 1))}% at n = {n}" for n in small) +
        "), with a shallow minimum at epochs "
        + ", ".join(f"{cv[n]['gmin_ep']}" for n in small) + " respectively"
        + (f"; at n = {', '.join(str(n) for n in rising)} it is still rising at the last epoch" if rising else "") +
        ". This is a slight late overfit of FIRE's small-scale structure: the training loss keeps falling while the "
        f"error on held-out truth rises (n = {n0}: minimum {cv[n0]['gmin']:.2f}% at epoch {cv[n0]['gmin_ep']}, "
        f"{cv[n0]['g2500']:.2f}% at 2500). For n ≥ 500 everything is still improving at the last epoch: between epochs "
        f"2000 and 2500 the median acceleration error at n = {n1} goes {cv[n1]['g2000']:.2f}% → {cv[n1]['g2500']:.2f}% "
        f"and the median ρ<sub>DM</sub> error {sg(cv[n1]['dm2000'], 1)}% → {sg(cv[n1]['dm2500'], 1)}%. The error-vs-n slope "
        "of Figure 1 therefore depends on the budget at both ends (Table 2, and the 10,000-epoch test in Figures 6 and 7)."))
    rows = [["n", "acc. 1000", "acc. 2000", "acc. 2500", "acc. min (epoch)", f"{RHO}<sub>DM</sub> 1000",
             f"{RHO}<sub>DM</sub> 2000", f"{RHO}<sub>DM</sub> 2500"]]
    for n in N:
        c = cv[n]
        rows.append([n, f"{c['g1000']:.2f}", f"{c['g2000']:.2f}", f"{c['g2500']:.2f}", f"{c['gmin']:.2f} ({c['gmin_ep']})",
                     sg(c['dm1000'], 1), sg(c['dm2000'], 1), sg(c['dm2500'], 1)])
    A(KeepTogether([
        p("<b>Table 2.</b> Production run, median over the 1,000 models per n at epochs 1000 / 2000 / 2500, in %: "
          f"acceleration error and signed {RHO}<sub>DM</sub> error; 'min' is the lowest median acceleration error over "
          "the run and its epoch.", CAP),
        table(rows, [0.5, 0.75, 0.75, 0.75, 1.15, 0.95, 0.95, 0.95])]))

    # ---------------- figures 6 + 7 + table 3
    if st is not None:
        L, sv = S["L"], S["sub_vs_prod"]
        A(fig("clean_long_convergence", 6.9, heading="Figure 6 — Training to 10,000 epochs (diagnostic)", caption=
              "<b>Figure 6</b> (clean_long_convergence.pdf). Catalog chunk 0 (10 catalogs × 10 members = 100 models per "
              "n) retrained with the same seeds to 10,000 epochs; the first 2500 epochs reproduce the production run. "
              "Median acceleration error (left), ρ<sub>DM</sub> error (middle) and Sun offset "
              "|â(x<sub>⊙</sub>) − a<sub>⊙</sub>| (right). Dotted: the production budget."))
        rows = [["n", "acc. 2500", "acc. 5000", "acc. 10000", "acc. min (epoch)", f"{RHO}<sub>DM</sub> 2500",
                 f"{RHO}<sub>DM</sub> 5000", f"{RHO}<sub>DM</sub> 10000"]]
        for n in st.index:
            rows.append([n, f"{L[n]['g2500']:.2f}", f"{L[n]['g5000']:.2f}", f"{L[n]['g10000']:.2f}",
                         f"{st.loc[n, 'gacc_best']:.2f} ({st.loc[n, 'best_epoch']})", sg(L[n]['dm2500'], 1),
                         sg(L[n]['dm5000'], 1), sg(L[n]['dm10000'], 1)])
        A(KeepTogether([
            p("<b>Table 3.</b> The 100-model diagnostic: medians at epochs 2500 / 5000 / 10000 (%).", CAP),
            table(rows, [0.5, 0.75, 0.75, 0.8, 1.15, 0.95, 0.95, 0.95])]))
        dacc = max(abs(sv[n][0]) for n in st.index if n >= 200)
        A(p("<b>What it shows.</b> " +
            "Relative to epoch 2500, training to 10,000 epochs changes the median acceleration error by "
            + ", ".join(f"{sg(100 * (L[n]['g10000'] / L[n]['g2500'] - 1))}% (n = {n})" for n in st.index) +
            f". At n = {n1} the median ρ<sub>DM</sub> error goes {sg(L[n1]['dm2500'], 1)}% → {sg(L[n1]['dm5000'], 1)}% → "
            f"{sg(L[n1]['dm10000'], 1)}% at 2500 / 5000 / 10000 epochs. From 2500 to 5000 epochs the ρ<sub>DM</sub> bias "
            "falls at every n, even where the acceleration error is over-training "
            f"(n = 200: {sg(L[200]['dm2500'], 1)}% → {sg(L[200]['dm5000'], 1)}% while the acceleration error rises "
            f"{L[200]['g2500']:.2f}% → {L[200]['g5000']:.2f}%); at 10,000 epochs it is still below its 2500-epoch value at "
            "every n, though not monotonically"
            + (f" (n = 200 climbs back to {sg(L[200]['dm10000'], 1)}%)" if L[200]['dm10000'] > L[200]['dm5000'] else "") +
            ". The best stopping point therefore depends on the metric as well as on n. These 100 models are the first "
            f"ten catalogs: at epoch 2500 they match the production acceleration medians to within {dacc:.2f} percentage "
            f"points for n ≥ 200 ({L[n0]['g2500']:.2f}% vs {cv[n0]['g2500']:.2f}% at n = {n0}), but their small-n "
            f"ρ<sub>DM</sub> medians are noisy ({sg(sv[n0][1], 1)}% vs {sg(sv[n0][2], 1)}% over all 1,000 models at "
            f"n = {n0}). Read Table 3 as changes with training, not as levels."))
        b, ov = S["b"], S["over10k"]
        A(fig("clean_stopping", 5.6, heading="Figure 7 — How the stopping rule changes the n-dependence", caption=
              "<b>Figure 7</b> (clean_stopping.pdf). The 100-model diagnostic of Figure 6, read at three stopping points: "
              "the production budget (2500 epochs), a 4× longer fixed budget, and the epoch where the median "
              "acceleration error is lowest for that n (an oracle that uses the truth: a lower bound on the median "
              "acceleration error for one stopping epoch per n, not a usable rule). The right panel shows "
              "ρ<sub>DM</sub> at that same acceleration-optimal epoch, which is not a bound for ρ<sub>DM</sub>: it is "
              f"worse than the production budget at n = {n0} ({sg(st.loc[n0, 'rhodm_best'], 1)}% vs "
              f"{sg(st.loc[n0, 'rhodm_2500'], 1)}%) and n = 200 ({sg(st.loc[200, 'rhodm_best'], 1)}% vs "
              f"{sg(st.loc[200, 'rhodm_2500'], 1)}%)."))
        A(p("<b>What it shows.</b> " +
            f"No fixed budget suits every n. The production budget is close to the acceleration optimum at n ≤ 200 "
            f"(n = 200: {st.loc[200, 'gacc_2500']:.2f}% vs best {st.loc[200, 'gacc_best']:.2f}% at epoch "
            f"{st.loc[200, 'best_epoch']}) but stops far too early at n = {n1} ({st.loc[n1, 'gacc_2500']:.2f}% vs best "
            f"{st.loc[n1, 'gacc_best']:.2f}% at epoch {st.loc[n1, 'best_epoch']}). The best epoch grows with n "
            f"({', '.join(str(e) for e in st['best_epoch'])} for n = {', '.join(str(n) for n in st.index)}). The fitted "
            f"exponent b (error ∝ n<super>−b</super>, n ≥ 200) is {b['2500']:.2f} at the production budget and "
            f"{b['best']:.2f} at the best epoch per n, so the production curve in Figure 1 is too flat. A fixed 10,000-epoch "
            f"budget gives b = {b['10000']:.2f}, but that overshoots rather than measuring the slope better: it over-trains "
            "n = 200–1000 (median error " + ", ".join(f"{ov[n]:.0f}%" for n in st.index if 200 <= n <= 1000) +
            f" above the best epoch, against {ov[n1]:.0f}% at n = {n1})."))

    # ---------------- figure 8 + anchor + table 4
    var = S["var"]
    shift_big = max(abs(S["ens_median_shift"][n]) for n in N if n >= 200)
    A(fig("clean_ensemble_size", 6.9, heading="Figure 8 — Ensemble size", caption=
          "<b>Figure 8</b> (clean_ensemble_size.pdf). Median (open marker), 50% (thick bar) and 90% (thin bar) over all "
          "disjoint K-member subsets of each catalog's 10 members (K = 1: every model; K = 10: one ensemble per catalog), "
          "for n = 50, 200, 2000; the series are offset slightly in K."))
    A(p("<b>What it shows.</b> " +
        f"Ensembling helps the acceleration error most at large n (n = {n1}: {ind[n1]['gacc'][0]:.2f}% → "
        f"{ens[n1]['gacc'][0]:.2f}%) and narrows the density spread at large n, but leaves the density bias in place. The "
        "reason is in Table 4: at small n the spread between catalogs dominates, at large n the spread between "
        "initializations of the same catalog does; an ensemble over initializations removes only the latter. For the "
        "linear density metrics a catalog's ensemble value is exactly the mean of its members' values, so the mean error "
        "over catalogs cannot change; the median can still move slightly (by at most "
        f"{shift_big:.1f} percentage points in ρ<sub>DM</sub> for n ≥ 200, and {sg(S['ens_median_shift'][n0], 1)} at "
        f"n = {n0}, within the sampling uncertainty of a median over 100 catalogs)."))
    ae = S["anchor_ens"]
    lo_off = min(ind[n]['sun_off'][0] for n in N if n <= 1000)
    hi_off = max(ind[n]['sun_off'][0] for n in N if n <= 1000)
    A(p("<b>Absolute field and the Sun anchor.</b> " +
        "The data term is Sun-relative and cannot see a constant offset, so only the soft anchor, whose relative weight "
        "is 3/(n+3), pins the absolute field. The median Sun offset stays at "
        f"{lo_off:.2f}–{hi_off:.2f}&nbsp;{ACC} from n = {n0} to 1000 although that weight falls {(1003 / 53):.0f}×, then rises "
        f"to {ind[1500]['sun_off'][0]:.2f} at n = 1500 and {ind[n1]['sun_off'][0]:.2f} at n = {n1} "
        f"({100 * ind[n1]['sun_off'][0] / S['a_sun']:.1f}% of |a<sub>⊙</sub>| = {S['a_sun']:.2f}), and it keeps growing with "
        "longer training (Figure 6). At small n the offset is random and averages out in 10-member ensembles "
        f"(ensemble median {max(ae[n] for n in N if n <= 500):.2f} or less for n ≤ 500); at n = {n1} it is systematic "
        f"(ensemble median {ae[n1]:.2f}). The weak anchor is the likely enabler, but this was not tested. None of the "
        "figures is affected (the Sun-relative error, the Gauss fluxes and full-ring averages are blind to a constant "
        "offset, and the Sun-wedge curve uses the observer-referenced field), but the absolute-field error is not "
        f"monotonic in n ({ind[1000]['acc'][0]:.2f}% at n = 1000, {ind[n1]['acc'][0]:.2f}% at n = {n1}). If absolute "
        "fields matter, the anchor weight should scale with n, or the anchor be imposed exactly."))
    rows = [["n", "acc. between", "acc. within", f"{RHO}<sub>tot</sub> between", f"{RHO}<sub>tot</sub> within",
             f"{RHO}<sub>DM</sub> between", f"{RHO}<sub>DM</sub> within"]]
    for n, r in var.iterrows():
        rows.append([n] + [f"{v:.2f}" for v in r.values])
    A(KeepTogether([
        p("<b>Table 4.</b> Standard deviation (percentage points) of each metric within a catalog (σ<sub>W</sub>: "
          "root-mean-square over catalogs of the spread of its 10 members, i.e. initialization + collocation points) "
          "and between catalogs (σ<sub>B</sub> = √(var(catalog means) − σ<sub>W</sub>²/10): the catalog-to-catalog "
          "part, with the residual initialization noise of a 10-member mean removed).", CAP),
        table(rows, [0.5, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95])]))

    # ---------------- decisions
    A(p("Open decisions", H2))
    A(bullets([
        "<b>Stopping rule for clean data (most important).</b> The fixed 2500-epoch budget of methods.tex is near the "
        "acceleration optimum for small catalogs and far too short for large ones (Figures 5–7), which flattens the "
        "error-vs-n curve, and the best stopping point also differs between metrics. Options: (a) keep it and present "
        "Figure 1 explicitly as fixed-budget results; (b) a per-n stopping rule that uses no truth, e.g. held-out pulsars "
        "or leave-one-out on the clean catalog (the LOO machinery of loo_vs_chi.py exists); (c) a learning-rate schedule "
        f"plus a longer budget, checked at both ends of n. Re-running the full grid costs about {S['gpu_h']:.1f} GPU-hours "
        "per 2500 epochs.",
        "<b>Which rotation curve.</b> The full-ring average (methods.tex) is mostly extrapolation; the Sun-wedge version "
        "shows what the pulsars constrain. Showing both side by side makes that point; the r<sub>s</sub> switch needs "
        "either a sentence or an r<sub>0</sub> ablation if anything beyond 15 kpc is shown.",
        "<b>Acceleration-error normalization.</b> Keep |δ(<b>a</b> − <b>a</b><sub>⊙</sub>)|/|<b>a</b>| (matches earlier "
        f"runs) and state it, or normalize by the mean Sun-relative signal in the bubble ({S['acc_norm'][1]:.1f}&nbsp;{ACC}; "
        f"errors ~{S['acc_norm'][0] / S['acc_norm'][1]:.1f}× larger at every n).",
        "<b>Paper figures.</b> Nothing has been copied into accelerations-paper yet. All figures use the paper style "
        "(scienceplots, the paper palette, frameless legends, sentence-case labels). Figures 1–6 and 8 are 7.2 in wide "
        "for full text width; Figure 7 is 5.6 in.",
    ]))

    # ---------------- audit + reproducibility
    A(p("Independent audit", H2))
    A(p(audit_text))
    A(p("Reproducing", H2))
    A(p("<font name='DVM' size='7.5'>cd galactoPINNs<br/>"
        "D=clean_experiments/fire_sims_v2/clean_data<br/>"
        "bash $D/run_all.sh status            # what exists<br/>"
        "bash $D/run_all.sh all               # inputs → gate → train → finish (Figures 1–5, 8)<br/>"
        "sbatch -p mit_normal_gpu -A mit_amf_advanced_gpu -q mit_amf_advanced_gpu --gres=gpu:l40s:1 \\<br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;-t 00:50:00 --array=0-4 $D/slurm/long.sbatch   # 10k-epoch test → results_long/<br/>"
        ".venv/bin/python $D/plots.py         # all figures → $D/figs/<br/>"
        "PYTHONPATH=&lt;reportlab site-packages&gt; .venv/bin/python $D/make_report.py   # this report"
        "</font>"))
    A(p("Code and decisions: clean_data/PLAN.md, STATUS.md, train_clean.py, common.py, plots.py; notebooks "
        "01_error_vs_n … 04_diagnostics plot whatever shards exist. Final parameters of all 11,000 models: "
        "/orcd/data/mki_aryeh/001/pablomer/galactopinns_clean_data/params/.", SMALL))

    out.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(out), pagesize=letter, leftMargin=0.8 * inch, rightMargin=0.8 * inch,
                            topMargin=0.7 * inch, bottomMargin=0.7 * inch,
                            title="Clean-data recovery vs number of pulsars", author="galactoPINNs clean_data run")

    def footer(canvas, doc_):
        canvas.saveState()
        canvas.setFont("DV", 7.5)
        canvas.setFillColor(colors.HexColor("#777777"))
        canvas.drawString(0.8 * inch, 0.45 * inch, "Clean-data recovery vs n · galactoPINNs fire_sims_v2/clean_data")
        canvas.drawRightString(letter[0] - 0.8 * inch, 0.45 * inch, f"{doc_.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=HERE / "report" / "clean_data_report.pdf")
    ap.add_argument("--audit", type=Path, default=HERE / "report" / "audit.txt",
                    help="paragraph summarizing the independent audit")
    args = ap.parse_args()
    audit = args.audit.read_text().strip() if args.audit.exists() else "(no audit summary found)"
    res = C.load_results(verbose=False)
    long_dir = HERE / "results_long"
    res_long = (C.load_results(results=long_dir, verbose=False)
                if (long_dir / "shards").exists() and any((long_dir / "shards").glob("n*_c*.npz")) else None)
    print("wrote", build(res, res_long, args.out, audit))
