"""Build tidal_tensor_primer.pdf (reportlab). Run make_figs.py first.

reportlab is not in the project venvs; run with
  PYTHONPATH=<dir with reportlab> .venv/bin/python make_pdf.py
"""
import json
from pathlib import Path

import matplotlib
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, ListFlowable, ListItem, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

HERE = Path(__file__).resolve().parent
FIG = HERE / "figs"
OUT = HERE / "tidal_tensor_primer.pdf"
S = json.load(open(HERE / "asym_summary.json"))

# DejaVu Sans has Greek, the solar symbol and math signs; reportlab's built-in fonts do not
_TTF = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
for name, f in (("DV", "DejaVuSans.ttf"), ("DV-B", "DejaVuSans-Bold.ttf"),
                ("DV-I", "DejaVuSans-Oblique.ttf"), ("DV-BI", "DejaVuSans-BoldOblique.ttf")):
    pdfmetrics.registerFont(TTFont(name, str(_TTF / f)))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-BI")

SS = getSampleStyleSheet()
INK = colors.HexColor("#1a1a1a")
BODY = ParagraphStyle("body", parent=SS["BodyText"], fontName="DV", fontSize=9.3, leading=13.2,
                      alignment=TA_LEFT, spaceAfter=5, textColor=INK)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=7.8, leading=10.2, textColor=colors.HexColor("#444444"))
H2 = ParagraphStyle("h2", parent=SS["Heading2"], fontName="DV-B", fontSize=11.5, leading=15, spaceBefore=9,
                    spaceAfter=4, textColor=INK)
TITLE = ParagraphStyle("title", parent=SS["Heading1"], fontName="DV-B", fontSize=18, leading=22, spaceAfter=3,
                       textColor=INK)
SUB = ParagraphStyle("sub", parent=BODY, fontSize=9.5, textColor=colors.HexColor("#52514e"), spaceAfter=8)
CAP = ParagraphStyle("cap", parent=BODY, fontSize=8.0, leading=10.6, textColor=colors.HexColor("#333333"),
                     spaceBefore=3, spaceAfter=8)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=7.6, leading=9.4, spaceAfter=0)
BOX = ParagraphStyle("box", parent=BODY, backColor=colors.HexColor("#f3f6fb"), borderColor=colors.HexColor("#b7d3f6"),
                     borderWidth=0.6, borderPadding=6, spaceBefore=6, spaceAfter=10)
U2 = "(km&nbsp;s<super>−1</super>&nbsp;kpc<super>−1</super>)<super>2</super>"
DENS = "M<sub>⊙</sub>&nbsp;pc<super>−3</super>"
ACC = "mm&nbsp;s<super>−1</super>&nbsp;yr<super>−1</super>"
KMSKPC = "km&nbsp;s<super>−1</super>&nbsp;kpc<super>−1</super>"


def p(t, st=BODY):
    return Paragraph(t, st)


def T(i, j):
    return f"T<sub>{i}{j}</sub>"


def bullets(items, st=BODY):
    return ListFlowable([ListItem(p(t, st), leftIndent=10, value="•") for t in items], bulletType="bullet",
                        start="•", leftIndent=12, bulletFontName="DV")


def img(name, width):
    path = FIG / name
    w, h = PILImage.open(path).size
    return Image(str(path), width=width * inch, height=width * inch * h / w)


def eq(name, scale=1.0):
    """mathtext PNG at 300 dpi, shown at ~10.5 pt (rendered at 11.5 pt)."""
    w, h = PILImage.open(FIG / f"{name}.png").size
    wi = w / 300 * 0.92 * scale
    return Table([[Image(str(FIG / f"{name}.png"), width=wi * inch, height=wi * inch * h / w)]],
                 colWidths=[6.9 * inch], style=[("ALIGN", (0, 0), (-1, -1), "CENTER"),
                                                ("TOPPADDING", (0, 0), (-1, -1), 3),
                                                ("BOTTOMPADDING", (0, 0), (-1, -1), 5)])


def table(rows, widths, header_rows=1, shade_rows=()):
    t = Table([[p(str(c), CELL) for c in r] for r in rows], colWidths=[w * inch for w in widths])
    style = [("LINEBELOW", (0, header_rows - 1), (-1, header_rows - 1), 0.6, colors.HexColor("#898781")),
             ("LINEABOVE", (0, 0), (-1, 0), 0.6, colors.HexColor("#898781")),
             ("LINEBELOW", (0, -1), (-1, -1), 0.6, colors.HexColor("#898781")),
             ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 2),
             ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]
    for r in shade_rows:
        style.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#f4f3ef")))
    t.setStyle(TableStyle(style))
    return t


def fmt3(v, nd=0):
    return " / ".join(f"{x:.{nd}f}" for x in v)


story = []
story += [p("The local tidal tensor from pulsar accelerations", TITLE),
          p("A short primer for the galactoPINNs accelerations paper, and what it can say about asymmetry · "
            "13 October 2026", SUB)]

story.append(p(
    "<b>In one paragraph.</b> The tidal tensor <b>T</b> is the gradient of the gravitational acceleration at the Sun. "
    "Its 6 numbers hold everything a pulsar's line-of-sight (LOS) acceleration can tell you at first order: the local "
    "density (trace), the in-plane tide that defines <i>dynamical</i> Oort constants, and three components that vanish "
    "for an axisymmetric, north–south-symmetric galaxy, i.e. clean <i>asymmetry</i> tests. Direct Taylor fits to "
    "real pulsars are badly biased, because the disk's vertical structure breaks the expansion. A PINN avoids that and "
    "lets us pick the averaging scale. With today's 47 pulsars, the asymmetry terms can only be <i>bounded</i> "
    "(±150–650 " + U2 + " with Gaussian noise; ~1.45× wider with Donlon+2025's Lorentzian intrinsic scatter), not "
    "detected at FIRE-like amplitudes.", BOX))

# ---------------------------------------------------------------- 1
story.append(p("1. What it is", H2))
story.append(p("Taylor-expand the acceleration field around the Sun. The first-order coefficient is the tidal "
               "tensor:"))
story.append(eq("eq_def"))
story.append(p(
    "Because <b>a</b> = −∇Φ is curl-free, <b>T</b> is symmetric: 6 independent numbers. It is the force-field analogue "
    "of the velocity-gradient tensor whose components are the Oort constants. It has units of 1/time<super>2</super> "
    "rather than 1/time, and it describes the force itself, not how stars move in it. Unit: " + U2 + ". A component "
    "of 1000 " + U2 + " produces 1.02 " + ACC + " of LOS acceleration per kpc of distance. Frame: <i>x</i> toward the "
    "Galactic centre, <i>y</i> along rotation (<i>l</i> = 90°), <i>z</i> toward the NGP."))
rows = [["", T("x", "x"), T("y", "y"), T("z", "z"), T("x", "y"), T("x", "z"), T("y", "z"), "ρ [" + DENS + "]"],
        ["MW2022 (gala), point at the Sun", "866", "−798", "−7133", "0", "0 (−52 at z<sub>⊙</sub> = 21 pc)", "0",
         "0.131"],
        ["Heisler–Tremaine, Gaia A = 15.3, B = −11.9; ρ = 0.1", "925", "−740", "−5590", "0", "0", "0", "0.10"],
        ["FIRE m12i, 1-kpc bubble", "1247", "−950", "−2270", "198", "165", "51", "0.037"],
        ["FIRE m12i, 2-kpc bubble", "909", "−934", "−1929", "57", "75", "10", "0.036"]]
story.append(KeepTogether([
    table(rows, [2.05, 0.5, 0.5, 0.55, 0.5, 1.15, 0.45, 0.75]),
    p("Table 1. Reference tensors in " + U2 + ". The m12i rows are least-squares linear fits to particle-truth "
      "accelerations at uniform points within 1 or 2 kpc of the 'Sun' (equivalent to an (R²−r²)-weighted ball "
      "average). The m12i tensor is strongly scale-dependent: within 0.5 kpc the off-diagonals reach 200–400.", CAP)]))

# ---------------------------------------------------------------- 2
story.append(p("2. What a pulsar measures", H2))
story.append(eq("eq_los"))
story.append(p(
    "Here a<sub>los</sub> is the <i>Sun-relative</i> LOS acceleration: what the timing measures after the Shklovskii "
    "and intrinsic corrections, with the catalog sign convention verified against MW2022. The Sun's absolute "
    "acceleration is a uniform offset and drops out of <b>T</b>. Each pulsar measures one projection:"))
story.append(eq("eq_sky", 0.95))
story.append(p(
    "On the sky this contains only two angular scales: the monopole tr<b>T</b>/3 (<i>ℓ</i> = 0) and five quadrupole "
    "patterns (<i>ℓ</i> = 2). Six or more well-spread sightlines determine <b>T</b>. The next Taylor order (third "
    "derivatives of Φ, ∝ d²) is odd in n̂ (<i>ℓ</i> = 1, 3). On a lopsided sky it leaks into a fitted <b>T</b>."))
story.append(KeepTogether([
    img("fig_sky.png", 6.9),
    p("Figure 1. Sky patterns of a<sub>los</sub>/d = n̂<super>T</super><b>T</b>n̂ (Mollweide, Galactic coordinates, "
      "<i>l</i> increasing to the left). <b>Top:</b> an axisymmetric MW-like tensor (Heisler–Tremaine, A = 15.3, "
      "B = −11.9 " + KMSKPC + ", ρ = 0.1 " + DENS + "). Panel (a) shows all terms; (b) the in-plane 'Oort' part "
      "(note its ±1.0 colour scale); (c) the vertical part. The vertical tide dominates: |" + T("z", "z") + "| ≈ 6|"
      + T("x", "x") + "|. <b>Bottom:</b> the three off-diagonal patterns for an amplitude of 100 " + U2 + ". "
      "These vanish for an axisymmetric, N–S-symmetric galaxy seen from its midplane. Dots: the 47 pulsars of "
      "the repo's Donlon+2025 sample.", CAP)]))

# ---------------------------------------------------------------- 3
story.append(p("3. The trace is the density; data measure sphere averages", H2))
story.append(eq("eq_trace", 0.9))
story.append(p(
    "Poisson's equation makes the trace −4πG times the <i>total</i> density (stars + gas + dark matter) at a point. "
    "Data at finite distance measure averages instead. The top-hat sphere average of <b>T</b> is a surface integral "
    "of <b>a</b> (divergence theorem), so a constant offset integrates to zero and the average is gauge-free. Its "
    "trace is exactly the Gauss-flux density already in the paper."))
story.append(p(
    "The decomposition on the right is exact. Mass <i>inside</i> the sphere contributes only to the isotropic part. "
    "The traceless part comes only from mass <i>outside</i> it, but 'outside' includes the disk just beyond the "
    "sphere's edge in the plane (and, for R below the scale height, the disk above and below it), which is why the "
    "local disk dominates the traceless " + T("z", "z") + "."))
story.append(p(
    "The tensor is scale-dependent. In MW2022, ⟨" + T("z", "z") + "⟩ falls to 54% (R = 0.5 kpc) and 22% (R = 2 kpc) "
    "of its point value, and ρ̄ = 0.070 and 0.029 against a point value of 0.131 " + DENS + "."))
story.append(p(
    "A direct Taylor fit therefore cannot recover the point value. A linear-<b>T</b> fit to noise-free MW-like "
    "potentials at the real pulsar positions returns ρ ≈ 0.055–0.061 " + DENS + " <i>whatever the true ρ</i> (0.10 "
    "for MW2015, 0.13 for MW2022, 0.19 for MW2022 plus a thin layer), and for MW2022 " + T("z", "z") + " is biased "
    "by ~7σ. Donlon+2025 likewise find that linear models underestimate the Oort limit "
    "by 40–70%. A PINN avoids the truncation: it is curl-free and effectively integrates along rays, and it lets us "
    "<i>choose</i> the averaging scale. We adopt sphere averages at R = 1 and 2 kpc."))

# ---------------------------------------------------------------- 4
story.append(p("4. Link to the Oort constants", H2))
story.append(p("Assume an axisymmetric potential that is symmetric about the midplane, circular orbits, and the Sun "
               "in the midplane. Then (Heisler &amp; Tremaine 1986; checked to machine precision):"))
story.append(eq("eq_ht"))
story.append(p("and conversely"))
story.append(eq("eq_inv", 0.92))
story.append(bullets([
    "<b>Dynamical Oort constants.</b> The in-plane tidal tensor gives Oort constants from the force field, with no "
    "kinematic assumptions. Pulsars in the plane see the pattern (A²−B²) + 2AΩ cos 2l (Fig. 1b).",
    "<b>What has no tidal counterpart.</b> <b>T</b> has no antisymmetric part, so the vorticity B enters only through "
    "Ω = A − B. The kinematic C and K have no <i>direct</i> tidal counterpart: <b>T</b> does not determine them, "
    "and they enter <b>T</b> only through a dynamical relation. For a steady, cold flow with velocity-gradient "
    "tensor <b>G</b>, <b>T</b> = <b>G</b>² + (<b>v</b>·∇)<b>G</b>. This is verified to 10<super>−12</super> for the "
    "in-plane (x, y) block with circular flow in MW2022; " + T("z", "z") + " has no cold-flow counterpart, because "
    "vertical support needs velocity dispersion. Velocity dispersion (asymmetric drift) and time dependence add "
    "further terms.",
    "<b>Donlon+2024's values.</b> Their pulsar Oort constants (A = 15.4 ± 2.6, B = −13.1 ± 2.6 " + KMSKPC + ") come "
    "from a single fitted rotation-curve slope with V<sub>LSR</sub> and R<sub>⊙</sub> held fixed, so A − B = 28.5 by "
    "construction. The tensor measures " + T("x", "x") + " and " + T("y", "y") + " separately.",
    "<b>Two acceleration-only routes from the PINN.</b>"
    "<br/>(i) <i>Direct</i>: v<sub>c</sub>²(R) = R⟨−a<sub>R</sub>⟩ on rings, then Ω, A, B from v<sub>c</sub> and "
    "dv<sub>c</sub>/dR at R<sub>⊙</sub>. This needs the absolute acceleration: anchored in mocks, and by Gaia's "
    "solar acceleration for real data."
    "<br/>(ii) <i>Tensor</i>: the inverse map above. It uses only gradients, i.e. what pulsars constrain, but "
    "assumes axisymmetry."
    "<br/>The two routes agree only for an axisymmetric potential. Route (i) averages over the ring, so its Ω² "
    "differs from −" + T("y", "y") + " by Φ<sub>φφ</sub>/R² plus the non-axisymmetric part of a<sub>R</sub> at the "
    "Sun, and its A and B also pick up the non-axisymmetric part of Φ<sub>RR</sub>. The local version, −"
    + T("y", "y") + " − (−a<sub>R,⊙</sub>/R<sub>⊙</sub>) = Φ<sub>φφ</sub>/R², is itself an asymmetry test (§5).",
    "<b>Expected precision.</b> With today's catalog, an axisymmetric 3-parameter fit gives σ(A, B) ≈ 1.5 / 2.5 "
    + KMSKPC + " from measurement errors alone (2 / 5.5 with the off-diagonals free), and ≈ 4 / 9–11 with "
    "ξ = 1.6 " + ACC + ". Gaia kinematics give ±0.4, so the Oort constants are a consistency check, not the "
    "selling point.",
]))

# ---------------------------------------------------------------- 5
story.append(p("5. Can the tensor measure asymmetry?", H2))
story.append(eq("eq_asym", 0.92))
story.append(p(
    "Yes, in a precise sense: <b>three components vanish identically</b> for a potential that is axisymmetric and "
    "N–S symmetric about the Sun's plane. Above, <i>x</i> = −R̂ and <i>y</i> = φ̂ at the Sun, with φ increasing in "
    "the direction of Galactic rotation; with the right-handed φ = atan2(y, x) of astropy and gala, <i>y</i> = −φ̂ "
    "and the signs of the " + T("x", "y") + " and " + T("y", "z") + " expressions flip. Each component is a null "
    "test:"))
story.append(bullets([
    T("x", "y") + ": in-plane non-axisymmetry (bar, spiral arms).",
    T("x", "z") + ": radial–vertical coupling, i.e. a tilted, offset or radially corrugated midplane. The Sun's own height "
    "(z<sub>⊙</sub> ≈ 21 pc) gives ≈ −52 " + U2 + " in MW2022, which must be modelled.",
    T("y", "z") + ": azimuthal–vertical coupling, i.e. a warp or an azimuthal corrugation.",
    "A fourth test compares −" + T("y", "y") + " with Ω<sub>c</sub>² = −a<sub>R,⊙</sub>/R<sub>⊙</sub> from the "
    "absolute solar acceleration. The difference is Φ<sub>φφ</sub>/R².",
]))
story.append(p(
    "<b>Not in T:</b> the N–S asymmetry Donlon et al. measure is |a<sub>z</sub>(+z)| ≠ |a<sub>z</sub>(−z)|, i.e. "
    "a<sub>z</sub>(+z) + a<sub>z</sub>(−z) ≠ 0 (their z³ term in Φ). That is a third-derivative, odd-harmonic "
    "effect; the signed difference a<sub>z</sub>(+z) − a<sub>z</sub>(−z) ≈ 2" + T("z", "z") + "z <i>is</i> in "
    "<b>T</b>. The PINN models the full Φ, so it can extract the asymmetric part too, but it is a different "
    "statistic."))
story.append(p(
    "<b>How big is the signal?</b>"
    "<br/>• m12i: 57 / 75 / 10 " + U2 + " at 2 kpc and 198 / 165 / 51 at 1 kpc (" + T("x", "y") + " / "
    + T("x", "z") + " / " + T("y", "z") + "), reaching 200–400 at 0.5 kpc."
    "<br/>• Typical for a FIRE MW-mass disk: over 16 Sun-like observers on the m12i solar circle, the top-hat "
    "2-kpc sphere tensor has median |" + T("x", "y") + "|, |" + T("x", "z") + "|, |" + T("y", "z") + "| ≈ 23 / 23 / "
    "21 (max 117), and the 1-kpc tensor 72 / 53 / 33 (max 217)."
    "<br/>• Milky Way (order of magnitude): a spiral arm perturbs <b>T</b> by |δT| ~ 10²–7×10², mostly in "
    + T("x", "x") + ". Its " + T("x", "y") + " share is ≈ sin p cos p ≈ 0.2 of that (≲ 10²–1.5×10²). The bar "
    "gives ≲ tens, plus the z<sub>⊙</sub> term in " + T("x", "z") + "."
    "<br/><b>How well can we measure it?</b>"
    "<br/>• The real 47-pulsar geometry gives a linear Fisher σ of " + fmt3([S["fisher_S47"]["xi=0.0"][k]
                                                                            for k in ("Txy", "Txz", "Tyz")])
    + " with measurement errors only, and "
    + fmt3([S["fisher_S47"]["xi=1.6"][k] for k in ("Txy", "Txz", "Tyz")])
    + " with ξ = 1.6 " + ACC + " added in quadrature. That is a Gaussian stand-in for Donlon+2025's Lorentzian "
    "intrinsic-scatter term; treating ξ as a Lorentzian width (Voigt noise) halves the information per pulsar, "
    "giving ≈ 430 / 760 / 920."
    "<br/>• Figure 2 and Table 2 use the 22,000 already-trained m12i models, with no retraining."))
story.append(KeepTogether([
    img("fig_asym.png", 6.9),
    p("Figure 2. Recovery of the three asymmetry components on FIRE m12i vs number of pulsars, for PINNs trained on "
      "realistic-noise (blue) and noise-free (green) catalogs. PINN lines are "
      "medians over 1000 models (100 catalogs × 10 members) and use the same 2-kpc-bubble estimator as the truth "
      "(dashed). The Taylor line is the median of 100 per-catalog fits applied directly to the same noisy training "
      "catalogs; it targets a differently weighted tensor. Shaded bands are 16–84% (±1σ-equivalent) and dotted lines "
      "2.3–97.7% (±2σ-equivalent) of the estimates; at small n they extend beyond the ±150 range shown. The error bar at the left (value printed in each panel) is the ±1σ linear-fit Fisher "
      "forecast for the real 47-pulsar catalog with its measurement errors. m12i mock frame.", CAP)]))


def row(n):
    def g(key, f):
        return S["rows"][f"{key}|n={n}"][f][3:]
    return [str(n), fmt3(g("noisy:bub_a_chi:R2", "catalog_scatter")), fmt3(g("noisy:bub_a_chi:R2",
            "snr_truth_over_scatter"), 1), fmt3(g("noisy:taylor", "catalog_scatter")),
            fmt3(g("clean:bub_a:R2", "catalog_scatter")), fmt3(g("clean:bub_a:R2", "snr_truth_over_scatter"), 1)]


rows = [["n", "PINN, noisy: scatter", "S/N", "Taylor, noisy: scatter", "PINN, noise-free: scatter", "S/N"]]
rows += [row(n) for n in (50, 200, 500, 2000)]
story.append(KeepTogether([
    table(rows, [0.45, 1.45, 1.05, 1.5, 1.5, 1.05]),
    p("Table 2. Across-catalog scatter (std of the 100 per-catalog estimates; PINN = 10-member ensemble mean; noisy "
      "PINN = χ-stop models, as in Fig. 2) for " + T("x", "y") + " / " + T("x", "z") + " / " + T("y", "z") + " in "
      + U2 + ". S/N = |m12i truth| / scatter at the 2-kpc scale; the PINN's bias is not included. S/N = 0.0 means "
      "the true signal is negligible next to the scatter (e.g. the 2-kpc " + T("y", "z") + " is only 10, so "
      "10/226 = 0.04 at n = 50), i.e. that component carries no detectable asymmetry at that n.", CAP)]))
story.append(p(
    "<b>Verdict.</b>", BODY))
story.append(bullets([
    "<b>Today</b> (47 pulsars, real noise): FIRE-like or expected MW-like asymmetry is not detectable. What we "
    "<i>can</i> do is bound it. A ≈2σ limit is |" + T("o", "ff") + "| ≲ 300–1300 " + U2 + " with Gaussian noise "
    "(≈ 300–1800 with Lorentzian intrinsic scatter), comparable to the axisymmetric in-plane tide itself (|"
    + T("x", "x") + "| ≈ 900). That is still informative. It tests the large values a naive Taylor fit to the real "
    "data returns (" + T("x", "z") + " ≈ +1600, " + T("y", "z") + " ≈ −2400; χ²/dof = 8.7) and claims of strong local "
    "disequilibrium. Those naive values are driven by a few pulsars: dropping J0645+5158 alone gives "
    + T("x", "z") + " ≈ +60 and " + T("y", "z") + " ≈ −800, while truncation leakage at these positions is only "
    "~150–300.",
    "<b>Mocks.</b> With realistic Gaussian noise, m12i's 2-kpc asymmetry stays below 2σ even at n = 2000. With "
    "noise-free data, " + T("x", "z") + " is detected (>2σ in 70% of catalogs) from n ≈ 200 and " + T("x", "y")
    + " from n ≈ 300–500. Table 2's S/N uses the true value, and at n = 200 the PINN recovers only about half of "
    + T("x", "y") + ". At large n the PINN is ≈2.4× tighter than a Taylor fit.",
    "<b>Smaller spheres.</b> These carry more asymmetry, but the PINN comes out low there. At 1 kpc and n = 2000, "
    + T("x", "y") + " and " + T("x", "z") + " are low by ≈100 (noisy) and 20–60 (noise-free) " + U2 + " against the "
    "raw particle truth. That truth is itself grainy (0.5-kpc smoothing lowers its " + T("x", "x") + " by ~200), so "
    "this is not yet a measured resolution limit; the Stage-1 top-hat truth will settle it.",
    "<b>An argument the paper can make about the MW:</b> a PINN-calibrated <i>upper limit</i> on the local tidal "
    "asymmetry. Detecting FIRE-like 2-kpc asymmetry needs several thousand pulsars at today's per-pulsar "
    "precision (≳3×10³ for " + T("x", "z") + " and ~10⁴ for " + T("x", "y") + ", even with optimistic Gaussian "
    "noise); " + T("y", "z") + " is out of reach.",
]))

# ---------------------------------------------------------------- 6
story.append(p("6. Caveats", H2))
story.append(bullets([
    "<b>The m12i observer is off its force midplane.</b> It sits ~0.3 kpc above it (a<sub>z,⊙</sub> = −0.66 " + ACC
    + "; a<sub>z</sub> = 0 at z = −0.30 kpc). On its own that offset would give a <i>negative</i> " + T("x", "z")
    + " (≈ −130 at 2 kpc, the same sign as MW2022's −52 at z<sub>⊙</sub> = 21 pc), opposite to the measured value. "
    "m12i's " + T("x", "z") + " therefore reflects a tilted local midplane, partly offset by the height term, which "
    "must be modelled before " + T("x", "z") + " is interpreted. Its old stars also lag v<sub>c</sub> by "
    "~36 km s<super>−1</super>.",
    "<b>Sign conventions.</b> m12i rotates the opposite way to the MW in the mock frame, so flip " + T("x", "y")
    + " before comparing. The signs of " + T("x", "z") + " and " + T("y", "z") + " depend on which side is called "
    "north.",
    "<b>Mock noise is optimistic.</b> It is Gaussian with the real σ's: no intrinsic Lorentzian scatter, no "
    "distance errors (median σ<sub>d</sub>/d = 0.17), no outliers. Hence the ξ = 1.6 bars in Fig. 2.",
    "<b>Shrinkage at small n.</b> At n ≈ 50 the traceless part of the PINN tensor is shrunk toward isotropy "
    "(plausibly toward the NFW baseline; the cause is untested), biasing A and B by about −1.5 and −2.1 " + KMSKPC
    + " at 2 kpc (all 100 catalogs), so bias and scatter should be quoted separately.",
    "<b>Preliminary estimator.</b> Table 1 and Fig. 2 use least-squares fits over the stored 2-kpc bubble points. "
    "The Stage-1 pilot (now running) uses exact top-hat sphere averages (eq. in §3) at R = 0.25–4 kpc with fresh "
    "particle truth; the FIRE 16-observer numbers in §5 already use it.",
], SMALL))
story.append(Spacer(1, 6))
story.append(p(
    "<b>References.</b> Heisler &amp; Tremaine 1986, Icarus 65, 13 · Donlon et al. 2024, arXiv:2401.15808 · "
    "Donlon et al. 2025, arXiv:2501.03409 · Donlon, Widrow &amp; Chakrabarti 2025, arXiv:2511.15865 · Chakrabarti "
    "et al. 2021, ApJL 907, L26 · Moran et al. 2024, PRD 109, 123015 · Bovy 2017, MNRAS 468, L63 · Bovy 2020, "
    "arXiv:2012.02169.<br/>Numbers and code: galactoPINNs/tensor/primer/ (asym_data.py, make_figs.py, make_pdf.py) "
    "and tensor/scoping/.", SMALL))


def on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("DV", 7.5)
    canvas.setFillColor(colors.HexColor("#898781"))
    canvas.drawRightString(letter[0] - 0.7 * inch, 0.45 * inch, f"tidal tensor primer · {doc.page}")
    canvas.restoreState()


doc = SimpleDocTemplate(str(OUT), pagesize=letter, leftMargin=0.8 * inch, rightMargin=0.8 * inch,
                        topMargin=0.65 * inch, bottomMargin=0.7 * inch, title="The local tidal tensor from pulsar "
                        "accelerations", author="galactoPINNs")
doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
print("wrote", OUT)
