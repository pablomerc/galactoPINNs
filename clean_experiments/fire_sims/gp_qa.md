# Gaussian processes in galactoPINNs — twelve questions, answered

*Companion to `06_gp.ipynb`. Open this file with VS Code's markdown preview
(`Ctrl+Shift+V` / `⌘⇧V`) so the math renders.*

**Setup recap so the answers have referents.** In notebook 06 we put a
zero-mean GP with a squared-exponential (SE) kernel

$$k(x, x') = A^2 \exp\!\left(-\frac{|x-x'|^2}{2\ell^2}\right)$$

on the **residual** $\delta\Phi = \Phi - \Phi_{\mathrm{BFE}}$, condition it on
50 noisy line-of-sight accelerations plus 3 Sun-anchor rows (53 rows total),
pick $(A, \ell)$ by evidence maximization, and read off the posterior mean and
variance for $\mathbf{a}$, $\Phi$, and $\rho$ in closed form — one 53×53
Cholesky, no training.

---

## 1. Do we have to assume nearby points are correlated, the function is smooth, and it follows a Gaussian distribution?

Separate the three. **Gaussian** is the one non-negotiable assumption: a GP
says any finite set of function values is jointly multivariate normal.
**Correlation structure** and **smoothness** are not fixed assumptions —
they are choices you make through the kernel. Our SE kernel says correlation
decays over a length scale $\ell$ and sample functions are infinitely
differentiable; a Matérn-1/2 kernel would give continuous-but-jagged
functions instead. So "nearby points are correlated with a single smoothness
scale" is what *we chose*, not what GPs require.

## 2. Do we expect this of the residuals? Couldn't the potential residuals be anything? Are we modeling residuals at all?

Yes, we model the residual $\delta\Phi$, not the raw potential. And in
principle the residual could be anything — but a prior isn't a hard
constraint, it's a statement about what's *probable before seeing data*. A
Gaussian prior with amplitude $A$ doesn't forbid large residuals; it just
penalizes them, and the data can overrule it. Crucially, $A$ and $\ell$ are
not asserted — they're fit by evidence maximization on the same 53 rows the
NN saw, so the prior's amplitude and wiggliness are learned, not assumed.

Where the assumption genuinely bites: the *true* FIRE residual is not a
Gaussian random field (spiral arms, disk structure, satellites are
non-Gaussian "texture"), and the density obeys $\rho \ge 0$, which no
Gaussian can encode. That is exactly why the notebook frames the GP as the
*floor*: any PINN advantage must come from what the Gaussian can't express.

## 3. Is the residual smooth because the true potential is smooth and the baseline is smooth?

Essentially yes, and this is the main reason to residualize. The potential
is two integrals of the density (Poisson), so it is intrinsically much
smoother than $\rho$; the $n, l \le 4$ BFE is smooth and soaks up the
large-scale trend. What's left is small-amplitude and slowly varying — a
good match for a *zero-mean, stationary* prior. If we had put the GP on raw
$\Phi$, the zero-mean assumption would be badly wrong (the GP would spend
its whole budget modeling the global monopole) and no single $\ell$ would
fit. Strictly, the SE kernel assumes *more* smoothness than the truth has,
but we also need four derivatives of the kernel to exist (see Q4), which SE
gives us for free.

## 4. Our data live in acceleration but we predict the potential — how does that change things vs. a normal GP?

Surprisingly little, and that's the deep trick of the whole notebook:
**derivatives of a GP are GPs**, and differentiation is linear. Each
observation

$$y_j = -\hat u_j \cdot \nabla\,\delta\Phi(p_j) + \varepsilon_j$$

is a *linear functional* of the field, so exact Gaussian conditioning still
applies — only the covariance entries change, becoming kernel derivatives:

| block | kernel expression | derivative order |
|---|---|---|
| data–data (LOS × LOS) | $\hat u_i^\top\, \partial_x \partial_{x'} k\, \hat u_j$ | 2nd |
| data–potential target | $-\hat u_j \cdot \partial_{x'} k$ | 1st |
| data–acceleration target | $e_k^\top\, \partial_x \partial_{x'} k\, \hat u_j$ | 2nd |
| data–density target | $-\hat u_j \cdot \partial_{x'} \nabla_x^2 k$ | 3rd |
| density prior variance | $\nabla_x^2 \nabla_{x'}^2 k$ | 4th |

In the code all of these come from `jax.grad` / `jax.hessian` of the one
scalar `kfun` — no hand-derived formulas (cell 3 of `06_gp.ipynb`).

The one genuine change vs. a "normal" GP: gradient data can never measure
the additive constant of $\Phi$ (gauge freedom), so we only quote the gauged
functional $\Phi(x) - \Phi(\odot)$, in which the constant cancels.

## 5. Can we use tricks with the derivative of a Gaussian, or the Laplacian of a Gaussian — like a LoG filter?

You've independently rediscovered what the code does. With a Gaussian
kernel, every covariance entry literally *is* a derivative of a Gaussian:
the data–data entries are second derivatives (Hermite polynomial × Gaussian
shapes), and the density blocks involve the Laplacian of a Gaussian — the
LoG / "Mexican hat" shape from image processing, exactly. Predicting $\rho$
from the posterior is, in a precise sense, applying a LoG-like filter to the
inferred field.

The image-processing intuition carries over too: LoG filters are
scale-selective and noise-amplifying, which is why the density posterior is
the quantity most sensitive to $\ell$ and carries the widest error bars. We
never write the Hermite formulas down — autodiff produces them, and the
Gauss-law cross-check in the notebook (a 1st-derivative flux against a
3rd-derivative Laplacian of the same posterior) would catch any sign error.

## 6. What is the prior? Is it given by the kernel?

The prior is the pair (mean function, kernel), and once you fix the mean the
kernel is everything. Ours is mean $0$ (that's what residualizing buys) plus
the SE kernel, so the full prior statement is: *before data,
$\delta\Phi$ is a random smooth field with typical amplitude $A$ and typical
wiggle scale $\ell$.*

One honest asterisk: $(A, \ell)$ are chosen by maximizing the marginal
likelihood (type-II maximum likelihood, a.k.a. empirical Bayes), so the data
picks its own prior — standard practice, but philosophically a small cheat.

## 7. Is the kernel the "infinite-dimensional functions" part people talk about?

Yes. The kernel is the device that upgrades "a Gaussian in $n$ dimensions"
to "a Gaussian over functions": you never instantiate the infinite object —
the kernel is the rule that generates the finite covariance matrix for
*whichever* points you happen to query, consistently.

An equivalent view worth knowing: an SE-kernel GP is exactly Bayesian linear
regression with **infinitely many basis functions** (Gaussian priors on the
weights of the kernel's feature expansion). There's a nice symmetry in our
setup: the BFE baseline is a *finite* basis expansion ($n, l \le 4$), and
the GP residual is its infinite-basis completion.

## 8. How do you figure out the covariance matrix? Is it just the kernel?

For a textbook GP, yes: $K_{ij} = k(x_i, x_j)$, plus noise variance on the
diagonal. For ours, same idea with the derivative twist from Q4:

$$K_{ij} = \hat u_i^\top \left[\partial_x \partial_{x'} k\right](p_i, p_j)\, \hat u_j,
\qquad C = A^2 K + \mathrm{diag}(\sigma_i^2),$$

with the catalog $\sigma$'s converted to physical units. $C$ is 53×53; one
Cholesky factorization of it powers the posterior mean, the variances, and
the evidence.

## 9. Can we say the GP is optimal at $n = 50$ but breaks down at, say, $n > 1000$?

Careful — two different things can "break," and neither is statistical
optimality. Under its assumptions (linear observations, Gaussian prior,
Gaussian noise) the GP posterior is the *exact* Bayes answer at any $n$;
more data never makes it wrong. What actually degrades:

- **Compute.** Exact GPs are $O(n^3)$ time / $O(n^2)$ memory: sub-second at
  $n = 53$, fine to a few thousand, and in need of approximations (inducing
  points, iterative solvers) by $n \sim 10^4$–$10^5$.
- **Model capacity.** With lots of data, the data starts to resolve
  structure the single-$\ell$ stationary Gaussian prior can't represent, so
  misspecification — not information — becomes the bottleneck.

Our own ladder in the notebook shows the empirical version: at $n = 50$ the
GP beats or ties the PINN on every trial; the NN reaches in-ball parity
around $n \approx 200$–$500$. The defensible sentence: *at pulsar-regime
$n$, the GP is exactly optimal under its assumptions and empirically at
least as good as the PINN; at much larger $n$ the interesting question
shifts from information content to what the Gaussian prior can't express.*

## 10. Does the GP break down if the noise is not really Gaussian? Could we test mis-stated catalog $\sigma$'s?

The closed form silently keeps working but loses its optimality guarantee.
Two useful facts:

1. Even with non-Gaussian noise, the GP posterior mean remains the best
   *linear* estimator given the assumed second moments — this is the
   Wiener-filter property.
2. What suffers most is *calibration*: the error bars assume Gaussian
   tails, so heavy-tailed noise (outliers) both drags the mean (each point
   gets weight $\propto 1/\sigma^2$, with no way to say "ignore this one")
   and makes the $\sigma$ bands over-confident.

The notebook already flags the relevant asymmetry: the NN trained with a
whitened-L1 loss, which is implicitly a robust Laplace likelihood, while the
GP is Gaussian at the catalog $\sigma$'s.

The experiment you're describing is cheap and worth doing: draw the noise
from a Student-$t$, or make the catalog $\sigma$'s lie (e.g. true noise =
2× catalog on 10% of rows) while the GP still trusts them, then measure
(i) rec4/rec15 degradation and (ii) the coverage of the $\sigma$ bands (the
fig-8-style calibration test). One GP fit is under a second, so a whole
contamination grid over 6 trials is minutes. A robust-likelihood GP exists
($t$-likelihood + EP or variational inference) but forfeits the closed
form — which would undercut the "no training, no iteration" argument.

## 11. Pros and limitations of GPs for the galactoPINNs case

**Pros**

- Exact closed-form Bayes under the stated assumptions — the *information
  floor* the PINN must be judged against.
- No training: no seeds, no stopping rule, no optimization variance (the
  GP's biggest empirical wins were on the NN's unlucky trials).
- ~53×53 linear algebra, sub-second — the whole $n$-ladder and all 6 trials
  cost nothing.
- Calibrated, *testable* error bars for $\mathbf{a}$, $\Phi$, and $\rho$
  from one posterior.
- The posterior variance never touches the measured values, so "where
  should the next pulsar go?" has a closed-form, data-free answer (fig 9) —
  no NN can offer this.
- Handles derivative observations natively; density comes from the same
  posterior via kernel derivatives.
- Sane extrapolation: the mean reverts to the BFE baseline outside the data
  instead of inventing structure (the NN's 15-kpc error *grew* with $n$;
  the GP's held).

**Limitations**

- Cannot encode $\rho \ge 0$ — an inequality constraint is fundamentally
  non-Gaussian. This is the single strongest argument left for the PINN.
- Gaussian likelihood → fragile to outliers and mis-stated catalog
  $\sigma$'s (Q10).
- Stationary, isotropic, single-$\ell$ SE prior: one smoothness everywhere;
  can't express disk-vs-halo anisotropy or non-Gaussian FIRE texture.
  Fancier kernels help but erode the simplicity that is the point.
- Mean reversion cuts both ways: the GP will never discover real structure
  outside the data's reach.
- $O(n^3)$ scaling — irrelevant at pulsar-scale $n$, real by $n \sim 10^4$.
- $\Phi$'s additive constant is unmeasured (shared with the NN; handled by
  gauging to the Sun).

## 12. Is it true that in some sense it's not an algorithm but a formula — no optimization loop?

For fixed hyperparameters — yes, exactly, and that's the notebook's thesis
(its subtitle is "the same measurement, in closed form"). The posterior mean
and covariance,

$$\mathbb{E}[t \mid y] = C_{td}\,(K_{dd} + N)^{-1} y, \qquad
\mathrm{Var}[t \mid y] = C_{tt} - C_{td}\,(K_{dd} + N)^{-1} C_{dt},$$

are one Cholesky solve: no loop, no learning rate, no convergence
diagnostics, no randomness. Two honest caveats: choosing $(A, \ell)$ *is* an
optimization — we do it by brute force on a 13×17 evidence grid, so there is
still no gradient loop, but it is a fit; and at large $n$ the linear algebra
itself becomes iterative. But the contrast with the PINN is real, and it is
precisely why the GP works as the control experiment: everything the NN gets
from thousands of SGD steps, the GP gets from a formula.

## Follow-up: where does the next-measurement map (fig 9) come from? Is it just the covariance matrix from the evidence-fit kernel?

Almost — but the map is built from the *posterior* covariance machinery,
not the prior covariance matrix alone. The exact pipeline, as implemented in
the fig-9 cell of `06_gp.ipynb`:

**Step 1 — hyperparameters.** $(A, \ell)$ come from maximizing
$p(y \mid A, \ell) = N(y;\, 0,\; A^2 K_u(\ell) + N)$ on the 53 rows. And
"data likelihood" vs. "evidence": they are the *same object* here. The
evidence (also called the marginal likelihood) is the probability of the
data with the unknown function integrated out — as opposed to the ordinary
likelihood $p(y \mid f)$, which conditions on a particular function.
Maximizing it is "type-II maximum likelihood."

**Step 2 — the covariances.** With $(A, \ell)$ fixed, the SE kernel
generates every covariance the map needs, all via kernel derivatives: the
53×53 row–row matrix $C = A^2 K + \mathrm{diag}(\sigma_i^2)$ (2nd
derivatives, with the noise model on the diagonal — an ingredient in its own
right, not part of the kernel), the cross-covariance between each row and
the target (3rd derivatives), and the target's prior variance (4th
derivatives).

**Step 3 — what actually gets mapped.** Not "where is the posterior most
uncertain" — for a stationary kernel that is nearly featureless and answers
no scientific question. The map is *c-optimality for a named target*: the
expected drop in the posterior variance of $\rho_\odot$ (density at the Sun)
if one hypothetical row were added at $(\ell, b)$, distance $d$, precision
$\sigma$. Each candidate pointing is scored by a rank-1 update:

$$\mathrm{Var}_{\mathrm{new}} = \mathrm{Var}_{53} -
\frac{\left(c_{t,\mathrm{new}} - c_t^\top C^{-1} k_{\mathrm{new}}\right)^2}
{v_{\mathrm{new}} + \sigma_{\mathrm{new}}^2 - k_{\mathrm{new}}^\top C^{-1} k_{\mathrm{new}}},
\qquad \Delta \mathrm{bits} = \frac{1}{2} \log_2
\frac{\mathrm{Var}_{53}}{\mathrm{Var}_{\mathrm{new}}}$$

- The numerator is the candidate's covariance with the target *after
  projecting out what the existing 53 rows already know* — this is what
  penalizes redundancy automatically (duplicating the best existing pulsar
  is worth far less than the best new pointing; the notebook quantifies it).
- The denominator is the candidate's own noise-plus-prior variance, likewise
  deflated by what the 53 rows already pin down.

So the geometry of the *existing* 53 sightlines enters just as much as the
kernel does — that is why the map avoids directions the current draws
already cover.

**One honest asterisk on "data-value-free."** The measured values $y$ never
appear in the variance formula — that is the theorem that makes the map
closed-form. But $y$ did sneak in once, upstream: $(A, \ell)$ were fit to
$y$ in step 1. So strictly the map is data-value-free *conditional on the
hyperparameters*. The notebook's other stated caveats are in the same
spirit: the map is conditional on the SE prior (a different kernel moves the
details, not the "vertical, nearby, precise" logic); it scores one added
measurement (batch design would iterate greedily); and the map's structure
collapses as $\sigma_{\mathrm{new}}$ degrades toward the catalog median —
precision dominates position.

## Follow-up: what is c-optimality — and can we claim the GP is "information-theoretically optimal"?

**c-optimality.** A term from classical optimal experiment design, where the
criteria are named by letters. You have a posterior covariance over your
unknowns, and each letter picks a different scalar summary of it to minimize
when choosing the next measurement:

- **A-optimality**: minimize the *average* variance over all unknowns
  (trace of the covariance).
- **D-optimality**: minimize the *volume* of the joint uncertainty
  ellipsoid (determinant) — equivalent to maximizing total Shannon
  information gain in a linear-Gaussian model.
- **E-optimality**: minimize the variance in the single *worst* direction
  (largest eigenvalue).
- **c-optimality**: minimize the variance of **one specific, named linear
  combination** $c$ of the unknowns — a single scalar target you care
  about.

In fig 9 the unknown is the whole field $\delta\Phi$, and the named target
is one linear functional of it: the density at the Sun,
$\rho_\odot = \nabla^2 \delta\Phi(\odot)/4\pi G$. Each candidate pulsar is
scored purely by how much it shrinks $\mathrm{Var}(\rho_\odot)$ — that is
the "$c$". The reason for choosing c- over D- or A-optimality is stated in
the notebook: for a stationary kernel, "reduce uncertainty about the field
everywhere" just rewards pointing at whatever region has no data yet — a
nearly featureless map that answers no scientific question. Naming a target
is what makes the map mean something. And $\Delta\mathrm{bits}$ is exactly
the information-theoretic version of it:
$\frac{1}{2}\log_2(\mathrm{Var}_{\mathrm{before}}/\mathrm{Var}_{\mathrm{after}})$
is the mutual information, in bits, between the hypothetical measurement and
$\rho_\odot$.

**Can we claim "information-theoretically optimal"?** You can make a strong
claim, but it must carry a conditional clause — and the conditional is not a
formality, it is the actual scientific content.

The claim you *can* make rigorously: **conditional on the model
assumptions** — $\delta\Phi$ drawn from the GP prior with the stated kernel,
observations linear in the field, Gaussian noise at the catalog $\sigma$'s —
the GP posterior is the *exact* Bayesian posterior, not an approximation.
That buys a stack of optimality properties simultaneously:

- the posterior mean is the minimum-mean-squared-error (MMSE) estimator of
  any functional of the field;
- the posterior variance saturates the Bayesian Cramér–Rao (van Trees)
  bound, so no estimator of any kind does better under the model;
- the posterior is a sufficient statistic — it extracts *all* the
  information in the 53 rows about any target, with nothing left for a
  cleverer algorithm to find;
- and a weaker claim survives even dropping Gaussian noise: with only the
  second moments assumed, the GP mean is still the best *linear* estimator
  (the Wiener-filter property).

The claim you *cannot* make: unconditional optimality. The truth is not a
draw from a stationary SE Gaussian field — FIRE has a thin disk, spiral
structure, satellites — and $\rho \ge 0$ is genuine information the Gaussian
cannot even express. If the prior is wrong, a differently-structured method
can beat "optimal." Two further honest dents: the hyperparameters were fit
to the data (empirical Bayes, not a strict end-to-end Bayesian procedure),
and the error-bar calibration was *tested* rather than guaranteed — fig 8
found it ~2× overdispersed in-ball and ~10× in the far field, which is
itself a measurement of how misspecified the prior is.

This is exactly why the notebook says "information **floor**" rather than
"optimum," and it is the framing to use in a paper: *the GP is exact
inference under an explicitly stated prior, so it lower-bounds what the data
contain under Gaussian assumptions; any method that beats it must be
extracting information from precisely what those assumptions exclude (the
$\rho \ge 0$ inequality, non-Gaussian structure).* That turns "the PINN beat
the GP" from a benchmark result into an interpretable statement about
*where* the extra information came from — and "the PINN merely matched the
GP" into evidence that the network machinery added nothing.
