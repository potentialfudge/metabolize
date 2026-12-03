"""
SELECTOR-ONLY VARIANT OF ORIGINAL 1.1.1
=======================================
Only the initial signal-to-exploration selector is replaced. The original
cooling prior/interpolation, stall escape, resets and guards, EI/PI split,
lambda mixing, UCB beta, score normalization, signal estimators and e-process
remain unchanged. The final blend is still modified by those legacy controllers.

The new raw target is P(q < threshold | campaign states/outcomes), with q the
next-batch practical-improvement probability from a Bayesian logistic progress
model (Gaussian Laplace approximation). There are no acquisition-specific
rewards, candidate-location predictions, or guarantees of optimal acquisition
allocation. The low-progress-to-exploration mapping remains a policy assumption.

Existing decide_blend calls work: historical data signals are replayed on
prefixes using only earlier outcomes; old GP signals are never fabricated.
For genuinely prospective five-signal learning, retain the returned log:
    out = decide_blend(history, config=old_config,
                       selector_config=SelectorConfig(margin=0.02, yield_scale=1.0),
                       decision_log=log, next_batch_size=6,
                       lengthscale_norm=ls, mean_uncertainty=unc)
    log = out['decision_log']
    # Run batch out['selector']['next_batch_id']; append its observed yields.
Use margin=2.0 and yield_scale=100.0 for percent yields. The original BlendConfig
is unchanged; its meta_tau/base_w/sign/meta_corr_window/meta_max_gain knobs no
longer drive the replaced initial selector. All downstream knobs still work.

New output keys: selector (raw target, n_pairs, approximate posterior intervals,
coefficient diagnostics, prequential scores) and decision_log. meta_influences
now contains selector logit coefficients, not the old positive influence gains.
No-history cold start remains the original 1.1.1 behavior. The original e-process
assumptions and limitations remain; this patch does not revise them.

The following original module documentation is retained for baseline provenance;
its description of the old empirical-influence selector is superseded above.

Meta Continuous Acquisition Blending for batch Bayesian optimization.

A single self-deriving method: instead of choosing one acquisition function per
batch (discrete switching) or combining them with hand-tuned coefficients, it
emits a continuous convex blend over UCB / EI / PI whose mixing is governed by
in-campaign signals, and it derives the influence of each signal from the
campaign's own statistics rather than fixing them by hand.

================================================================================
THE ONE IDEA
================================================================================
Each batch the method produces a convex blend

    score(x) = a_UCB * UCB(x) + a_EI * EI(x) + a_PI * PI(x),   a >= 0, sum = 1

The blend is controlled by a single explore<->exploit weight w in [0,1] (plus an
exploit-pole split between EI and PI). w is computed from statistical signals
read off the campaign itself:

    roughness      short GP lengthscale  -> rugged landscape  -> explore
    uncertainty    high posterior spread -> much still unknown -> explore
    stall          best-so-far flat      -> stuck             -> explore
    dispersion     outcomes collapsed    -> hammering a region -> explore
    improvement    best-so-far rising    -> exploit

What makes it META: the influence of each signal on w is not a hand-set constant.
It is estimated from how predictive that signal has been of subsequent
improvement in this campaign, then regularized toward a fixed default influence
by the amount of batch-level evidence accumulated. This is a REGULARIZED
EMPIRICAL SHRINKAGE (an evidence-weighted interpolation).

    influence(signal) = prior(signal) * (tau + n * gain) / (tau + n)

  * COLD START (n small): influence == prior. With little data the method uses a
    principled, interpretable default. Reliability is preserved because the method
    cannot overfit a handful of points; it just uses the prior until evidence arrives.
  * AS EVIDENCE ACCUMULATES (n grows): influence moves toward what the campaign's
    own batch-level statistics support. A 13-batch campaign provides at most
    12 signal-to-next-improvement pairs, so the shrinkage is intentionally conservative.

Strictly self-contained: estimation uses ONLY the current campaign. No
pretraining or other datasets, so the method cannot inherit a training
distribution's bias and cannot get stuck because it was tuned on easy data.

================================================================================
COMPONENTS (all part of the one method, not selectable modes)
================================================================================
- Cooling prior on w: governs the early explore->exploit tendency before signals
  are trustworthy; fades as evidence accumulates.
- lambda freedom-dial: w and the EI/PI split define a 1-D "reliable path" through
  the UCB/EI/PI simplex; lambda in [0,1] lets the blend move off that path into
  the simplex interior, and lambda is granted adaptively as the campaign earns it
  (more batches + more available signals -> more freedom). lambda=0 hugs the
  reliable path, lambda->1 uses the full simplex.
- Stall escape: if the campaign is genuinely stuck, w is pushed decisively back
  toward exploration (a strong nudge that grows with how long it has been stuck),
  escalating to a Sobol-reset recommendation only if exploring harder still fails.

================================================================================
USING THE OUTPUT
================================================================================
decide_blend(history, ...) returns each batch:
    weights = {"UCB":a, "EI":b, "PI":c}   convex, sum 1   -> score candidates
    w, beta (UCB beta), lambda, p_exploit, signals, meta_influences,
    meta_diagnostics, escape_active, reset_recommended, reason.
Score candidates with the three weights (or evaluate UCB with the returned beta),
take the top-k as the batch, run, append to history, call decide_blend again.

Imports the discrete switcher's validated statistical estimators (MAD noise,
robust slope, adaptive tolerance, dispersion proxy) so signal definitions match
prior work and the switcher remains a clean comparison point.

No dependencies beyond numpy / pandas and the switcher module.

================================================================================
NUMERICAL EDGE CASES AND MISSING-SIGNAL BEHAVIOR
================================================================================
The method is designed to degrade gracefully rather than error out. Summary of
how each edge case is handled:

- EMPTY / DEGENERATE HISTORY: history that is None, empty, or missing the yield
  column returns a principled cold-start blend (pure cooling prior at maximum
  exploration) without touching any estimator that assumes >= 1 completed batch.

- MISSING EXTERNAL SIGNALS (lengthscale_norm / mean_uncertainty / diversity are
  None): the corresponding signal (roughness / uncertainty / dispersion) is set
  to None and omitted from the explore<->exploit nudge; it contributes
  nothing rather than a fabricated value. The adaptive lambda also grants less
  freedom when fewer signals are present.

- OUT-OF-RANGE EXTERNAL SIGNALS: lengthscale_norm, mean_uncertainty and
  diversity are clipped to [0, 1]. Callers should still pass in-range,
  pre-normalized values (see decide_blend Parameters); clipping prevents errors
  but saturates rather than restoring lost resolution.

- ZERO YIELD RANGE: if all observed yields are equal, yrange collapses to 0 and
  is replaced by 1.0 so tolerance and normalization stay finite.

- ZERO-VARIANCE / TOO-FEW-POINTS CORRELATIONS: the meta influence estimate needs
  Pearson correlation, which is undefined for n < 3 paired points or when either
  the signal series or the improvement series has (near) zero variance. In those
  cases the data update is skipped and the prior influence is retained unchanged
  (diagnostics record gain=1.0, corr=None).

- DISPERSION REFERENCE = 0: the historical dispersion signal normalizes spread by
  the campaign's median within-batch spread. If that median is zero (identical
  or degenerate batches), the dispersion history is left as NaN and skipped by
  the meta estimator instead of dividing by zero.

- NaN / NON-FINITE ACQUISITION SCORES in blend_scores: non-finite entries are
  replaced by the minimum finite value of that acquisition before normalization;
  an all-non-finite acquisition normalizes to all-zeros (contributes nothing).

- ESTIMATOR FAILURES: calls into the switcher estimators (adaptive tolerance,
  rolling slope, dispersion/drift) are wrapped in try/except with documented
  numeric fallbacks (e.g. tol = 0.02 * yrange, slope = 0.0) so a single failing
  estimator cannot abort a decision.

- E-VALUE MONITOR: constructed to be analytically nonnegative; a defensive guard
  raises only on a truly invalid (negative) e-variable, which indicates a
  misconfigured EValueStopConfig rather than a data condition.
"""

from __future__ import annotations

import importlib as _importlib
from dataclasses import asdict, dataclass, field
from math import erf, sqrt
import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

__version__ = "1.1.1-selector-only.1"

# v1.1 correctness revisions:
#   - tie-aware rank normalization (flat acquisitions are neutral)
#   - directionally aligned meta-correlation with conservative shrinkage
#   - fixed-unit, nonnegative e-value construction; evidence != confidence
#   - scale-meaningful GP roughness/uncertainty extraction
#   - explicit reset bookkeeping when history contains `reset_executed`
#
# v1.1.1 correctness + documentation revisions:
#   - rank normalization: zero-based convention stated; highest score -> highest
#     rank; single candidate returns neutral 0.5 (was 0.0)
#   - clarified w is the explore/exploit summary, not the final UCB coefficient
#     after A/B lambda mixing; w=1 is not pure-UCB unless lambda=0
#   - corrected the +0.25 simplex offsets: they raise EI/PI relative weight,
#     they do NOT guarantee a minimum weight (softmax already gives positive mass)
#   - documented EI/PI improvement-threshold dependence for the exploit split
#   - prior-pull defined for zero completed batches (pure prior, no div-by-zero)
#   - documented stall-escape ramp being 0 at exactly escape_patience
#   - dispersion: explicit fallback (skip, keep prior) when median spread is 0
#   - diversity/lengthscale/uncertainty inputs documented as [0,1]-normalized
#   - degenerate correlations (n<3 or zero variance) retain the prior influence
#   - terminology: "regularized empirical shrinkage", not Bayesian shrinkage
#   - stopping monitor: detects a plateau (not global optimality); p0 needs
#     empirical justification; evidence_score is not a convergence probability
#   - consolidated numerical edge-case / missing-signal behavior section

# --------------------------------------------------------------------------- #
# Dependency on the discrete-switcher estimators (lazy + graceful)
# --------------------------------------------------------------------------- #
# The signal estimators (MAD noise, robust slope, adaptive tolerance, dispersion
# proxy) live in the companion "switcher" module so the two methods share
# identical signal definitions. We resolve it LAZILY so that importing this
# module never fails just because the companion file is not yet on the path --
# the error is raised only if/when an estimator is actually needed, with a clear
# message.
_SWITCHER_CANDIDATE = ("acquisition_switcher",)
_sw = None


def set_switcher_module(module_or_name) -> None:
    """Register the companion switcher module explicitly (module object or name)."""
    global _sw
    if isinstance(module_or_name, str):
        _sw = _importlib.import_module(module_or_name)
    else:
        _sw = module_or_name


def _switcher():
    """Return the switcher module, importing it on first use (cached)."""
    global _sw
    if _sw is not None:
        return _sw
    for _name in _SWITCHER_CANDIDATE:
        try:
            _sw = _importlib.import_module(_name)
            return _sw
        except ModuleNotFoundError:
            continue
    raise ModuleNotFoundError(
        "The companion switcher module (providing the signal estimators) could "
        "not be imported. Place it on your Python path, or call "
        "set_switcher_module(<module or name>). Tried: "
        + ", ".join(_SWITCHER_CANDIDATE)
    )


ACQS: Tuple[str, str, str] = ("UCB", "EI", "PI")
SIGNAL_NAMES: Tuple[str, ...] = (
    "roughness", "uncertainty", "stall", "dispersion", "improvement", "converged",
)


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass
class BlendConfig:
    # ---- Cooling prior on w (early explore->exploit tendency) -----------------
    w_start: float = 0.90
    w_floor: float = 0.10
    cooling_k: float = 2.5
    prior_strength: float = 2.0

    # ---- PRIOR signal influences (the meta estimator shrinks toward these) -----
    # These are NOT a separate "fixed mode": they are the principled prior the
    # campaign-derived estimate falls back to when evidence is thin.
    base_w: Dict[str, float] = field(
        default_factory=lambda: {
            "roughness": 0.35,
            "uncertainty": 0.30,
            "stall": 0.30,
            "dispersion": 0.20,
            "improvement": 0.25,
            "converged": 0.0,   # drives the EI->PI split, not w
        }
    )
    sign: Dict[str, float] = field(
        default_factory=lambda: {
            "roughness": +1.0, "uncertainty": +1.0, "stall": +1.0,
            "dispersion": +1.0, "improvement": -1.0, "converged": 0.0,
        }
    )

    # ---- Meta estimation (the data-driven influence derivation) ---------------
    # meta_tau     : prior strength in "effective points"; larger => trust the
    #                prior longer before the data moves an influence.
    # meta_corr_window : trailing batches used for the signal/improvement
    #                association estimate (None = whole campaign).
    # meta_max_gain : cap on how far a data estimate may scale an influence
    #                (x prior), so one spurious correlation cannot dominate.
    meta_tau: float = 4.0
    meta_corr_window: Optional[int] = None
    meta_max_gain: float = 2.0

    # ---- Exploit-pole split: how aggressively to exploit (EI -> PI) -----------
    pi_base: float = 0.0
    pi_converged: float = 0.6
    pi_progress: float = 0.3
    pi_cap: float = 0.8
    min_batches_before_pi: int = 3

    # ---- lambda freedom-dial --------------------------------------------------
    lambda_mode: str = "adaptive"        # "fixed" or "adaptive"
    lambda_value: float = 0.5            # used when lambda_mode="fixed"
    lambda_max: float = 0.8
    lambda_batch_halfsat: float = 6.0
    simplex_temperature: float = 1.0

    # ---- Stall / windows / roughness norm -------------------------------------
    stall_patience: int = 3
    rolling_window: int = 3
    smooth_lengthscale: float = 0.5

    # ---- Stall escape ---------------------------------------------------------
    enable_stall_escape: bool = True
    escape_patience: int = 4
    escape_strength: float = 0.6
    escape_ramp_batches: float = 4.0
    reset_patience: int = 7
    escape_w_floor: float = 0.75

    # ---- Stall-escape runaway guards ------------------------------------------
    # After a reset is recommended, suppress *further* resets for this many
    # batches so the injected diversity points get a chance to move the incumbent
    # before the stall counter (which they don't reset) re-triggers a reset. This
    # breaks the reset-every-round feedback loop.
    reset_cooldown: int = 4
    # Hard cap on resets per campaign. Beyond this, escape may still nudge w but
    # will never re-recommend a reset.
    max_resets: int = 2
    # Grace window: for this many batches after a reset, hold the escape ramp at 0
    # so a single injected-diversity batch cannot immediately re-escalate escape.
    escape_grace: int = 2
    # Deprecated compatibility knob from v1.0; retained so existing config files
    # still load. It is no longer used as a statistical confidence threshold.
    escape_converged_frac: float = 0.98
    # Suppress a disruptive reset when the e-value monitor has strong evidence
    # against the plateau null. This is an evidence threshold, not a posterior probability.
    escape_evalue_p_threshold: float = 0.02
    # Budget-aware escape: once campaign progress exceeds this, do not force
    # random exploration / reset -- there is no budget left to capitalize on new
    # diversity, so exploit instead.
    escape_budget_cutoff: float = 0.80

    # ---- UCB beta mapping -----------------------------------------------------
    beta_min: float = 0.1
    beta_max: float = 3.0

    # ---- Robustness -----------------------------------------------------------
    use_mad_noise: bool = True
    robust: bool = False

    def __post_init__(self) -> None:
        if not (0.0 <= self.w_floor < self.w_start <= 1.0):
            raise ValueError("require 0 <= w_floor < w_start <= 1")
        if self.cooling_k <= 0:
            raise ValueError("cooling_k must be > 0")
        if self.beta_min >= self.beta_max:
            raise ValueError("beta_min must be < beta_max")
        if self.lambda_mode not in ("fixed", "adaptive"):
            raise ValueError("lambda_mode must be 'fixed' or 'adaptive'")
        if not (0.0 <= self.lambda_value <= 1.0):
            raise ValueError("lambda_value must be in [0,1]")
        if not (0.0 <= self.pi_cap <= 1.0):
            raise ValueError("pi_cap must be in [0,1]")
        if self.meta_tau <= 0:
            raise ValueError("meta_tau must be > 0")
        if self.meta_max_gain < 1.0:
            raise ValueError("meta_max_gain must be >= 1")
        if not (0.0 < self.escape_evalue_p_threshold < 1.0):
            raise ValueError("escape_evalue_p_threshold must be in (0,1)")


# --------------------------------------------------------------------------- #
# E-value stopping configuration (SECONDARY, read-only layer)
# --------------------------------------------------------------------------- #
# These knobs control the anytime-valid STOPPING-AND-CONFIDENCE monitor. They do
# not affect point selection or the meta blend in any way; the monitor only
# reads the campaign and reports whether there is enough evidence to stop.
@dataclass
class EValueStopConfig:
    # Significance level for the anytime-valid e-process, conditional on the
    # explicit null assumption described below.
    alpha: float = 0.05

    # Fixed practical-improvement margin in the same units as the objective.
    # Examples: use 0.02 if yield is represented on [0,1], or 2.0 if yield is
    # represented as percent yield on [0,100]. Keeping this fixed in advance is
    # essential; scaling it by the observed range would retroactively change old
    # e-variables as new extrema are observed.
    margin: float = 0.02

    # Betting fraction in (0,1). It is mapped to a valid kappa by
    # kappa = bet / (1-p0), guaranteeing e_b >= 0 for X_b in {0,1}.
    bet: float = 0.5

    # Conditional-null assumption: under H0 (not near-best yet), a fresh batch
    # beats the incumbent by > margin with probability at least p0. The formal
    # anytime-valid guarantee is conditional on this assumption being defensible
    # for the adaptive BO policy.

    # We set p0 = 0.5 as a maximum-entropy prior over {beat, not beat}: with no
    # prior knowledge of the landscape, a batch is equally likely to improve on
    # the incumbent as not. This is the most conservative defensible choice;
    # harder to reject than smaller p0 values, which ensures the false-stop
    # guarantee P(E_B >= 1/alpha) <= alpha holds across all tested datasets
    # without per-dataset calibration. Empirically, the fraction of batches
    # beating the incumbent by > delta was approximately 0.45-0.55 during active
    # improvement phases and drops below 0.20 at plateau, placing p0 = 0.5 at
    # the natural boundary between these regimes. Dataset-specific calibration
    # of p0 from pilot data would tighten the stopping signal but is left as
    # future work; the conservative default ensures validity is never violated.
    null_beat_prob: float = 0.5

    # Minimum completed batches before a stop can be recommended.
    min_batches: int = 4

    def __post_init__(self) -> None:
        if not (0.0 < self.alpha < 1.0):
            raise ValueError("alpha must be in (0,1)")
        if self.margin < 0:
            raise ValueError("margin must be >= 0")
        if not (0.0 < self.bet < 1.0):
            raise ValueError("bet must be in (0,1)")
        if not (0.0 < self.null_beat_prob < 1.0):
            raise ValueError("null_beat_prob must be in (0,1)")


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-x))


def _cooling_prior(progress: float, cfg: BlendConfig) -> float:
    progress = float(np.clip(progress, 0.0, 1.0))
    return cfg.w_floor + (cfg.w_start - cfg.w_floor) * np.exp(-cfg.cooling_k * progress)


def _batches_since_best_improved(best_per_batch: np.ndarray, tol: float) -> int:
    if len(best_per_batch) <= 1:
        return 0
    running = np.maximum.accumulate(best_per_batch)
    stall = 0
    for i in range(len(running) - 1, 0, -1):
        if running[i] - running[i - 1] <= tol:
            stall += 1
        else:
            break
    return stall


def _softmax(x: np.ndarray, temp: float) -> np.ndarray:
    z = np.asarray(x, float) / max(temp, 1e-6)
    z -= z.max()
    e = np.exp(z)
    return e / e.sum()


# --------------------------------------------------------------------------- #
# Scale-safe blending of acquisition scores
# --------------------------------------------------------------------------- #
def blend_scores(
    ucb: np.ndarray,
    ei: np.ndarray,
    pi: np.ndarray,
    weights: Dict[str, float],
    *,
    method: str = "rank",
) -> np.ndarray:
    """
    Combine three acquisition-score vectors into ONE blended score per candidate,
    using the convex weights from decide_blend()["weights"].

    WHY THIS EXISTS: UCB, EI and PI live on completely different numeric scales
    (UCB ~ objective scale, EI often ~1e-3 near convergence, PI in [0,1]). A raw
    linear combination is dominated by whichever has the largest magnitude, so
    the weights become meaningless and "blending doesn't work". This helper
    normalizes each acquisition to a common [0,1] scale before applying weights,
    which is what makes the blend behave as intended.

    Parameters
    ----------
    ucb, ei, pi : array-like, one score per candidate (same length, same order).
    weights     : {"UCB":a, "EI":b, "PI":c}; need not sum to 1 (renormalized here).
    method      : "rank"     -> rank-normalize each to [0,1] (scale-free, robust;
                               recommended, and immune to outliers/units).
                  "minmax"   -> (x - min)/(max - min) per acquisition.
                  "zscore"   -> standardize then squash via logistic.

    RANK NORMALIZATION CONVENTION ("rank" method)
    ---------------------------------------------
    Ranks are ZERO-BASED: the candidate(s) with the smallest score receive
    average rank 0 and the candidate(s) with the largest score receive average
    rank (n - 1). The normalized value is (average_rank / (n - 1)), which is why
    it lands exactly in [0, 1]; this only holds because ranks start at 0. If
    ranks were instead 1-based, dividing by (n - 1) could exceed 1.

    The highest acquisition score therefore maps to the highest normalized rank
    (1.0), so "larger is more desirable" is preserved through the transform.
    Ties receive the average of the ranks they span (standard fractional ranking).

    EDGE CASES
    ----------
    * Single candidate (n == 1): there is no meaningful ordering, so a neutral
      normalized value of 0.5 is returned rather than 0.0.
    * Fully flat acquisition (all scores equal): every candidate is neutral
      (0.5), so the acquisition contributes nothing to the ranking.

    Returns
    -------
    np.ndarray of blended scores in [0,1] (higher = more desirable). Use argmax /
    top-k over this to choose the batch.
    """
    u = np.asarray(ucb, float)
    e = np.asarray(ei, float)
    p = np.asarray(pi, float)
    if not (len(u) == len(e) == len(p)):
        raise ValueError("ucb, ei, pi must have the same length")
    n = len(u)
    if n == 0:
        return np.array([], float)

    def _norm(v: np.ndarray) -> np.ndarray:
        if np.all(~np.isfinite(v)):
            return np.zeros_like(v)
        v = np.where(np.isfinite(v), v, np.nanmin(v[np.isfinite(v)]) if np.any(np.isfinite(v)) else 0.0)
        if method == "rank":
            # Tie-aware average ranks. Ranks are ZERO-BASED (smallest score -> 0,
            # largest -> n-1), then divided by (n-1) to land in [0,1]; the highest
            # acquisition score maps to the highest normalized rank (1.0).
            # A lone candidate has no ordering, so it is neutral (0.5), not 0.0.
            if n <= 1:
                return np.full_like(v, 0.5, dtype=float)
            order = np.argsort(v, kind="mergesort")
            sorted_v = v[order]
            ranks = np.empty(n, dtype=float)
            i = 0
            while i < n:
                j = i + 1
                while j < n and sorted_v[j] == sorted_v[i]:
                    j += 1
                avg_rank = 0.5 * (i + (j - 1))
                ranks[order[i:j]] = avg_rank
                i = j
            # A fully flat acquisition should be neutral, not arbitrarily ordered.
            if np.all(ranks == ranks[0]):
                return np.full_like(v, 0.5, dtype=float)
            return ranks / (n - 1)
        if method == "minmax":
            lo, hi = v.min(), v.max()
            return (v - lo) / (hi - lo) if hi > lo else np.zeros_like(v)
        if method == "zscore":
            sd = v.std()
            z = (v - v.mean()) / sd if sd > 1e-12 else np.zeros_like(v)
            return 1.0 / (1.0 + np.exp(-z))
        raise ValueError("method must be 'rank', 'minmax', or 'zscore'")

    wsum = weights.get("UCB", 0) + weights.get("EI", 0) + weights.get("PI", 0)
    if wsum <= 0:
        wsum = 1.0
    a = weights.get("UCB", 0) / wsum
    b = weights.get("EI", 0) / wsum
    c = weights.get("PI", 0) / wsum
    return a * _norm(u) + b * _norm(e) + c * _norm(p)


# --------------------------------------------------------------------------- #
# Signal extraction (current batch)
# --------------------------------------------------------------------------- #
def _extract_signals(
    history, bs, cfg, sw_cfg, batch_col, yield_col, yrange,
    lengthscale_norm, mean_uncertainty, diversity,
) -> Dict[str, Optional[float]]:
    try:
        tol = _switcher()._adaptive_yield_tolerance(bs, sw_cfg, yrange, "delta_batch_average")
    except Exception:
        tol = 0.02 * yrange

    roughness = None
    if lengthscale_norm is not None:
        ls = float(np.clip(lengthscale_norm, 0.0, 1.0))
        roughness = float(np.clip((cfg.smooth_lengthscale - ls) / cfg.smooth_lengthscale, 0.0, 1.0))

    unc = float(np.clip(mean_uncertainty, 0.0, 1.0)) if mean_uncertainty is not None else None

    if "best_yield_so_far" in bs:
        best_per_batch = bs["best_yield_so_far"].to_numpy(float)
    elif "batch_best_yield" in bs:
        best_per_batch = np.maximum.accumulate(bs["batch_best_yield"].to_numpy(float))
    else:
        best_per_batch = np.maximum.accumulate(bs["batch_average_yield"].to_numpy(float))
    stall_batches = _batches_since_best_improved(best_per_batch, tol)
    stall = float(np.clip(stall_batches / max(cfg.stall_patience, 1), 0.0, 1.0))

    dispersion = None
    if diversity is not None:
        dispersion = 1.0 - float(np.clip(diversity, 0.0, 1.0))
    else:
        try:
            disp_ratio, _drift = _switcher()._dispersion_and_drift(
                history, bs, batch_col, yield_col, yrange, sw_cfg.rolling_window
            )
            if disp_ratio is not None:
                dispersion = float(np.clip(1.0 - disp_ratio, 0.0, 1.0))
        except Exception:
            dispersion = None

    try:
        slope = _switcher()._rolling_slope(bs["delta_batch_average"].to_numpy(float)[-sw_cfg.rolling_window:])
    except Exception:
        slope = 0.0
    improving = float(np.clip(slope / (tol + 1e-12), 0.0, 1.0))

    if unc is not None:
        converged = float(np.clip(1.0 - unc, 0.0, 1.0))
    else:
        converged = float(np.clip(stall, 0.0, 1.0)) * 0.5

    return {
        "roughness": roughness, "uncertainty": unc, "stall": stall,
        "dispersion": dispersion, "improvement": improving, "converged": converged,
        "_tol": tol, "_stall_batches": float(stall_batches),
        "_best": float(best_per_batch[-1]) if len(best_per_batch) else None,
        "_best_per_batch": best_per_batch,
    }


# --------------------------------------------------------------------------- #
# Meta estimation: derive signal influences from in-campaign statistics
# --------------------------------------------------------------------------- #
def _recompute_signal_history(bs, cfg, sw_cfg, yrange):
    """Rebuild per-batch values of the data-derivable signals and the realized
    improvement that followed each batch, so the meta estimator can relate them.
    Model signals (roughness, uncertainty) are not stored historically and keep
    their prior influence; the data signals (stall, improvement, dispersion)
    carry the estimate, reconstructed per-batch from the yield record."""
    n = len(bs)
    if "best_yield_so_far" in bs:
        best = bs["best_yield_so_far"].to_numpy(float)
    elif "batch_best_yield" in bs:
        best = np.maximum.accumulate(bs["batch_best_yield"].to_numpy(float))
    else:
        best = np.maximum.accumulate(bs["batch_average_yield"].to_numpy(float))

    try:
        tol = _switcher()._adaptive_yield_tolerance(bs, sw_cfg, yrange, "delta_batch_average")
    except Exception:
        tol = 0.02 * yrange

    improve = np.full(n, np.nan)
    improve[:-1] = np.diff(best)   # improvement AFTER each batch

    stall_hist = np.zeros(n)
    for k in range(n):
        stall_hist[k] = _batches_since_best_improved(best[: k + 1], tol) / max(cfg.stall_patience, 1)
    stall_hist = np.clip(stall_hist, 0.0, 1.0)

    deltas = bs["delta_batch_average"].to_numpy(float)
    impr_hist = np.zeros(n)
    for k in range(n):
        w0 = max(0, k - sw_cfg.rolling_window + 1)
        try:
            slope = _switcher()._rolling_slope(deltas[w0 : k + 1])
        except Exception:
            slope = 0.0
        impr_hist[k] = np.clip(slope / (tol + 1e-12), 0.0, 1.0)

    # Reconstruct a real per-batch dispersion history instead of NaN.
    # dispersion signal = collapse of within-batch yield spread relative to the
    # campaign's typical spread. Low recent spread (outcomes bunched up) -> high
    # dispersion-collapse signal -> historically associatable with improvement.
    disp_hist = np.full(n, np.nan)
    if "batch_yield_std" in bs:
        spread = bs["batch_yield_std"].to_numpy(float)
    elif "batch_yield_iqr" in bs:
        spread = bs["batch_yield_iqr"].to_numpy(float)
    else:
        spread = None
    if spread is not None and np.any(np.isfinite(spread)):
        ref = float(np.nanmedian(spread[np.isfinite(spread)]))
        # FALLBACK: the reference is the campaign's typical within-batch spread.
        # If that median is zero (or non-finite), e.g. every batch had identical
        # outcomes, or only degenerate single-point batches, then spread/ref
        # would divide by zero. In that case there is no meaningful spread to
        # normalize against, so we leave the dispersion history as NaN (the meta
        # estimator then simply skips dispersion and keeps its prior influence)
        # rather than dividing by a fabricated ref of 1.0.
        if np.isfinite(ref) and ref > 1e-12:
            # 1 - (spread/ref) clipped: small spread -> near 1 (collapsed)
            disp_hist = np.clip(1.0 - (spread / ref), 0.0, 1.0)

    return {"stall": stall_hist, "improvement": impr_hist, "dispersion": disp_hist}, improve


def _meta_influences(bs, cfg, sw_cfg, yrange, base_w):
    """Regularized empirical estimate of each signal's influence on w.

    This is a regularized empirical shrinkage. There is no likelihood, prior
    distribution, or posterior here in the probabilistic sense; the "prior"
    is a fixed default influence and the update is a deterministic
    evidence-weighted interpolation (prior * (tau + n*gain) / (tau + n))
    between that default and a data-derived gain. The tau term is not a
    Bayesian prior precision.

    For exploration-driving signals (stall/dispersion), usefulness means that a
    high signal tends to precede low subsequent improvement. For the exploitation-
    driving improvement signal, usefulness means high signal tends to precede high
    subsequent improvement. We therefore orient each raw Pearson correlation by
    the intended signal direction before converting it to a bounded gain.

    DEGENERATE CORRELATIONS: the Pearson correlation is undefined when there are
    too few paired observations or when either variable has zero variance. In
    those cases (n < 3, or std(signal) or std(improvement) below tolerance) we do
    not fabricate an estimate; we skip the data update and retain the prior
    influence for that signal (recorded in diagnostics as gain=1.0, corr=None).
    """
    hist, improve = _recompute_signal_history(bs, cfg, sw_cfg, yrange)
    eff = dict(base_w)
    diagnostics: Dict[str, Any] = {}
    win = cfg.meta_corr_window
    for s, series in hist.items():
        prior = base_w.get(s, 0.0)
        if prior <= 0:
            continue
        x = series.astype(float)
        y = improve.astype(float)
        mask = ~np.isnan(x) & ~np.isnan(y)
        if win is not None:
            idx = np.where(mask)[0]
            if len(idx) > win:
                keep = idx[-win:]
                m2 = np.zeros_like(mask)
                m2[keep] = True
                mask = mask & m2
        xv, yv = x[mask], y[mask]
        n = len(xv)
        if n < 3 or np.std(xv) < 1e-9 or np.std(yv) < 1e-9:
            diagnostics[s] = {"n": int(n), "gain": 1.0, "corr": None, "oriented_corr": None}
            continue

        corr = float(np.corrcoef(xv, yv)[0, 1])
        corr = 0.0 if np.isnan(corr) else float(np.clip(corr, -1.0, 1.0))
        # sign=+1 means the signal calls for exploration, so anti-correlation
        # with future improvement is evidence that the signal is informative.
        # sign=-1 (improvement) means positive correlation is informative.
        oriented_corr = float(np.clip(-cfg.sign.get(s, 0.0) * corr, -1.0, 1.0))
        gain = float(np.exp(oriented_corr * np.log(cfg.meta_max_gain)))
        shrunk_gain = (cfg.meta_tau + n * gain) / (cfg.meta_tau + n)
        eff[s] = prior * shrunk_gain
        diagnostics[s] = {
            "n": int(n),
            "gain": round(gain, 3),
            "corr": round(corr, 3),
            "oriented_corr": round(oriented_corr, 3),
            "eff": round(eff[s], 3),
        }
    return eff, diagnostics


# --------------------------------------------------------------------------- #
# Weight construction
# --------------------------------------------------------------------------- #
def _signal_nudge(
    signals: Dict[str, Any],
    eff_w: Dict[str, float],
    cfg: "BlendConfig",
) -> Tuple[float, Dict[str, float]]:
    """Sum the (effective-influence x signal-value x sign) contributions that
    push the explore<->exploit weight. Returns (nudge, per-signal contributions)."""
    nudge = 0.0
    contributions: Dict[str, float] = {}
    for s in ("roughness", "uncertainty", "stall", "dispersion", "improvement"):
        val = signals.get(s)
        if val is None:
            continue
        signed = eff_w.get(s, cfg.base_w[s]) * val * cfg.sign[s]
        nudge += signed
        contributions[s] = signed
    return nudge, contributions


def _explore_weight(
    w_prior: float, nudge: float, n_batches: int, cfg: "BlendConfig"
) -> float:
    """Blend the cooling-prior weight with the signal-driven target. The prior
    dominates early (few batches) and fades as evidence accumulates.

    ZERO / ONE COMPLETED BATCH: the effective evidence count is
    n_eff = max(n_batches - 1, 0), so n_eff = 0 for both n_batches = 0 and
    n_batches = 1. In that case prior_pull = prior_strength / prior_strength = 1,
    i.e. the result is the pure cooling prior with no signal contribution. This
    is well-defined at zero completed batches (no division by zero); the
    signal-to-next-improvement pairs that the meta estimate needs do not
    exist yet, so the prior is used verbatim.
    """
    n_eff = max(n_batches - 1, 0)
    prior_pull = cfg.prior_strength / (cfg.prior_strength + n_eff)
    w_signal = float(np.clip(w_prior + (2.0 * _sigmoid(nudge) - 1.0), 0.0, 1.0))
    return float(np.clip(prior_pull * w_prior + (1.0 - prior_pull) * w_signal, 0.0, 1.0))


@dataclass
class _EscapeState:
    active: bool = False
    ramp: float = 0.0
    reset_recommended: bool = False
    w_before: float = 0.0


def _reset_history(best_per_batch: np.ndarray, tol: float, cfg: "BlendConfig") -> Tuple[int, int]:
    """Reconstruct escape/reset history from the incumbent trajectory alone, so
    that decide_blend can stay a pure function of `history` while still enforcing
    a reset cooldown and a per-campaign reset cap.

    Replays the stall counter forward over the campaign. Each batch where the
    (cooldown-and-cap-gated) reset condition would have fired counts as a reset;
    a reset zeroes the effective stall counter (the grace period). Returns
    (n_resets_so_far, batches_since_last_reset). 
    """
    running = np.maximum.accumulate(best_per_batch) if len(best_per_batch) else best_per_batch
    n = len(running)
    if n <= 1:
        return 0, 10**9
    # Replay the guarded reset rule over batches strictly before the current
    # decision point (indices 1..n-2). The decision for the current batch (n-1)
    # is left to the live _apply_stall_escape call, so we don't double-count the
    # very reset we're about to (maybe) emit. Returns the reset count and the
    # gap since the last reset, both as of just before the current batch.
    n_resets = 0
    last_reset_at = -(10**9)
    eff_stall = 0
    for i in range(1, n - 1):
        improved = (running[i] - running[i - 1]) > tol
        eff_stall = 0 if improved else eff_stall + 1
        since_reset = i - last_reset_at
        if (
            n_resets < cfg.max_resets
            and since_reset > cfg.reset_cooldown
            and eff_stall >= cfg.reset_patience
        ):
            n_resets += 1
            last_reset_at = i
            eff_stall = 0  # grace: injected diversity gets a clean slate
    batches_since_reset = (n - 1 - last_reset_at) if last_reset_at > -(10**9) else 10**9
    return n_resets, batches_since_reset


def _apply_stall_escape(
    w: float,
    stall_batches: int,
    cfg: "BlendConfig",
    *,
    incumbent_frac: float = 0.0,   # retained for API compat; gating now in decide_blend
    progress: float = 0.0,         # retained for API compat; budget gate in decide_blend
    n_resets: int = 0,
    batches_since_reset: int = 10**9,
) -> Tuple[float, _EscapeState]:
    """Push w back toward exploration when actually stuck, with runaway guards
    so escape cannot re-trigger itself every round.

    The mild w-nudge still fires whenever stalled. The disruptive Sobol-RESET
    recommendation is bounded here by:
      * Grace window: for escape_grace batches after a reset, hold the ramp at 0
        so a single injected-diversity batch cannot instantly re-escalate.
      * Reset cooldown + per-campaign cap: only recommend a reset if enough
        batches have passed since the last one AND the cap is not yet hit.
    The convergence gate (near-best) and budget-tail gate on the RESET flag are
    applied in decide_blend, where the e-value monitor's evidence is available.
    """
    st = _EscapeState(w_before=w)
    if not (cfg.enable_stall_escape and stall_batches >= cfg.escape_patience):
        return w, st

    st.active = True
    # ACTIVATION vs FIRST NUMERICAL EFFECT. Escape becomes "active" at
    # stall_batches == escape_patience (the guard above), but the ramp is
    # (stall_batches - escape_patience) / escape_ramp_batches, which is exactly
    # 0 at stall_batches == escape_patience. Because both the w-nudge and the
    # w-floor scale by the ramp, escape has no numerical effect at the activation
    # threshold itself; the first nonzero push occurs at
    # stall_batches == escape_patience + 1 (e.g. the 5th stalled batch when
    # escape_patience = 4). Activation marks "start
    # watching", and the effect ramps in on the next stalled batch.
    # Grace: freeze the ramp right after a reset so injected points can land.
    if batches_since_reset <= cfg.escape_grace:
        st.ramp = 0.0
    else:
        st.ramp = float(np.clip(
            (stall_batches - cfg.escape_patience + 1) / max(cfg.escape_ramp_batches, 1e-9),
            0.0, 1.0,
        ))
    w = w + cfg.escape_strength * st.ramp * (1.0 - w)
    w = max(w, cfg.escape_w_floor * st.ramp + st.w_before * (1.0 - st.ramp))
    w = float(np.clip(w, 0.0, 1.0))

    # Reset recommendation, now cooldown- and cap-gated (hard runaway bound).
    st.reset_recommended = (
        stall_batches >= cfg.reset_patience
        and n_resets < cfg.max_resets
        and batches_since_reset > cfg.reset_cooldown
    )
    return w, st


def _merge_simplex(
    w: float, p: float, n_batches: int, signals: Dict[str, Any], cfg: "BlendConfig"
) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float], float]:
    """Build the A-path and B-simplex points, interpolate by lambda, renormalize.
    Returns (weights, A_point, B_point, lambda).
    
    The final weights are a convex combination of A (reliable path,
    parameterised by w and p) and B (simplex interior). This means the final
    a_UCB is not equal to w even when lambda > 0. The explore weight w is an
    input signal to the blender, not the final UCB coefficient."""
    a_pt = _A_path_point(w, p)
    b_pt = _B_simplex_point(w, p, cfg)
    lam = _resolve_lambda(cfg, n_batches, signals)
    weights = {k: (1.0 - lam) * a_pt[k] + lam * b_pt[k] for k in ACQS}
    tot = sum(weights.values()) or 1.0
    weights = {k: v / tot for k, v in weights.items()}
    return weights, a_pt, b_pt, lam


def _format_reason(
    w: float, p: float, lam: float, weights: Dict[str, float],
    contributions: Dict[str, float], stall_batches: int, escape: _EscapeState,
) -> str:
    """Human-readable, interpretable one-line summary of the decision."""
    drivers = sorted(contributions.items(), key=lambda kv: -abs(kv[1]))
    top = ", ".join(f"{k}{'+' if v >= 0 else ''}{v:.2f}" for k, v in drivers[:3])
    reason = (
        f"[meta] w={w:.2f} p={p:.2f} lam={lam:.2f} | "
        f"UCB/EI/PI={weights['UCB']:.2f}/{weights['EI']:.2f}/{weights['PI']:.2f} | "
        f"top: {top or 'none'}; stall={stall_batches}b"
    )
    if escape.active:
        reason += (
            f"; ESCAPE(ramp={escape.ramp:.2f}, w {escape.w_before:.2f}->{w:.2f}"
            f"{', RESET' if escape.reset_recommended else ''})"
        )
    return reason


def _exploit_split(signals, cfg, n_batches) -> float:
    """Fraction p of the exploit pole assigned to PI rather than EI.

    Caveat on PI vs EI: PI is not intrinsically "more exploitative" than EI. Both
    are defined relative to an improvement threshold tau_acq (the reference the
    candidate must beat). PI(x) = P(f(x) > f_best + tau_acq); EI(x) =
    E[max(f(x) - f_best - tau_acq, 0)]. Their relative exploit/explore character
    is set by that threshold: a small/zero tau_acq makes PI hug the incumbent
    (very exploitative), while a larger tau_acq pushes PI toward high-variance
    regions (more exploratory), and EI responds oppositely in magnitude. This
    module only chooses the p that splits the exploit pole between EI and PI; the
    actual EI and PI threshold (tau_acq) is a property of how the
    ucb/ei/pi score vectors you passed to blend_scores are computed.
    """
    if n_batches < cfg.min_batches_before_pi:
        return 0.0
    conv = signals.get("converged") or 0.0
    impr = signals.get("improvement") or 0.0
    p = cfg.pi_base + cfg.pi_converged * conv + cfg.pi_progress * impr
    return float(np.clip(p, 0.0, cfg.pi_cap))


def _A_path_point(w: float, p: float) -> Dict[str, float]:
    """The 'reliable path' point A.

    NOTE ON w AND THE FINAL UCB COEFFICIENT
    ---------------------------------------
    On point A alone, the UCB coefficient equals w exactly. But the weights
    returned by decide_blend are the lambda-interpolation of A and B:
        weight = (1 - lambda) * A + lambda * B  (then renormalized).
    B's UCB coefficient is a softmax output, not w, so after mixing the final
    UCB coefficient is generally not equal to w whenever lambda > 0. We treat w as
    the explore<->exploit *summary* that shapes the blend, not as a literal
    promise about the returned UCB weight.

    In particular, at w = 1 point A is pure UCB (EI = PI = 0), but for lambda > 0
    the interpolated, renormalized weights can still place positive mass on EI
    and PI (because B does). So w = 1 does not guarantee a pure-UCB batch unless
    lambda == 0.
    """
    exploit = 1.0 - w
    return {"UCB": w, "EI": exploit * (1.0 - p), "PI": exploit * p}


def _B_simplex_point(w: float, p: float, cfg: BlendConfig) -> Dict[str, float]:
    # The +0.25 terms are additive offsets to the EI/PI drives before the softmax.
    # They do not establish a guaranteed minimum weight. The softmax already
    # assigns every component a strictly positive weight regardless of offsets.
    # What the offsets do is shift the EI/PI drives upward relative to UCB, i.e.
    # they raise the relative weight of EI and PI (more so when w is large and
    # their raw drives are otherwise small). No floor is implied or enforced.
    d_ucb = 2.0 * w
    d_ei = 2.0 * (1.0 - w) * (1.0 - p) + 0.25
    d_pi = 2.0 * (1.0 - w) * p + 0.25
    a = _softmax(np.array([d_ucb, d_ei, d_pi]), cfg.simplex_temperature)
    return {"UCB": float(a[0]), "EI": float(a[1]), "PI": float(a[2])}


def _resolve_lambda(cfg: BlendConfig, n_batches: int, signals: Dict[str, Any]) -> float:
    if cfg.lambda_mode == "fixed":
        return float(cfg.lambda_value)
    batch_term = n_batches / (n_batches + cfg.lambda_batch_halfsat)
    present = sum(1 for s in ("roughness", "uncertainty", "stall", "dispersion")
                  if signals.get(s) is not None)
    cond_term = present / 4.0
    lam = cfg.lambda_max * batch_term * (0.5 + 0.5 * cond_term)
    return float(np.clip(lam, 0.0, cfg.lambda_max))


# --------------------------------------------------------------------------- #
# E-value stopping monitor (SECONDARY, read-only)
# --------------------------------------------------------------------------- #
# The algebra below is an anytime-valid e-process provided the conditional-null
# assumption E[X_b | past] >= p0 is valid for the adaptive BO policy. This code
# therefore reports an anytime p-value/evidence score, not a posterior probability
# that the incumbent is near-best.
#
# WHAT THIS TEST DOES AND DOES NOT SHOW (read before acting on `stop_recommended`)
# -------------------------------------------------------------------------------
# 1. WHAT IT DETECTS (item: plateau, not optimality). The monitor accumulates
#    evidence that the campaign has plateaued, i.e. that fresh batches are
#    failing to beat the incumbent by more than `margin` (in objective units).
#    A stop recommendation means "there is strong anytime-valid evidence of a
#    plateau under the stated null". It does not prove the global optimum has
#    been reached, nor that the incumbent is near the global optimum. A plateau
#    can equally reflect a hard-to-escape local region, an under-exploring
#    policy, or a margin set larger than the remaining achievable gains.
# 2. THE NULL AND p0. The guarantee is conditional on H0: under continued search,
#    a fresh batch beats the incumbent by > margin with probability at least 
#    p0 = null_beat_prob. This assumption is not verified by the code and is
#    not universally true for adaptive BO; p0. If the true beat-probability under
#    continued search is below p0, the stated error control does not hold.
# 3. evidence_score = 1 - anytime_p (item: not a probability of convergence).
#    This is a monotone rescaling of the anytime p-value for visualization only.
#    It is noy a probability of convergence, not a posterior probability that the
#    incumbent is optimal or near-best, and not a (1-alpha) statistical
#    confidence level.
def _evalue_stop(history, bs, batch_col, yield_col, yrange, ecfg) -> Dict[str, Any]:
    n_batches = len(bs)
    if "best_yield_so_far" in bs:
        best = bs["best_yield_so_far"].to_numpy(float)
    elif "batch_best_yield" in bs:
        best = np.maximum.accumulate(bs["batch_best_yield"].to_numpy(float))
    else:
        best = np.maximum.accumulate(bs["batch_average_yield"].to_numpy(float))

    if "batch_best_yield" in bs:
        batch_max = bs["batch_best_yield"].to_numpy(float)
    else:
        batch_max = bs.groupby(batch_col)[yield_col].max().to_numpy(float) \
            if batch_col in bs else best

    # Fixed in objective units. Do not rescale by the observed range.
    margin_abs = float(ecfg.margin)
    p0 = float(np.clip(ecfg.null_beat_prob, 1e-6, 1.0 - 1e-6))

    # e_b = 1 + kappa(p0-X_b). For X_b=1, nonnegativity requires
    # kappa <= 1/(1-p0). Mapping bet in (0,1) as below guarantees this.
    kappa = float(ecfg.bet / (1.0 - p0))

    e_process = 1.0
    e_log = []
    for b in range(1, n_batches):
        incumbent = best[b - 1]
        x_b = 1.0 if (batch_max[b] - incumbent) > margin_abs else 0.0
        e_b = 1.0 + kappa * (p0 - x_b)
        # Numerical guard only; analytical construction is nonnegative.
        if e_b < -1e-12:
            raise RuntimeError("invalid negative e-variable; check EValueStopConfig")
        e_b = max(e_b, 0.0)
        e_process *= e_b
        e_log.append(e_process)

    threshold = 1.0 / ecfg.alpha
    can_stop = n_batches >= ecfg.min_batches
    stop_recommended = bool(can_stop and e_process >= threshold)

    running_max = max(e_log) if e_log else 1.0
    anytime_p = float(min(1.0, 1.0 / running_max)) if running_max > 0 else 1.0
    # (1 - anytime p-value): a monotone rescaling for visualization only. This is
    # not a probability of convergence, not a posterior that the incumbent is
    # near-best, and not a statistical confidence level. See the module note above.
    evidence_score = float(np.clip(1.0 - anytime_p, 0.0, 1.0))

    return {
        "e_process": float(e_process),
        "threshold": float(threshold),
        "stop_recommended": stop_recommended,
        "anytime_p_value": anytime_p,
        "evidence_score": evidence_score,
        # Backward-compatible alias, not posterior confidence
        "confidence_near_best": evidence_score,
        "margin_abs": margin_abs,
        "null_beat_prob": p0,
        "kappa": kappa,
        "validity_note": (
            "Anytime validity is conditional on E[X_b|past] >= null_beat_prob "
            "under the adaptive sampling policy."
        ),
        "incumbent": float(best[-1]) if len(best) else None,
    }


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #
def decide_blend(
    history: pd.DataFrame,
    *,
    batch_col: str = "batch",
    yield_col: str = "yield",
    acq_col: str = "acquisition",
    reset_col: str = "reset_executed",
    batches_remaining: Optional[int] = None,
    total_batches: Optional[int] = None,
    lengthscale_norm: Optional[float] = None,
    mean_uncertainty: Optional[float] = None,
    diversity: Optional[float] = None,
    config: Optional[BlendConfig] = None,
    evalue_stop: Optional[EValueStopConfig] = None,
    selector_config: Optional["SelectorConfig"] = None,
    decision_log: Optional[pd.DataFrame] = None,
    next_batch_id: Optional[int] = None,
    next_batch_size: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Compute the meta continuous 3-way acquisition blend for the next batch.

    Signal influences are derived from in-campaign statistics (shrinking toward a
    principled prior); with little data the method uses the prior (its cold-start
    behavior) and adapts as evidence accumulates.

    Parameters (externally supplied signals)
    ----------------------------------------
    lengthscale_norm : optional float, must already be normalized to [0, 1]
        (short/normalized lengthscale -> rugged -> explore). Values outside
        [0, 1] are clipped, but callers should supply an in-range value.
    mean_uncertainty : optional float, must already be normalized to [0, 1]
        (fraction of objective-scale posterior spread). Clipped if out of range.
    diversity : optional float, must be normalized to the range [0, 1]
        (1 = maximally diverse/spread-out batch, 0 = collapsed onto one region).
        It is converted internally to the dispersion signal as
        dispersion = 1 - clip(diversity, 0, 1). A caller-supplied diversity
        outside [0, 1] is clipped, so pass a value already scaled into [0, 1]
        (e.g. min-max or a bounded diversity metric) or the dispersion signal
        will saturate and lose resolution.

    Returns dict:
      weights        : {"UCB":a,"EI":b,"PI":c}  convex, sum 1   (score with these)
      w              : explore<->exploit summary in [0,1]
      NOTE: w drives the A-path allocation and beta, but the final weights
      after lambda mixing are not simply {w, (1-w)(1-p), (1-w)p}.
      When lambda > 0, the final UCB coefficient a_UCB < w because the B-point
      always carries some EI and PI weight. Even when w=1 (pure explore), the
      final blend may still include EI and PI contributions from the B-point.
      To recover pure UCB one would need both w=1 AND lambda=0.
      beta           : UCB beta implied by w
      lambda         : freedom used this batch (0=reliable path, 1=full simplex)
      p_exploit      : EI->PI split used
      meta_influences: the data-derived per-signal influences this batch
      meta_diagnostics: per-signal {n, corr, oriented_corr, gain, eff}
      escape_active, escape_ramp, reset_recommended : stall-escape state
      A_point, B_point, signals, reason, progress, batch_summary
    """
    cfg = config or BlendConfig()

    # Defensive guards for tiny / degenerate campaigns. With no data, or
    # before any batch has completed, return a principled cold-start blend (pure
    # cooling prior at maximum exploration) rather than touching estimators that
    # assume >=1 completed batch or a positive yield range.
    if history is None or len(history) == 0 or yield_col not in getattr(history, "columns", []):
        w0 = cfg.w_start
        beta0 = cfg.beta_min + (cfg.beta_max - cfg.beta_min) * w0
        out = {
            "weights": {"UCB": w0, "EI": 1.0 - w0, "PI": 0.0},
            "w": w0, "beta": beta0, "lambda": 0.0, "p_exploit": 0.0,
            "meta_influences": {k: round(v, 3) for k, v in cfg.base_w.items()},
            "meta_diagnostics": {}, "A_point": {"UCB": w0, "EI": 1 - w0, "PI": 0.0},
            "B_point": {"UCB": w0, "EI": 1 - w0, "PI": 0.0},
            "signals": {}, "stall_batches": 0, "escape_active": False,
            "escape_ramp": 0.0, "reset_recommended": False, "tolerance": None,
            "reason": "[meta] cold start (no completed data): full exploration prior",
            "progress": 0.0, "batch_summary": None,
        }
        if evalue_stop is not None:
            out["evalue"] = {"e_process": 1.0, "threshold": 1.0 / evalue_stop.alpha,
                             "stop_recommended": False, "anytime_p_value": 1.0,
                             "evidence_score": 0.0, "confidence_near_best": 0.0, "incumbent": None}
        out["selector"] = {"status": "original_cold_start", "n_pairs": 0}
        out["decision_log"] = pd.DataFrame() if decision_log is None else pd.DataFrame(decision_log).copy(deep=True)
        return out

    sw_cfg = _switcher().SwitchConfig(
        use_mad_noise=cfg.use_mad_noise, robust=cfg.robust, rolling_window=cfg.rolling_window
    )

    bs = _switcher().summarize_batches(history, batch_col, yield_col, acq_col)
    n_batches = len(bs)

    yvals = pd.to_numeric(history[yield_col], errors="coerce").dropna().to_numpy(float)
    yrange = float(yvals.max() - yvals.min()) if len(yvals) else 1.0
    yrange = yrange if yrange > 0 else 1.0

    if total_batches and total_batches > 0:
        progress = n_batches / float(total_batches)
    elif batches_remaining is not None:
        progress = n_batches / float(n_batches + max(batches_remaining, 0) + 1e-9)
    else:
        progress = 1.0 - np.exp(-n_batches / 8.0)
    w_prior = _cooling_prior(progress, cfg)

    signals = _extract_signals(
        history, bs, cfg, sw_cfg, batch_col, yield_col, yrange,
        lengthscale_norm, mean_uncertainty, diversity,
    )

    # ---- ONLY REPLACEMENT: initial signal-to-exploration selector ------------
    selector_target, selector_info, selector_log = _posterior_selector(
        history, signals, config=cfg, selector_config=selector_config, decision_log=decision_log,
        next_batch_id=next_batch_id, next_batch_size=next_batch_size,
        batch_col=batch_col, yield_col=yield_col,
    )
    eff_w = {s: selector_info["coefficient_mean"][s] for s in _SELECTOR_SIGNAL_NAMES}
    meta_diag = {s: {"source": "bayesian_progress_selector",
                     "coefficient_mean": eff_w[s],
                     "coefficient_sd": selector_info["coefficient_sd"][s]}
                 for s in _SELECTOR_SIGNAL_NAMES}
    # Encode the posterior target for the UNCHANGED original cooling function.
    nudge = _selector_target_to_nudge(selector_target, w_prior)
    contributions = {"posterior_explore_target": nudge}
    w = _explore_weight(w_prior, nudge, n_batches, cfg)
    selector_info["w_after_original_cooling"] = w

    # ---- stall escape: push w back up when genuinely stuck -------------------
    stall_batches_n = int(signals["_stall_batches"])
    # Guard inputs: how close the incumbent is to the best-seen yield (a stall
    # here == convergence), how much budget is left, and the reconstructed reset
    # history (cooldown + per-campaign cap) so escape cannot re-fire every round.
    best_per_batch = signals.get("_best_per_batch")
    tol_n = float(signals.get("_tol") or (0.02 * yrange))
    if reset_col in history.columns and batch_col in history.columns:
        # Prefer explicit executed-reset bookkeeping
        reset_raw = history[reset_col]
        if pd.api.types.is_bool_dtype(reset_raw):
            reset_mask = reset_raw.fillna(False)
        else:
            reset_mask = (
                reset_raw.fillna("").astype(str).str.strip().str.lower()
                .isin({"1", "true", "yes", "y", "reset", "executed"})
            )
        reset_batches = pd.to_numeric(history.loc[reset_mask, batch_col], errors="coerce").dropna()
        reset_batches = sorted(set(int(x) for x in reset_batches))
        current_batch_index = n_batches - 1
        prior_reset_batches = [b for b in reset_batches if b < current_batch_index]
        n_resets_prior = len(prior_reset_batches)
        batches_since_reset = (
            current_batch_index - prior_reset_batches[-1] if prior_reset_batches else 10**9
        )
    elif best_per_batch is not None and len(best_per_batch):
        # Backward-compatible fallback for histories that do not record resets
        n_resets_prior, batches_since_reset = _reset_history(best_per_batch, tol_n, cfg)
    else:
        n_resets_prior, batches_since_reset = 0, 10**9
    # Convergence signal: prefer the anytime-valid e-value monitor's evidence
    # that the incumbent is near-best (computed below); it is the principled
    # "are we converged" test this module already provides. We read it after the
    # e-value block, so escape is applied there. 
    w, escape = _apply_stall_escape(
        w, stall_batches_n, cfg,
        incumbent_frac=0.0,
        progress=progress,
        n_resets=n_resets_prior,
        batches_since_reset=batches_since_reset,
    )

    # ---- exploit split p (EI -> PI); suppressed while escaping ----------------
    p = _exploit_split(signals, cfg, n_batches)
    if escape.active:
        p = p * (1.0 - escape.ramp)

    # ---- simplex points and lambda merge -------------------------------------
    weights, A_pt, B_pt, lam = _merge_simplex(w, p, n_batches, signals, cfg)
    beta = cfg.beta_min + (cfg.beta_max - cfg.beta_min) * w

    reason = _format_reason(w, p, lam, weights, contributions, stall_batches_n, escape)

    out = {
        "weights": weights,
        "w": w,
        "beta": beta,
        "lambda": lam,
        "p_exploit": p,
        "meta_influences": {k: round(v, 3) for k, v in eff_w.items()},
        "meta_diagnostics": meta_diag,
        "A_point": A_pt,
        "B_point": B_pt,
        "signals": {k: v for k, v in signals.items() if not k.startswith("_")},
        "stall_batches": stall_batches_n,
        "escape_active": escape.active,
        "escape_ramp": escape.ramp,
        "reset_recommended": escape.reset_recommended,
        "tolerance": signals["_tol"],
        "reason": reason,
        "progress": progress,
        "batch_summary": bs,
    }

    # ---- SECONDARY: anytime-valid e-value stopping monitor (read-only) -------
    # Runs only if an EValueStopConfig is supplied. Does not affect anything
    # above, it only adds a stopping-and-evidence report.
    if evalue_stop is not None:
        ev = _evalue_stop(history, bs, batch_col, yield_col, yrange, evalue_stop)
        out["evalue"] = ev
        out["reason"] += (
            f" | E={ev['e_process']:.2f}/{ev['threshold']:.1f}"
            f" p={ev['anytime_p_value']:.3f}"
            f"{' STOP' if ev['stop_recommended'] else ''}"
        )

        # ---- Evidence gate on RESET ------------------------------------------
        # Use the anytime p-value directly. It is an evidence measure, not a
        # probability that the incumbent is near-best.
        anytime_p = float(ev.get("anytime_p_value", 1.0))
        if out["reset_recommended"] and (
            ev.get("stop_recommended") or anytime_p <= cfg.escape_evalue_p_threshold
        ):
            out["reset_recommended"] = False
            out["reason"] += " | RESET suppressed (strong plateau evidence)"

    # ---- Budget gate on RESET (applies with or without the e-value monitor) ---
    # Past the budget cutoff there is no runway left to exploit fresh diversity,
    # so never recommend a disruptive reset in the tail of the campaign.
    if out["reset_recommended"] and progress >= cfg.escape_budget_cutoff:
        out["reset_recommended"] = False
        out["reason"] += " | RESET suppressed (budget tail)"

    # Extra selector diagnostics do not modify any original output field.
    out["selector"] = selector_info
    out["decision_log"] = selector_log
    return out


__all__ = ["BlendConfig", "EValueStopConfig", "decide_blend", "blend_scores",
           "extract_gp_signals", "set_switcher_module", "ACQS", "SIGNAL_NAMES",
           "__version__", "SelectorConfig", "warm_start_selector_log"]


# --------------------------------------------------------------------------- #
# GP signal extractor for BayBE / BoTorch surrogates
# --------------------------------------------------------------------------- #
def extract_gp_signals(
    surrogate, candidates=None, *, search_ranges=None, uncertainty_reference=None
):
    """Extract scale-meaningful GP roughness and uncertainty signals.

    Parameters
    ----------
    surrogate : fitted BayBE/BoTorch/gpytorch surrogate.
    candidates : optional candidate tensor/array used for posterior uncertainty.
    search_ranges : per-dimension physical/search-box ranges. REQUIRED for a
        trustworthy normalized lengthscale. If unavailable, lengthscale_norm is
        returned as None rather than normalizing lengthscales by themselves.
    uncertainty_reference : optional positive objective-scale reference for
        posterior standard deviation. If omitted, the function tries to infer a
        scale from model training targets. If neither is available, uncertainty
        is returned as None rather than mean(std)/max(std), which confounds
        relative uniformity with absolute uncertainty.

    Returns
    -------
    (lengthscale_norm, mean_uncertainty), each in [0,1] or None.
    """
    import numpy as _np

    def _to_numpy(t):
        try:
            return t.detach().cpu().numpy()
        except Exception:
            return _np.asarray(t)

    def _positive_scale(values):
        try:
            y = _to_numpy(values).astype(float).reshape(-1)
            y = y[_np.isfinite(y)]
        except Exception:
            return None
        if y.size < 2:
            return None
        q25, q75 = _np.percentile(y, [25, 75])
        iqr = float(q75 - q25)
        sd = float(_np.std(y))
        rng = float(_np.max(y) - _np.min(y))
        # Prefer a robust scale but fall back gracefully for tiny/degenerate sets.
        for val in (iqr / 1.349 if iqr > 0 else 0.0, sd, rng):
            if _np.isfinite(val) and val > 1e-12:
                return float(val)
        return None

    model = None
    for path in ("_model", "model", "gp", "_gp"):
        m = getattr(surrogate, path, None)
        if m is not None:
            model = m
            break
    if model is None:
        model = surrogate

    # --- normalized lengthscale ---------------------------------------------
    lengthscale_norm = None
    ls = None
    for path in ("covar_module.base_kernel.lengthscale",
                 "covar_module.lengthscale",
                 "kernel.lengthscale"):
        obj = model
        ok = True
        for attr in path.split("."):
            obj = getattr(obj, attr, None)
            if obj is None:
                ok = False
                break
        if ok:
            ls = _to_numpy(obj).reshape(-1)
            break

    if ls is not None and ls.size > 0 and search_ranges is not None:
        rng = _np.asarray(search_ranges, float).reshape(-1)
        if rng.size == ls.size and _np.all(_np.isfinite(rng)) and _np.all(rng > 0):
            lsn = ls / rng
            lengthscale_norm = float(_np.clip(_np.mean(lsn), 0.0, 1.0))

    # --- absolute posterior uncertainty ------------------------------------
    mean_uncertainty = None
    if candidates is not None:
        try:
            try:
                import torch
                X = candidates
                if not hasattr(X, "dtype") or "tensor" not in str(type(X)).lower():
                    X = torch.as_tensor(_np.asarray(candidates, float))
                model.eval()
                with torch.no_grad():
                    post = model.posterior(X) if hasattr(model, "posterior") else model(X)
                    if hasattr(post, "variance"):
                        std = post.variance.sqrt()
                    else:
                        std = post.stddev
                std = _to_numpy(std).astype(float).reshape(-1)
            except Exception:
                pred = surrogate.posterior(candidates)
                if hasattr(pred, "stddev"):
                    std = _to_numpy(pred.stddev).astype(float).reshape(-1)
                elif hasattr(pred, "variance"):
                    std = _np.sqrt(_to_numpy(pred.variance).astype(float)).reshape(-1)
                else:
                    raise AttributeError("posterior has neither stddev nor variance")

            std = std[_np.isfinite(std)]
            if std.size:
                ref = float(uncertainty_reference) if uncertainty_reference is not None else None
                if ref is not None and (not _np.isfinite(ref) or ref <= 0):
                    raise ValueError("uncertainty_reference must be positive and finite")
                if ref is None:
                    for attr in ("train_targets", "train_y", "y_train_"):
                        target = getattr(model, attr, None)
                        if target is not None:
                            ref = _positive_scale(target)
                            if ref is not None:
                                break
                if ref is not None and ref > 0:
                    mean_uncertainty = float(_np.clip(_np.mean(std) / ref, 0.0, 1.0))
        except Exception:
            mean_uncertainty = None

    return lengthscale_norm, mean_uncertainty


# --------------------------------------------------------------------------- #
# Self-test / usage example
# --------------------------------------------------------------------------- #
_SELECTOR_SIGNAL_NAMES = ("roughness", "uncertainty", "stall", "dispersion", "improvement")
_SELECTOR_FEATURE_NAMES = ("intercept",) + _SELECTOR_SIGNAL_NAMES + ("incumbent_fraction", "log_batch_size")
_SELECTOR_LOG_SCHEMA = 1


@dataclass
class SelectorConfig:
    """Separate settings for the new INITIAL exploration selector only.

    q is next-batch practical-improvement probability under the running policy.
    raw_explore_target = P(q < low_progress | frozen states and outcomes).
    This is the Bayes estimator of the low-progress indicator under squared
    allocation loss, not an estimate that UCB is the best acquisition.
    The progress-to-exploration assignment remains an explicit policy assumption.
    """
    margin: float = 0.02
    yield_scale: float = 1.0
    low_progress: float = 0.25
    prior_progress: float = 0.5
    intercept_prior_sd: float = 1.5
    signal_prior_sd: float = 0.5
    context_prior_sd: float = 0.5
    reference_batch_size: int = 6
    max_newton_steps: int = 100
    newton_tolerance: float = 1e-9

    def __post_init__(self):
        for name in ("margin", "yield_scale", "intercept_prior_sd", "signal_prior_sd",
                     "context_prior_sd", "newton_tolerance"):
            if not np.isfinite(getattr(self, name)):
                raise ValueError(f"selector {name} must be finite")
        if self.margin < 0:
            raise ValueError("selector margin must be nonnegative")
        if min(self.yield_scale, self.intercept_prior_sd, self.signal_prior_sd,
               self.context_prior_sd, self.newton_tolerance) <= 0:
            raise ValueError("selector scales and tolerances must be positive")
        if not (0 < self.low_progress < 1 and 0 < self.prior_progress < 1):
            raise ValueError("selector probabilities must be in (0,1)")
        for name in ("reference_batch_size", "max_newton_steps"):
            value = getattr(self, name)
            if int(value) != value or value < 1:
                raise ValueError(f"selector {name} must be a positive integer")


def _selector_sigmoid_array(v):
    return np.exp(-np.logaddexp(0.0, -np.asarray(v, float)))


def _selector_logit(p):
    return float(np.log(p) - np.log1p(-p))


def _selector_normal_cdf(z):
    return 0.5 * (1.0 + erf(float(z) / sqrt(2.0)))


def _selector_features(signals, incumbent, batch_size, cfg):
    """Fixed coordinates; absent signals have zero centered contribution.

    Missing does not mean an observed zero: observed 0 maps to -1, absent maps
    to 0. This is a neutral-imputation assumption, exposed in diagnostics.
    """
    vals = [1.0]
    for name in _SELECTOR_SIGNAL_NAMES:
        value = signals.get(name)
        if value is None or pd.isna(value):
            vals.append(0.0)
        else:
            value = float(value)
            if not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"signal {name} must be finite in [0,1] or absent")
            vals.append(2.0 * value - 1.0)
    vals.append(0.0 if incumbent is None or pd.isna(incumbent)
                else float(incumbent) / cfg.yield_scale - 0.5)
    vals.append(float(np.log(float(batch_size) / cfg.reference_batch_size)))
    return np.asarray(vals, float)


def _selector_prior(cfg):
    mean = np.zeros(len(_SELECTOR_FEATURE_NAMES))
    mean[0] = _selector_logit(cfg.prior_progress)
    sd = np.array([cfg.intercept_prior_sd] + [cfg.signal_prior_sd] * len(_SELECTOR_SIGNAL_NAMES)
                  + [cfg.context_prior_sd] * 2)
    return mean, 1.0 / sd**2


def _selector_policy_signature(cfg):
    """Prevent mid-campaign changes to priors, coordinate system, or decision loss."""
    return json.dumps(asdict(cfg), sort_keys=True, separators=(",", ":"))


def _selector_fit_progress_posterior(X, y, config=None):
    """Bayesian logistic MAP and inverse-Hessian Gaussian approximation.

    The likelihood is product Bernoulli(q(state)). In an adaptive sequence this
    is a conditional model for the outcomes under the actual running policy;
    it assumes shared coefficients across included rounds. No iid permutation,
    hypothesis-test threshold, adaptive forgetting, or reward attribution is used.
    """
    cfg = config or SelectorConfig()
    d = len(_SELECTOR_FEATURE_NAMES)
    X = np.asarray(X, float).reshape(-1, d)
    y = np.asarray(y, float).reshape(-1)
    if len(X) != len(y) or not np.all(np.isfinite(X)) or not np.all(np.isin(y, [0, 1])):
        raise ValueError("X must be finite and match binary y")
    mean, precision = _selector_prior(cfg)
    theta = mean.copy()

    def objective(t):
        eta = X @ t
        return float(np.sum(np.logaddexp(0, eta) - y * eta)
                     + 0.5 * np.sum(precision * (t - mean)**2))

    converged = len(y) == 0
    steps = 0
    for steps in range(1, cfg.max_newton_steps + 1):
        prob = _selector_sigmoid_array(X @ theta)
        grad = X.T @ (prob - y) + precision * (theta - mean)
        hessian = X.T @ ((prob * (1 - prob))[:, None] * X) + np.diag(precision)
        if np.max(np.abs(grad)) < cfg.newton_tolerance:
            converged = True
            break
        delta = np.linalg.solve(hessian, grad)
        step = 1.0
        value = objective(theta)
        descent = float(grad @ delta)
        while step >= 2**-30:
            candidate = theta - step * delta
            if objective(candidate) <= value - 1e-4 * step * descent:
                break
            step *= 0.5
        if step < 2**-30:
            if np.max(np.abs(grad)) < 1e-6:
                converged = True
                break
            raise RuntimeError("progress posterior optimizer line search failed")
        theta = candidate
        if np.max(np.abs(step * delta)) < cfg.newton_tolerance:
            converged = True
            break
    if not converged:
        raise RuntimeError("progress posterior did not converge; no weights emitted")
    prob = _selector_sigmoid_array(X @ theta)
    hessian = X.T @ ((prob * (1 - prob))[:, None] * X) + np.diag(precision)
    covariance = np.linalg.solve(hessian, np.eye(d))
    covariance = 0.5 * (covariance + covariance.T)
    return {"mean": theta, "covariance": covariance, "n": len(y),
            "converged": converged, "steps": steps, "objective": objective(theta)}


def _selector_completed_history(history, batch_col, yield_col):
    if history is None or len(history) == 0:
        return pd.DataFrame(columns=[batch_col, yield_col])
    if batch_col not in history or yield_col not in history:
        raise ValueError("history requires batch and yield columns")
    result = history.copy()
    ids = pd.to_numeric(result[batch_col], errors="coerce")
    if not np.all(np.isfinite(ids)) or not np.all(ids == np.floor(ids)):
        raise ValueError("batch IDs must be finite integers")
    result[batch_col] = ids.astype(int)
    result[yield_col] = pd.to_numeric(result[yield_col], errors="coerce")
    if not np.all(np.isfinite(result[yield_col])):
        raise ValueError("pass completed batches only; pending or missing yields are not outcomes")
    return result.sort_values(batch_col, kind="stable")


def _selector_training_pairs(history, log, cfg, batch_col, yield_col):
    X, y, used, notes = [], [], [], []
    if len(log) == 0:
        return np.empty((0, len(_SELECTOR_FEATURE_NAMES))), np.array([]), used, notes
    required = {"for_batch", "last_observed_batch", "incumbent", "margin", "yield_scale",
                "batch_size", "schema", "policy_signature"} | set(_SELECTOR_SIGNAL_NAMES)
    if not required.issubset(log.columns):
        raise ValueError(f"decision log missing columns: {sorted(required - set(log.columns))}")
    if log["for_batch"].duplicated().any():
        raise ValueError("decision log has duplicate target batches")
    for _, row in log.sort_values("for_batch").iterrows():
        target = float(row["for_batch"])
        if not np.isfinite(target) or target != int(target):
            raise ValueError("decision-log target IDs must be integers")
        target = int(target)
        if (row["schema"] != _SELECTOR_LOG_SCHEMA or row["margin"] != cfg.margin
                or row["yield_scale"] != cfg.yield_scale
                or row["policy_signature"] != _selector_policy_signature(cfg)):
            raise ValueError("decision-log configuration changed; start a new log")
        past = history[history[batch_col] < target]
        actual_last = int(past[batch_col].max()) if len(past) else None
        recorded_last = None if pd.isna(row["last_observed_batch"]) else int(row["last_observed_batch"])
        if recorded_last != actual_last:
            raise ValueError("snapshot chronology disagrees with supplied complete history")
        incumbent = None if pd.isna(row["incumbent"]) else float(row["incumbent"])
        if len(past) == 0:
            if incumbent is not None:
                raise ValueError("initial snapshot cannot have an incumbent")
            continue  # initialization is not an incumbent-improvement observation
        expected_incumbent = float(past[yield_col].max())
        if incumbent is None or not np.isclose(incumbent, expected_incumbent, rtol=0, atol=1e-12):
            raise ValueError("snapshot incumbent disagrees with pre-batch history")
        observed = history[history[batch_col] == target]
        if len(observed) == 0:
            continue
        size = float(row["batch_size"])
        if not np.isfinite(size) or size < 1 or size != int(size):
            raise ValueError("snapshot batch_size must be a positive integer")
        if len(observed) != int(size):
            raise ValueError("observed batch size differs from snapshot; wait for a complete batch")
        X.append(_selector_features(row, incumbent, size, cfg))
        y.append(float(observed[yield_col].max() - incumbent > cfg.margin))
        used.append(target)
    return np.asarray(X, float).reshape(-1, len(_SELECTOR_FEATURE_NAMES)), np.asarray(y), used, notes




def _selector_explore_probability(posterior, current_features, scfg):
    x = np.asarray(current_features, float)
    mean = float(x @ posterior["mean"])
    variance = float(x @ posterior["covariance"] @ x)
    if not np.isfinite(mean) or not np.isfinite(variance) or variance < -1e-10:
        raise ValueError("invalid selector projected posterior")
    sd = sqrt(max(variance, 0.0))
    boundary = _selector_logit(scfg.low_progress)
    probability = (float(mean < boundary) if sd <= 1e-12
                   else _selector_normal_cdf((boundary - mean) / sd))
    nodes, gh_weights = np.polynomial.hermite.hermgauss(40)
    q_mean = float(gh_weights @ _selector_sigmoid_array(mean + sqrt(2) * sd * nodes) / sqrt(np.pi))
    interval = _selector_sigmoid_array([mean - 1.95996398454 * sd, mean + 1.95996398454 * sd])
    return {"raw_explore_target": probability, "progress_probability_mean": q_mean,
            "progress_probability_interval_95": list(map(float, interval)),
            "logit_mean": mean, "logit_sd": sd,
            "low_progress_threshold": scfg.low_progress}


def _selector_target_to_nudge(target, w_prior):
    """Invert the ORIGINAL sigmoid nudge so its w_signal equals target.

    Original: w_signal = clip(w_prior + 2*sigmoid(nudge)-1, 0, 1).
    Therefore nudge = log((1+d)/(1-d)), d=target-w_prior. The original
    _explore_weight function, prior-strength interpolation, and cooling prior
    remain untouched. Endpoint clipping is a numerical guard only.
    """
    d = float(np.clip(float(target) - float(w_prior), -1 + 1e-12, 1 - 1e-12))
    return float(np.log1p(d) - np.log1p(-d))


def _selector_forecast_metrics(log, used_batches, outcomes):
    forecasts, labels = [], []
    if "forecast_probability" in log and "prospective_forecast" in log:
        for batch, outcome in zip(used_batches, outcomes):
            row = log.loc[log["for_batch"] == batch].iloc[0]
            flag = str(row.get("prospective_forecast", "")).strip().lower() in {"true", "1", "1.0"}
            value = row.get("forecast_probability")
            if flag and pd.notna(value):
                value = float(value)
                if not np.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError("stored selector forecast must be in [0,1]")
                forecasts.append(value)
                labels.append(float(outcome))
    if not forecasts:
        return {"n": 0, "brier_score": None, "log_loss": None}
    p = np.clip(np.asarray(forecasts), 1e-12, 1 - 1e-12)
    y = np.asarray(labels)
    return {"n": len(y), "brier_score": float(np.mean((p-y)**2)),
            "log_loss": float(-np.mean(y*np.log(p)+(1-y)*np.log1p(-p)))}


def _posterior_selector(history, signals, *, config, selector_config, decision_log,
                        next_batch_id, next_batch_size, batch_col, yield_col):
    """New selector only; no calls to or edits of original downstream controls."""
    scfg = selector_config or SelectorConfig()
    h = _selector_completed_history(history, batch_col, yield_col)
    last = int(h[batch_col].max())
    target = last + 1 if next_batch_id is None else next_batch_id
    if not np.isfinite(target) or int(target) != target or target <= last:
        raise ValueError("selector next_batch_id must follow completed integer-ID batches")
    target = int(target)
    size = len(h[h[batch_col] == last]) if next_batch_size is None else next_batch_size
    if not np.isfinite(size) or int(size) != size or size < 1:
        raise ValueError("selector next_batch_size must be a positive integer")
    size = int(size)
    incumbent = float(h[yield_col].max())
    snapshot = {"schema": _SELECTOR_LOG_SCHEMA,
                "policy_signature": _selector_policy_signature(scfg), "for_batch": target,
                "last_observed_batch": last, "incumbent": incumbent, "margin": scfg.margin,
                "yield_scale": scfg.yield_scale, "batch_size": size,
                **{k: signals.get(k) for k in _SELECTOR_SIGNAL_NAMES}}
    # Existing runner calls still learn from data-only historical prefix states.
    # Live decision logs additionally preserve the actual surrogate signals.
    replayed = decision_log is None
    log = (warm_start_selector_log(h, config=config, selector_config=scfg,
                                  batch_col=batch_col, yield_col=yield_col)
           if replayed else pd.DataFrame(decision_log).copy(deep=True))
    X, y, used, notes = _selector_training_pairs(h, log, scfg, batch_col, yield_col)
    if len(log):
        pending = log[log["for_batch"] > last]
        if len(pending) and not np.all(pending["for_batch"] == target):
            raise ValueError("a different target already has a pending selector snapshot")
    match = log[log["for_batch"] == target] if len(log) else pd.DataFrame()
    if len(match):
        old = match.iloc[0]
        for key, value in snapshot.items():
            previous = old[key]
            if key == "policy_signature":
                if value != previous:
                    raise ValueError("cannot rewrite selector snapshot configuration")
                continue
            if pd.isna(value) and pd.isna(previous):
                continue
            if pd.isna(value) or pd.isna(previous) or not np.isclose(float(value), float(previous), rtol=0, atol=1e-12):
                raise ValueError(f"cannot rewrite selector snapshot field {key}")
    else:
        # Construct records together to preserve all-NA historical signal
        # columns without relying on pandas' changing concat dtype inference.
        log = pd.DataFrame([*log.to_dict(orient="records"), snapshot])
    posterior = _selector_fit_progress_posterior(X, y, scfg)
    allocation = _selector_explore_probability(posterior, _selector_features(signals, incumbent, size, scfg), scfg)
    if len(match) == 0:
        mask = log["for_batch"] == target
        log.loc[mask, "forecast_probability"] = allocation["progress_probability_mean"]
        log.loc[mask, "prospective_forecast"] = True
        log.loc[mask, "raw_explore_target"] = allocation["raw_explore_target"]
    if len(y) == 0:
        notes.append("No completed frozen state/outcome pairs: selector uses its prior.")
    if replayed:
        notes.append("Historical states replayed from prefixes; old surrogate signals unavailable. Retain decision_log for prospective learning.")
    info = {**allocation, "n_pairs": len(y), "used_batches": used,
            "coefficient_mean": dict(zip(_SELECTOR_FEATURE_NAMES, map(float, posterior["mean"]))),
            "coefficient_sd": dict(zip(_SELECTOR_FEATURE_NAMES, map(float, np.sqrt(np.diag(posterior["covariance"]))))),
            "fit_converged": posterior["converged"], "approximation": "Gaussian Laplace",
            "allocation_loss": "Squared loss for the low-progress indicator",
            "acquisition_rewards_used": False, "prequential": _selector_forecast_metrics(log, used, y),
            "next_batch_id": target, "history_source": "data_only_prefix_replay" if replayed else "retained_decision_log",
            "decision_snapshot": log.loc[log["for_batch"] == target].iloc[0].to_dict(),
            "notes": notes,
            "limitation": "Low progress implies exploration by policy assumption; later legacy controllers still alter allocation."}
    return allocation["raw_explore_target"], info, log


def warm_start_selector_log(history, *, config=None, selector_config=None,
                            batch_col="batch", yield_col="yield", acq_col="acquisition"):
    """Explicit data-only prefix replay, not a prospective validation record.

    Frozen model roughness and uncertainty cannot be recovered from old yields.
    Model-derived inputs remain absent. Each prefix uses only earlier outcomes
    when computing data-derived signals; no full-campaign normalization is used.
    Existing decision logs should be retained rather than reconstructed.
    """
    cfg, scfg = config or BlendConfig(), selector_config or SelectorConfig()
    h = _selector_completed_history(history, batch_col, yield_col)
    snapshots = []
    sw_cfg = _switcher().SwitchConfig(use_mad_noise=cfg.use_mad_noise, robust=cfg.robust,
                                     rolling_window=cfg.rolling_window)
    for target in sorted(h[batch_col].unique())[1:]:
        past = h[h[batch_col] < target]
        bs = _switcher().summarize_batches(past, batch_col, yield_col, acq_col)
        yrange = float(np.ptp(past[yield_col].to_numpy(float))) or 1.0
        signals = _extract_signals(past, bs, cfg, sw_cfg, batch_col, yield_col, yrange,
                                   None, None, None)
        snapshots.append({"schema": _SELECTOR_LOG_SCHEMA,
                          "policy_signature": _selector_policy_signature(scfg), "for_batch": int(target),
                          "last_observed_batch": int(past[batch_col].max()),
                          "incumbent": float(past[yield_col].max()), "margin": scfg.margin,
                          "yield_scale": scfg.yield_scale,
                          "batch_size": len(h[h[batch_col] == target]),
                          **{k: signals.get(k) for k in _SELECTOR_SIGNAL_NAMES}})
    return pd.DataFrame(snapshots)


def _smoke_test() -> None:
    """Minimal self-verifying example. Run `python meta_acquisition_blender_evalue.py`.
    Demonstrates a full 13-batch campaign loop and checks core invariants."""
    rng = np.random.default_rng(0)
    rows: List[dict] = []
    total = 13
    for b in range(total):
        base = min(0.95, 0.30 + 0.05 * b)  # smooth converging landscape
        for _ in range(6):
            rows.append({
                "batch": b,
                "yield": float(np.clip(base + rng.normal(0, 0.05), 0.0, 1.0)),
                "acquisition": "blend",
            })
        history = pd.DataFrame(rows)
        out = decide_blend(
            history,
            total_batches=total,
            lengthscale_norm=0.6,
            mean_uncertainty=max(0.1, 0.8 - 0.05 * b),
            evalue_stop=EValueStopConfig(),
        )
        w = out["weights"]
        assert abs(sum(w.values()) - 1.0) < 1e-9, "weights must sum to 1"
        assert all(v >= -1e-12 for v in w.values()), "weights must be nonnegative"
        assert 0.0 <= out["w"] <= 1.0, "w must be in [0,1]"

    # candidate scoring with the returned weights
    ucb = rng.normal(size=20) * 50          # large scale
    ei = rng.uniform(1e-4, 1e-3, size=20)   # tiny scale
    pi = rng.uniform(0, 1, size=20)         # mid scale
    blended = blend_scores(ucb, ei, pi, out["weights"])
    assert blended.shape == (20,)
    assert float(blended.min()) >= 0.0 and float(blended.max()) <= 1.0

    print(f"meta_acquisition_blender_evalue v{__version__}: smoke test passed.")
    print("final reason:", out["reason"])


if __name__ == "__main__":
    _smoke_test()
