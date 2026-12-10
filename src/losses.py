"""
The n-anchored heteroscedastic loss (flagship method) and its ablations.

Total predictive variance:  var_tot = var_a + var_e
  var_a = s^2 / n_hh   -- survey-design aleatoric variance. FIXED by the survey
                          (not learned => not gameable). Passed per-sample.
  var_e = softplus(raw) -- learned model-variance head (Kendall-Gal style).

Gaussian NLL:  L = (y - mu)^2 / (2 var_tot) + 0.5 * log(var_tot)

Variants (--variant in the trainers):
  homo     : plain MSE (var_tot treated as constant; sigma fitted post hoc
             from val residuals for the calibration tables)
  learned  : var_tot = var_e only            (Kendall & Gal baseline)
  anchored : var_tot = var_a only            (OURS, pure survey anchoring;
             log-term is a constant, so this is a principled weighted MSE)
  both     : var_tot = var_a + var_e         (OURS, full model)

Targets are z-scored during training; var_a must be passed in the SAME z-scored
units, i.e. divided by y_std^2 (the trainers handle this).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

VARIANTS = ("homo", "learned", "anchored", "both")
_MIN_VAR = 1e-4


def model_var(raw_logvar: torch.Tensor) -> torch.Tensor:
    """Learned variance head output -> positive variance."""
    return F.softplus(raw_logvar) + _MIN_VAR


def total_var(variant: str, var_a: torch.Tensor,
              raw_logvar: torch.Tensor | None) -> torch.Tensor:
    if variant == "learned":
        return model_var(raw_logvar)
    if variant == "anchored":
        return var_a.clamp_min(_MIN_VAR)
    if variant == "both":
        return var_a + model_var(raw_logvar)
    raise ValueError(f"no total_var for variant '{variant}'")


def uq_loss(variant: str, mu: torch.Tensor, y: torch.Tensor,
            var_a: torch.Tensor, raw_logvar: torch.Tensor | None,
            beta: float = 0.5) -> torch.Tensor:
    """Per-batch mean loss for the chosen variant.

    `beta` applies the beta-NLL reweighting of Seitzer et al. (2022): each
    sample's NLL is scaled by a detached var^beta. beta=0 is the plain Gaussian
    NLL (which lets the variance head down-weight hard examples and hurts the
    mean predictor -- we saw r^2 drop 0.71->0.66 and seed instability); beta=0.5
    restores most of the mean-fitting signal while keeping calibrated sigma;
    beta=1 is ~MSE on the mean. Default 0.5.
    """
    if variant == "homo":
        return F.mse_loss(mu, y)
    var = total_var(variant, var_a, raw_logvar)
    nll = 0.5 * (y - mu) ** 2 / var + 0.5 * torch.log(var)
    if beta > 0:
        nll = (var.detach() ** beta) * nll
    return nll.mean()


def gls_survey_loss(mu: torch.Tensor, y: torch.Tensor, var_a: torch.Tensor,
                    raw_logvar: torch.Tensor, omega2: torch.Tensor,
                    groups: list[torch.Tensor]) -> torch.Tensor:
    """Marginal ML under a per-survey random effect (Innovation B).

    Model:  y_c = mu_c + b_s + eps_c,  b_s ~ N(0, omega^2) shared by all
    clusters of survey s,  eps_c ~ N(0, d_c) with d_c = var_a + var_e(x).
    Within a survey group the covariance is  Sigma = omega^2 * 11^T + diag(d),
    and by Woodbury the exact negative log-likelihood is
        1/2 [ sum log d_i + log(1 + omega^2 * S1)
              + sum r_i^2/d_i - omega^2 * S2^2 / (1 + omega^2 * S1) ]
    with r = y - mu, S1 = sum 1/d_i, S2 = sum r_i/d_i. This penalises
    CORRELATED (systematic per-survey) errors -- exactly the component that
    differencing amplifies in the change task. omega^2 is a learnable scalar;
    omega^2 -> 0 recovers the independent n-anchored NLL.

    `groups` = list of index tensors, one per survey present in the batch.
    Returns the mean NLL per sample.
    """
    d = var_a + model_var(raw_logvar)
    r = y - mu
    total = mu.new_zeros(())
    n = 0
    for g in groups:
        dg, rg = d[g], r[g]
        s1 = (1.0 / dg).sum()
        s2 = (rg / dg).sum()
        quad = (rg ** 2 / dg).sum() - omega2 * s2 ** 2 / (1 + omega2 * s1)
        logdet = torch.log(dg).sum() + torch.log1p(omega2 * s1)
        total = total + 0.5 * (quad + logdet)
        n += len(g)
    return total / max(n, 1)
