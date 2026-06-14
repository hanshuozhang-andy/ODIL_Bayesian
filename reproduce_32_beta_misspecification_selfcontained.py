#!/usr/bin/env python3
"""Self-contained reproduction of B-ODIL Section 3.2.

Section 3.2 studies beta selection under model misspecification:
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

# Keep matplotlib from trying to write to a user-level cache on locked systems.
os.environ.setdefault("MPLCONFIGDIR", str((Path.cwd() / ".matplotlib_cache").resolve()))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:  # SciPy is faster, but the script also has a NumPy fallback.
    import scipy.linalg as _sla
except Exception:  # pragma: no cover - only used on systems without scipy.
    _sla = None

Z_90 = 1.6448536269514722  # two-sided central 90% Gaussian interval, 5%-95%.


@dataclass
class NonlinearData:
    t: np.ndarray
    x_clean: np.ndarray
    v_clean: np.ndarray
    x_noisy: np.ndarray
    train_idx: np.ndarray
    val_idx: np.ndarray


@dataclass
class FitSummary:
    t: np.ndarray
    x_mean: np.ndarray
    v_mean: np.ndarray
    x_sd: np.ndarray
    v_sd: np.ndarray
    beta: float | None = None
    effective_beta: float | None = None
    theta: float | None = None


def integrate_nonlinear_oscillator(
    t_eval: np.ndarray,
    *,
    T: float,
    x0: float,
    v0: float,
    m: float,
    k1: float,
    k2: float,
    n_steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate dx/dt=v, dv/dt=-(k1*x+k2*x^3)/m by fixed-step RK4."""
    grid = np.linspace(0.0, T, n_steps + 1)
    dt = grid[1] - grid[0]
    x = np.empty_like(grid)
    v = np.empty_like(grid)
    x[0] = x0
    v[0] = v0

    def rhs(x_val: float, v_val: float) -> tuple[float, float]:
        return v_val, -(k1 * x_val + k2 * x_val**3) / m

    for i in range(n_steps):
        k1x, k1v = rhs(float(x[i]), float(v[i]))
        k2x, k2v = rhs(float(x[i] + 0.5 * dt * k1x), float(v[i] + 0.5 * dt * k1v))
        k3x, k3v = rhs(float(x[i] + 0.5 * dt * k2x), float(v[i] + 0.5 * dt * k2v))
        k4x, k4v = rhs(float(x[i] + dt * k3x), float(v[i] + dt * k3v))
        x[i + 1] = x[i] + dt * (k1x + 2.0 * k2x + 2.0 * k3x + k4x) / 6.0
        v[i + 1] = v[i] + dt * (k1v + 2.0 * k2v + 2.0 * k3v + k4v) / 6.0

    return np.interp(t_eval, grid, x), np.interp(t_eval, grid, v)


def make_nonlinear_data(
    *,
    T: float,
    nd: int,
    sigma: float,
    seed: int,
    train_fraction: float,
    x0: float,
    v0: float,
    m: float,
    k1: float,
    k2: float,
    rk4_steps: int,
) -> NonlinearData:
    rng = np.random.default_rng(seed)
    # Avoid endpoints, matching the usual synthetic-data setup.
    t = np.linspace(0.0, T, nd + 2)[1:-1]
    x_clean, v_clean = integrate_nonlinear_oscillator(
        t, T=T, x0=x0, v0=v0, m=m, k1=k1, k2=k2, n_steps=rk4_steps
    )
    x_noisy = x_clean + rng.normal(0.0, sigma, size=nd)

    perm = rng.permutation(nd)
    n_train = int(round(train_fraction * nd))
    train_idx = np.sort(perm[:n_train])
    val_idx = np.sort(perm[n_train:])
    return NonlinearData(
        t=t,
        x_clean=x_clean,
        v_clean=v_clean,
        x_noisy=x_noisy,
        train_idx=train_idx,
        val_idx=val_idx,
    )


def build_midpoint_residual_matrix(n_intervals: int, T: float, theta: float) -> np.ndarray:
    """Build R for the linear oscillator midpoint residuals R @ [x, v].

    State vector is [x_0,...,x_N, v_0,...,v_N].
    Residuals are
        (x_{i+1}-x_i)/dt - (v_{i+1}+v_i)/2,
        (v_{i+1}-v_i)/dt + theta*(x_{i+1}+x_i)/2.
    """
    dt = T / n_intervals
    n_points = n_intervals + 1
    n_state = 2 * n_points
    R = np.zeros((2 * n_intervals, n_state), dtype=float)

    for i in range(n_intervals):
        rx = 2 * i
        rv = 2 * i + 1

        # dx/dt = v residual.
        R[rx, i] += -1.0 / dt
        R[rx, i + 1] += 1.0 / dt
        R[rx, n_points + i] += -0.5
        R[rx, n_points + i + 1] += -0.5

        # dv/dt = -theta*x residual.
        R[rv, n_points + i] += -1.0 / dt
        R[rv, n_points + i + 1] += 1.0 / dt
        R[rv, i] += 0.5 * theta
        R[rv, i + 1] += 0.5 * theta

    return R


def observation_matrix(t_obs: np.ndarray, n_intervals: int, T: float) -> np.ndarray:
    """Linear interpolation matrix mapping full state to position x(t_obs)."""
    t_obs = np.asarray(t_obs, dtype=float)
    n_points = n_intervals + 1
    H = np.zeros((t_obs.size, 2 * n_points), dtype=float)

    scaled = np.clip(t_obs / T * n_intervals, 0.0, float(n_intervals))
    left = np.floor(scaled).astype(int)
    alpha = scaled - left

    for r, (idx, a) in enumerate(zip(left, alpha)):
        if idx >= n_intervals:
            H[r, n_intervals] = 1.0
        else:
            H[r, idx] = 1.0 - a
            H[r, idx + 1] = a
    return H


def beta_to_effective(beta: float, n_intervals: int, beta_scale: Literal["paper", "raw"]) -> float:
    """Convert displayed beta to precision multiplying the unaveraged residual sum.

    beta_scale='paper' uses beta_eff = beta * N.  This is convenient when the
    plotted beta is meant to correspond to the paper/ODIL convention in which
    the residual loss is averaged over the grid.  beta_scale='raw' uses beta as
    the direct precision on sum_i r_i^2.
    """
    if beta_scale == "paper":
        return float(beta) * float(n_intervals)
    if beta_scale == "raw":
        return float(beta)
    raise ValueError(f"Unknown beta_scale={beta_scale!r}")


def _cho_factor(P: np.ndarray):
    if _sla is not None:
        return _sla.cho_factor(P, lower=True, check_finite=False)
    L = np.linalg.cholesky(P)
    return L


def _cho_solve(factor, B: np.ndarray) -> np.ndarray:
    if _sla is not None:
        return _sla.cho_solve(factor, B, check_finite=False)
    L = factor
    y = np.linalg.solve(L, B)
    return np.linalg.solve(L.T, y)


def _cholesky_logpdf(residual: np.ndarray, cov: np.ndarray) -> float:
    cov = 0.5 * (cov + cov.T)
    if _sla is not None:
        L = _sla.cholesky(cov, lower=True, check_finite=False)
        z = _sla.solve_triangular(L, residual, lower=True, check_finite=False)
    else:
        L = np.linalg.cholesky(cov)
        z = np.linalg.solve(L, residual)
    return float(
        -0.5 * (z @ z)
        - np.sum(np.log(np.diag(L)))
        - 0.5 * residual.size * np.log(2.0 * np.pi)
    )


def assemble_precision(
    *,
    beta: float,
    data_t: np.ndarray,
    n_intervals: int,
    T: float,
    theta: float,
    sigma: float,
    beta_scale: Literal["paper", "raw"],
    jitter: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    R = build_midpoint_residual_matrix(n_intervals, T, theta)
    H = observation_matrix(data_t, n_intervals, T)
    effective_beta = beta_to_effective(beta, n_intervals, beta_scale)

    n_state = 2 * (n_intervals + 1)
    precision = (H.T @ H) / sigma**2 + effective_beta * (R.T @ R) + jitter * np.eye(n_state)
    precision = 0.5 * (precision + precision.T)
    return precision, H, effective_beta


def fit_bodil_gaussian(
    *,
    beta: float,
    data_t: np.ndarray,
    data_x: np.ndarray,
    n_intervals: int,
    T: float,
    theta: float,
    sigma: float,
    beta_scale: Literal["paper", "raw"],
    jitter: float,
) -> FitSummary:
    """Exact Gaussian MAP/Laplace fit for fixed-theta linear B-ODIL."""
    precision, H, effective_beta = assemble_precision(
        beta=beta,
        data_t=data_t,
        n_intervals=n_intervals,
        T=T,
        theta=theta,
        sigma=sigma,
        beta_scale=beta_scale,
        jitter=jitter,
    )
    rhs = H.T @ data_x / sigma**2
    factor = _cho_factor(precision)
    mean = _cho_solve(factor, rhs)

    # The problem is small in this benchmark, so compute full covariance once
    # for plotting credible intervals.
    cov = _cho_solve(factor, np.eye(mean.size))
    cov = 0.5 * (cov + cov.T)

    n_points = n_intervals + 1
    t_grid = np.linspace(0.0, T, n_points)
    x_mean = mean[:n_points]
    v_mean = mean[n_points:]
    x_sd = np.sqrt(np.maximum(np.diag(cov)[:n_points], 0.0))
    v_sd = np.sqrt(np.maximum(np.diag(cov)[n_points:], 0.0))
    return FitSummary(
        t=t_grid,
        x_mean=x_mean,
        v_mean=v_mean,
        x_sd=x_sd,
        v_sd=v_sd,
        beta=beta,
        effective_beta=effective_beta,
        theta=theta,
    )


def validation_log_likelihood(
    *,
    beta: float,
    train_t: np.ndarray,
    train_x: np.ndarray,
    val_t: np.ndarray,
    val_x: np.ndarray,
    n_intervals: int,
    T: float,
    theta: float,
    sigma: float,
    beta_scale: Literal["paper", "raw"],
    jitter: float,
    mode: Literal["full", "diagonal", "mean"],
) -> float:
    """Posterior predictive log-likelihood for held-out position data."""
    precision, H_train, _ = assemble_precision(
        beta=beta,
        data_t=train_t,
        n_intervals=n_intervals,
        T=T,
        theta=theta,
        sigma=sigma,
        beta_scale=beta_scale,
        jitter=jitter,
    )
    rhs = H_train.T @ train_x / sigma**2
    factor = _cho_factor(precision)
    mean = _cho_solve(factor, rhs)

    H_val = observation_matrix(val_t, n_intervals, T)
    pred_mean = H_val @ mean
    residual = val_x - pred_mean

    if mode == "mean":
        var = np.full_like(residual, sigma**2, dtype=float)
        return float(np.sum(-0.5 * (np.log(2.0 * np.pi * var) + residual**2 / var)))

    # H_val P^{-1} H_val^T, without forming P^{-1}.
    solved = _cho_solve(factor, H_val.T)
    pred_cov = H_val @ solved
    if mode == "diagonal":
        var = np.maximum(np.diag(pred_cov), 0.0) + sigma**2
        return float(np.sum(-0.5 * (np.log(2.0 * np.pi * var) + residual**2 / var)))
    if mode == "full":
        full_cov = pred_cov + sigma**2 * np.eye(val_t.size)
        return _cholesky_logpdf(residual, full_cov)
    raise ValueError(f"Unknown validation mode: {mode}")


def scan_beta(
    *,
    beta_values: np.ndarray,
    data: NonlinearData,
    n_intervals: int,
    T: float,
    theta: float,
    sigma: float,
    beta_scale: Literal["paper", "raw"],
    jitter: float,
    validation_mode: Literal["full", "diagonal", "mean"],
) -> tuple[np.ndarray, int]:
    train_t = data.t[data.train_idx]
    train_x = data.x_noisy[data.train_idx]
    val_t = data.t[data.val_idx]
    val_x = data.x_noisy[data.val_idx]

    values = np.empty_like(beta_values, dtype=float)
    for i, beta in enumerate(beta_values):
        values[i] = validation_log_likelihood(
            beta=float(beta),
            train_t=train_t,
            train_x=train_x,
            val_t=val_t,
            val_x=val_x,
            n_intervals=n_intervals,
            T=T,
            theta=theta,
            sigma=sigma,
            beta_scale=beta_scale,
            jitter=jitter,
            mode=validation_mode,
        )
    return values, int(np.nanargmax(values))


def fit_exact_linear_strong_model(
    *,
    data_t: np.ndarray,
    data_x: np.ndarray,
    eval_t: np.ndarray,
    theta: float,
    sigma: float,
    prior_std: float = 1.0e6,
) -> FitSummary:
    """Conventional beta->infinity posterior for the exact linear oscillator.

    This is the stable two-parameter posterior over initial position and
    velocity, q=[x(0), v(0)].
    """
    if theta <= 0.0:
        # Limit omega -> 0: x(t)=x0+v0*t, v(t)=v0.
        G = np.column_stack([np.ones_like(data_t), data_t])
        Sx = np.column_stack([np.ones_like(eval_t), eval_t])
        Sv = np.column_stack([np.zeros_like(eval_t), np.ones_like(eval_t)])
    else:
        omega = float(np.sqrt(theta))
        G = np.column_stack([np.cos(omega * data_t), np.sin(omega * data_t) / omega])
        Sx = np.column_stack([np.cos(omega * eval_t), np.sin(omega * eval_t) / omega])
        Sv = np.column_stack([-omega * np.sin(omega * eval_t), np.cos(omega * eval_t)])

    prior_precision = 1.0 / prior_std**2
    precision = G.T @ G / sigma**2 + prior_precision * np.eye(2)
    rhs = G.T @ data_x / sigma**2
    factor = _cho_factor(precision)
    q_mean = _cho_solve(factor, rhs)
    q_cov = _cho_solve(factor, np.eye(2))
    q_cov = 0.5 * (q_cov + q_cov.T)

    x_mean = Sx @ q_mean
    v_mean = Sv @ q_mean
    x_var = np.einsum("ij,jk,ik->i", Sx, q_cov, Sx)
    v_var = np.einsum("ij,jk,ik->i", Sv, q_cov, Sv)
    return FitSummary(
        t=eval_t,
        x_mean=x_mean,
        v_mean=v_mean,
        x_sd=np.sqrt(np.maximum(x_var, 0.0)),
        v_sd=np.sqrt(np.maximum(v_var, 0.0)),
        beta=None,
        effective_beta=None,
        theta=theta,
    )


def plot_reproduction(
    *,
    out_path: Path,
    beta_values: np.ndarray,
    log_likelihoods: np.ndarray,
    beta_star: float,
    data: NonlinearData,
    truth_t: np.ndarray,
    truth_x: np.ndarray,
    truth_v: np.ndarray,
    bodil_fit: FitSummary,
    strong_fit: FitSummary,
    title: str,
) -> None:
    fig = plt.figure(figsize=(14.5, 7.0), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.05, 1.30, 1.30])
    ax_ll = fig.add_subplot(gs[:, 0])
    ax_bx = fig.add_subplot(gs[0, 1])
    ax_bv = fig.add_subplot(gs[1, 1], sharex=ax_bx)
    ax_cx = fig.add_subplot(gs[0, 2], sharey=ax_bx)
    ax_cv = fig.add_subplot(gs[1, 2], sharex=ax_cx, sharey=ax_bv)

    ax_ll.plot(beta_values, log_likelihoods, "o-", ms=3.0, lw=1.2, color="#1b4965")
    ax_ll.axvline(beta_star, color="#e76f51", ls="--", lw=1.6, label=fr"$\beta^*$={beta_star:.3g}")
    ax_ll.set_xscale("log")
    ax_ll.set_xlabel(r"$\beta$")
    ax_ll.set_ylabel("validation log-likelihood")
    ax_ll.set_title("Beta selection")
    ax_ll.legend(fontsize=8)

    def draw(ax_x, ax_v, fit: FitSummary, heading: str, show_legend: bool = False) -> None:
        ax_x.fill_between(
            fit.t,
            fit.x_mean - Z_90 * fit.x_sd,
            fit.x_mean + Z_90 * fit.x_sd,
            color="#7aa6c2",
            alpha=0.28,
            linewidth=0,
        )
        ax_x.plot(fit.t, fit.x_mean, color="#17496b", lw=2.0, label="posterior mean")
        ax_x.plot(truth_t, truth_x, color="black", lw=1.35, label="nonlinear truth")
        ax_x.scatter(
            data.t[data.train_idx],
            data.x_noisy[data.train_idx],
            s=13,
            color="#b23a48",
            alpha=0.42,
            label="train",
        )
        ax_x.scatter(
            data.t[data.val_idx],
            data.x_noisy[data.val_idx],
            s=20,
            marker="x",
            color="#6d597a",
            alpha=0.85,
            label="validation",
        )
        ax_x.set_ylabel("position x")
        ax_x.set_title(heading)
        if show_legend:
            ax_x.legend(loc="upper right", fontsize=8, frameon=True)

        ax_v.fill_between(
            fit.t,
            fit.v_mean - Z_90 * fit.v_sd,
            fit.v_mean + Z_90 * fit.v_sd,
            color="#83b692",
            alpha=0.30,
            linewidth=0,
        )
        ax_v.plot(fit.t, fit.v_mean, color="#276749", lw=2.0)
        ax_v.plot(truth_t, truth_v, color="black", lw=1.35)
        ax_v.set_xlabel("time t")
        ax_v.set_ylabel("velocity v")

    draw(ax_bx, ax_bv, bodil_fit, fr"B-ODIL, $\beta$={beta_star:.3g}", show_legend=True)
    draw(ax_cx, ax_cv, strong_fit, "Strong linear model, " + r"$\beta\to\infty$", show_legend=False)

    fig.suptitle(title)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce B-ODIL Section 3.2 beta selection under model misspecification.")
    parser.add_argument("--T", type=float, default=20.0)
    parser.add_argument("--n", type=int, default=64, help="Number of linear-model time intervals.")
    parser.add_argument("--nd", type=int, default=200, help="Number of noisy position observations.")
    parser.add_argument("--sigma", type=float, default=0.4, help="Observation noise standard deviation.")
    parser.add_argument("--seed", type=int, default=18)
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--x0", type=float, default=2.0)
    parser.add_argument("--v0", type=float, default=0.0)
    parser.add_argument("--m", type=float, default=15.0)
    parser.add_argument("--k1", type=float, default=1.0)
    parser.add_argument("--k2", type=float, default=2.0)
    parser.add_argument("--rk4-steps", type=int, default=20000)
    parser.add_argument(
        "--theta-linear",
        type=float,
        default=0.5,
        help=(
            "Misspecified linear oscillator theta=omega^2. Default 0.5 gives a Fig. 4-like "
            "finite beta optimum. Try 1.0 to see a much more severely misspecified model."
        ),
    )
    parser.add_argument("--beta-min", type=float, default=1.0e-2)
    parser.add_argument("--beta-max", type=float, default=1.0e6)
    parser.add_argument("--beta-count", type=int, default=121)
    parser.add_argument(
        "--beta-scale",
        choices=["paper", "raw"],
        default="paper",
        help="paper: effective residual precision is beta*N; raw: precision is beta.",
    )
    parser.add_argument("--validation-mode", choices=["full", "diagonal", "mean"], default="full")
    parser.add_argument(
        "--final-fit",
        choices=["all", "train"],
        default="all",
        help="After selecting beta, refit B-ODIL using all data or only the training subset.",
    )
    parser.add_argument(
        "--jitter",
        type=float,
        default=1.0e-9,
        help="Tiny prior precision for numerical positive definiteness; not visually influential.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("outputs_section32_beta"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    data = make_nonlinear_data(
        T=args.T,
        nd=args.nd,
        sigma=args.sigma,
        seed=args.seed,
        train_fraction=args.train_fraction,
        x0=args.x0,
        v0=args.v0,
        m=args.m,
        k1=args.k1,
        k2=args.k2,
        rk4_steps=args.rk4_steps,
    )

    beta_values = np.logspace(np.log10(args.beta_min), np.log10(args.beta_max), args.beta_count)
    log_likelihoods, best_idx = scan_beta(
        beta_values=beta_values,
        data=data,
        n_intervals=args.n,
        T=args.T,
        theta=args.theta_linear,
        sigma=args.sigma,
        beta_scale=args.beta_scale,
        jitter=args.jitter,
        validation_mode=args.validation_mode,
    )
    beta_star = float(beta_values[best_idx])

    if args.final_fit == "all":
        fit_t = data.t
        fit_x = data.x_noisy
    else:
        fit_t = data.t[data.train_idx]
        fit_x = data.x_noisy[data.train_idx]

    bodil_fit = fit_bodil_gaussian(
        beta=beta_star,
        data_t=fit_t,
        data_x=fit_x,
        n_intervals=args.n,
        T=args.T,
        theta=args.theta_linear,
        sigma=args.sigma,
        beta_scale=args.beta_scale,
        jitter=args.jitter,
    )

    truth_t = np.linspace(0.0, args.T, 1200)
    truth_x, truth_v = integrate_nonlinear_oscillator(
        truth_t,
        T=args.T,
        x0=args.x0,
        v0=args.v0,
        m=args.m,
        k1=args.k1,
        k2=args.k2,
        n_steps=args.rk4_steps,
    )

    strong_eval_t = np.linspace(0.0, args.T, args.n + 1)
    strong_fit = fit_exact_linear_strong_model(
        data_t=fit_t,
        data_x=fit_x,
        eval_t=strong_eval_t,
        theta=args.theta_linear,
        sigma=args.sigma,
    )

    fig_path = args.out_dir / "section32_beta_misspecification.png"
    csv_path = args.out_dir / "beta_scan.csv"
    summary_path = args.out_dir / "run_summary.txt"

    plot_reproduction(
        out_path=fig_path,
        beta_values=beta_values,
        log_likelihoods=log_likelihoods,
        beta_star=beta_star,
        data=data,
        truth_t=truth_t,
        truth_x=truth_x,
        truth_v=truth_v,
        bodil_fit=bodil_fit,
        strong_fit=strong_fit,
        title="Section 3.2: beta choice under model misspecification",
    )

    np.savetxt(
        csv_path,
        np.column_stack([beta_values, log_likelihoods]),
        delimiter=",",
        header="beta,validation_log_likelihood",
        comments="",
    )

    lines = [
        "B-ODIL Section 3.2 beta misspecification reproduction",
        f"nonlinear data: x0={args.x0}, v0={args.v0}, m={args.m}, k1={args.k1}, k2={args.k2}",
        f"data points: {args.nd} ({data.train_idx.size} train, {data.val_idx.size} validation), sigma={args.sigma}",
        f"linear inference theta=omega^2: {args.theta_linear:.8g}",
        f"beta scale: {args.beta_scale}, validation mode: {args.validation_mode}, final fit: {args.final_fit}",
        f"selected beta*: {beta_star:.8g}",
        f"validation log-likelihood at beta*: {log_likelihoods[best_idx]:.8f}",
        f"effective beta used in residual precision: {bodil_fit.effective_beta:.8g}",
        f"figure: {fig_path}",
        f"csv: {csv_path}",
    ]
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n".join(lines))


if __name__ == "__main__":
    main()
