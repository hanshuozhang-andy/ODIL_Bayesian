#!/usr/bin/env python3
"""Reproduce Section 3.1, harmonic oscillator, from the B-ODIL paper.

The script implements the linear harmonic-oscillator example with the
midpoint-rule residual used in Eq. (15).  For fixed omega the posterior over
the discretized state is Gaussian, so the MAP and Laplace covariance are
obtained by solving one weighted least-squares problem.

Outputs:
  outputs_harmonic_oscillator/fig1_known_omega.png
  outputs_harmonic_oscillator/fig1_hmc_known_omega.png, if --hmc-samples > 0
  outputs_harmonic_oscillator/fig2_theta_marginal.png
  outputs_harmonic_oscillator/fig3_grid_convergence.png
  outputs_harmonic_oscillator/fig3_beta_sweep.png
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str((Path.cwd() / ".matplotlib_cache").resolve()))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


Z_50 = 0.6744897501960817
Z_90 = 1.6448536269514722


@dataclass
class FitResult:
    t: np.ndarray
    mean: np.ndarray
    cov: np.ndarray | None
    precision: np.ndarray
    rhs: np.ndarray
    nll_map: float
    logdet_precision: float

    @property
    def n_points(self) -> int:
        return self.t.size

    @property
    def x_mean(self) -> np.ndarray:
        return self.mean[: self.n_points]

    @property
    def v_mean(self) -> np.ndarray:
        return self.mean[self.n_points :]

    @property
    def x_var(self) -> np.ndarray:
        if self.cov is None:
            raise ValueError("Covariance was not computed.")
        return np.diag(self.cov)[: self.n_points]

    @property
    def v_var(self) -> np.ndarray:
        if self.cov is None:
            raise ValueError("Covariance was not computed.")
        return np.diag(self.cov)[self.n_points :]


@dataclass
class HMCResult:
    samples: np.ndarray
    acceptance_rate: float


def exact_solution(
    t: np.ndarray,
    x0: float = 0.5,
    v0: float = 0.2,
    omega: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Analytical solution for dx/dt=v, dv/dt=-omega^2 x."""
    x = x0 * np.cos(omega * t) + (v0 / omega) * np.sin(omega * t)
    v = -x0 * omega * np.sin(omega * t) + v0 * np.cos(omega * t)
    return x, v


def make_observations(
    *,
    T: float,
    nd: int,
    sigma: float,
    seed: int,
    random_times: bool = False,
    x0: float = 0.5,
    v0: float = 0.2,
    omega: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate noisy position observations on t in (0, T/2)."""
    rng = np.random.default_rng(seed)
    if random_times:
        data_t = np.sort(rng.uniform(0.0, T / 2.0, size=nd))
    else:
        data_t = np.linspace(0.0, T / 2.0, nd + 2)[1:-1]
    clean_x, _ = exact_solution(data_t, x0=x0, v0=v0, omega=omega)
    data_x = clean_x + rng.normal(0.0, sigma, size=nd)
    return data_t, data_x, clean_x


def interp_position_row(t_obs: float, grid_t: np.ndarray) -> np.ndarray:
    """Linear interpolation row h(t_obs) for the position part of the state."""
    n_points = grid_t.size
    row = np.zeros(2 * n_points)
    if t_obs <= grid_t[0]:
        row[0] = 1.0
        return row
    if t_obs >= grid_t[-1]:
        row[n_points - 1] = 1.0
        return row

    i = int(np.searchsorted(grid_t, t_obs, side="right") - 1)
    i = min(max(i, 0), n_points - 2)
    frac = (t_obs - grid_t[i]) / (grid_t[i + 1] - grid_t[i])
    row[i] = 1.0 - frac
    row[i + 1] = frac
    return row


def build_weighted_system(
    *,
    n_intervals: int,
    T: float,
    theta: float,
    beta: float,
    data_t: np.ndarray,
    data_x: np.ndarray,
    sigma: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build A, b so that -log posterior = 0.5 * ||A z - b||^2 + const."""
    n_points = n_intervals + 1
    dim = 2 * n_points
    dt = T / n_intervals
    grid_t = np.linspace(0.0, T, n_points)

    rows: list[np.ndarray] = []
    rhs: list[float] = []

    # beta * (1 / N) * sum_i (r_x,i^2 + r_v,i^2)
    # equals 0.5 * sum_i ||sqrt(2 beta / N) * r_i||^2.
    pde_weight = np.sqrt(2.0 * beta / n_intervals)
    for i in range(n_intervals):
        row_x = np.zeros(dim)
        row_x[i] = -1.0 / dt
        row_x[i + 1] = 1.0 / dt
        row_x[n_points + i] = -0.5
        row_x[n_points + i + 1] = -0.5
        rows.append(pde_weight * row_x)
        rhs.append(0.0)

        row_v = np.zeros(dim)
        row_v[i] = 0.5 * theta
        row_v[i + 1] = 0.5 * theta
        row_v[n_points + i] = -1.0 / dt
        row_v[n_points + i + 1] = 1.0 / dt
        rows.append(pde_weight * row_v)
        rhs.append(0.0)

    obs_weight = 1.0 / sigma
    for tj, xj in zip(data_t, data_x):
        rows.append(obs_weight * interp_position_row(float(tj), grid_t))
        rhs.append(obs_weight * float(xj))

    return np.vstack(rows), np.asarray(rhs), grid_t


def solve_gaussian_posterior(
    *,
    n_intervals: int,
    T: float,
    theta: float,
    beta: float,
    data_t: np.ndarray,
    data_x: np.ndarray,
    sigma: float,
    compute_cov: bool = True,
) -> FitResult:
    """Compute MAP and, optionally, full Laplace covariance."""
    A, b, grid_t = build_weighted_system(
        n_intervals=n_intervals,
        T=T,
        theta=theta,
        beta=beta,
        data_t=data_t,
        data_x=data_x,
        sigma=sigma,
    )
    precision = A.T @ A
    rhs = A.T @ b
    precision = 0.5 * (precision + precision.T)

    try:
        L = np.linalg.cholesky(precision)
        y = np.linalg.solve(L, rhs)
        mean = np.linalg.solve(L.T, y)
        logdet = 2.0 * np.sum(np.log(np.diag(L)))
        if compute_cov:
            Linv = np.linalg.solve(L, np.eye(precision.shape[0]))
            cov = Linv.T @ Linv
        else:
            cov = None
    except np.linalg.LinAlgError:
        mean = np.linalg.solve(precision, rhs)
        sign, logdet = np.linalg.slogdet(precision)
        if sign <= 0:
            raise RuntimeError("Precision matrix is not positive definite.")
        cov = np.linalg.inv(precision) if compute_cov else None

    residual = A @ mean - b
    nll_map = 0.5 * float(residual @ residual)

    return FitResult(
        t=grid_t,
        mean=mean,
        cov=cov,
        precision=precision,
        rhs=rhs,
        nll_map=nll_map,
        logdet_precision=float(logdet),
    )


def covariance_to_correlation(cov: np.ndarray) -> np.ndarray:
    sd = np.sqrt(np.maximum(np.diag(cov), 0.0))
    denom = np.outer(sd, sd)
    corr = np.divide(cov, denom, out=np.zeros_like(cov), where=denom > 0)
    return np.clip(corr, -1.0, 1.0)


def run_hmc_gaussian(
    *,
    precision: np.ndarray,
    rhs: np.ndarray,
    initial: np.ndarray,
    n_samples: int,
    burnin: int,
    leapfrog_steps: int,
    step_size: float,
    seed: int,
) -> HMCResult:
    """HMC for the fixed-omega Gaussian posterior, using identity mass matrix."""
    rng = np.random.default_rng(seed)
    q = initial.copy()
    samples = []
    accepted = 0
    total = burnin + n_samples

    def potential(x: np.ndarray) -> float:
        return 0.5 * float(x @ (precision @ x)) - float(rhs @ x)

    def grad_potential(x: np.ndarray) -> np.ndarray:
        return precision @ x - rhs

    current_u = potential(q)
    for it in range(total):
        p0 = rng.normal(size=q.size)
        q_prop = q.copy()
        p_prop = p0.copy()

        p_prop -= 0.5 * step_size * grad_potential(q_prop)
        for lf in range(leapfrog_steps):
            q_prop += step_size * p_prop
            if lf != leapfrog_steps - 1:
                p_prop -= step_size * grad_potential(q_prop)
        p_prop -= 0.5 * step_size * grad_potential(q_prop)
        p_prop = -p_prop

        proposed_u = potential(q_prop)
        current_h = current_u + 0.5 * float(p0 @ p0)
        proposed_h = proposed_u + 0.5 * float(p_prop @ p_prop)
        if np.log(rng.random()) < current_h - proposed_h:
            q = q_prop
            current_u = proposed_u
            accepted += 1

        if it >= burnin:
            samples.append(q.copy())

    return HMCResult(samples=np.asarray(samples), acceptance_rate=accepted / total)


def save_known_omega_figure(
    fit: FitResult,
    *,
    data_t: np.ndarray,
    data_x: np.ndarray,
    T: float,
    out_path: Path,
) -> None:
    if fit.cov is None:
        raise ValueError("Known-omega figure needs covariance.")

    truth_x, truth_v = exact_solution(fit.t)
    x_sd = np.sqrt(np.maximum(fit.x_var, 0.0))
    v_sd = np.sqrt(np.maximum(fit.v_var, 0.0))

    fig = plt.figure(figsize=(11.5, 7.0), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.45, 1.0])
    ax_x = fig.add_subplot(gs[0, 0])
    ax_v = fig.add_subplot(gs[1, 0], sharex=ax_x)
    ax_c = fig.add_subplot(gs[:, 1])

    ax_x.fill_between(
        fit.t,
        fit.x_mean - Z_90 * x_sd,
        fit.x_mean + Z_90 * x_sd,
        color="#7aa6c2",
        alpha=0.32,
        label="5-95% Laplace interval",
    )
    ax_x.plot(fit.t, fit.x_mean, color="#17496b", lw=2.0, label="posterior mean")
    ax_x.plot(fit.t, truth_x, "k--", lw=1.4, label="exact trajectory")
    ax_x.scatter(data_t, data_x, marker="x", s=42, color="#b23a48", label="data")
    ax_x.axvspan(T / 2.0, T, color="0.92", zorder=-2)
    ax_x.set_ylabel("position x")
    ax_x.set_title("Known omega: position")
    ax_x.legend(loc="upper right", fontsize=8)

    ax_v.fill_between(
        fit.t,
        fit.v_mean - Z_90 * v_sd,
        fit.v_mean + Z_90 * v_sd,
        color="#83b692",
        alpha=0.32,
    )
    ax_v.plot(fit.t, fit.v_mean, color="#276749", lw=2.0)
    ax_v.plot(fit.t, truth_v, "k--", lw=1.4)
    ax_v.axvspan(T / 2.0, T, color="0.92", zorder=-2)
    ax_v.set_xlabel("time t")
    ax_v.set_ylabel("velocity v")
    ax_v.set_title("Known omega: velocity")

    corr = covariance_to_correlation(fit.cov)
    im = ax_c.imshow(corr, cmap="coolwarm", vmin=-1.0, vmax=1.0, origin="lower")
    ax_c.axhline(fit.n_points - 0.5, color="k", lw=0.6)
    ax_c.axvline(fit.n_points - 0.5, color="k", lw=0.6)
    ax_c.set_title("Laplace posterior correlation")
    ax_c.set_xlabel("[x grid, v grid]")
    ax_c.set_ylabel("[x grid, v grid]")
    fig.colorbar(im, ax=ax_c, fraction=0.046, pad=0.04)

    fig.suptitle("B-ODIL harmonic oscillator, Section 3.1")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def save_hmc_known_omega_figure(
    *,
    hmc: HMCResult,
    data_t: np.ndarray,
    data_x: np.ndarray,
    grid_t: np.ndarray,
    T: float,
    out_path: Path,
) -> None:
    n_points = grid_t.size
    x_samples = hmc.samples[:, :n_points]
    v_samples = hmc.samples[:, n_points:]
    x_mean = x_samples.mean(axis=0)
    v_mean = v_samples.mean(axis=0)
    x_q05, x_q95 = np.quantile(x_samples, [0.05, 0.95], axis=0)
    v_q05, v_q95 = np.quantile(v_samples, [0.05, 0.95], axis=0)
    truth_x, truth_v = exact_solution(grid_t)
    corr = covariance_to_correlation(np.cov(hmc.samples, rowvar=False))

    fig = plt.figure(figsize=(11.5, 7.0), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.45, 1.0])
    ax_x = fig.add_subplot(gs[0, 0])
    ax_v = fig.add_subplot(gs[1, 0], sharex=ax_x)
    ax_c = fig.add_subplot(gs[:, 1])

    ax_x.fill_between(grid_t, x_q05, x_q95, color="#c49a6c", alpha=0.32, label="5-95% HMC interval")
    ax_x.plot(grid_t, x_mean, color="#7f4f24", lw=2.0, label="sample mean")
    ax_x.plot(grid_t, truth_x, "k--", lw=1.4, label="exact trajectory")
    ax_x.scatter(data_t, data_x, marker="x", s=42, color="#b23a48", label="data")
    ax_x.axvspan(T / 2.0, T, color="0.92", zorder=-2)
    ax_x.set_ylabel("position x")
    ax_x.set_title("Known omega: HMC position")
    ax_x.legend(loc="upper right", fontsize=8)

    ax_v.fill_between(grid_t, v_q05, v_q95, color="#c49a6c", alpha=0.32)
    ax_v.plot(grid_t, v_mean, color="#7f4f24", lw=2.0)
    ax_v.plot(grid_t, truth_v, "k--", lw=1.4)
    ax_v.axvspan(T / 2.0, T, color="0.92", zorder=-2)
    ax_v.set_xlabel("time t")
    ax_v.set_ylabel("velocity v")
    ax_v.set_title(f"Known omega: HMC velocity, accept={hmc.acceptance_rate:.2f}")

    im = ax_c.imshow(corr, cmap="coolwarm", vmin=-1.0, vmax=1.0, origin="lower")
    ax_c.axhline(n_points - 0.5, color="k", lw=0.6)
    ax_c.axvline(n_points - 0.5, color="k", lw=0.6)
    ax_c.set_title("HMC empirical correlation")
    ax_c.set_xlabel("[x grid, v grid]")
    ax_c.set_ylabel("[x grid, v grid]")
    fig.colorbar(im, ax=ax_c, fraction=0.046, pad=0.04)

    fig.suptitle("B-ODIL harmonic oscillator, HMC check")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def normalize_density(x: np.ndarray, logp: np.ndarray) -> np.ndarray:
    shifted = np.exp(logp - np.max(logp))
    if hasattr(np, "trapezoid"):
        area = np.trapezoid(shifted, x)
    else:
        area = np.trapz(shifted, x)
    return shifted / area


def save_theta_marginal_figure(
    *,
    n_intervals: int,
    T: float,
    beta: float,
    data_t: np.ndarray,
    data_x: np.ndarray,
    sigma: float,
    out_path: Path,
) -> tuple[float, float]:
    """Plot marginal density of theta=omega^2 using exact Gaussian integration."""
    omega_grid = np.linspace(0.7, 1.3, 50)
    theta_grid = omega_grid**2
    log_exact = []
    log_mode = []

    for theta in theta_grid:
        fit = solve_gaussian_posterior(
            n_intervals=n_intervals,
            T=T,
            theta=float(theta),
            beta=beta,
            data_t=data_t,
            data_x=data_x,
            sigma=sigma,
            compute_cov=False,
        )
        log_exact.append(-fit.nll_map - 0.5 * fit.logdet_precision)
        log_mode.append(-fit.nll_map)

    log_exact = np.asarray(log_exact)
    log_mode = np.asarray(log_mode)
    dens_exact = normalize_density(theta_grid, log_exact)
    dens_mode = normalize_density(theta_grid, log_mode)

    imax = int(np.argmax(log_exact))
    lo = max(0, imax - 4)
    hi = min(theta_grid.size, imax + 5)
    coeff = np.polyfit(theta_grid[lo:hi], log_exact[lo:hi], 2)
    a, b, _ = coeff
    if a < 0:
        theta_laplace_mean = -b / (2.0 * a)
        theta_laplace_var = -1.0 / (2.0 * a)
        dens_laplace = (
            np.exp(-0.5 * (theta_grid - theta_laplace_mean) ** 2 / theta_laplace_var)
            / np.sqrt(2.0 * np.pi * theta_laplace_var)
        )
    else:
        theta_laplace_mean = float(theta_grid[imax])
        theta_laplace_var = float("nan")
        dens_laplace = dens_exact

    fig, ax = plt.subplots(figsize=(7.5, 4.8), constrained_layout=True)
    ax.plot(theta_grid, dens_exact, "o", ms=4, color="#1b4965", label="integrated Gaussian state")
    ax.plot(theta_grid, dens_laplace, color="#2a9d8f", lw=2.0, label="local Laplace fit")
    ax.plot(theta_grid, dens_mode, "--", color="#e76f51", lw=2.0, label="mode approximation")
    ax.axvline(1.0, color="k", lw=1.0, ls=":", label="true theta=omega^2")
    ax.set_xlabel("theta = omega^2")
    ax.set_ylabel("posterior density")
    ax.set_title("Unknown omega: marginal posterior")
    ax.legend(fontsize=8)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)

    return float(theta_grid[np.argmax(dens_exact)]), float(theta_laplace_mean)


def save_grid_convergence_figure(
    *,
    n_values: list[int],
    T: float,
    beta: float,
    data_t: np.ndarray,
    data_x: np.ndarray,
    sigma: float,
    out_path: Path,
) -> None:
    means = []
    vars_ = []
    for n_intervals in n_values:
        fit = solve_gaussian_posterior(
            n_intervals=n_intervals,
            T=T,
            theta=1.0,
            beta=beta,
            data_t=data_t,
            data_x=data_x,
            sigma=sigma,
            compute_cov=True,
        )
        means.append(fit.x_mean[-1])
        vars_.append(fit.x_var[-1])

    means = np.asarray(means)
    sd = np.sqrt(np.asarray(vars_))
    truth_x_T, _ = exact_solution(np.asarray([T]))

    fig, ax = plt.subplots(figsize=(7.5, 4.8), constrained_layout=True)
    ax.fill_between(n_values, means - Z_90 * sd, means + Z_90 * sd, color="#7aa6c2", alpha=0.28, label="90% interval")
    ax.fill_between(n_values, means - Z_50 * sd, means + Z_50 * sd, color="#17496b", alpha=0.22, label="50% interval")
    ax.plot(n_values, means, "o-", color="#17496b", label="posterior mean")
    ax.axhline(float(truth_x_T[0]), color="k", ls="--", lw=1.1, label="exact x(T)")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("number of time intervals N")
    ax.set_ylabel("posterior prediction of x(T)")
    ax.set_title("Grid convergence at t = T")
    ax.legend(fontsize=8)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def save_beta_sweep_figure(
    *,
    n_intervals: int,
    T: float,
    sigma: float,
    seed: int,
    out_path: Path,
) -> None:
    beta_values = np.logspace(-2, 7, 28)
    nd_values = [10, 100, 1000]

    fig, ax = plt.subplots(figsize=(7.5, 4.8), constrained_layout=True)
    colors = ["#8f2d56", "#218380", "#335c67"]
    all_curves = []
    for color, nd in zip(colors, nd_values):
        data_t, data_x, _ = make_observations(T=T, nd=nd, sigma=sigma, seed=seed + nd)
        variances = []
        for beta in beta_values:
            fit = solve_gaussian_posterior(
                n_intervals=n_intervals,
                T=T,
                theta=1.0,
                beta=float(beta),
                data_t=data_t,
                data_x=data_x,
                sigma=sigma,
                compute_cov=True,
            )
            variances.append(fit.x_var[-1])
        variances = np.asarray(variances)
        all_curves.append(variances)
        ax.loglog(beta_values, variances, "o-", ms=3.5, color=color, label=f"N_D={nd}")

    ref_start = all_curves[0][4]
    ref_beta = beta_values[4]
    ax.loglog(
        beta_values,
        ref_start * ref_beta / beta_values,
        "k--",
        lw=1.1,
        label="reference slope 1/beta",
    )
    ax.set_xlabel("beta")
    ax.set_ylabel("variance of x(T)")
    ax.set_title("Effect of beta on posterior variance")
    ax.legend(fontsize=8)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--T", type=float, default=20.0)
    parser.add_argument("--n", type=int, default=64, help="Number of time intervals for the main reproduction.")
    parser.add_argument("--nd", type=int, default=20, help="Number of position observations.")
    parser.add_argument("--sigma", type=float, default=0.1, help="Known observation standard deviation.")
    parser.add_argument("--beta", type=float, default=1.0e4, help="PDE-prior weight.")
    parser.add_argument("--seed", type=int, default=2, help="Random seed for synthetic data.")
    parser.add_argument("--random-data-times", action="store_true", help="Use random instead of evenly spaced observation times.")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs_harmonic_oscillator"))
    parser.add_argument("--skip-scans", action="store_true", help="Skip grid convergence and beta sweep figures.")
    parser.add_argument("--hmc-samples", type=int, default=0, help="Optional fixed-omega HMC sample count.")
    parser.add_argument("--hmc-burnin", type=int, default=1000)
    parser.add_argument("--hmc-step-size", type=float, default=0.008)
    parser.add_argument("--hmc-leapfrog-steps", type=int, default=10)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    data_t, data_x, clean_x = make_observations(
        T=args.T,
        nd=args.nd,
        sigma=args.sigma,
        seed=args.seed,
        random_times=args.random_data_times,
    )

    fit = solve_gaussian_posterior(
        n_intervals=args.n,
        T=args.T,
        theta=1.0,
        beta=args.beta,
        data_t=data_t,
        data_x=data_x,
        sigma=args.sigma,
        compute_cov=True,
    )

    fig1 = args.out_dir / "fig1_known_omega.png"
    save_known_omega_figure(fit, data_t=data_t, data_x=data_x, T=args.T, out_path=fig1)

    saved = [fig1]
    hmc_acceptance = None
    if args.hmc_samples > 0:
        hmc = run_hmc_gaussian(
            precision=fit.precision,
            rhs=fit.rhs,
            initial=fit.mean,
            n_samples=args.hmc_samples,
            burnin=args.hmc_burnin,
            leapfrog_steps=args.hmc_leapfrog_steps,
            step_size=args.hmc_step_size,
            seed=args.seed + 10_000,
        )
        hmc_acceptance = hmc.acceptance_rate
        fig1_hmc = args.out_dir / "fig1_hmc_known_omega.png"
        save_hmc_known_omega_figure(
            hmc=hmc,
            data_t=data_t,
            data_x=data_x,
            grid_t=fit.t,
            T=args.T,
            out_path=fig1_hmc,
        )
        saved.append(fig1_hmc)

    fig2 = args.out_dir / "fig2_theta_marginal.png"
    theta_map, theta_laplace_mean = save_theta_marginal_figure(
        n_intervals=args.n,
        T=args.T,
        beta=args.beta,
        data_t=data_t,
        data_x=data_x,
        sigma=args.sigma,
        out_path=fig2,
    )

    saved.append(fig2)
    if not args.skip_scans:
        fig3a = args.out_dir / "fig3_grid_convergence.png"
        save_grid_convergence_figure(
            n_values=[16, 32, 64, 128, 256],
            T=args.T,
            beta=args.beta,
            data_t=data_t,
            data_x=data_x,
            sigma=args.sigma,
            out_path=fig3a,
        )
        saved.append(fig3a)

        fig3b = args.out_dir / "fig3_beta_sweep.png"
        save_beta_sweep_figure(
            n_intervals=256,
            T=args.T,
            sigma=args.sigma,
            seed=args.seed,
            out_path=fig3b,
        )
        saved.append(fig3b)

    true_x_T, _ = exact_solution(np.asarray([args.T]))
    x_T_mean = fit.x_mean[-1]
    x_T_sd = float(np.sqrt(fit.x_var[-1]))

    print("B-ODIL harmonic oscillator reproduction")
    print(f"  main grid intervals N: {args.n}")
    print(f"  observations N_D: {args.nd}, sigma: {args.sigma}, beta: {args.beta:g}")
    print(f"  clean data x range: [{clean_x.min():.4f}, {clean_x.max():.4f}]")
    print(f"  x(T) true: {float(true_x_T[0]): .6f}")
    print(f"  x(T) posterior mean: {x_T_mean: .6f}")
    print(f"  x(T) 90% interval: [{x_T_mean - Z_90 * x_T_sd: .6f}, {x_T_mean + Z_90 * x_T_sd: .6f}]")
    print(f"  theta=omega^2 posterior mode on grid: {theta_map:.4f}")
    print(f"  theta local Laplace mean: {theta_laplace_mean:.4f}")
    if hmc_acceptance is not None:
        print(f"  fixed-omega HMC acceptance rate: {hmc_acceptance:.3f}")
    print("Saved figures:")
    for path in saved:
        print(f"  {path}")


if __name__ == "__main__":
    main()
