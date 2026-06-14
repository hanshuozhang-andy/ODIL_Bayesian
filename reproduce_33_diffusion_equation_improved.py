#!/usr/bin/env python3
"""Reproduce Section 3.3, Diffusion equation, from the B-ODIL paper.

This version keeps the original purpose of the script, but adds several
practical improvements:

1. two observation modes:
   - grid: observations are taken at grid nodes, matching Eq. (20) directly;
   - continuous: observations are sampled at continuous (x,t) locations and
     linked to the grid with bilinear interpolation in space-time.
2. exact Gaussian MAP + Laplace covariance for the quadratic posterior;
3. optional PyTorch L-BFGS MAP, matching the optimizer style described in the
   paper;
4. pointwise 5%-95% credible intervals from the covariance diagonal;
5. extra diagnostics and figures:
   - a paper-style four-panel Fig. 5 reproduction;
   - time-slice plots with 90% credible bands;
   - coverage/RMSE/uncertainty summary.

Recommended run:

    python reproduce_33_diffusion_equation_improved.py

Useful variants:

    # More faithful to "uniformly sampled locations in space-time"
    python reproduce_33_diffusion_equation_improved.py --obs-mode continuous

    # Use the same kind of optimizer as the paper, but still compute covariance exactly
    python reproduce_33_diffusion_equation_improved.py --map-method lbfgs

Main outputs:
    outputs_diffusion_equation/fig5_diffusion_laplace.png
    outputs_diffusion_equation/time_slices_with_ci.png
    outputs_diffusion_equation/diffusion_results.npz
    outputs_diffusion_equation/run_summary.txt
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

os.environ.setdefault("MPLCONFIGDIR", str((Path.cwd() / ".matplotlib_cache").resolve()))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    import scipy.linalg as sla
except Exception:  # pragma: no cover - fallback for minimal environments.
    sla = None


Z_90 = 1.6448536269514722  # standard normal quantile for 5%-95% interval


@dataclass(frozen=True)
class Grid:
    x: np.ndarray
    t: np.ndarray
    dx: float
    dt: float
    L: float
    T: float


@dataclass(frozen=True)
class Dataset:
    x_obs: np.ndarray
    t_obs: np.ndarray
    values: np.ndarray
    clean_values: np.ndarray
    obs_mode: str
    time_idx: np.ndarray | None = None
    space_idx: np.ndarray | None = None


@dataclass
class FitResult:
    mean: np.ndarray
    sd: np.ndarray
    precision: np.ndarray
    rhs: np.ndarray
    nll: float
    history: list[tuple[int, float]]


def make_grid(nx: int, nt: int, L: float, T: float, dt_mode: str) -> Grid:
    """Create the space-time grid.

    The paper reports nx*nt = 16*64 = 1024 unknowns and states dt=T/nt.  This
    corresponds to time nodes t_n=n*T/nt, n=0,...,nt-1.  For users who prefer
    including the endpoint T exactly, --dt-mode endpoint is also provided.
    """
    if nx < 3:
        raise ValueError("nx must be at least 3 for a periodic second derivative.")
    if nt < 2:
        raise ValueError("nt must be at least 2.")

    dx = L / nx
    x = np.arange(nx, dtype=float) * dx

    if dt_mode == "paper":
        dt = T / nt
        t = np.arange(nt, dtype=float) * dt
    elif dt_mode == "endpoint":
        dt = T / (nt - 1)
        t = np.linspace(0.0, T, nt)
    else:
        raise ValueError(f"unknown dt_mode={dt_mode!r}")

    return Grid(x=x, t=t, dx=dx, dt=dt, L=L, T=T)


def exact_solution_at(x: np.ndarray, t: np.ndarray, D: float, L: float) -> np.ndarray:
    """Exact solution for u(x,0)=cos(2*pi*x/L), periodic boundaries."""
    k = 2.0 * np.pi / L
    return np.exp(-D * k * k * t) * np.cos(k * x)


def exact_diffusion_solution(grid: Grid, D: float) -> np.ndarray:
    return exact_solution_at(grid.x[None, :], grid.t[:, None], D=D, L=grid.L)


def make_dataset(
    *,
    truth: np.ndarray,
    grid: Grid,
    nd: int,
    sigma: float,
    seed: int,
    include_initial_data: bool,
    obs_mode: str,
    D: float,
) -> Dataset:
    """Generate synthetic noisy observations.

    In grid mode, the observation operator is exactly one grid value.
    In continuous mode, observations are sampled in continuous space-time and
    later mapped to the grid by bilinear interpolation.
    """
    rng = np.random.default_rng(seed)
    nt, nx = truth.shape

    if obs_mode == "grid":
        candidates = np.arange(nt * nx) if include_initial_data else np.arange(nx, nt * nx)
        if nd > candidates.size:
            raise ValueError(f"ND={nd} exceeds available sample locations={candidates.size}.")
        flat = rng.choice(candidates, size=nd, replace=False)
        time_idx = flat // nx
        space_idx = flat % nx
        x_obs = grid.x[space_idx]
        t_obs = grid.t[time_idx]
        clean_values = truth[time_idx, space_idx]
        values = clean_values + rng.normal(0.0, sigma, size=nd)
        return Dataset(
            x_obs=x_obs,
            t_obs=t_obs,
            values=values,
            clean_values=clean_values,
            obs_mode=obs_mode,
            time_idx=time_idx,
            space_idx=space_idx,
        )

    if obs_mode == "continuous":
        t_min = 0.0 if include_initial_data else grid.dt
        t_max = float(grid.t[-1])
        if t_min >= t_max:
            raise ValueError("time range for continuous observations is empty.")
        x_obs = rng.uniform(0.0, grid.L, size=nd)
        t_obs = rng.uniform(t_min, t_max, size=nd)
        clean_values = exact_solution_at(x_obs, t_obs, D=D, L=grid.L)
        values = clean_values + rng.normal(0.0, sigma, size=nd)
        return Dataset(
            x_obs=x_obs,
            t_obs=t_obs,
            values=values,
            clean_values=clean_values,
            obs_mode=obs_mode,
        )

    raise ValueError(f"unknown obs_mode={obs_mode!r}")


def state_index(n: int, i: int, nx: int) -> int:
    return n * nx + (i % nx)


def build_diffusion_residual_matrix(*, nx: int, nt: int, dx: float, dt: float, D: float) -> np.ndarray:
    """Build R for Eq. (19), with periodic spatial indexing.

    Each row computes

        (u_i^{n+1}-u_i^n)/dt
        - D * (u_{i-1}^{n+1/2}-2u_i^{n+1/2}+u_{i+1}^{n+1/2})/dx^2.

    The residual is linear in the whole unknown vector u, so the posterior in
    this example is Gaussian.
    """
    n_res = (nt - 1) * nx
    n_state = nt * nx
    R = np.zeros((n_res, n_state), dtype=float)
    lap = D / (dx * dx)

    row = 0
    for n in range(nt - 1):
        for i in range(nx):
            # Time derivative.
            R[row, state_index(n + 1, i, nx)] += 1.0 / dt
            R[row, state_index(n, i, nx)] += -1.0 / dt

            # -D * second derivative at the temporal midpoint.
            for level in (n, n + 1):
                R[row, state_index(level, i - 1, nx)] += -0.5 * lap
                R[row, state_index(level, i, nx)] += lap
                R[row, state_index(level, i + 1, nx)] += -0.5 * lap
            row += 1

    return R


def _add_periodic_linear_space_weights(H_row: np.ndarray, base_index: int, nx: int, x: float, L: float, dx: float, weight: float) -> None:
    sx = (x % L) / dx
    i0 = int(np.floor(sx)) % nx
    ax = sx - np.floor(sx)
    i1 = (i0 + 1) % nx
    H_row[base_index + i0] += weight * (1.0 - ax)
    H_row[base_index + i1] += weight * ax


def build_observation_matrix(dataset: Dataset, grid: Grid, nx: int, nt: int) -> np.ndarray:
    H = np.zeros((dataset.values.size, nx * nt), dtype=float)

    if dataset.obs_mode == "grid":
        if dataset.time_idx is None or dataset.space_idx is None:
            raise ValueError("grid observations require time_idx and space_idx.")
        H[np.arange(dataset.values.size), dataset.time_idx * nx + dataset.space_idx] = 1.0
        return H

    if dataset.obs_mode == "continuous":
        # Linear interpolation in time, periodic linear interpolation in space.
        for row, (x, t) in enumerate(zip(dataset.x_obs, dataset.t_obs)):
            st = np.clip(t / grid.dt, 0.0, nt - 1.0)
            n0 = int(np.floor(st))
            if n0 >= nt - 1:
                n0 = nt - 2
                at = 1.0
            else:
                at = st - n0
            n1 = n0 + 1
            _add_periodic_linear_space_weights(H[row], n0 * nx, nx, x, grid.L, grid.dx, 1.0 - at)
            _add_periodic_linear_space_weights(H[row], n1 * nx, nx, x, grid.L, grid.dx, at)
        return H

    raise ValueError(f"unknown obs_mode={dataset.obs_mode!r}")


def assemble_gaussian_system(
    *,
    grid: Grid,
    dataset: Dataset,
    nx: int,
    nt: int,
    D: float,
    beta: float,
    sigma: float,
    jitter: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return A, b, precision, rhs, R, H for 0.5 ||A u - b||^2.

    Eq. (20) has the negative log-posterior

        sum_k (y_k-H_k u)^2/(2 sigma^2) + beta/N sum_i residual_i(u)^2.

    Written as 0.5 ||A u - b||^2, the PDE rows have weight sqrt(2 beta/N).
    """
    R = build_diffusion_residual_matrix(nx=nx, nt=nt, dx=grid.dx, dt=grid.dt, D=D)
    H = build_observation_matrix(dataset, grid, nx=nx, nt=nt)
    n_res = R.shape[0]

    pde_weight = np.sqrt(2.0 * beta / n_res)
    A = np.vstack([H / sigma, pde_weight * R])
    b = np.concatenate([dataset.values / sigma, np.zeros(n_res)])

    precision = A.T @ A
    if jitter > 0.0:
        precision = precision + jitter * np.eye(precision.shape[0])
    precision = 0.5 * (precision + precision.T)
    rhs = A.T @ b
    return A, b, precision, rhs, R, H


def cholesky_solve_and_cov_diag(precision: np.ndarray, rhs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Solve precision*mean=rhs and return diagonal of precision^{-1}."""
    if sla is not None:
        factor = sla.cho_factor(precision, lower=True, check_finite=False)
        mean = sla.cho_solve(factor, rhs, check_finite=False)
        eye = np.eye(precision.shape[0])
        cov_diag = np.diag(sla.cho_solve(factor, eye, check_finite=False))
    else:
        L = np.linalg.cholesky(precision)
        y = np.linalg.solve(L, rhs)
        mean = np.linalg.solve(L.T, y)
        Linv = np.linalg.solve(L, np.eye(precision.shape[0]))
        cov_diag = np.sum(Linv * Linv, axis=0)
    return mean, np.maximum(cov_diag, 0.0)


def solve_exact_map(*, A: np.ndarray, b: np.ndarray, precision: np.ndarray, rhs: np.ndarray) -> FitResult:
    mean, var = cholesky_solve_and_cov_diag(precision, rhs)
    residual = A @ mean - b
    nll = 0.5 * float(residual @ residual)
    return FitResult(mean=mean, sd=np.sqrt(var), precision=precision, rhs=rhs, nll=nll, history=[])


def initial_guess(grid: Grid, dataset: Dataset, nx: int, nt: int, init: str) -> np.ndarray:
    if init == "zero":
        return np.zeros(nx * nt)

    if init == "data":
        z = np.full((nt, nx), float(np.mean(dataset.values)))
        if dataset.obs_mode == "grid" and dataset.time_idx is not None and dataset.space_idx is not None:
            for n, i, y in zip(dataset.time_idx, dataset.space_idx, dataset.values):
                z[n, i] = y
        return z.reshape(-1)

    if init == "cosine":
        return np.cos(2.0 * np.pi * grid.x / grid.L)[None, :].repeat(nt, axis=0).reshape(-1)

    raise ValueError(f"unknown init={init!r}")


def solve_lbfgs_map(
    *,
    A: np.ndarray,
    b: np.ndarray,
    precision: np.ndarray,
    rhs: np.ndarray,
    grid: Grid,
    dataset: Dataset,
    nx: int,
    nt: int,
    init: str,
    steps: int,
    max_iter: int,
    history_size: int,
    lr: float,
    report_every: int,
) -> FitResult:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("L-BFGS mode needs PyTorch.") from exc

    A_t = torch.as_tensor(A, dtype=torch.float64)
    b_t = torch.as_tensor(b, dtype=torch.float64)
    z0 = initial_guess(grid, dataset, nx=nx, nt=nt, init=init)
    z = torch.tensor(z0, dtype=torch.float64, requires_grad=True)

    opt = torch.optim.LBFGS(
        [z],
        lr=lr,
        max_iter=max_iter,
        history_size=history_size,
        line_search_fn="strong_wolfe",
    )
    history: list[tuple[int, float]] = []

    def closure():
        opt.zero_grad(set_to_none=True)
        residual = A_t.mv(z) - b_t
        loss = 0.5 * residual.dot(residual)
        loss.backward()
        return loss

    for step in range(1, steps + 1):
        loss = opt.step(closure)
        if step == 1 or step % report_every == 0 or step == steps:
            value = float(loss.detach().cpu())
            history.append((step, value))
            print(f"LBFGS step={step:4d}/{steps}  nll={value:.8e}")

    mean = z.detach().cpu().numpy()
    _, var = cholesky_solve_and_cov_diag(precision, rhs)
    residual = A @ mean - b
    nll = 0.5 * float(residual @ residual)
    return FitResult(mean=mean, sd=np.sqrt(var), precision=precision, rhs=rhs, nll=nll, history=history)


def reshape_field(vec: np.ndarray, nt: int, nx: int) -> np.ndarray:
    return np.asarray(vec).reshape(nt, nx)


def credible_bounds(mean: np.ndarray, sd: np.ndarray, z: float = Z_90) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lower = mean - z * sd
    upper = mean + z * sd
    spread = upper - lower
    return lower, upper, spread


def save_figure(
    *,
    out_path: Path,
    grid: Grid,
    dataset: Dataset,
    truth: np.ndarray,
    fit: FitResult,
    nx: int,
    nt: int,
) -> None:
    """Save a four-panel figure analogous to Fig. 5 in the paper."""
    mean = reshape_field(fit.mean, nt, nx)
    sd = reshape_field(fit.sd, nt, nx)
    _, _, spread90 = credible_bounds(mean, sd)

    abs_lim = float(max(1.0, np.max(np.abs(dataset.values)), np.max(np.abs(truth))))
    spread_vmax = float(np.nanpercentile(spread90, 98.0))
    if spread_vmax <= 0.0:
        spread_vmax = float(np.max(spread90) + 1.0e-12)

    fig, axes = plt.subplots(1, 4, figsize=(15.2, 4.35), constrained_layout=True)
    extent = [0.0, grid.L, float(grid.t[0]), float(grid.t[-1])]

    sc = axes[0].scatter(
        dataset.x_obs,
        dataset.t_obs,
        c=dataset.values,
        s=18,
        cmap="coolwarm",
        vmin=-abs_lim,
        vmax=abs_lim,
        linewidths=0.0,
    )
    axes[0].set_title("Noisy data")
    axes[0].set_xlim(0.0, grid.L)
    axes[0].set_ylim(float(grid.t[0]), float(grid.t[-1]))
    fig.colorbar(sc, ax=axes[0], fraction=0.046, pad=0.04)

    panels = [
        (truth, "Exact solution", "coolwarm", -abs_lim, abs_lim),
        (mean, "MAP solution", "coolwarm", -abs_lim, abs_lim),
        (spread90, "5%-95% width", "magma", 0.0, spread_vmax),
    ]
    for ax, (arr, title, cmap, vmin, vmax) in zip(axes[1:], panels):
        im = ax.imshow(arr, origin="lower", aspect="auto", extent=extent, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    for ax in axes:
        ax.set_xlabel("x")
        ax.set_ylabel("t")

    fig.suptitle("B-ODIL Section 3.3: diffusion equation with Laplace uncertainty")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _select_time_indices(nt: int, requested: Iterable[int] | None = None) -> list[int]:
    if requested:
        idx = sorted({max(0, min(nt - 1, int(i))) for i in requested})
        return idx
    return sorted({0, max(0, nt // 4), max(0, nt // 2), nt - 1})


def save_slice_figure(
    *,
    out_path: Path,
    grid: Grid,
    truth: np.ndarray,
    fit: FitResult,
    nx: int,
    nt: int,
    time_indices: Iterable[int] | None = None,
) -> None:
    """Save line plots showing MAP and pointwise 90% credible intervals."""
    mean = reshape_field(fit.mean, nt, nx)
    sd = reshape_field(fit.sd, nt, nx)
    lower, upper, _ = credible_bounds(mean, sd)
    idx = _select_time_indices(nt, time_indices)

    fig, axes = plt.subplots(len(idx), 1, figsize=(7.2, 2.3 * len(idx)), sharex=True, constrained_layout=True)
    if len(idx) == 1:
        axes = [axes]

    for ax, n in zip(axes, idx):
        ax.fill_between(grid.x, lower[n], upper[n], alpha=0.25, label="5%-95% interval")
        ax.plot(grid.x, mean[n], label="MAP")
        ax.plot(grid.x, truth[n], linestyle="--", label="exact")
        ax.set_ylabel(f"t={grid.t[n]:.3g}")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best", fontsize=8)

    axes[-1].set_xlabel("x")
    fig.suptitle("Pointwise credible intervals from the covariance diagonal")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def compute_diagnostics(*, truth: np.ndarray, fit: FitResult, nx: int, nt: int) -> dict[str, float]:
    mean = reshape_field(fit.mean, nt, nx)
    sd = reshape_field(fit.sd, nt, nx)
    lower, upper, spread = credible_bounds(mean, sd)

    inside = (truth >= lower) & (truth <= upper)
    diagnostics = {
        "rmse_full": float(np.sqrt(np.mean((mean - truth) ** 2))),
        "rmse_t0": float(np.sqrt(np.mean((mean[0] - truth[0]) ** 2))),
        "rmse_final": float(np.sqrt(np.mean((mean[-1] - truth[-1]) ** 2))),
        "mean_90_width_full": float(np.mean(spread)),
        "mean_90_width_t0": float(np.mean(spread[0])),
        "mean_90_width_final": float(np.mean(spread[-1])),
        "coverage_90_full": float(np.mean(inside)),
        "coverage_90_t0": float(np.mean(inside[0])),
        "coverage_90_final": float(np.mean(inside[-1])),
        "sd_max": float(np.max(sd)),
        "sd_min": float(np.min(sd)),
    }
    return diagnostics


def write_summary(
    *,
    path: Path,
    args: argparse.Namespace,
    grid: Grid,
    dataset: Dataset,
    fit: FitResult,
    nx: int,
    nt: int,
    n_res: int,
    diagnostics: dict[str, float],
) -> str:
    lines = [
        "B-ODIL Section 3.3 diffusion equation reproduction",
        f"  nx={nx}, nt={nt}, dimension={nx * nt}, residuals={n_res}",
        f"  L={args.L}, T={args.T}, D={args.D}, dt_mode={args.dt_mode}, dx={grid.dx:.8g}, dt={grid.dt:.8g}",
        f"  ND={args.ND}, sigma={args.sigma}, beta={args.beta}",
        f"  obs_mode={args.obs_mode}, include_initial_data={args.include_initial_data}, seed={args.seed}",
        f"  map_method={args.map_method}, nll={fit.nll:.8e}",
        "",
        "Pointwise 5%-95% interval is computed as MAP ± 1.64485*sqrt(diag(covariance)).",
        "For this linear-Gaussian diffusion example, the Laplace covariance is the exact posterior covariance.",
        "",
        "Diagnostics:",
    ]
    for key, value in diagnostics.items():
        lines.append(f"  {key}={value:.8e}")
    if fit.history:
        lines.extend(["", "Optimizer history:"])
        lines.extend([f"  step={step:4d}, nll={value:.8e}" for step, value in fit.history])

    text = "\n".join(lines) + "\n"
    path.write_text(text, encoding="utf-8")
    return text


def save_npz(
    *,
    path: Path,
    grid: Grid,
    dataset: Dataset,
    truth: np.ndarray,
    fit: FitResult,
    args: argparse.Namespace,
    diagnostics: dict[str, float],
) -> None:
    mean = reshape_field(fit.mean, args.nt, args.nx)
    sd = reshape_field(fit.sd, args.nt, args.nx)
    lower, upper, spread = credible_bounds(mean, sd)

    metadata = {
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "diagnostics": diagnostics,
        "note": "lower90 and upper90 are pointwise 5%-95% Gaussian posterior quantiles.",
    }

    np.savez_compressed(
        path,
        x=grid.x,
        t=grid.t,
        truth=truth,
        map=mean,
        sd=sd,
        lower90=lower,
        upper90=upper,
        spread90=spread,
        data_x=dataset.x_obs,
        data_t=dataset.t_obs,
        data_values=dataset.values,
        data_clean_values=dataset.clean_values,
        data_time_idx=-np.ones_like(dataset.values, dtype=int) if dataset.time_idx is None else dataset.time_idx,
        data_space_idx=-np.ones_like(dataset.values, dtype=int) if dataset.space_idx is None else dataset.space_idx,
        beta=args.beta,
        sigma=args.sigma,
        D=args.D,
        metadata=json.dumps(metadata, ensure_ascii=False, indent=2),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--L", type=float, default=1.0)
    parser.add_argument("--T", type=float, default=1.0)
    parser.add_argument("--D", type=float, default=0.1)
    parser.add_argument("--nx", type=int, default=16)
    parser.add_argument("--nt", type=int, default=64)
    parser.add_argument("--dt-mode", choices=["paper", "endpoint"], default="paper")
    parser.add_argument("--ND", type=int, default=200)
    parser.add_argument("--sigma", type=float, default=0.1)
    parser.add_argument("--beta", type=float, default=1.0e4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--include-initial-data", action="store_true")
    parser.add_argument("--obs-mode", choices=["grid", "continuous"], default="grid")
    parser.add_argument("--jitter", type=float, default=1.0e-10)

    parser.add_argument("--map-method", choices=["exact", "lbfgs"], default="exact")
    parser.add_argument("--init", choices=["zero", "data", "cosine"], default="zero")
    parser.add_argument("--lbfgs-steps", type=int, default=500)
    parser.add_argument("--lbfgs-max-iter", type=int, default=20)
    parser.add_argument("--lbfgs-history-size", type=int, default=100)
    parser.add_argument("--lbfgs-lr", type=float, default=5.0e-4)
    parser.add_argument("--lbfgs-report-every", type=int, default=50)

    parser.add_argument("--out-dir", type=Path, default=Path("outputs_diffusion_equation"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    grid = make_grid(args.nx, args.nt, args.L, args.T, args.dt_mode)
    truth = exact_diffusion_solution(grid, D=args.D)
    dataset = make_dataset(
        truth=truth,
        grid=grid,
        nd=args.ND,
        sigma=args.sigma,
        seed=args.seed,
        include_initial_data=args.include_initial_data,
        obs_mode=args.obs_mode,
        D=args.D,
    )

    A, b, precision, rhs, R, H = assemble_gaussian_system(
        grid=grid,
        dataset=dataset,
        nx=args.nx,
        nt=args.nt,
        D=args.D,
        beta=args.beta,
        sigma=args.sigma,
        jitter=args.jitter,
    )

    if args.map_method == "exact":
        fit = solve_exact_map(A=A, b=b, precision=precision, rhs=rhs)
    else:
        fit = solve_lbfgs_map(
            A=A,
            b=b,
            precision=precision,
            rhs=rhs,
            grid=grid,
            dataset=dataset,
            nx=args.nx,
            nt=args.nt,
            init=args.init,
            steps=args.lbfgs_steps,
            max_iter=args.lbfgs_max_iter,
            history_size=args.lbfgs_history_size,
            lr=args.lbfgs_lr,
            report_every=args.lbfgs_report_every,
        )

    diagnostics = compute_diagnostics(truth=truth, fit=fit, nx=args.nx, nt=args.nt)

    fig_path = args.out_dir / "fig5_diffusion_laplace.png"
    save_figure(out_path=fig_path, grid=grid, dataset=dataset, truth=truth, fit=fit, nx=args.nx, nt=args.nt)

    slice_path = args.out_dir / "time_slices_with_ci.png"
    save_slice_figure(out_path=slice_path, grid=grid, truth=truth, fit=fit, nx=args.nx, nt=args.nt)

    npz_path = args.out_dir / "diffusion_results.npz"
    save_npz(path=npz_path, grid=grid, dataset=dataset, truth=truth, fit=fit, args=args, diagnostics=diagnostics)

    summary_path = args.out_dir / "run_summary.txt"
    summary = write_summary(
        path=summary_path,
        args=args,
        grid=grid,
        dataset=dataset,
        fit=fit,
        nx=args.nx,
        nt=args.nt,
        n_res=R.shape[0],
        diagnostics=diagnostics,
    )

    print(summary, end="")
    print("Saved files:")
    print(f"  {fig_path}")
    print(f"  {slice_path}")
    print(f"  {npz_path}")
    print(f"  {summary_path}")


if __name__ == "__main__":
    main()
