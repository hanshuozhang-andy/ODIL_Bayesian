#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Reproduce Section 3.4: Reaction-diffusion equation in
"Bayesian inference for PDE-based inverse problems using the optimization of a discrete loss".

This script generates three figures analogous to the paper's Fig. 6, Fig. 7 and Fig. 8:
  - fig6_reaction_diffusion_data.png
  - fig7_posterior_initial_position.png
  - fig8_reconstructed_concentration_contours.png

Two inference modes are provided:

1) --method forward
   Fast profile likelihood baseline. For each candidate initial center theta=(x0,y0),
   the reaction-diffusion PDE is solved forward exactly with an explicit finite-volume
   scheme, then the final-time Bernoulli likelihood is evaluated.
   This is the recommended mode for quickly reproducing Fig. 6-8 style outputs.

2) --method bodil
   ODIL/profile-posterior mode. For each candidate theta=(x0,y0), the full space-time
   concentration field u(x,y,t) is optimized with an ODIL loss:
       - final-time Bernoulli negative log-likelihood
       + lambda_pde * PDE residual loss
       + lambda_ic  * initial-condition loss.
   This is closer to the paper's mode approximation, but is much slower.

Notes:
  * The paper used BASIS/TMCMC with 256 samples and 20,000 Adam epochs per sample.
    This script uses a posterior grid over (x0,y0), then samples from the discrete
    posterior. This is much easier to reproduce and debug on a laptop.
  * The random diffusion fields are generated with the same idea as the paper
    (Fourier-filtered Gaussian random field + thresholding), but the exact random
    fields in the paper are not provided, so pixel-perfect figures are not expected.

Example quick run:
    python reproduce_34_reaction_diffusion_bodil.py \
        --method forward --nx 64 --grid-n 41 --posterior-samples 256 \
        --outdir out_34_forward

Example smaller ODIL run:
    python reproduce_34_reaction_diffusion_bodil.py \
        --method bodil --nx 32 --nt 33 --grid-n 11 --bodil-epochs 1000 \
        --posterior-samples 128 --only-case A --outdir out_34_bodil_A

Paper-like ODIL settings are very expensive:
    python reproduce_34_reaction_diffusion_bodil.py \
        --method bodil --nx 64 --nt 129 --grid-n 21 --bodil-epochs 20000 \
        --posterior-samples 256 --device cuda --outdir out_34_bodil
"""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    tqdm = lambda x, **kwargs: x


# -----------------------------
# Configuration containers
# -----------------------------

@dataclass(frozen=True)
class PosteriorCase:
    panel: str
    diffusion_case: int
    sigma_obs: float
    lambda_pde: float
    lambda_ic: float
    title: str


PAPER_CASES: List[PosteriorCase] = [
    PosteriorCase("A", 1, 0.05, 10.0, 100.0,  r"case 1, $\sigma=0.05$, $\lambda_{PDE}=10$, $\lambda_{IC}=100$"),
    PosteriorCase("B", 1, 0.01, 100.0, 1000.0, r"case 1, $\sigma=0.01$, $\lambda_{PDE}=100$, $\lambda_{IC}=1000$"),
    PosteriorCase("C", 1, 0.01, 10.0, 100.0,  r"case 1, $\sigma=0.01$, $\lambda_{PDE}=10$, $\lambda_{IC}=100$"),
    PosteriorCase("D", 2, 0.05, 10.0, 100.0,  r"case 2, $\sigma=0.05$, $\lambda_{PDE}=10$, $\lambda_{IC}=100$"),
    PosteriorCase("E", 2, 0.01, 100.0, 1000.0, r"case 2, $\sigma=0.01$, $\lambda_{PDE}=100$, $\lambda_{IC}=1000$"),
    PosteriorCase("F", 2, 0.01, 10.0, 100.0,  r"case 2, $\sigma=0.01$, $\lambda_{PDE}=10$, $\lambda_{IC}=100$"),
]


# -----------------------------
# Basic numerical utilities
# -----------------------------

def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def make_xy_grid_np(nx: int, L: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    x = (np.arange(nx, dtype=np.float64) + 0.5) * L / nx
    y = (np.arange(nx, dtype=np.float64) + 0.5) * L / nx
    return np.meshgrid(x, y, indexing="ij")


def make_xy_grid_torch(nx: int, L: float, device: torch.device, dtype=torch.float32) -> Tuple[torch.Tensor, torch.Tensor]:
    x = (torch.arange(nx, device=device, dtype=dtype) + 0.5) * L / nx
    y = (torch.arange(nx, device=device, dtype=dtype) + 0.5) * L / nx
    return torch.meshgrid(x, y, indexing="ij")


def make_diffusion_field(
    nx: int,
    case: int,
    seed: int,
    d_low: float = 0.005,
    d_high: float = 0.1,
) -> np.ndarray:
    """Generate D(x,y) by Fourier-filtering a Gaussian random field, then thresholding.

    case=1: low-frequency modes dominate.
    case=2: higher-frequency modes are retained.
    """
    rng = np.random.default_rng(seed + 1000 * case)
    noise = rng.normal(size=(nx, nx))
    noise_hat = np.fft.fftn(noise)

    k = np.fft.fftfreq(nx) * nx
    kx, ky = np.meshgrid(k, k, indexing="ij")
    kk = np.sqrt(kx**2 + ky**2)

    # Tuned to visually resemble the paper: case 1 has large smooth regions,
    # case 2 has more fragmented regions.
    cutoff = 3.0 if case == 1 else 10.0
    filt = np.exp(-((kk / cutoff) ** 4))
    filt[0, 0] = 0.0

    smooth = np.fft.ifftn(noise_hat * filt).real
    smooth = (smooth - smooth.mean()) / (smooth.std() + 1e-12)
    threshold = np.median(smooth)

    # Low D in black regions, high D in gray/white regions.
    D = np.where(smooth >= threshold, d_high, d_low).astype(np.float32)
    return D


def initial_gaussian_np(
    theta: Tuple[float, float],
    nx: int,
    L: float = 1.0,
    R: Optional[float] = None,
) -> np.ndarray:
    if R is None:
        R = L / 16.0
    X, Y = make_xy_grid_np(nx, L)
    x0, y0 = theta
    u0 = np.exp(-((X - x0) ** 2 + (Y - y0) ** 2) / (2.0 * R**2))
    return u0.astype(np.float32)


def initial_gaussian_torch(
    theta: torch.Tensor,
    nx: int,
    L: float,
    R: float,
    device: torch.device,
    dtype=torch.float32,
) -> torch.Tensor:
    """Return initial Gaussian for theta of shape (B,2) or (2,)."""
    if theta.ndim == 1:
        theta = theta[None, :]
    theta = theta.to(device=device, dtype=dtype)
    X, Y = make_xy_grid_torch(nx, L, device, dtype=dtype)
    x0 = theta[:, 0, None, None]
    y0 = theta[:, 1, None, None]
    u0 = torch.exp(-((X[None, :, :] - x0) ** 2 + (Y[None, :, :] - y0) ** 2) / (2.0 * R**2))
    return u0


def periodic_div_D_grad(u: torch.Tensor, D: torch.Tensor, dx: float) -> torch.Tensor:
    """Finite-volume div(D grad u) with periodic boundaries.

    u may have shape (..., nx, ny). D has shape (nx, ny).
    """
    # x-direction faces
    D_xp = 0.5 * (D + torch.roll(D, shifts=-1, dims=-2))
    D_xm = torch.roll(D_xp, shifts=1, dims=-2)
    flux_xp = D_xp * (torch.roll(u, shifts=-1, dims=-2) - u) / dx
    flux_xm = D_xm * (u - torch.roll(u, shifts=1, dims=-2)) / dx

    # y-direction faces
    D_yp = 0.5 * (D + torch.roll(D, shifts=-1, dims=-1))
    D_ym = torch.roll(D_yp, shifts=1, dims=-1)
    flux_yp = D_yp * (torch.roll(u, shifts=-1, dims=-1) - u) / dx
    flux_ym = D_ym * (u - torch.roll(u, shifts=1, dims=-1)) / dx

    return (flux_xp - flux_xm) / dx + (flux_yp - flux_ym) / dx


def auto_forward_steps(nx: int, T: float, d_max: float) -> int:
    dx = 1.0 / nx
    dt_stable = 0.90 * dx * dx / (4.0 * d_max)
    return int(math.ceil(T / dt_stable))


@torch.no_grad()
def forward_solve_final(
    theta_array: np.ndarray,
    D_np: np.ndarray,
    nx: int,
    T: float,
    rho: float,
    R: float,
    n_steps: int,
    device: torch.device,
    chunk_size: int = 256,
) -> np.ndarray:
    """Explicit forward solve for a batch of theta values. Returns final u fields."""
    D = torch.as_tensor(D_np, dtype=torch.float32, device=device)
    dt = T / n_steps
    dx = 1.0 / nx
    out: List[np.ndarray] = []
    theta_array = np.asarray(theta_array, dtype=np.float32)
    for start in range(0, len(theta_array), chunk_size):
        th = torch.as_tensor(theta_array[start:start + chunk_size], device=device, dtype=torch.float32)
        u = initial_gaussian_torch(th, nx, 1.0, R, device)
        for _ in range(n_steps):
            diff = periodic_div_D_grad(u, D, dx)
            react = rho * u * (1.0 - u)
            u = torch.clamp(u + dt * (diff + react), 0.0, 1.0)
        out.append(u.detach().cpu().numpy())
    return np.concatenate(out, axis=0)


@torch.no_grad()
def forward_trajectory_single(
    theta: Tuple[float, float],
    D_np: np.ndarray,
    nx: int,
    nt: int,
    T: float,
    rho: float,
    R: float,
    n_steps: int,
    device: torch.device,
) -> np.ndarray:
    """Explicit forward solve and save nt equally spaced snapshots, including t=0,T."""
    D = torch.as_tensor(D_np, dtype=torch.float32, device=device)
    dt = T / n_steps
    dx = 1.0 / nx
    theta_t = torch.tensor(theta, device=device, dtype=torch.float32)
    u = initial_gaussian_torch(theta_t, nx, 1.0, R, device)[0]

    save_steps = np.round(np.linspace(0, n_steps, nt)).astype(int)
    save_set = set(save_steps.tolist())
    snapshots: List[np.ndarray] = []
    if 0 in save_set:
        snapshots.append(u.detach().cpu().numpy())
    for step in range(1, n_steps + 1):
        diff = periodic_div_D_grad(u, D, dx)
        react = rho * u * (1.0 - u)
        u = torch.clamp(u + dt * (diff + react), 0.0, 1.0)
        if step in save_set:
            snapshots.append(u.detach().cpu().numpy())
    if len(snapshots) != nt:
        # Fallback for rare duplicate save steps when nt > n_steps + 1.
        while len(snapshots) < nt:
            snapshots.append(snapshots[-1].copy())
        snapshots = snapshots[:nt]
    return np.stack(snapshots, axis=0).astype(np.float32)


def bernoulli_loglik_final_torch(
    u_final: torch.Tensor,
    y: torch.Tensor,
    sigma_obs: float,
    tau: float,
) -> torch.Tensor:
    """Sum log P(y|u) for Bernoulli threshold observation model."""
    logits = (u_final - tau) / sigma_obs
    return (y * F.logsigmoid(logits) + (1.0 - y) * F.logsigmoid(-logits)).sum()


def sample_binary_observation(
    u_final: np.ndarray,
    sigma_obs: float,
    tau: float,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    alpha = 1.0 / (1.0 + np.exp(-np.clip((u_final - tau) / sigma_obs, -80.0, 80.0)))
    y = rng.binomial(1, alpha).astype(np.float32)
    return y


# -----------------------------
# Posterior evaluation
# -----------------------------

def theta_grid(xmin: float, xmax: float, ymin: float, ymax: float, grid_n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs = np.linspace(xmin, xmax, grid_n, dtype=np.float32)
    ys = np.linspace(ymin, ymax, grid_n, dtype=np.float32)
    X, Y = np.meshgrid(xs, ys, indexing="xy")
    theta = np.stack([X.ravel(), Y.ravel()], axis=1)
    return theta, xs, ys


def evaluate_logp_forward(
    theta: np.ndarray,
    D_np: np.ndarray,
    y_np: np.ndarray,
    nx: int,
    T: float,
    rho: float,
    R: float,
    n_steps: int,
    sigma_obs: float,
    tau: float,
    device: torch.device,
    chunk_size: int,
) -> np.ndarray:
    """Fast posterior evaluation from a hard forward PDE solve."""
    fields = forward_solve_final(theta, D_np, nx, T, rho, R, n_steps, device, chunk_size=chunk_size)
    y = torch.as_tensor(y_np, dtype=torch.float32, device=device)
    logps: List[float] = []
    for start in range(0, len(fields), chunk_size):
        uf = torch.as_tensor(fields[start:start + chunk_size], dtype=torch.float32, device=device)
        logits = (uf - tau) / sigma_obs
        yy = y[None, :, :]
        logp = (yy * F.logsigmoid(logits) + (1.0 - yy) * F.logsigmoid(-logits)).sum(dim=(-2, -1))
        logps.extend(logp.detach().cpu().numpy().tolist())
    return np.asarray(logps, dtype=np.float64)


def optimize_field_for_theta(
    theta: Tuple[float, float],
    D_np: np.ndarray,
    y_np: np.ndarray,
    nx: int,
    nt: int,
    T: float,
    rho: float,
    R: float,
    n_forward_steps: int,
    sigma_obs: float,
    tau: float,
    lambda_pde: float,
    lambda_ic: float,
    epochs: int,
    lr: float,
    device: torch.device,
    verbose: bool = False,
) -> Tuple[float, np.ndarray, float]:
    """ODIL/profile posterior: optimize u(x,y,t) for fixed theta.

    Returns:
        logp_norm: negative normalized optimized loss; used as grid log posterior.
        final_field: optimized final-time concentration.
        final_loss: optimized normalized loss.
    """
    D = torch.as_tensor(D_np, dtype=torch.float32, device=device)
    y = torch.as_tensor(y_np, dtype=torch.float32, device=device)
    dx = 1.0 / nx
    dt = T / (nt - 1)

    # Initialize the whole space-time field from a forward trajectory.
    traj = forward_trajectory_single(theta, D_np, nx, nt, T, rho, R, n_forward_steps, device)
    eps = 1e-4
    z0 = np.log(np.clip(traj, eps, 1 - eps) / np.clip(1 - traj, eps, 1 - eps)).astype(np.float32)
    z = torch.nn.Parameter(torch.as_tensor(z0, dtype=torch.float32, device=device))

    theta_t = torch.tensor(theta, dtype=torch.float32, device=device)
    u0_target = initial_gaussian_torch(theta_t, nx, 1.0, R, device)[0]

    opt = torch.optim.Adam([z], lr=lr)
    best_loss = float("inf")
    best_final = None

    iterator: Iterable[int] = range(epochs)
    if verbose:
        iterator = tqdm(iterator, desc=f"ODIL theta=({theta[0]:.4f},{theta[1]:.4f})")

    for ep in iterator:
        opt.zero_grad(set_to_none=True)
        u = torch.sigmoid(z)
        umid = 0.5 * (u[1:] + u[:-1])
        pde_res = (u[1:] - u[:-1]) / dt - periodic_div_D_grad(umid, D, dx) - rho * umid * (1.0 - umid)
        L_pde = torch.mean(pde_res**2)
        L_ic = torch.mean((u[0] - u0_target) ** 2)
        loglik = bernoulli_loglik_final_torch(u[-1], y, sigma_obs=sigma_obs, tau=tau)

        # Normalize data term by number of pixels so lambda values are usable.
        nll = -loglik / (nx * nx)
        loss = nll + lambda_pde * L_pde + lambda_ic * L_ic
        loss.backward()
        torch.nn.utils.clip_grad_norm_([z], max_norm=10.0)
        opt.step()

        val = float(loss.detach().cpu())
        if val < best_loss:
            best_loss = val
            best_final = torch.sigmoid(z.detach())[-1].cpu().numpy().astype(np.float32)

    if best_final is None:
        best_final = torch.sigmoid(z.detach())[-1].cpu().numpy().astype(np.float32)
    logp_norm = -best_loss
    return logp_norm, best_final, best_loss


def evaluate_logp_bodil_grid(
    theta: np.ndarray,
    D_np: np.ndarray,
    y_np: np.ndarray,
    nx: int,
    nt: int,
    T: float,
    rho: float,
    R: float,
    n_forward_steps: int,
    sigma_obs: float,
    tau: float,
    lambda_pde: float,
    lambda_ic: float,
    epochs: int,
    lr: float,
    device: torch.device,
    panel: str,
) -> Tuple[np.ndarray, np.ndarray]:
    logps = []
    finals = []
    for th in tqdm(theta, desc=f"Panel {panel}: ODIL grid"):
        lp, uf, _ = optimize_field_for_theta(
            tuple(map(float, th)), D_np, y_np, nx, nt, T, rho, R, n_forward_steps,
            sigma_obs, tau, lambda_pde, lambda_ic, epochs, lr, device, verbose=False
        )
        logps.append(lp)
        finals.append(uf)
    return np.asarray(logps, dtype=np.float64), np.stack(finals, axis=0)


def discrete_posterior_sample(
    theta: np.ndarray,
    logp: np.ndarray,
    n_samples: int,
    temperature: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample from a discrete posterior defined on theta grid."""
    rng = np.random.default_rng(seed)
    scaled = logp / max(temperature, 1e-12)
    scaled = scaled - np.max(scaled)
    w = np.exp(np.clip(scaled, -700, 0))
    if not np.isfinite(w).all() or w.sum() <= 0:
        w = np.ones_like(w)
    prob = w / w.sum()
    idx = rng.choice(len(theta), size=n_samples, replace=True, p=prob)

    # Rank for coloring: 1 = highest posterior, 0 = lowest posterior.
    order = np.argsort(np.argsort(logp))
    rank = order / max(len(order) - 1, 1)
    return theta[idx], idx, rank[idx]


# -----------------------------
# Plotting
# -----------------------------

def panel_label(ax, label: str) -> None:
    ax.text(0.02, 0.98, label, transform=ax.transAxes, va="top", ha="left",
            fontsize=11, fontweight="bold",
            bbox=dict(facecolor="white", alpha=0.65, edgecolor="none", pad=1.5))


def plot_fig6(
    D_fields: Dict[int, np.ndarray],
    obs: Dict[Tuple[int, float], np.ndarray],
    outdir: str,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.8), constrained_layout=True)
    panels = [
        ("A", D_fields[1], "Diffusion field, case 1", "gray"),
        ("B", obs[(1, 0.01)], r"Data, case 1, $\sigma=0.01$", "gray"),
        ("C", obs[(1, 0.05)], r"Data, case 1, $\sigma=0.05$", "gray"),
        ("D", D_fields[2], "Diffusion field, case 2", "gray"),
        ("E", obs[(2, 0.01)], r"Data, case 2, $\sigma=0.01$", "gray"),
        ("F", obs[(2, 0.05)], r"Data, case 2, $\sigma=0.05$", "gray"),
    ]
    for ax, (lab, arr, title, cmap) in zip(axes.ravel(), panels):
        if lab in ("A", "D"):
            ax.imshow(arr.T, origin="lower", extent=[0, 1, 0, 1], cmap=cmap, vmin=0.0, vmax=0.1)
        else:
            ax.imshow(arr.T, origin="lower", extent=[0, 1, 0, 1], cmap=cmap, vmin=0.0, vmax=1.0)
        panel_label(ax, lab)
        ax.set_title(title, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")
    path = os.path.join(outdir, "fig6_reaction_diffusion_data.png")
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_fig7(
    results: Dict[str, dict],
    outdir: str,
    xlim: Tuple[float, float],
    ylim: Tuple[float, float],
    theta_ref: Tuple[float, float],
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(8.2, 4.8), sharex=True, sharey=True, constrained_layout=True)
    for ax, pc in zip(axes.ravel(), PAPER_CASES):
        r = results[pc.panel]
        samples = r["theta_samples"]
        rank = r["rank_samples"]
        ax.scatter(samples[:, 0], samples[:, 1], c=rank, s=8, alpha=0.55, cmap="Blues", edgecolors="none")
        ax.scatter([theta_ref[0]], [theta_ref[1]], marker="x", c="black", s=45, linewidths=1.2, label="true")
        panel_label(ax, pc.panel)
        ax.set_title(pc.title, fontsize=7)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.15, linewidth=0.5)
    for ax in axes[-1, :]:
        ax.set_xlabel(r"$x_0$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$y_0$")
    path = os.path.join(outdir, "fig7_posterior_initial_position.png")
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_fig8(
    results: Dict[str, dict],
    outdir: str,
    levels: Tuple[float, ...] = (0.1, 0.3, 0.5, 0.6),
) -> None:
    colors = ["red", "green", "blue", "magenta"]
    fig, axes = plt.subplots(2, 3, figsize=(8.2, 4.8), constrained_layout=True)
    x = np.linspace(0, 1, results["A"]["final_fields_samples"].shape[-2])
    y = np.linspace(0, 1, results["A"]["final_fields_samples"].shape[-1])
    X, Y = np.meshgrid(x, y, indexing="ij")

    for ax, pc in zip(axes.ravel(), PAPER_CASES):
        fields = results[pc.panel]["final_fields_samples"]
        # Plot all posterior-sample contours with low alpha.
        for uf in fields:
            for lev, col in zip(levels, colors):
                if np.nanmin(uf) <= lev <= np.nanmax(uf):
                    ax.contour(X, Y, uf, levels=[lev], colors=[col], linewidths=0.6, alpha=0.08)
        # Also plot posterior mean contours with solid lines for readability.
        mean_field = np.mean(fields, axis=0)
        handles = []
        for lev, col in zip(levels, colors):
            if np.nanmin(mean_field) <= lev <= np.nanmax(mean_field):
                cs = ax.contour(X, Y, mean_field, levels=[lev], colors=[col], linewidths=1.2, alpha=0.95)
                handles.append(cs)
        panel_label(ax, pc.panel)
        ax.set_title(pc.title, fontsize=7)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
    # Manual legend using invisible lines.
    lines = [plt.Line2D([0], [0], color=c, lw=1.5) for c in colors]
    fig.legend(lines, [f"u={lev}" for lev in levels], loc="lower center", ncol=4, fontsize=8)
    path = os.path.join(outdir, "fig8_reconstructed_concentration_contours.png")
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_posterior_heatmaps(
    results: Dict[str, dict],
    outdir: str,
    grid_n: int,
    xs: np.ndarray,
    ys: np.ndarray,
) -> None:
    """Extra diagnostic: log posterior surface over theta grid."""
    fig, axes = plt.subplots(2, 3, figsize=(8.2, 4.8), sharex=True, sharey=True, constrained_layout=True)
    for ax, pc in zip(axes.ravel(), PAPER_CASES):
        logp = results[pc.panel]["logp_grid"].reshape(grid_n, grid_n)
        logp = logp - np.max(logp)
        im = ax.imshow(logp.T, origin="lower", extent=[xs[0], xs[-1], ys[0], ys[-1]], aspect="auto", cmap="viridis")
        panel_label(ax, pc.panel)
        ax.set_title(pc.title, fontsize=7)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    for ax in axes[-1, :]:
        ax.set_xlabel(r"$x_0$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$y_0$")
    path = os.path.join(outdir, "diagnostic_logposterior_heatmaps.png")
    fig.savefig(path, dpi=220)
    plt.close(fig)


# -----------------------------
# Main reproduction pipeline
# -----------------------------

def run(args: argparse.Namespace) -> None:
    os.makedirs(args.outdir, exist_ok=True)
    set_seed(args.seed)
    device = get_device(args.device)
    print(f"Using device: {device}")

    nx = args.nx
    nt = args.nt
    T = args.T
    L = 1.0
    R = L / 16.0 if args.R is None else args.R
    theta_ref = (args.theta_ref_x, args.theta_ref_y)

    # Explicit solver time steps. For nx=64 and Dmax=0.1, this gives about 820-900 steps.
    n_forward_steps = args.n_forward_steps
    if n_forward_steps <= 0:
        n_forward_steps = auto_forward_steps(nx, T, d_max=args.d_high)
    print(f"Forward explicit steps for data/reference: {n_forward_steps}")

    # Diffusion fields and synthetic final-time observations.
    D_fields = {
        1: make_diffusion_field(nx, case=1, seed=args.seed, d_low=args.d_low, d_high=args.d_high),
        2: make_diffusion_field(nx, case=2, seed=args.seed, d_low=args.d_low, d_high=args.d_high),
    }

    reference_final: Dict[int, np.ndarray] = {}
    obs: Dict[Tuple[int, float], np.ndarray] = {}
    for c in [1, 2]:
        reference_final[c] = forward_solve_final(
            np.asarray([theta_ref], dtype=np.float32), D_fields[c], nx, T, args.rho, R,
            n_forward_steps, device, chunk_size=1,
        )[0]
        # Generate both sigma=0.01 and sigma=0.05 observations for Fig. 6 and posterior cases.
        for sigma in [0.01, 0.05]:
            obs[(c, sigma)] = sample_binary_observation(
                reference_final[c], sigma_obs=sigma, tau=args.tau,
                seed=args.seed + 100 * c + int(round(10000 * sigma)),
            )

    plot_fig6(D_fields, obs, args.outdir)
    print(f"Saved Fig. 6 style plot to {os.path.join(args.outdir, 'fig6_reaction_diffusion_data.png')}")

    theta, xs, ys = theta_grid(args.xmin, args.xmax, args.ymin, args.ymax, args.grid_n)
    print(f"Theta grid: {args.grid_n} x {args.grid_n} = {len(theta)} candidate initial positions")

    selected_cases = PAPER_CASES
    if args.only_case:
        selected_cases = [pc for pc in PAPER_CASES if pc.panel == args.only_case.upper()]
        if not selected_cases:
            raise ValueError(f"Unknown --only-case {args.only_case}; choose A-F")

    results: Dict[str, dict] = {}

    for pc in selected_cases:
        print("\n" + "=" * 80)
        print(f"Panel {pc.panel}: {pc.title}")
        D_np = D_fields[pc.diffusion_case]
        y_np = obs[(pc.diffusion_case, pc.sigma_obs)]

        if args.method == "forward":
            logp = evaluate_logp_forward(
                theta, D_np, y_np, nx, T, args.rho, R, n_forward_steps,
                sigma_obs=pc.sigma_obs, tau=args.tau, device=device, chunk_size=args.chunk_size,
            )
            grid_final_fields = None
        elif args.method == "bodil":
            logp, grid_final_fields = evaluate_logp_bodil_grid(
                theta, D_np, y_np, nx, nt, T, args.rho, R, n_forward_steps,
                sigma_obs=pc.sigma_obs, tau=args.tau,
                lambda_pde=pc.lambda_pde, lambda_ic=pc.lambda_ic,
                epochs=args.bodil_epochs, lr=args.lr, device=device, panel=pc.panel,
            )
        else:
            raise ValueError(f"Unknown method: {args.method}")

        samples, sample_idx, rank_samples = discrete_posterior_sample(
            theta, logp, n_samples=args.posterior_samples,
            temperature=args.posterior_temperature,
            seed=args.seed + ord(pc.panel),
        )

        # Reconstruct final fields from posterior samples.
        if args.method == "forward":
            final_fields_samples = forward_solve_final(
                samples, D_np, nx, T, args.rho, R, n_forward_steps,
                device, chunk_size=args.chunk_size,
            )
        else:
            assert grid_final_fields is not None
            final_fields_samples = grid_final_fields[sample_idx]

        results[pc.panel] = dict(
            case=pc,
            logp_grid=logp,
            theta_samples=samples,
            sample_idx=sample_idx,
            rank_samples=rank_samples,
            final_fields_samples=final_fields_samples,
        )

        best_i = int(np.argmax(logp))
        print(f"Best theta on grid: x0={theta[best_i,0]:.5f}, y0={theta[best_i,1]:.5f}")
        print(f"Sample mean theta: x0={samples[:,0].mean():.5f}, y0={samples[:,1].mean():.5f}")
        print(f"Sample std theta : x0={samples[:,0].std():.5f}, y0={samples[:,1].std():.5f}")

    # If only one case was requested, fill missing panels with repeated data so plotting functions remain simple.
    if args.only_case:
        only_panel = selected_cases[0].panel
        for pc in PAPER_CASES:
            if pc.panel not in results:
                results[pc.panel] = results[only_panel]

    plot_fig7(results, args.outdir, xlim=(args.xmin, args.xmax), ylim=(args.ymin, args.ymax), theta_ref=theta_ref)
    plot_fig8(results, args.outdir)
    plot_posterior_heatmaps(results, args.outdir, args.grid_n, xs, ys)

    print("\nSaved output files:")
    for name in [
        "fig6_reaction_diffusion_data.png",
        "fig7_posterior_initial_position.png",
        "fig8_reconstructed_concentration_contours.png",
        "diagnostic_logposterior_heatmaps.png",
    ]:
        print("  ", os.path.join(args.outdir, name))


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Reproduce Section 3.4 reaction-diffusion B-ODIL example")
    p.add_argument("--method", choices=["forward", "bodil"], default="forward",
                   help="forward = fast hard-PDE profile likelihood; bodil = optimize full field for each theta")
    p.add_argument("--outdir", type=str, default="out_reproduce_34_reaction_diffusion")
    p.add_argument("--device", type=str, default="auto", help="auto, cpu, cuda, cuda:0, ...")
    p.add_argument("--seed", type=int, default=1234)

    # PDE/domain settings.
    p.add_argument("--nx", type=int, default=64, help="spatial grid size nx=ny")
    p.add_argument("--nt", type=int, default=129, help="time grid points for ODIL field optimization")
    p.add_argument("--T", type=float, default=0.5)
    p.add_argument("--rho", type=float, default=8.0)
    p.add_argument("--R", type=float, default=None, help="initial Gaussian radius; default L/16")
    p.add_argument("--d-low", type=float, default=0.005)
    p.add_argument("--d-high", type=float, default=0.1)
    p.add_argument("--tau", type=float, default=0.5)
    p.add_argument("--theta-ref-x", type=float, default=2.0 / 3.0)
    p.add_argument("--theta-ref-y", type=float, default=1.0 / 3.0)
    p.add_argument("--n-forward-steps", type=int, default=0,
                   help="explicit steps for reference/data/forward mode; 0 = stability-based automatic")

    # Posterior grid settings.
    p.add_argument("--xmin", type=float, default=0.60)
    p.add_argument("--xmax", type=float, default=0.70)
    p.add_argument("--ymin", type=float, default=0.30)
    p.add_argument("--ymax", type=float, default=0.40)
    p.add_argument("--grid-n", type=int, default=41)
    p.add_argument("--posterior-samples", type=int, default=256)
    p.add_argument("--posterior-temperature", type=float, default=1.0,
                   help="larger values flatten the discrete posterior; useful if samples collapse to one grid cell")
    p.add_argument("--chunk-size", type=int, default=256)

    # ODIL optimizer settings.
    p.add_argument("--bodil-epochs", type=int, default=2000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--only-case", type=str, default=None, help="Run only one panel A-F, useful for slow --method bodil")
    return p


if __name__ == "__main__":
    parser = build_argparser()
    run(parser.parse_args())
