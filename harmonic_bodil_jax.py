#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
B-ODIL reproduction for Section 3.1 Harmonic oscillator.

This script follows the ODIL idea used in the supplied wave.py / velocity_tracer.py:
unknown fields are stored directly on a discrete grid and optimized through a
loss built from discrete physics residuals plus data terms.  Here the physics is
an ODE, so the fields are x(t) and v(t) on a 1-D time grid.

Main outputs:
  case=known   : Fig. 1 style Laplace posterior for known omega=1.
  case=unknown : Fig. 2 style posterior with unknown theta=omega^2.
  case=beta    : Fig. 3 style grid-size and beta studies.
  case=all     : runs all of the above.

Examples:
  python harmonic_bodil_jax.py --case known --epochs 10000 --outdir out_ho_known
  python harmonic_bodil_jax.py --case known --run_hmc 1 --hmc_samples 10000 --outdir out_ho_hmc
  python harmonic_bodil_jax.py --case unknown --mode_scan 1 --outdir out_ho_unknown
  python harmonic_bodil_jax.py --case beta --outdir out_ho_beta
"""

from __future__ import annotations

import os
os.environ.setdefault("JAX_ENABLE_X64", "true")
os.environ.setdefault("JAX_PLATFORM_NAME", "cpu")

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, Tuple, Optional

import numpy as np
import matplotlib.pyplot as plt

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

try:
    from scipy.optimize import minimize
except Exception:
    minimize = None


Z90 = 1.6448536269514722  # normal two-sided 5%-95% interval half-width.


# -----------------------------------------------------------------------------
# Exact oscillator and synthetic data.
# -----------------------------------------------------------------------------

def exact_solution(t, x0=0.5, v0=0.2, omega=1.0):
    t = np.asarray(t, dtype=np.float64)
    x = x0 * np.cos(omega * t) + (v0 / omega) * np.sin(omega * t)
    v = -x0 * omega * np.sin(omega * t) + v0 * np.cos(omega * t)
    return x, v


def make_data(args):
    rng = np.random.default_rng(args.seed)
    if args.data_kind == "linspace":
        # Interior points in (0, T/2), stable across runs.
        t_obs = np.linspace(0.0, args.T / 2.0, args.ND + 2)[1:-1]
    else:
        t_obs = np.sort(rng.uniform(0.0, args.T / 2.0, args.ND))

    x_true, _ = exact_solution(t_obs, args.x0, args.v0, args.omega_true)
    y_obs = x_true + rng.normal(0.0, args.sigma, size=args.ND)
    return t_obs.astype(np.float64), y_obs.astype(np.float64), x_true.astype(np.float64)


def make_time_grid(N: int, T: float):
    # N means number of time intervals, hence N+1 unknown values for x and v.
    return np.linspace(0.0, T, N + 1, dtype=np.float64)


# -----------------------------------------------------------------------------
# JAX posterior / loss construction.
# -----------------------------------------------------------------------------

def interp_linear_jax(x: jnp.ndarray, t_obs: jnp.ndarray, T: float):
    """Linear interpolation of grid values x[0..N] at observation times."""
    n_intervals = x.shape[0] - 1
    dt = T / n_intervals
    s = t_obs / dt
    i0 = jnp.floor(s).astype(jnp.int32)
    i0 = jnp.clip(i0, 0, n_intervals - 1)
    a = s - i0
    return (1.0 - a) * x[i0] + a * x[i0 + 1]


def pde_loss_midpoint(x: jnp.ndarray, v: jnp.ndarray, theta: jnp.ndarray, T: float):
    """Midpoint residuals from paper Eq. (15), theta = omega^2 = k/m."""
    n_intervals = x.shape[0] - 1
    dt = T / n_intervals
    rx = (x[1:] - x[:-1]) / dt - 0.5 * (v[1:] + v[:-1])
    rv = (v[1:] - v[:-1]) / dt + theta * 0.5 * (x[1:] + x[:-1])
    return jnp.mean(rx * rx + rv * rv)


def split_z(z: jnp.ndarray, N: int, infer_theta: bool):
    n_state = N + 1
    if infer_theta:
        theta = z[0]
        x = z[1:1 + n_state]
        v = z[1 + n_state:1 + 2 * n_state]
    else:
        theta = None
        x = z[:n_state]
        v = z[n_state:2 * n_state]
    return theta, x, v


def pack_z(x, v, theta: Optional[float] = None):
    if theta is None:
        return np.concatenate([np.asarray(x), np.asarray(v)]).astype(np.float64)
    return np.concatenate([[theta], np.asarray(x), np.asarray(v)]).astype(np.float64)


def make_nll(
    N: int,
    T: float,
    beta: float,
    sigma: float,
    t_obs_np: np.ndarray,
    y_obs_np: np.ndarray,
    infer_theta: bool = False,
    fixed_theta: float = 1.0,
    theta_prior_weight: float = 0.0,
):
    """Return negative log posterior up to constants."""
    t_obs = jnp.asarray(t_obs_np, dtype=jnp.float64)
    y_obs = jnp.asarray(y_obs_np, dtype=jnp.float64)

    def nll(z):
        theta_var, x, v = split_z(z, N, infer_theta)
        theta = theta_var if infer_theta else jnp.asarray(fixed_theta, dtype=jnp.float64)
        y_pred = interp_linear_jax(x, t_obs, T)
        data_term = 0.5 * jnp.sum(((y_obs - y_pred) / sigma) ** 2)
        phys_term = beta * pde_loss_midpoint(x, v, theta, T)
        # Optional very weak stabilizer for theta if user wants it. Default zero.
        prior = theta_prior_weight * (theta - fixed_theta) ** 2
        return data_term + phys_term + prior

    return nll


# -----------------------------------------------------------------------------
# Optimization.
# -----------------------------------------------------------------------------

def initial_state(args, t_grid, t_obs, y_obs, infer_theta=False):
    if args.init == "zero":
        x = np.zeros_like(t_grid)
        v = np.zeros_like(t_grid)
    elif args.init == "data":
        # Interpolate observed x in the observed region, then keep the last value.
        # This is just an initial guess; the ODE residual determines the trajectory.
        x = np.interp(t_grid, t_obs, y_obs, left=y_obs[0], right=y_obs[-1])
        v = np.gradient(x, t_grid)
    elif args.init == "exact":
        # Diagnostic only: starts near the generating process.
        x, v = exact_solution(t_grid, args.x0, args.v0, args.omega_true)
    else:
        raise ValueError(args.init)
    if infer_theta:
        return pack_z(x, v, theta=args.theta_init)
    return pack_z(x, v)


def adam_optimize(nll, z0, lr=1e-3, epochs=10000, report_every=1000):
    z = jnp.asarray(z0, dtype=jnp.float64)
    value_and_grad = jax.jit(jax.value_and_grad(nll))
    m = jnp.zeros_like(z)
    vv = jnp.zeros_like(z)
    b1, b2, eps = 0.9, 0.999, 1e-8
    hist = []
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        val, g = value_and_grad(z)
        m = b1 * m + (1.0 - b1) * g
        vv = b2 * vv + (1.0 - b2) * (g * g)
        mh = m / (1.0 - b1 ** epoch)
        vh = vv / (1.0 - b2 ** epoch)
        z = z - lr * mh / (jnp.sqrt(vh) + eps)
        if epoch == 1 or epoch % report_every == 0 or epoch == epochs:
            hist.append((epoch, float(val)))
            print(f"epoch={epoch:6d}  nll={float(val):.8e}")
    print(f"Adam time: {time.time() - t0:.2f} s")
    val, _ = value_and_grad(z)
    return np.asarray(z), float(val), hist


def lbfgs_optimize(nll, z0, maxiter=1000):
    if minimize is None:
        raise RuntimeError("scipy is not available; use --optimizer adam")
    vg = jax.jit(jax.value_and_grad(nll))

    def fun(z_np):
        val, grad = vg(jnp.asarray(z_np, dtype=jnp.float64))
        return float(val), np.asarray(grad, dtype=np.float64)

    res = minimize(fun, z0, method="L-BFGS-B", jac=True, options={"maxiter": maxiter, "ftol": 1e-12, "gtol": 1e-9})
    print(f"L-BFGS-B success={res.success} nit={res.nit} nll={res.fun:.8e}")
    return np.asarray(res.x, dtype=np.float64), float(res.fun), [(res.nit, float(res.fun))]


def optimize_map(args, N, t_obs, y_obs, infer_theta=False, fixed_theta=1.0, z0=None, epochs=None, quiet=False):
    t_grid = make_time_grid(N, args.T)
    if z0 is None:
        z0 = initial_state(args, t_grid, t_obs, y_obs, infer_theta=infer_theta)
    nll = make_nll(
        N=N,
        T=args.T,
        beta=args.beta,
        sigma=args.sigma,
        t_obs_np=t_obs,
        y_obs_np=y_obs,
        infer_theta=infer_theta,
        fixed_theta=fixed_theta,
    )
    if args.optimizer == "lbfgs":
        z_map, f_map, hist = lbfgs_optimize(nll, z0, maxiter=args.lbfgs_maxiter)
    else:
        z_map, f_map, hist = adam_optimize(
            nll,
            z0,
            lr=args.lr,
            epochs=args.epochs if epochs is None else epochs,
            report_every=args.report_every if not quiet else max(10**9, args.report_every),
        )
    return z_map, f_map, hist, nll


# -----------------------------------------------------------------------------
# Laplace approximation.
# -----------------------------------------------------------------------------

def laplace_covariance(nll, z_map, jitter=1e-9):
    print("Computing dense Hessian for Laplace approximation ...")
    t0 = time.time()
    H = np.asarray(jax.hessian(nll)(jnp.asarray(z_map, dtype=jnp.float64)), dtype=np.float64)
    H = 0.5 * (H + H.T)
    # Stabilize possible tiny negative numerical eigenvalues.
    evals = np.linalg.eigvalsh(H)
    min_eig = float(np.min(evals))
    if min_eig <= 0:
        add = -min_eig + jitter
    else:
        add = jitter
    Hs = H + add * np.eye(H.shape[0])
    cov = np.linalg.inv(Hs)
    cov = 0.5 * (cov + cov.T)
    print(f"Hessian size={H.shape}, min_eig={min_eig:.3e}, jitter_added={add:.3e}, time={time.time() - t0:.2f} s")
    return cov, H


def state_mean_std(z_map, cov, N, infer_theta=False):
    theta, x, v = split_z(jnp.asarray(z_map), N, infer_theta)
    x = np.asarray(x)
    v = np.asarray(v)
    offset = 1 if infer_theta else 0
    nx = N + 1
    sx = np.sqrt(np.clip(np.diag(cov)[offset:offset + nx], 0, np.inf))
    sv = np.sqrt(np.clip(np.diag(cov)[offset + nx:offset + 2 * nx], 0, np.inf))
    theta_val = None if theta is None else float(theta)
    return theta_val, x, v, sx, sv


# -----------------------------------------------------------------------------
# HMC sampler for optional comparison.
# -----------------------------------------------------------------------------

def run_hmc(nll, z_start, samples=2000, burnin=500, leapfrog=10, step_size=0.008, seed=0):
    rng = np.random.default_rng(seed)
    z = np.asarray(z_start, dtype=np.float64).copy()
    grad_fun = jax.jit(jax.grad(nll))
    val_fun = jax.jit(nll)

    def U(z_np):
        return float(val_fun(jnp.asarray(z_np, dtype=jnp.float64)))

    def grad_U(z_np):
        return np.asarray(grad_fun(jnp.asarray(z_np, dtype=jnp.float64)), dtype=np.float64)

    out = []
    accept = 0
    total = samples + burnin
    print(f"Running HMC: samples={samples}, burnin={burnin}, L={leapfrog}, eps={step_size}")
    t0 = time.time()
    for s in range(total):
        q = z.copy()
        p = rng.normal(size=z.shape)
        current_p = p.copy()
        g = grad_U(q)
        p -= 0.5 * step_size * g
        for lf in range(leapfrog):
            q += step_size * p
            g = grad_U(q)
            if lf != leapfrog - 1:
                p -= step_size * g
        p -= 0.5 * step_size * g
        p = -p

        current_H = U(z) + 0.5 * np.dot(current_p, current_p)
        proposed_H = U(q) + 0.5 * np.dot(p, p)
        loga = current_H - proposed_H
        if np.log(rng.uniform()) < loga:
            z = q
            accepted = True
        else:
            accepted = False
        if s >= burnin:
            out.append(z.copy())
            accept += int(accepted)
        if (s + 1) % max(1, total // 10) == 0:
            print(f"  hmc step {s+1}/{total}, post-burn acceptance~{accept / max(1, len(out)):.3f}")
    arr = np.asarray(out)
    print(f"HMC time: {time.time() - t0:.2f} s, acceptance={accept / samples:.3f}")
    return arr, accept / samples


# -----------------------------------------------------------------------------
# Plotting.
# -----------------------------------------------------------------------------

def save_known_plots(args, outdir, t_grid, t_obs, y_obs, z_map, cov, hmc_samples=None):
    N = len(t_grid) - 1
    _, x_mean, v_mean, sx, sv = state_mean_std(z_map, cov, N, infer_theta=False)
    x_ref, v_ref = exact_solution(t_grid, args.x0, args.v0, args.omega_true)

    # Fig. 1 left: posterior mean and 5-95% intervals.
    fig, axes = plt.subplots(2, 2 if hmc_samples is not None else 1, figsize=(9 if hmc_samples is not None else 5, 5), sharex=True)
    if hmc_samples is None:
        axes = np.asarray(axes).reshape(2, 1)

    def plot_col(axx, axv, xm, vm, xs, vs, title):
        axx.fill_between(t_grid, xm - Z90 * xs, xm + Z90 * xs, alpha=0.20)
        axx.plot(t_grid, xm, lw=2, label="posterior mean")
        axx.plot(t_grid, x_ref, "--", lw=1.3, color="black", label="truth")
        axx.scatter(t_obs, y_obs, marker="x", color="black", s=28, label="data")
        axx.set_ylabel("x")
        axx.set_title(title)
        axx.set_ylim(-1.05, 1.05)

        axv.fill_between(t_grid, vm - Z90 * vs, vm + Z90 * vs, alpha=0.20)
        axv.plot(t_grid, vm, lw=2)
        axv.plot(t_grid, v_ref, "--", lw=1.3, color="black")
        axv.set_ylabel("v")
        axv.set_xlabel("t")
        axv.set_ylim(-1.05, 1.05)

    plot_col(axes[0, 0], axes[1, 0], x_mean, v_mean, sx, sv, "Laplace")

    if hmc_samples is not None:
        nx = N + 1
        hx = hmc_samples[:, :nx]
        hv = hmc_samples[:, nx:2 * nx]
        hxm = hx.mean(axis=0)
        hvm = hv.mean(axis=0)
        hxs = hx.std(axis=0)
        hvs = hv.std(axis=0)
        plot_col(axes[0, 1], axes[1, 1], hxm, hvm, hxs, hvs, "HMC")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(outdir / "fig1_trajectory_laplace_hmc.png", dpi=200)
    plt.close(fig)

    # Fig. 1 right: covariance matrices.
    mats = [(cov, "Laplace covariance")]
    if hmc_samples is not None:
        mats.append((np.cov(hmc_samples.T), "HMC empirical covariance"))
    fig, axes = plt.subplots(1, len(mats), figsize=(4 * len(mats), 3.7))
    if len(mats) == 1:
        axes = [axes]
    vmax = max(np.max(np.abs(m[0])) for m in mats)
    for ax, (mat, title) in zip(axes, mats):
        im = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower")
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(im, ax=axes, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(outdir / "fig1_covariance.png", dpi=200)
    plt.close(fig)


def save_unknown_plots(args, outdir, t_grid, z_map, cov, mode_scan_data=None, hmc_samples=None):
    N = len(t_grid) - 1
    theta_map, x_mean, v_mean, sx, sv = state_mean_std(z_map, cov, N, infer_theta=True)
    print(f"MAP theta=omega^2: {theta_map:.8f}; omega={math.sqrt(max(theta_map, 0)):.8f}")

    # Covariance matrix of (theta, x, v).
    mats = [(cov, "Laplace")]
    if hmc_samples is not None:
        mats.append((np.cov(hmc_samples.T), "HMC"))
    fig, axes = plt.subplots(1, len(mats), figsize=(4 * len(mats), 3.7))
    if len(mats) == 1:
        axes = [axes]
    vmax = max(np.max(np.abs(m[0])) for m in mats)
    for ax, (mat, title) in zip(axes, mats):
        im = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower")
        ax.set_title(f"{title} covariance")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(im, ax=axes, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(outdir / "fig2_covariance_unknown_omega2.png", dpi=200)
    plt.close(fig)

    # Marginal posterior of theta=omega^2.
    fig, ax = plt.subplots(figsize=(5, 3.5))
    theta_std = math.sqrt(max(cov[0, 0], 0.0))
    theta_grid = np.linspace(0.7**2, 1.3**2, 400)
    lap = np.exp(-0.5 * ((theta_grid - theta_map) / theta_std) ** 2) / (theta_std * math.sqrt(2 * math.pi))
    ax.plot(theta_grid, lap, lw=2, label="Laplace")

    if hmc_samples is not None:
        ax.hist(hmc_samples[:, 0], bins=40, density=True, alpha=0.35, label="HMC")

    if mode_scan_data is not None:
        theta_s, dens = mode_scan_data
        ax.plot(theta_s, dens, "--", lw=2, label="mode approx")

    ax.axvline(args.omega_true**2, color="black", ls=":", lw=1.5, label="truth")
    ax.set_xlabel(r"$\omega^2$")
    ax.set_ylabel(r"$P(\omega^2 \mid \mathcal{D})$")
    ax.set_xlim(0.7**2, 1.3**2)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(outdir / "fig2_marginal_omega2.png", dpi=200)
    plt.close(fig)


def save_beta_plots(args, outdir, t_obs, y_obs):
    # Left: grid convergence of posterior x(T), fixed beta, ND=20.
    Ns = np.array(args.grid_study_N, dtype=int)
    means, q50lo, q50hi, q90lo, q90hi = [], [], [], [], []
    old_N = args.N
    old_beta = args.beta
    old_epochs = args.epochs
    old_opt = args.optimizer
    args.optimizer = "lbfgs" if minimize is not None else args.optimizer
    for N in Ns:
        print(f"Grid study N={N}")
        args.N = int(N)
        args.beta = old_beta
        # For speed, L-BFGS or fewer Adam epochs.
        z_map, f_map, hist, nll = optimize_map(args, int(N), t_obs, y_obs, infer_theta=False, fixed_theta=args.omega_true**2, quiet=True)
        cov, H = laplace_covariance(nll, z_map, jitter=args.hessian_jitter)
        nx = int(N) + 1
        xT = z_map[nx - 1]
        sT = math.sqrt(max(cov[nx - 1, nx - 1], 0.0))
        means.append(xT)
        q50lo.append(xT - 0.67449 * sT)
        q50hi.append(xT + 0.67449 * sT)
        q90lo.append(xT - Z90 * sT)
        q90hi.append(xT + Z90 * sT)

    # Right: var x(T) against beta for ND=10,100,1000.
    beta_vals = np.asarray(args.beta_study_values, dtype=np.float64)
    nd_vals = args.beta_study_ND
    curves: Dict[int, list] = {}
    for ND in nd_vals:
        print(f"Beta study ND={ND}")
        # Fresh data for each ND, as in the paper-style study.
        save_ND, args.ND = args.ND, int(ND)
        t_o, y_o, _ = make_data(args)
        args.ND = save_ND
        curves[int(ND)] = []
        warm_z = None
        for beta in beta_vals:
            print(f"  beta={beta:.3e}")
            args.N = 256
            args.beta = float(beta)
            z_map, f_map, hist, nll = optimize_map(args, 256, t_o, y_o, infer_theta=False, fixed_theta=args.omega_true**2, z0=warm_z, quiet=True)
            warm_z = z_map
            cov, H = laplace_covariance(nll, z_map, jitter=args.hessian_jitter)
            ixT = 256  # last x index in packed z.
            curves[int(ND)].append(float(cov[ixT, ixT]))

    args.N = old_N
    args.beta = old_beta
    args.epochs = old_epochs
    args.optimizer = old_opt

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7))
    ax = axes[0]
    means = np.asarray(means)
    q50lo = np.asarray(q50lo); q50hi = np.asarray(q50hi)
    q90lo = np.asarray(q90lo); q90hi = np.asarray(q90hi)
    ax.fill_between(Ns, q90lo, q90hi, alpha=0.15, label="90% interval")
    ax.fill_between(Ns, q50lo, q50hi, alpha=0.25, label="50% interval")
    ax.plot(Ns, means, "o-", label="mean")
    ax.set_xscale("log")
    ax.set_xlabel("N")
    ax.set_ylabel(r"$P(x(t=20)\mid\mathcal{D})$")
    ax.legend(frameon=False)

    ax = axes[1]
    for ND, vals in curves.items():
        ax.loglog(beta_vals, vals, "o-", label=f"ND={ND}")
    # Reference slope beta^-1 anchored to first curve.
    if nd_vals:
        ref0 = curves[int(nd_vals[0])][0]
        ax.loglog(beta_vals, ref0 * beta_vals[0] / beta_vals, "k-", lw=1, label=r"$\propto \beta^{-1}$")
    ax.set_xlabel(r"$\beta$")
    ax.set_ylabel(r"$\mathrm{Var}[x(t=20)]$")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(outdir / "fig3_grid_beta_study.png", dpi=200)
    plt.close(fig)


# -----------------------------------------------------------------------------
# Mode approximation for unknown omega.
# -----------------------------------------------------------------------------

def mode_scan_unknown_theta(args, t_obs, y_obs, outdir):
    if minimize is None:
        print("Skipping mode scan: scipy not available.")
        return None
    omega_values = np.linspace(args.mode_omega_min, args.mode_omega_max, args.mode_points)
    theta_values = omega_values ** 2
    logps = []
    warm_z = None
    old_optimizer = args.optimizer
    args.optimizer = "lbfgs"
    for j, theta in enumerate(theta_values):
        print(f"Mode scan {j+1}/{len(theta_values)}: omega={omega_values[j]:.4f}, theta={theta:.6f}")
        z_map, f_map, hist, nll = optimize_map(
            args,
            args.N,
            t_obs,
            y_obs,
            infer_theta=False,
            fixed_theta=float(theta),
            z0=warm_z,
            quiet=True,
        )
        warm_z = z_map
        # mode approximation P(theta|D) ~ P(u*(theta), theta|D) = exp(-nll)
        logps.append(-float(f_map))
    args.optimizer = old_optimizer
    logps = np.asarray(logps)
    logps -= np.max(logps)
    dens = np.exp(logps)
    # Normalize density over theta grid.
    area = np.trapz(dens, theta_values)
    if area > 0:
        dens /= area
    np.savetxt(outdir / "mode_scan_omega2.txt", np.c_[theta_values, dens], header="theta omega2_density")
    return theta_values, dens


# -----------------------------------------------------------------------------
# Run cases.
# -----------------------------------------------------------------------------

def run_known(args, outdir):
    print("\n=== Case known omega: Fig. 1 style ===")
    t_grid = make_time_grid(args.N, args.T)
    t_obs, y_obs, x_clean = make_data(args)
    z_map, f_map, hist, nll = optimize_map(args, args.N, t_obs, y_obs, infer_theta=False, fixed_theta=args.omega_true**2)
    cov, H = laplace_covariance(nll, z_map, jitter=args.hessian_jitter)

    hmc_samples = None
    if args.run_hmc:
        hmc_samples, acc = run_hmc(
            nll,
            z_map,
            samples=args.hmc_samples,
            burnin=args.hmc_burnin,
            leapfrog=args.hmc_leapfrog,
            step_size=args.hmc_step_size,
            seed=args.seed + 123,
        )
        np.save(outdir / "hmc_samples_known.npy", hmc_samples)

    save_known_plots(args, outdir, t_grid, t_obs, y_obs, z_map, cov, hmc_samples=hmc_samples)
    np.savez(outdir / "known_results.npz", t_grid=t_grid, t_obs=t_obs, y_obs=y_obs, z_map=z_map, cov=cov, H=H)


def run_unknown(args, outdir):
    print("\n=== Case unknown omega^2: Fig. 2 style ===")
    t_grid = make_time_grid(args.N, args.T)
    t_obs, y_obs, x_clean = make_data(args)
    z_map, f_map, hist, nll = optimize_map(args, args.N, t_obs, y_obs, infer_theta=True, fixed_theta=args.omega_true**2)
    cov, H = laplace_covariance(nll, z_map, jitter=args.hessian_jitter)

    hmc_samples = None
    if args.run_hmc:
        hmc_samples, acc = run_hmc(
            nll,
            z_map,
            samples=args.hmc_samples,
            burnin=args.hmc_burnin,
            leapfrog=args.hmc_leapfrog,
            step_size=args.hmc_step_size,
            seed=args.seed + 456,
        )
        np.save(outdir / "hmc_samples_unknown.npy", hmc_samples)

    mode_data = mode_scan_unknown_theta(args, t_obs, y_obs, outdir) if args.mode_scan else None
    save_unknown_plots(args, outdir, t_grid, z_map, cov, mode_scan_data=mode_data, hmc_samples=hmc_samples)
    np.savez(outdir / "unknown_results.npz", t_grid=t_grid, t_obs=t_obs, y_obs=y_obs, z_map=z_map, cov=cov, H=H)


def run_beta(args, outdir):
    print("\n=== Case grid/beta study: Fig. 3 style ===")
    t_obs, y_obs, _ = make_data(args)
    save_beta_plots(args, outdir, t_obs, y_obs)


# -----------------------------------------------------------------------------
# CLI.
# -----------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--case", choices=["known", "unknown", "beta", "all"], default="known")
    p.add_argument("--outdir", default="out_harmonic_bodil_jax")

    # Paper parameters for Section 3.1.
    p.add_argument("--N", type=int, default=64, help="Number of time intervals; number of grid nodes is N+1")
    p.add_argument("--T", type=float, default=20.0)
    p.add_argument("--ND", type=int, default=20)
    p.add_argument("--sigma", type=float, default=0.1)
    p.add_argument("--beta", type=float, default=1e4)
    p.add_argument("--x0", type=float, default=0.5)
    p.add_argument("--v0", type=float, default=0.2)
    p.add_argument("--omega_true", type=float, default=1.0)

    # Optimization.
    p.add_argument("--optimizer", choices=["adam", "lbfgs"], default="adam")
    p.add_argument("--epochs", type=int, default=10000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lbfgs_maxiter", type=int, default=1000)
    p.add_argument("--report_every", type=int, default=1000)
    p.add_argument("--init", choices=["zero", "data", "exact"], default="data")
    p.add_argument("--theta_init", type=float, default=1.0)
    p.add_argument("--hessian_jitter", type=float, default=1e-9)

    # Data and RNG.
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--data_kind", choices=["linspace", "random"], default="linspace")

    # Optional HMC comparison.
    p.add_argument("--run_hmc", type=int, default=0)
    p.add_argument("--hmc_samples", type=int, default=2000)
    p.add_argument("--hmc_burnin", type=int, default=500)
    p.add_argument("--hmc_leapfrog", type=int, default=10)
    p.add_argument("--hmc_step_size", type=float, default=0.008)

    # Unknown omega mode approximation.
    p.add_argument("--mode_scan", type=int, default=0)
    p.add_argument("--mode_points", type=int, default=50)
    p.add_argument("--mode_omega_min", type=float, default=0.7)
    p.add_argument("--mode_omega_max", type=float, default=1.3)

    # Fig. 3 studies. Defaults are lighter than the paper but preserve the trend.
    p.add_argument("--grid_study_N", type=int, nargs="+", default=[16, 32, 64, 128, 256])
    p.add_argument("--beta_study_values", type=float, nargs="+", default=[1e-2, 1e0, 1e2, 1e4, 1e6])
    p.add_argument("--beta_study_ND", type=int, nargs="+", default=[10, 100, 1000])

    return p.parse_args()


def main():
    args = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    with open(outdir / "args.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)

    if args.case in ("known", "all"):
        run_known(args, outdir)
    if args.case in ("unknown", "all"):
        run_unknown(args, outdir)
    if args.case in ("beta", "all"):
        run_beta(args, outdir)

    print(f"\nDone. Outputs written to: {outdir.resolve()}")


if __name__ == "__main__":
    main()
