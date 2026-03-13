#!/usr/bin/env python3
"""
Monte Carlo simulation of the Michel spectrum in muon decay.
BL4S 2026 Proposal: "How Does the Weak Force Break a Muon?"

This script:
  1. Samples muon decay events from the Michel spectrum for a given rho
  2. Applies Gaussian energy smearing to simulate detector resolution
  3. Fits the smeared spectrum to recover rho with proper uncertainty
  4. Fits the muon lifetime from the decay time distribution
  5. Produces publication-quality plots

Authors: G. Bogolyubov, X. Shen
School:  Institut Le Rosey, Rolle, Switzerland
Date:    March 2026
"""

import numpy as np
from scipy.optimize import minimize_scalar, curve_fit
import matplotlib.pyplot as plt

# ============================================================
# Physics: Michel spectrum
# ============================================================

def michel_spectrum(x, rho):
    """
    Differential decay rate dGamma/dx for muon decay.

    Parameters:
        x   : dimensionless electron energy E_e / E_max, where E_max = m_mu/2
        rho : Michel parameter (SM predicts rho = 3/4)

    Returns:
        dGamma/dx (unnormalized)

    Reference: L. Michel, Proc. Phys. Soc. A 63, 514 (1950)
    """
    return x**2 * ((3 - 3*x) + (2/3) * rho * (4*x - 3))


def smeared_spectrum(x_obs, rho, sigma_frac=0.12, n_points=500):
    """
    Michel spectrum convolved with Gaussian energy resolution.

    The detector measures E_obs = E_true * (1 + epsilon), where
    epsilon ~ N(0, sigma_frac). This function integrates the true
    Michel spectrum weighted by the Gaussian response.

    Parameters:
        x_obs      : observed (smeared) energy fraction
        rho        : Michel parameter
        sigma_frac : fractional energy resolution (sigma_E / E)
        n_points   : integration grid points

    Returns:
        Smeared dGamma/dx at x_obs
    """
    x_true = np.linspace(0.001, 1.2, n_points)
    dx = x_true[1] - x_true[0]
    sigma = sigma_frac * x_true
    gauss = np.exp(-0.5 * ((x_obs - x_true) / sigma)**2) / (sigma * np.sqrt(2 * np.pi))
    spectrum = np.where((x_true > 0) & (x_true <= 1), michel_spectrum(x_true, rho), 0)
    return np.sum(spectrum * gauss * dx)


# ============================================================
# Monte Carlo sampling
# ============================================================

def generate_events(n_events, rho, sigma_frac=0.12, seed=42):
    """
    Generate muon decay events via rejection sampling, then smear.

    Parameters:
        n_events   : number of events to generate
        rho        : true Michel parameter
        sigma_frac : detector energy resolution
        seed       : random seed for reproducibility

    Returns:
        true_x    : true energy fractions (before smearing)
        smeared_x : observed energy fractions (after smearing)
    """
    rng = np.random.default_rng(seed)

    # Find envelope for rejection sampling
    x_grid = np.linspace(0.001, 1, 100000)
    f_max = michel_spectrum(x_grid, rho).max() * 1.01

    samples = []
    while len(samples) < n_events:
        x_cand = rng.uniform(0.001, 1.0, n_events * 3)
        y_cand = rng.uniform(0, f_max, n_events * 3)
        accepted = x_cand[y_cand < michel_spectrum(x_cand, rho)]
        samples.extend(accepted.tolist())

    true_x = np.array(samples[:n_events])

    # Apply Gaussian smearing (relative resolution)
    smeared_x = true_x * (1 + rng.normal(0, sigma_frac, n_events))

    return true_x, smeared_x


# ============================================================
# Fitting
# ============================================================

def fit_rho(counts, centers, n_events, sigma_frac=0.12):
    """
    Fit the Michel parameter rho to a binned energy spectrum.

    Uses Pearson chi-squared minimisation with smeared analytic predictions.
    Uncertainty is derived from the Delta-chi2 = 1 criterion (1-sigma).

    Returns:
        best_rho  : best-fit value of rho
        rho_err   : 1-sigma uncertainty from Delta-chi2 = 1
        chi2_min  : chi-squared at best fit
        ndf       : number of degrees of freedom
    """
    def chi2_func(rho):
        pred = np.array([smeared_spectrum(c, rho, sigma_frac) for c in centers])
        norm = n_events / np.sum(pred)
        pred_norm = pred * norm
        # Pearson chi2: predicted counts in denominator
        return np.sum((counts - pred_norm)**2 / pred_norm)

    result = minimize_scalar(chi2_func, bounds=(0, 1.5), method='bounded')
    chi2_min = result.fun
    best_rho = result.x
    ndf = len(counts) - 1  # 1 fitted parameter

    # Uncertainty: scan for Delta-chi2 = 1
    target = chi2_min + 1.0
    rho_up = best_rho
    while chi2_func(rho_up) < target and rho_up < 1.5:
        rho_up += 0.0001
    rho_down = best_rho
    while chi2_func(rho_down) < target and rho_down > 0:
        rho_down -= 0.0001
    rho_err = (rho_up - rho_down) / 2

    return best_rho, rho_err, chi2_min, ndf


# ============================================================
# Main simulation
# ============================================================

if __name__ == "__main__":
    # Parameters
    N_EVENTS = 40000
    RHO_TRUE = 0.75
    SIGMA_FRAC = 0.12  # 12% energy resolution
    X_MIN, X_MAX = 0.1, 1.0
    N_BINS = 18
    TAU_MU = 2.1969811  # PDG muon lifetime in microseconds

    print("=" * 60)
    print("Michel Parameter Monte Carlo Simulation")
    print("=" * 60)
    print(f"  Events generated : {N_EVENTS}")
    print(f"  True rho         : {RHO_TRUE}")
    print(f"  Energy resolution: {SIGMA_FRAC*100:.0f}%")
    print()

    # Generate events
    true_x, smeared_x = generate_events(N_EVENTS, RHO_TRUE, SIGMA_FRAC)

    # Apply acceptance cuts
    mask = (smeared_x > X_MIN) & (smeared_x <= X_MAX)
    smeared_cut = smeared_x[mask]
    n_accepted = len(smeared_cut)
    print(f"  Events after cuts: {n_accepted} ({n_accepted/N_EVENTS*100:.1f}%)")

    # Bin the data
    bins = np.linspace(X_MIN, X_MAX, N_BINS + 1)
    counts, edges = np.histogram(smeared_cut, bins=bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bin_width = edges[1] - edges[0]
    errors = np.sqrt(np.maximum(counts, 1))

    # Fit rho with proper uncertainty from Delta-chi2 = 1
    best_rho, rho_err, chi2_min, ndf = fit_rho(
        counts, centers, n_accepted, SIGMA_FRAC
    )
    print(f"  Best-fit rho     : {best_rho:.4f} +/- {rho_err:.4f}")
    print(f"  Chi2/ndf         : {chi2_min:.1f}/{ndf} = {chi2_min/ndf:.2f}")
    print()

    # --------------------------------------------------------
    # Plot 1: Michel spectrum (theory comparison)
    # --------------------------------------------------------
    fig1, ax1 = plt.subplots(figsize=(6, 4))
    x_plot = np.linspace(0.01, 0.99, 500)

    ax1.plot(x_plot, michel_spectrum(x_plot, 0.0), 'k--', lw=2,
             label=r'$\rho = 0$ (pure $S, P$)')
    ax1.plot(x_plot, michel_spectrum(x_plot, 0.75), 'r-', lw=2,
             label=r'$\rho = 3/4$ (SM, $V{-}A$)')
    ax1.plot(x_plot, michel_spectrum(x_plot, 1.0), 'b:', lw=2,
             label=r'$\rho = 1$')

    ax1.set_xlabel(r'$x = E_e / E_{\mathrm{max}}$', fontsize=12)
    ax1.set_ylabel(r'$d\Gamma/dx$ (arb. units)', fontsize=12)
    ax1.legend(fontsize=10)
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0)
    ax1.grid(True, alpha=0.3)
    fig1.tight_layout()
    fig1.savefig('michel_spectrum_theory.pdf', dpi=300)
    print("  Saved: michel_spectrum_theory.pdf")

    # --------------------------------------------------------
    # Plot 2: Monte Carlo with fit
    # --------------------------------------------------------
    fig2, ax2 = plt.subplots(figsize=(6, 4))

    ax2.bar(centers, counts, width=bin_width * 0.9, alpha=0.4, color='blue',
            edgecolor='navy',
            label=f'MC ($\\rho = 3/4$, $N = {N_EVENTS/1000:.0f}k$)')
    ax2.errorbar(centers, counts, yerr=errors, fmt='none', ecolor='navy', capsize=2)

    # Plot smeared curves at best-fit rho (not true rho) for the fit curve
    for rho_val, color, ls, label in [
        (best_rho, 'red', '-',
         f'Fit: $\\hat{{\\rho}} = {best_rho:.3f} \\pm {rho_err:.3f}$'),
        (0.0, 'black', '--', r'$\rho = 0$ (excluded)'),
        (1.0, 'blue', ':', r'$\rho = 1$ (excluded)'),
    ]:
        pred = np.array([smeared_spectrum(c, rho_val, SIGMA_FRAC) for c in centers])
        norm = n_accepted / np.sum(pred)
        ax2.plot(centers, pred * norm, color=color, ls=ls, lw=2, label=label)

    ax2.set_xlabel(r'$x = E_e / E_{\mathrm{max}}$', fontsize=12)
    ax2.set_ylabel('Events per bin', fontsize=12)
    ax2.legend(fontsize=9)
    ax2.set_xlim(X_MIN, X_MAX)
    ax2.set_ylim(0)
    ax2.grid(True, alpha=0.3)
    fig2.tight_layout()
    fig2.savefig('michel_mc_fit.pdf', dpi=300)
    print("  Saved: michel_mc_fit.pdf")

    # --------------------------------------------------------
    # Plot 3: Muon lifetime (decay time distribution)
    # --------------------------------------------------------
    fig3, ax3 = plt.subplots(figsize=(6, 4))

    rng = np.random.default_rng(123)
    decay_times = rng.exponential(TAU_MU, n_accepted)

    # Cut to trigger window
    dt_mask = (decay_times > 0.5) & (decay_times < 10)
    decay_cut = decay_times[dt_mask]
    print(f"  Lifetime events  : {len(decay_cut)} in 0.5-10 us window")

    t_bins = np.linspace(0.5, 10, 20)
    t_counts, t_edges = np.histogram(decay_cut, bins=t_bins)
    t_centers = 0.5 * (t_edges[:-1] + t_edges[1:])
    t_bw = t_edges[1] - t_edges[0]
    t_errors = np.sqrt(np.maximum(t_counts, 1))

    # Proper exponential fit with curve_fit
    def exp_model(t, A, tau):
        return A * np.exp(-t / tau)

    popt, pcov = curve_fit(exp_model, t_centers, t_counts,
                           p0=[10000, 2.2],
                           sigma=t_errors, absolute_sigma=True)
    perr = np.sqrt(np.diag(pcov))

    # Chi2 of the lifetime fit
    t_expected = exp_model(t_centers, *popt)
    t_chi2 = np.sum((t_counts - t_expected)**2 / t_expected)
    t_ndf = len(t_counts) - 2  # 2 fitted parameters (A, tau)

    print(f"  Lifetime fit     : tau = {popt[1]:.4f} +/- {perr[1]:.4f} us")
    print(f"  Lifetime chi2/ndf: {t_chi2:.1f}/{t_ndf} = {t_chi2/t_ndf:.2f}")
    print(f"  PDG value        : {TAU_MU} us")

    ax3.bar(t_centers, t_counts, width=t_bw * 0.9, alpha=0.4, color='green',
            edgecolor='darkgreen', label='MC data')
    ax3.errorbar(t_centers, t_counts, yerr=t_errors,
                 fmt='none', ecolor='darkgreen', capsize=2)

    t_fine = np.linspace(0.5, 10, 200)
    ax3.plot(t_fine, exp_model(t_fine, *popt), 'r-', lw=2,
             label=f'Fit: $\\tau_\\mu = {popt[1]:.2f} \\pm {perr[1]:.3f}\\;\\mu$s')

    ax3.set_xlabel(r'$\Delta t\;(\mu\mathrm{s})$', fontsize=12)
    ax3.set_ylabel(f'Events per {t_bw:.2f} $\\mu$s bin', fontsize=12)
    ax3.set_yscale('log')
    ax3.legend(fontsize=10)
    ax3.grid(True, alpha=0.3)
    fig3.tight_layout()
    fig3.savefig('muon_lifetime.pdf', dpi=300)
    print("  Saved: muon_lifetime.pdf")

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------
    print()
    print("=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"  Michel parameter : rho = {best_rho:.4f} +/- {rho_err:.4f}"
          f"  (true: {RHO_TRUE})")
    print(f"  Muon lifetime    : tau = {popt[1]:.4f} +/- {perr[1]:.4f} us"
          f"  (PDG: {TAU_MU})")
    print(f"  All plots saved as PDF.")
    print("=" * 60)
