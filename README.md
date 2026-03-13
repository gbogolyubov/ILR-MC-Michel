# BL4S 2026: How Does the Weak Force Break a Muon?

Monte Carlo simulation for our Beamline for Schools 2026 proposal, where we measure the Michel parameter ρ in muon decay at the CERN PS T9 beamline.

**Author(s):** G. Bogolyubov, X. Shen  
**School:** Institut Le Rosey, Rolle, Switzerland

## What it does

- Samples 40,000 muon decays from the Michel spectrum (ρ = 3/4) via rejection sampling
- Applies 12% Gaussian energy smearing to simulate detector resolution
- Fits the smeared spectrum via χ² minimisation to recover ρ, with uncertainty from Δχ² = 1
- Fits the muon lifetime from the decay time distribution using scipy curve_fit
- Produces publication-quality PDF plots

## Run
```
pip install numpy scipy matplotlib
python michel_mc.py
```

## Results
```
Michel parameter : rho = 0.7501 +/- 0.0097  (true: 0.75)
Muon lifetime    : tau = 2.1795 +/- 0.0150 us  (PDG: 2.1970)
```

## References

- L. Michel, Proc. Phys. Soc. A 63, 514 (1950)
- TWIST Collaboration, Phys. Rev. D 85, 092013 (2012)
- PDG Review of Particle Physics (2022)
