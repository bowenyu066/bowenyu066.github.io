---
title: "Probing Non-Equilibrium Grain Boundary Dynamics with XPCS and Domain-Adaptive Machine Learning"
authors: "Mouyang Cheng†,*, Bowen Yu†, Chu-Liang Fu, Nina Andrejevic, Matthias T. Agne, Riley Hanus, Qiwei Wan, Nathan C. Drucker, Thanh Nguyen, Andrei Fluerasu, Lutz Wiegart, Xiaoqian M Chen, Daniel Pajerowski, Yongqiang Cheng, Joshua J Turner, G. Jeffrey Snyder, and Mingda Li*"
authorNote: "† Equal contribution. * Corresponding author."
image: "/images/publications/XPCS-GB-Dynamics.png"
imageAlt: "Integrated workflow for XPCS, theory, and domain-adaptive machine learning in grain-boundary dynamics"
summary: "Pairing X-ray photon correlation spectroscopy (XPCS) with semi-supervised domain adaptation to quantify slow, non-equilibrium grain-boundary dynamics in nanocrystalline silicon"
arxivDate: 2026-05-12
status: "In review"
arxivUrl: "https://arxiv.org/abs/2605.12194"
paperUrl: "https://arxiv.org/abs/2605.12194"
highlighted: true
highlightOrder: 1
---

Grain-boundary motion shapes the stability, mechanics, and functional response of nanocrystalline materials, but its slow non-equilibrium dynamics are difficult to measure directly. In this work, we establish X-ray photon correlation spectroscopy (XPCS) as a route to probe these dynamics through two-time correlation maps measured from nanocrystalline silicon. We combine temperature- and grain-size-dependent XPCS experiments with continuum simulations of diffusion and curvature-driven grain-boundary migration. The resulting maps reveal departures from time-translation invariance, showing that grain-boundary relaxation can remain far from equilibrium over experimental timescales. To extract quantitative kinetic parameters from noisy experimental fluctuation maps, we introduce a semi-supervised domain-adaptive learning framework. By aligning simulated and experimental XPCS representations, we infer physical parameters including bulk diffusivity, grain-boundary stiffness, and effective grain-boundary concentration from unlabeled experimental measurements.

## My Contribution

I led the machine learning work and designed the loss functions and representation alignment that let the model infer grain boundary kinetics from unlabeled experimental XPCS data.
