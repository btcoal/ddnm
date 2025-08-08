## DDNM Implementation TODOs

A lightweight roadmap of remaining tasks to move from a minimal demo to a complete, paper-aligned toolkit.

### Core modeling
- [ ] Full one-step recoupling per Appendix B
  - [ ] Include state-uncertainty terms: $R_{j\phi}$, $R_{j\gamma}$, $R_{j\phi\gamma}$
  - [ ] Incorporate degrees of freedom and $u_{jt}$ term in $q_{jt}$
  - [ ] Option to return Student‑t predictive details per series
- [ ] Model space and selection
  - [ ] Generate candidate models per series (parent sets, lags, $\delta$, $\beta$)
  - [ ] Maintain per-model DLM states and predictive log-likelihoods (Student‑$t$)
  - [ ] Power discount $\alpha$ updates; track and persist weights
  - [ ] Model-averaged univariate forecasts to feed recoupling
- [ ] Multi-step forecasting
  - [ ] Implement `simulate_paths(k, n_sims, …)` with triangular sampling
  - [ ] Optional state/variance evolution under ($\delta$, $\beta$)
  - [ ] Validate $k=1$ MC moments ≈ analytic ($f$, $Q$)

### Predictors, filtering, structure
- [ ] Predictors for lags > 0 (alignment/warm-up trimming)
- [ ] Optional exogenous regressors (static or time-varying)
- [ ] Structure helpers (chain, banded, sector-based parents)
- [ ] Optional heuristic/learned ordering/parent discovery

### Portfolio
- [ ] Constrained optimization (no-short/box), turnover, costs
- [ ] Regularization; CVXPY backend with fallbacks

### Data utilities
- [ ] Returns/log-returns transforms, scaling/standardization
- [ ] Rolling train/validation splits and evaluation helpers

### Testing and validation
- [ ] Numerical tests for Appendix B recoupling with R-terms
- [ ] End-to-end model-selection test on tiny system
- [ ] Multi-step simulation tests; reproducibility via seeds
- [ ] Performance smoke (≈100 series × T≈1000) with timing budget

### Docs and ergonomics
- [ ] Docstrings and API examples for all public functions
- [ ] CLI/runner for CSV→forecast pipeline
- [ ] Save/load fitted states and configurations
- [ ] Logging and config handling; reproducible seeds

### Performance/stability
- [ ] Conditioning/regularization for covariances; pinv vs inv
- [ ] Vectorization opportunities and basic profiling

---

Notes
- Current status: minimal pipeline works (filter → one-step recoupling) with tests.
- Priorities: Full Appendix B recoupling; model selection; multi-step simulation.
