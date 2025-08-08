Perfect. Here’s your **fully revised `ddm-implementation.md`** with the four refinements integrated inline, plus **worked numeric examples** for both model-probability updates and one-step recoupling so you (or an agent) can test the logic immediately.

---

# Implementation Plan for Dynamic Dependence Network Models (DDNM)

This plan outlines a **clear, minimal, research-oriented** Python implementation of DDNMs (Dynamic Dependence Network Models) as described by Zhao, Xie, and West (2016). The focus is on code clarity and core model logic over optimization, using standard libraries like **NumPy**, **pandas**, **SciPy**, **matplotlib**, etc.
The input data is assumed to be a pandas DataFrame (time index × series columns), with an initial scale of 20–100 time series.

---

## Notation Mapping to the Paper

To allow direct cross-checking with equations in the paper, code variable names will be explicitly mapped to the symbols used in Zhao et al.:

| **Code Variable**       | **Paper Symbol**  | **Meaning**                                                                        |
| ----------------------- | ----------------- | ---------------------------------------------------------------------------------- |
| `coef_mean`             | $m_{j,t}$         | Posterior mean vector of state parameters $\theta_{jt}$ for series $j$ at time $t$ |
| `coef_cov`              | $C_{j,t}$         | Posterior covariance matrix of state parameters                                    |
| `obs_var`               | $s_{j,t}$         | Posterior residual variance estimate, i.e. $1/\lambda_{jt}$                        |
| `discount_factor_state` | $\delta_j$        | State evolution discount factor                                                    |
| `discount_factor_vol`   | $\beta_j$         | Volatility discount factor                                                         |
| `forecast_mean`         | $f_{jt}$          | One-step-ahead forecast mean for series $j$                                        |
| `forecast_var`          | $q_{jt}$          | One-step-ahead forecast variance                                                   |
| `parents[series]`       | $pa(j)$           | Set of contemporaneous parent series indices                                       |
| `model_probabilities`   | $p(M_j \mid D_t)$ | Posterior model probabilities for series $j$ at time $t$                           |
| `power_discount`        | $\alpha$          | Power discount factor for model probabilities                                      |

---

## Project Structure

```plaintext
ddnm_project/
├── ddnm/                   # Package for DDNM model code
│   ├── __init__.py
│   ├── structure.py        # Triangular MDM structure (network of parents)
│   ├── dlm_filter.py       # Discounted Dynamic Linear Model filtering
│   ├── tvar_model.py       # Time-varying autoregressive model components
│   ├── model_select.py     # Bayesian model selection (parent sets, lags, discounts)
│   ├── forecasting.py      # Forecasting (1-step analytic recoupling & multi-step simulation)
│   ├── portfolio.py        # Portfolio optimization using forecast outputs
│   └── utils.py            # Shared utilities (data prep, math helpers)
├── tests/                  # Unit tests for each component
└── examples/
    └── demo_notebook.ipynb # End-to-end usage demo
```

---

## Data Flow Diagram

```
      ┌─────────────────────────────┐
      │ Raw Time Series DataFrame   │
      └───────────────┬─────────────┘
                      │
             ┌────────▼────────┐
             │ structure.py    │   Defines $pa(j)$, ordering
             └────────┬────────┘
                      │
             ┌────────▼────────┐
             │ tvar_model.py   │   Builds predictors (intercept, lags, parents)
             └────────┬────────┘
                      │
             ┌────────▼────────┐
             │ dlm_filter.py   │   Updates $m_{j,t}$, $C_{j,t}$, $s_{j,t}$
             └────────┬────────┘
          ┌───────────┴───────────┐
          │                       │
┌─────────▼─────────┐    ┌────────▼─────────┐
│ model_select.py    │    │ forecasting.py   │
│ Updates $p(M_j)$   │    │ 1-step recoupling│
│ with $\alpha$      │    │ & k-step MC      │
└─────────┬──────────┘    └────────┬─────────┘
          │                        │
          └───────────┬────────────┘
                      ▼
              portfolio.py   Optimizes weights from forecast mean & cov
```

---

## 1. Triangular MDM Structure (`structure.py`)

**Purpose:** Represent the **multiregression dynamic model (MDM)** structure – a DAG defining contemporaneous dependencies $pa(j)$ consistent with a triangular ordering.

**Key Functions:**

```python
define_structure(order: list, parents: dict) -> dict
get_parents(series: str) -> list
```

* Validates acyclicity and ordering (no parent index ≥ child index in order).
* Returns dictionary mapping each series → its parent list.

**Validation Tests:** reject cycles; reject ordering violations; confirm small known structures.

---

## 2. Discounted Dynamic Linear Model Filtering (`dlm_filter.py`)

**Purpose:** Sequential Bayesian update for each univariate series $j$:

* State $\theta_{jt}$ includes intercept, AR lags, and parent coefficients.
* Observation variance $1/\lambda_{jt}$ updated via volatility discount $\beta_j$.
* State covariance inflated via state discount $\delta_j$.

**Key Functions:**

```python
init_dlm_state(series_name, n_coeff, init_mean, init_cov) -> dict
dlm_filter_step(series_name, state, observation, predictors, δ, β) -> tuple
filter_series(data: pd.Series, predictors_matrix: pd.DataFrame, init_state, δ, β) -> list
```

* Direct mapping to Appendix A (A1–A4).

**Validation:** simulate AR(1)/regression; vary $\delta_j$ to see adaptation speed.

---

## 3. Time-Varying Autoregressive Components (`tvar_model.py`)

**Purpose:** Extend predictors to include own lags up to $p_{j\lambda}$.

**Key Function:**

```python
make_predictors_matrix(data: DataFrame, structure: dict, p: int) -> dict[DataFrame]
```

* Adds intercept, own lags $y_{j,t-1},\dots,y_{j,t-p}$, and contemporaneous parents’ $y_{i,t}$.

**Validation:** AR-only recovers autocorrelation; ensure lag alignment at start.

---

## 4. Bayesian Model Selection with Power Discounting (`model_select.py`)

**Purpose:** Maintain and update posterior probabilities $p(M_j\mid D_t)$ over discrete candidate models $M_j$ differing in $pa(j)$, $p_{j\lambda}$, and $(\delta_j,\beta_j)$.

**Key Functions:**

```python
generate_model_space(...)
init_model_probabilities(...)
update_model_probabilities(..., α)
model_averaged_forecast(...)
```

### Worked Numeric Example — Model Probability Update (Single Series)

**Setup (minimal model space):**

* Two candidate models $i\in\{1,2\}$ for series $j$.
* Prior weights: $w_1^{(t-1)} = w_2^{(t-1)} = 0.5$.
* Observation at time $t$: $y_t = 0.20$.
* Power discount: $\alpha = 0.98$.

**Model 1:** $\mu_1=0.10,\ q_1=0.04$ (sd $=0.2$)
**Model 2:** $\mu_2=0.05,\ q_2=0.05$ (sd $\approx 0.2236$)

Assume Gaussian predictive likelihoods:

$$
L_i = \frac{1}{\sqrt{2\pi q_i}} \exp\!\left(-\frac{(y_t-\mu_i)^2}{2q_i}\right).
$$

Compute:

* $L_1 \approx \frac{1}{\sqrt{2\pi\cdot 0.04}} \exp\!\big(-\frac{(0.2-0.1)^2}{2\cdot 0.04}\big)$
  $= \frac{1}{0.5013}\exp(-0.125) \approx 1.9947 \times 0.8825 \approx 1.760.$
* $L_2 \approx \frac{1}{\sqrt{2\pi\cdot 0.05}} \exp\!\big(-\frac{(0.2-0.05)^2}{2\cdot 0.05}\big)$
  $= \frac{1}{0.5605}\exp(-0.225) \approx 1.783 \times 0.7985 \approx 1.422.$

Power-discounted update (eq. (9) in paper):

$$
w_i^{(t)} \propto \big(w_i^{(t-1)}\big)^\alpha \cdot L_i^\alpha,\quad
\sum_i w_i^{(t)}=1.
$$

Since both priors are equal, $(0.5)^\alpha$ cancels. Use $L_i^\alpha$:

* $\log L_1 = 0.5653 \Rightarrow (\log L_1) \alpha \approx 0.5540 \Rightarrow L_1^\alpha \approx e^{0.5540}=1.740.$
* $\log L_2 = 0.3520 \Rightarrow (\log L_2) \alpha \approx 0.3450 \Rightarrow L_2^\alpha \approx e^{0.3450}=1.412.$

Normalize:

$$
w_1^{(t)}=\frac{1.740}{1.740+1.412}\approx 0.552,\quad
w_2^{(t)}\approx 0.448.
$$

**Model-averaged forecast:**
$\displaystyle f_{jt}=\sum_i w_i^{(t)}\mu_i \approx 0.552\cdot 0.10 + 0.448\cdot 0.05 = 0.0776.$
$\displaystyle q_{jt}=\sum_i w_i^{(t)}\big(q_i+\mu_i^2\big) - f_{jt}^2 \approx 0.552(0.04+0.01) + 0.448(0.05+0.0025) - 0.0776^2 \approx 0.0432.$

This is the exact calculation your `update_model_probabilities` and `model_averaged_forecast` should reproduce.

---

## 5. One-Step Forecast Recoupling (`forecasting.py`)

**Purpose:** Combine univariate forecasts into joint $(\mathbf{f}_t,Q_t)$ analytically (Appendix B).

**Recoupling Formula (Appendix B.1, mapped to code):**

1. For $j = m$:

$$
f_{mt} = f_{mt}(\varnothing), \quad Q_{m,m,t} = q_{mt}.
$$

2. For $j = m-1,\dots,1$:

$$
f_{jt} = x_{jt}^\top a_{j\phi,t} + f_{pa(j),t}^\top a_{j\gamma,t},
$$

$$
q_{jt} = \frac{(s_{j,t-1} + u_{jt})r_{jt}}{r_{jt} - 2} + a_{j\gamma,t}^\top Q_{pa(j),t}\, a_{j\gamma,t},
$$

with

$$
u_{jt} = f_{pa(j),t}^\top R_{j\gamma,t} f_{pa(j),t} + \mathrm{tr}\!\big(R_{j\gamma,t} Q_{pa(j),t}\big)
+ 2x_{jt}^\top R_{j\phi\gamma,t} f_{pa(j),t} + x_{jt}^\top R_{j\phi,t} x_{jt}.
$$

Cross-covariances (fill $Q_t$ row/col $j$ accordingly):

$$
\mathrm{Cov}(y_{jt},y_{h,t}\mid D_{t-1}) = Q_{j+1:m,t}\, a_{j+1:m,\gamma,t}.
$$

### Worked Numeric Example — One-Step Recoupling (3-Series Triangular System)

**Order:** $(1,2,3)$.
**Parents:** $pa(1)=\varnothing$, $pa(2)=\{1\}$, $pa(3)=\{1,2\}$.
Interpretation (triangular regression form with independent residuals $e_j$):

$$
\begin{aligned}
y_1 &= e_1, \quad &\mathrm{Var}(e_1)=s_1,\\
y_2 &= a_{21} y_1 + e_2, \quad &\mathrm{Var}(e_2)=s_2,\\
y_3 &= a_{31} y_1 + a_{32} y_2 + e_3, \quad &\mathrm{Var}(e_3)=s_3.
\end{aligned}
$$

**Choose numbers (simple, consistent):**

* $a_{21}=0.5,\ a_{31}=0.3,\ a_{32}=0.2.$
* $ \mathrm{Var}(y_1) = q_{1}=0.04$ (sd $=0.2$). Thus $s_1=0.04$.
* Set $s_2=0.01$ so $ \mathrm{Var}(y_2) = a_{21}^2 q_1 + s_2 = 0.25\cdot 0.04 + 0.01 = 0.02.$
* Set $s_3=0.02$.

**Means (take simple nonzero):**
Let $E[y_1]=f_1=0.10$. Then

$$
f_2 = a_{21} f_1 = 0.5 \cdot 0.10 = 0.05, \quad
f_3 = a_{31} f_1 + a_{32} f_2 = 0.3\cdot 0.10 + 0.2\cdot 0.05 = 0.04.
$$

So $\mathbf{f}_t = (0.10,\ 0.05,\ 0.04)^\top$.

**Covariances:**

$$
\begin{aligned}
\mathrm{Cov}(y_2,y_1) &= a_{21}\,\mathrm{Var}(y_1) = 0.5 \cdot 0.04 = 0.02,\\
\mathrm{Cov}(y_3,y_1) &= a_{31}\,\mathrm{Var}(y_1) + a_{32}\,\mathrm{Cov}(y_2,y_1)
= 0.3\cdot 0.04 + 0.2\cdot 0.02 = 0.016,\\
\mathrm{Cov}(y_3,y_2) &= a_{31}\,\mathrm{Cov}(y_1,y_2) + a_{32}\,\mathrm{Var}(y_2)
= 0.3\cdot 0.02 + 0.2\cdot 0.02 = 0.010.
\end{aligned}
$$

**Variances:**

$$
\begin{aligned}
\mathrm{Var}(y_1) &= 0.04,\\
\mathrm{Var}(y_2) &= 0.02\quad(\text{checked above}),\\
\mathrm{Var}(y_3)
&= a_{31}^2 \mathrm{Var}(y_1) + a_{32}^2 \mathrm{Var}(y_2)
 + 2 a_{31} a_{32}\,\mathrm{Cov}(y_1,y_2) + s_3 \\
&= 0.09\cdot 0.04 + 0.04\cdot 0.02 + 2\cdot 0.3\cdot 0.2\cdot 0.02 + 0.02 \\
&= 0.0036 + 0.0008 + 0.0024 + 0.02 = 0.0268.
\end{aligned}
$$

**Assemble $Q_t$:**

$$
Q_t =
\begin{pmatrix}
0.0400 & 0.0200 & 0.0160 \\
0.0200 & 0.0200 & 0.0100 \\
0.0160 & 0.0100 & 0.0268
\end{pmatrix}.
$$

Your `recouple_one_step` should reproduce $\mathbf{f}_t=(0.10,0.05,0.04)$ and the matrix above when passed the same triangular coefficients and univariate variances.

**Notes for code mapping:**

* In a full DDNM, $a_{j\gamma,t}$ are the (posterior mean) contemporaneous coefficients and $q_j$ the one-step variances from the DLMs; the example above corresponds to using those means and assuming independent residuals consistent with the triangular structure (the Appendix B recursion handles the general case with $R$-terms).

---

## 6. Multi-Step Forecasting via Monte Carlo (`forecasting.py`)

**Purpose:** For $k>1$, simulate paths forward using DDNM generative structure, as per Appendix C.2.

**Key Function:**

```python
simulate_paths(k, n_sims, structure, final_states, model_probabilities) -> np.ndarray
```

* For each step: simulate series in order using current simulated parent values and lagged self-values.
* Optionally evolve $\theta_{jt}$ stochastically using $\delta_j,\beta_j$.

**Validation:** for $k=1$, Monte Carlo moments match analytic $(\mathbf{f}_t,Q_t)$; deterministic settings yield identical paths.

---

## 7. Portfolio Optimization (`portfolio.py`)

**Purpose:** Use $(\mathbf{f}_t,Q_t)$ for mean–variance optimization.

**Key Functions:**

```python
markowitz_weights(mean, cov, target_return=None, allow_short=True) -> np.ndarray
portfolio_metrics(weights, mean, cov) -> dict
optimize_portfolio(mean, cov, strategy="min_variance", **kwargs) -> np.ndarray
```

* Strategies: min variance, target return, max Sharpe.
* Closed form (unconstrained) or QP (constrained).

**Validation:** symmetric assets → equal weights; single high-return asset → heavy allocation.

---

## 8. Integration & Testing

* **Synthetic End-to-End:** Known structure and parameters → check recovery, forecast accuracy, recoupled covariances, portfolio behavior.
* **Case Study Check:** Run on a small financial subset; sanity-check RMSEs, covariance stability, and weights.
* **Stress Test:** N=100 series × T≈1000 runs in reasonable time; all intermediates inspectable.

---

**Sources (for reference):**

* Zhao, Xie, and West (2016). *Dynamic dependence networks: Financial time series forecasting and portfolio decisions.*
* West & Harrison (1997). *Bayesian Forecasting and Dynamic Models* (2nd ed.).
* Markowitz, H. (1952). *Portfolio selection.* Journal of Finance.

---

## Quickstart

### Using Conda

1. Create and activate the environment:

```
conda env create -f environment.yml
conda activate ddnm
```

2. Run tests:

```
pytest -q
```

3. Example notebook:

Open `examples/ddnm_example.ipynb`, set `csv_path` to your data, and run all cells to produce a joint one-step forecast `(f, Q)` and an optional portfolio.

### Minimal programmatic usage

```python
import pandas as pd
from ddnm.forecasting import fit_filter_all_series, one_step_joint_forecast

data = pd.read_csv('your_timeseries.csv').dropna()
order = list(data.columns)
parents = {order[0]: []}
for i in range(1, len(order)):
    parents[order[i]] = [order[i-1]]

states = fit_filter_all_series(
    data=data,
    order=order,
    parents_by_series=parents,
    num_lags=0,
    state_discount=0.98,
    vol_discount=0.98,
)

f, Q = one_step_joint_forecast(
    data=data,
    order=order,
    parents_by_series=parents,
    states=states,
    num_lags=0,
)
```

See `IMPLEMENTATION_TODO.md` for remaining features and roadmap.