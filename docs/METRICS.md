# Metrics and formulas

All the metrics of the diagnostics, with the formula, the meaning of the values, and where the code is.
Paths are relative to `src/aifs_lens/steps/`.

Notation:
- `a_ij`: attention weight from query node `i` (edge destination) to source node `j` (the key).
  For each `i`, `sum_j a_ij = 1`. In this file, "target" in the metric names means the source node `j`.
- Shapes: a per-`i` metric (entropy, target distance) has one value for each query node.
  A column sum `c_j = sum_i a_ij` has one value for each source node. The hub share is one number per head.
- `K_i`: number of source nodes of `i` (the number of edges that end at `i`).
- `x`: state (normalised units). `x_t`: input state. `x̂`: normal forecast. `x̂ᶜ`: forecast with one change.
  `a`: analysis at the forecast time (the truth).
- `mean_A(.)`: mean over the grid points, area-weighted (as in the training loss).
- `d(i, j)`: great-circle distance in km.
- "Median over the variables": the tables and plots give the median over the prognostic variables.

---

## 1. Attention weights (encoder, decoder)

Same definitions in the two mappers, so they can be compared.
Code: `metrics.py` (`mapper_measures`, `per_node_attention_entropy`), `mappers.py` (`head_measures`).

| Metric | Formula | Values |
|---|---|---|
| Entropy (one point) | `H_i = -sum_j a_ij log a_ij` (nats) | 0: all weight on one target. `log K_i`: equal weights. |
| Normalised entropy | `H_i / log K_i`, mean over the points (points with `K_i = 1` left out) | 1: equal weights. 0: one target. |
| Hub share | `k / n`: sort the column sums `c_j = sum_i a_ij` from the largest; `k` = smallest number of columns whose sum is at least half of `sum_j c_j`; `n` = number of source nodes. One number per head: how concentrated the head is. | The equal-weights value comes from the graph (encoder 0.335, decoder 0.450, the same for all the heads of a block), so the steps also give `hub share / hub share(equal weights)`: 1 = no hubs beyond the graph. Small: a few nodes get half of all the weight. |
| Largest column sum | `max_j c_j` | 1: equal weights. |
| Target distance | `D_i = sum_j a_ij d(i, j)`, mean over `i` | km |
| Target distance ratio | `mean D_i / mean D_i(equal weights)` | < 1: the head prefers near targets. |
| Dirichlet energy among the targets | `E_i = sum_j a_ij |x_j - m_i|^2 / C`, `m_i = sum_j a_ij x_j`, `C` = number of channels | The weighted spread of the target values. |
| Dirichlet energy ratio | `mean[E_i / (1 - sum_j a_ij^2)] / mean[same, equal weights]` | < 1: the head picks targets that are alike. The factor `1 - sum a²` removes the effect of only having unequal weights. |
| Hub ratio (one node, one head) | `r_j = c_j / c_j^eq`, `c_j^eq = sum_i 1/K_i` over the queries `i` that read `j` (the weight `j` gets with equal weights; it depends only on the graph, the same for all heads, and changes from node to node) | 1: no preference. > 1: preferred. > 10: a hub. |
| Hub (one node) | hub ratio > 10 (`HUB_RATIO`) in at least one head | The one rule for "a hub" in all the steps. |
| Hub map | `log2 r_j` for each source node `j`, one map per head | 0: no preference. > 3.3 (r > 10): a hub. The panel title gives the hub share, / equal and the number of hubs. |

Notes:
- The entropy maps of the encoder show `H_i / log K_i`, because `K_i` changes with the latitude.
  The decoder has `K_i = 3` for every point, so raw and normalised are the same up to a factor.

## 2. Geometry tests (fixed weights)

The real weights are replaced by weights that depend only on the geometry. The forecast is run again and the
error ratio (section 4) is measured.

| Test | Weights used | Code |
|---|---|---|
| Equal weights | `a_ij = 1 / K_i` | `forecast.py`, `hooks.py` (`mapper_change`) |
| Distance-only | mean of the real weights over the edges with the same distance | `mappers.py` (`geometry_vs_content`) |
| Position-only | mean of the real weights over the edges with the same place east/north of the node | same |

Error ratio ≈ 1: the geometry is enough; the weights do not need the weather.

## 3. Parts of a mapper output

Code: `mappers.py` (`part_maps`), `mapper_paths.py` (`MapperFunction.parts`).
The output at a node is `P m + P r + b + t + MLP`: `m` the weighted messages of the sources, `r` the self term,
`P` the output projection, `b` its bias, `t` the point embedding.

| Metric | Formula | Values |
|---|---|---|
| Size of a part | `|part| / |output|` at each node | Small: the part adds little. |
| Cosine of two parts | `cos(part_1, part_2)` at each node | 1: the same direction. -1: they cancel. |

## 4. Forecast tests

Code: `forecast.py`. All MSEs are area-weighted, per variable, then the median over the variables.

| Metric | Formula | Values |
|---|---|---|
| Skill | `MSE(x̂ᶜ - a) / MSE(x_t - a)` | 1: as good as persistence. Lower is better. Normal 6 h forecast ≈ 0.08. |
| Error ratio | `MSE(x̂ᶜ - a) / MSE(x̂ - a)` | 1: the change has no effect. 2: twice the error. |
| RMSE ratio | `sqrt(median skill(x̂ᶜ) / median skill(x̂))`, median over the prognostic variables | 1: no effect. The bars of the heads-removed figures. |
| MSE ratio (per variable) | `skill(x̂ᶜ) / skill(x̂)` for each variable | 1: no effect. The upper heat map of the removed figures. |
| Added error (per variable) | `skill(x̂ᶜ) - skill(x̂)` for each variable | In units of the real 6-h change: 1 = the added error is as large as the change. Does not inflate the variables with a small normal error. |
| Correlation of the change | `corr(x̂ᶜ - x_t, x̂ - x_t)` (anomaly correlation, area-weighted) | 1: the forecast change is unchanged. |
| Random control | the same change size at each node, in a random direction (`hooks.matched_random`) | Shows if an effect comes from *which* part was changed, or only from the change size. |
| First step only | the change only in the first 6 h step of a rollout | If the error decays: the part is needed at every step. |

Changes that are tested (encoder and decoder): a head held at its mean over the nodes ("removed"), the
smallest or largest heads removed together, all heads at their mean, the node MLP at its mean over the nodes (alone and with all heads at their mean), equal /
distance-only / position-only weights, learned numbers removed, the T - 6 h input set to T.

Limit: "skipped" removes a part completely. The next layer then gets a state in a form that it does not
expect, so the error of a full skip can be too large.

## 5. Scales (spectra)

Code: `rollout.py` (`_Spectra`, `_medium_range`), with `utils/sht.py`.

| Metric | Formula | Values |
|---|---|---|
| Power spectrum | spherical harmonic transform, power `P(l)` by total wave number `l` | wavelength ≈ 40 000 km / `l` |
