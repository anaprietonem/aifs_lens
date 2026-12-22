# Metrics

All the metrics of the repo (from docs/METRICS.md; edit that file, not this one).

| Section | Metric | Formula | Values / code |
|---|---|---|---|
| Attention weights (encoder, decoder) | Entropy (one point) | `H_i = -sum_j a_ij log a_ij` (nats) | 0: all weight on one target. `log K_i`: equal weights. |
| Attention weights (encoder, decoder) | Normalised entropy | `H_i / log K_i`, mean over the points (points with `K_i = 1` left out) | 1: equal weights. 0: one target. |
| Attention weights (encoder, decoder) | Hub share | `k / n`: sort the column sums `c_j = sum_i a_ij` from the largest; `k` = smallest number of columns whose sum is at least half of `sum_j c_j`; `n` = number of source nodes. One number per head: how concentrated the head is. | The equal-weights value comes from the graph (encoder 0.335, decoder 0.450, the same for all the heads of a block), so the steps also give `hub share / hub share(equal weights)`: 1 = no hubs beyond the graph. Small: a few nodes get half of all the weight. |
| Attention weights (encoder, decoder) | Largest column sum | `max_j c_j` | 1: equal weights. |
| Attention weights (encoder, decoder) | Target distance | `D_i = sum_j a_ij d(i, j)`, mean over `i` | km |
| Attention weights (encoder, decoder) | Target distance ratio | `mean D_i / mean D_i(equal weights)` | < 1: the head prefers near targets. |
| Attention weights (encoder, decoder) | Dirichlet energy among the targets | `E_i = sum_j a_ij | x_j - m_i ^2 / C`, `m_i = sum_j a_ij x_j`, `C` = number of channels The weighted spread of the target values. |
| Attention weights (encoder, decoder) | Dirichlet energy ratio | `mean[E_i / (1 - sum_j a_ij^2)] / mean[same, equal weights]` | < 1: the head picks targets that are alike. The factor `1 - sum a²` removes the effect of only having unequal weights. |
| Attention weights (encoder, decoder) | Hub ratio (one node, one head) | `r_j = c_j / c_j^eq`, `c_j^eq = sum_i 1/K_i` over the queries `i` that read `j` (the weight `j` gets with equal weights; it depends only on the graph, the same for all heads, and changes from node to node) | 1: no preference. > 1: preferred. > 10: a hub. |
| Attention weights (encoder, decoder) | Hub (one node) | hub ratio > 10 (`HUB_RATIO`) in at least one head | The one rule for "a hub" in all the steps. |
| Attention weights (encoder, decoder) | Hub map | `log2 r_j` for each source node `j`, one map per head | 0: no preference. > 3.3 (r > 10): a hub. The panel title gives the hub share, / equal and the number of hubs. |
| Geometry tests (fixed weights) | Equal weights | `a_ij = 1 / K_i` | `forecast.py`, `hooks.py` (`mapper_change`) |
| Geometry tests (fixed weights) | Distance-only | mean of the real weights over the edges with the same distance | `mappers.py` (`geometry_vs_content`) |
| Geometry tests (fixed weights) | Position-only | mean of the real weights over the edges with the same place east/north of the node | same |
| Parts of a mapper output | Size of a part | ` | part / output ` at each node Small: the part adds little. |
| Parts of a mapper output | Cosine of two parts | `cos(part_1, part_2)` at each node | 1: the same direction. -1: they cancel. |
| Forecast tests | Skill | `MSE(x̂ᶜ - a) / MSE(x_t - a)` | 1: as good as persistence. Lower is better. Normal 6 h forecast ≈ 0.08. |
| Forecast tests | Error ratio | `MSE(x̂ᶜ - a) / MSE(x̂ - a)` | 1: the change has no effect. 2: twice the error. |
| Forecast tests | RMSE ratio | `sqrt(median skill(x̂ᶜ) / median skill(x̂))`, median over the prognostic variables | 1: no effect. The bars of the heads-removed figures. |
| Forecast tests | MSE ratio (per variable) | `skill(x̂ᶜ) / skill(x̂)` for each variable | 1: no effect. The upper heat map of the removed figures. |
| Forecast tests | Added error (per variable) | `skill(x̂ᶜ) - skill(x̂)` for each variable | In units of the real 6-h change: 1 = the added error is as large as the change. Does not inflate the variables with a small normal error. |
| Forecast tests | Correlation of the change | `corr(x̂ᶜ - x_t, x̂ - x_t)` (anomaly correlation, area-weighted) | 1: the forecast change is unchanged. |
| Forecast tests | Random control | the same change size at each node, in a random direction (`hooks.matched_random`) | Shows if an effect comes from *which* part was changed, or only from the change size. |
| Forecast tests | First step only | the change only in the first 6 h step of a rollout | If the error decays: the part is needed at every step. |
| Scales (spectra) | Power spectrum | spherical harmonic transform, power `P(l)` by total wave number `l` | wavelength ≈ 40 000 km / `l` |
