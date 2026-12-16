# Metrics and formulas

All the metrics of the diagnostics, with the formula, the meaning of the values, and where the code is.
Paths are relative to `src/aifs_jlens/diagnostics/`.

Notation:
- `a_ij`: attention weight from query node `i` (edge destination) to source node `j` (the key).
  For each `i`, `sum_j a_ij = 1`. In this file, "target" in the metric names means the source node `j`.
- Shapes: a per-`i` metric (entropy, target distance) has one value for each query node.
  A column sum `c_j = sum_i a_ij` has one value for each source node. The hub share is one number per head.
- `K_i`: number of source nodes of `i` (mapper: number of edges; processor: window, 2241 nodes).
- `x`: state (normalised units). `x_t`: input state. `x̂`: normal forecast. `x̂ᶜ`: forecast with one change.
  `a`: analysis at the forecast time (the truth).
- `mean_A(.)`: mean over the grid points, area-weighted (as in the training loss).
- `d(i, j)`: great-circle distance in km.
- "Median over the variables": the tables and plots give the median over the prognostic variables.

---

## 1. Attention weights (encoder, processor, decoder)

Same definitions in the three blocks, so the blocks can be compared.
Code: `metrics.py` (`mapper_measures`, `per_layer_attention_diagnostics`, `per_node_attention_entropy`).

| Metric | Formula | Values |
|---|---|---|
| Entropy (one point) | `H_i = -sum_j a_ij log a_ij` (nats) | 0: all weight on one target. `log K_i`: equal weights. |
| Normalised entropy | `H_i / log K_i`, mean over the points (points with `K_i = 1` left out) | 1: equal weights. 0: one target. |
| Hub share | `k / n`: sort the column sums `c_j = sum_i a_ij` from the largest; `k` = smallest number of columns whose sum is at least half of `sum_j c_j`; `n` = number of source nodes. One number per head: how concentrated the head is. | Processor: ~0.5 with equal weights. Mappers: the equal-weights value comes from the graph (encoder 0.335, decoder 0.450, the same for all the heads of a block), so the mappers also give `hub share / hub share(equal weights)`: 1 = no hubs beyond the graph. Small: a few nodes get half of all the weight. |
| Largest column sum | `max_j c_j` | 1: equal weights. |
| Target distance | `D_i = sum_j a_ij d(i, j)`, mean over `i` | km |
| Target distance ratio | `mean D_i / mean D_i(equal weights)` | < 1: the head prefers near targets. |
| Dirichlet energy among the targets | `E_i = sum_j a_ij |x_j - m_i|^2 / C`, `m_i = sum_j a_ij x_j`, `C` = number of channels | The weighted spread of the target values. |
| Dirichlet energy ratio | `mean[E_i / (1 - sum_j a_ij^2)] / mean[same, equal weights]` | < 1: the head picks targets that are alike. The factor `1 - sum a²` removes the effect of only having unequal weights. |
| Hub ratio (one node, one head) | `r_j = c_j / c_j^eq`, `c_j^eq = sum_i 1/K_i` over the queries `i` that read `j` (the weight `j` gets with equal weights; it depends only on the graph or window, the same for all heads). Processor: `c_j^eq` ~ 1 (smaller only at the ends of the node list). Mappers: it changes from node to node (number of readers and their `K_i`). | 1: no preference. > 1: preferred. > 10: a hub. |
| Hub (one node) | hub ratio > 10 (HUB_RATIO): of one head; of a layer or block: in at least one head (`max_h r_j > 10`) | The one rule for "a hub" in all the steps (hub_influence, hub_sharing, hub_local, sink_check, o96_layers, hubs_vs_sinks, the counts in the logs and map titles). hub_sharing: the hubs that a node reads = the hubs (this rule) in its window to which it gives more than the equal weight. Until 2026-11-12 sink_check used the raw column sum > 10 and hub_sharing a weight > 10 x equal for each query. Until 2026-11 hub_influence, hub_sharing and o96_layers used the top 1 % (or top 10) of the nodes instead; processor_hub_influence_top1pct.png keeps that rule for comparison. |
| Hub map | `log2 r_j` for each source node `j`, one map per head (processor by layer: of the mean over the heads) | 0: no preference. > 3.3 (r > 10): a hub. The panel title gives the hub share (mappers: also / equal and the number of hubs). |

Notes:
- The entropy maps of the encoder show `H_i / log K_i`, because `K_i` changes with the latitude.
  The decoder has `K_i = 3` for every point, so raw and normalised are the same up to a factor.
- Processor: only the centre row of a captured window has its real window; the other rows are an approximation.

## 2. Geometry tests (fixed weights)

The real weights are replaced by weights that depend only on the geometry. The forecast is run again and the
error ratio (section 4) is measured.

| Test | Weights used | Code |
|---|---|---|
| Equal weights | `a_ij = 1 / K_i` | `forecast.py`, `hooks.py` (`mapper_change`) |
| Distance-only | mean of the real weights over the edges with the same distance | `encoder.py` (`geometry_vs_content`) |
| Position-only | mean of the real weights over the edges with the same place east/north of the node | same |
| Processor, fixed by place | mean attention row of the latitude ring, by window offset (`_ring_attention_pattern`) | `forecast.py` (`processor_fixed_weights`) |

Error ratio ≈ 1: the geometry is enough; the weights do not need the weather.

## 3. Size and form of an update (processor)

Code: `processor.py` (`update_size`). In each layer `x <- x + attention(norm(x)) + MLP(...)`.
The attention output is `W_O z`; head `h` adds `c_h = W_O[:, cols_h] z_h`.

| Metric | Formula | Values |
|---|---|---|
| Update size | `|W_O z| / |x|` at each node, median over the nodes (same for the MLP) | Small: the layer changes little. |
| Varying part | `mean_n |c - mean_n c|^2 / mean_n |c|^2` | 0: the same vector at every node (a constant). 1: no common part. |
| Ring share | `sum_n |ring mean of c|^2 / sum_n |c|^2` | 1: one value per latitude ring (bands on a map). |

## 4. Forecast tests

Code: `forecast.py`. All MSEs are area-weighted, per variable, then the median over the variables.

| Metric | Formula | Values |
|---|---|---|
| Skill | `MSE(x̂ᶜ - a) / MSE(x_t - a)` | 1: as good as persistence. Lower is better. Normal 6 h forecast ≈ 0.08. |
| Error ratio | `MSE(x̂ᶜ - a) / MSE(x̂ - a)` | 1: the change has no effect. 2: twice the error. |
| Correlation of the change | `corr(x̂ᶜ - x_t, x̂ - x_t)` (anomaly correlation, area-weighted) | 1: the forecast change is unchanged. |
| Random control | the same change size at each node, in a random direction (`hooks.matched_random`) | Shows if an effect comes from *which* part was changed, or only from the change size. |
| First step only | the change only in the first 6 h step of a rollout | If the error decays: the part is needed at every step. |

Changes that are tested: a head held at its mean over the nodes ("removed"), a layer's attention skipped,
its MLP skipped, the whole layer skipped, equal / distance-only / position-only weights, 77 heads pruned,
the decoder local path off.

Limit: "skipped" removes a part completely. The next layer then gets a state in a form that it does not
expect, so the error of a full skip can be too large.

## 5. Scales (spectra)

Code: `forecast.py` (`spectra_by_block`, `medium_range`).

| Metric | Formula | Values |
|---|---|---|
| Power spectrum | spherical harmonic transform, power `P(l)` by total wave number `l` | wavelength ≈ 40 000 km / `l` |
| Spectral centroid | `sum_l l P(l) / sum_l P(l)` | Large: the block acts mostly on small scales. |

## 6. Readout of inner layers

Code: `forecast.py` (`spectra_by_block`, `lstsq_stats`, `lstsq_readout`).

| Readout | Formula |
|---|---|
| Direct | `decoder(h_l)`: the real decoder applied to the state after layer `l` |
| Translated (least squares) | `decoder([h_l, 1] W)`; `W` fitted by ridge least squares from `h_l` to the final state, on the *other* dates only |
| Translated per band | the same, one `W` per latitude band |

| Metric | Formula | Values |
|---|---|---|
| Gap | `rms(readout - x̂) / rms(x̂ - x_t)` | 0: the readout is the forecast itself. |
| Skill, correlation | as in section 4, for the readout | |

The translation needs at least 6 other dates (`LSTSQ_MIN_DATES`).

## 7. Sensitivity (gradients)

Code: `processor.py` (`sensitivity`), plots in `sensitivity_plots.py`.
For one block `l`: input `x` = state before the block, output `out` = state after it.

| Metric | Formula | Values |
|---|---|---|
| Influence of a node (test A) | `|sum_q d(out_q - x_q) / d x_p|` (Frobenius, over the 1024 channels); the skip connection is taken out | How much node `p` changes the block's update, everywhere. |
| Hubs / others | median influence of the hubs / median influence of the other nodes | > 1: the hubs give more. |
| Sensitivity row (test B) | `s_j = |d out_t / d x_j|` for every `j` in the window of probe `t` (`t` itself left out) | The real footprint of the block around `t`. |
| Reach | `sum_j w_j d(t, j) / sum_j w_j`, with `w = a` (attention) or `w = s` (sensitivity) | km. Sensitivity reach < attention reach: the real effect is more local. |
| Share from within a distance | `sum_{d(t,j) < r} w_j / sum_j w_j` | Curve against `r`. |
| Rank correlation | Spearman between the attention and the influence or sensitivity | |

Probe points (all processor steps that use probes): 80N, 45N, 0N, 45S, 80S, all at 0E (`processor.PROBE_TARGETS`).
Limit: the maps are normalised to a sum of 1, so they show the form, not the size.

## 8. Other tests

| Metric | Formula | Code |
|---|---|---|
| Stripe lift | `(sum_j a_j r_j - mean_j r_j) / sd_j r_j`, `r_j` = similarity of the O96 learned numbers of the probe and of `j`, minus its fit by the place of `j` | `processor.py` (`attention_vs_stripes`) |
| Stripe control | the same with a common longitude shift of the learned numbers, 50 shifts; `z = (real - mean of shifts) / sd of shifts` | same |
| Neighbour spread | std of a field over the real sources of each node | `metrics.py` (`per_node_neighbor_spread`) |
