# Shapes of AIFS Single 1.1

Grids: data N320 (542 080 points), latent O96 (40 320 nodes). Latent width 1024. Input: 2 times × 103 variables + 12 node attributes = 218 columns. Output: 102 variables (90 prognostic, 12 diagnostic). Made from facts.json of aifs-single-mse-1.1.ckpt.

### Table 1: Encoder (N320 → O96): 16 heads × 64, 15-40, mean 18.6 edges per O96 node

| Term | Formula | Shape | Input | Role |
|---|---|---|---|---|
| source state $x_j$ | embedding of the source input | `[542 080, 1024]` | N320 input [2·103 + 12] | keys and values |
| destination state $y_i$ | embedding of the destination input | `[40 320, 1024]` | O96 node attributes [12] | queries, self term |
| edge term $e_{ij}$ | embedding of edge length, direction and 8 learned numbers | `[748 348, 1024]` | graph | added to keys and values |
| query, key, value | $q_i = W_Q y_i$, $k_j = W_K x_j$, $v_j = W_V x_j$ | `[nodes, 16, 64]` | states | per head |
| weight $a_{ij}$ | $\mathrm{softmax}_j(q_i \cdot (k_j + e_{ij}) / \sqrt{d_h})$ | `[748 348, 16]` | q, k, e | how much $i$ reads $j$; $\sum_j a_{ij} = 1$ |
| message $m_i$ | $\sum_j a_{ij}(v_j + e_{ij})$ | `[40 320, 16, 64]` | a, v, e | what each head sends |
| self term $r_i$ | $W_S y_i$ | `[40 320, 1024]` | y | the node's own part |
| projection $P$ | all heads together | `[1024, 1024]` | m + r | attention update $P(m_i + r_i)$ |
| output | $y_i + P(m_i + r_i)$ + MLP | `[40 320, 1024]` | update | latent state lat0, to the processor |

### Table 2: Processor (O96 → O96): 16 layers, 16 heads × 64, window 2 241 nodes

| Term | Formula | Shape | Input | Role |
|---|---|---|---|---|
| state $x$ | lat0, then after each layer | `[40 320, 1024]` | encoder | the latent state |
| query, key, value | $W_Q, W_K, W_V$ of LayerNorm($x$) | `[40 320, 16, 64]` | x | per head |
| weight $a_{ij}$ | $\mathrm{softmax}_j(q_i \cdot k_j / \sqrt{d_h})$ over the window | `[40 320, 16, 2 241]` | q, k | no edges, no edge term |
| head output $z_i$ | $\sum_j a_{ij} v_j$ | `[40 320, 16, 64]` | a, v | what each head sends |
| $W_O$ | all heads together | `[1024, 1024]` | z | attention update |
| MLP | 1024 → 4096 → 1024 | `[40 320, 1024]` | x | MLP update |
| update $u$ | attention update + MLP update | `[40 320, 1024]` | x | $x \leftarrow x + u$, each layer |
| processor output | lat0 + all updates | `[40 320, 1024]` | x | to the decoder |

### Table 3: Decoder (O96 → N320): 16 heads × 64, 3 edges per N320 node

| Term | Formula | Shape | Input | Role |
|---|---|---|---|---|
| source state $x_j$ | embedding of the source input | `[40 320, 1024]` | processor output | keys and values |
| destination state $y_i$ | embedding of the destination input | `[542 080, 1024]` | N320 input [2·103 + 12] (point input) | queries, self term |
| edge term $e_{ij}$ | embedding of edge length, direction and 8 learned numbers | `[1 626 240, 1024]` | graph | added to keys and values |
| query, key, value | $q_i = W_Q y_i$, $k_j = W_K x_j$, $v_j = W_V x_j$ | `[nodes, 16, 64]` | states | per head |
| weight $a_{ij}$ | $\mathrm{softmax}_j(q_i \cdot (k_j + e_{ij}) / \sqrt{d_h})$ | `[1 626 240, 16]` | q, k, e | how much $i$ reads $j$; $\sum_j a_{ij} = 1$ |
| message $m_i$ | $\sum_j a_{ij}(v_j + e_{ij})$ | `[542 080, 16, 64]` | a, v, e | what each head sends |
| self term $r_i$ | $W_S y_i$ | `[542 080, 1024]` | y | the node's own part |
| projection $P$ | all heads together | `[1024, 1024]` | m + r | attention update $P(m_i + r_i)$ |
| output | $y_i + P(m_i + r_i)$ + MLP | `[542 080, 1024]` | update | block output, to the output layer |

### Table 4: Output

| Term | Formula | Shape | Input | Role |
|---|---|---|---|---|
| decoder output $y$ | output layer of the block output | `[542 080, 102]` | decoder | the predicted change (prognostic) or value (diagnostic) |
| forecast $F$ | $y + x_T$ for the prognostic variables | `[542 080, 102]` | y, input at T | the forecast at T + 6 h |
