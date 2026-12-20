"""A short explanation of each step for the HTML report: how it is computed and how to read it.

``ABOUT[step key] = (how, read)``. The report shows them under the title of
the step; the formulas are in the comments of the step itself.
"""

from __future__ import annotations

# Words used below. Entropy: of the attention weights of one point (0: all on
# one target; log n, or 1 normalised: equal weights). Hub: a target that gets
# more weight than equal weights would give it. Dirichlet energy ratio: how
# much the selected targets differ from each other, against equal weights
# (< 1: the head picks targets that are alike).

ABOUT: dict[str, tuple[str, str]] = {
    # ── capture ──────────────────────────────────────────────────────────
    "capture.model": (
        "Loads the AIFS checkpoint in float32 and checks that the installed anemoi-models fits it.",
        "Setup step: only its status matters."),
    "capture.graph": (
        "Reads the encoder (N320 → O96) and decoder (O96 → N320) graphs from the checkpoint and finds the "
        "N320 points that have no encoder edge.",
        "The counts are fixed by the model; the isolated points are used again by the decoder and grid steps."),
    "capture.inputs": (
        "Loads the ECMWF analysis of the run date (T − 6 h and T), builds the encoder input and runs the encoder once.",
        "Setup step for everything after it."),
    "capture.encoder_attention": (
        "Records the post-softmax attention weight of every encoder edge for all 16 heads, from the real encoder pass.",
        "Setup step; the encoder section is computed from these weights."),
    "capture.processor_decoder": (
        "Runs the real processor (float16, flash attention), then the decoder once in float32 on the CPU, "
        "recording the weight of every decoder edge.",
        "Setup step. On the CPU because all 1.6 M decoder edges do not fit on a 23 GB GPU in one pass."),
    "capture.decoder_chunked": (
        "Runs the decoder in pieces on the GPU and compares its weights and output with the real pass.",
        "Both differences should be close to 0; the later decoder and forecast tests use this version."),

    # ── encoder ──────────────────────────────────────────────────────────
    "encoder.head_measures": (
        "For each head, over all O96 nodes: normalised entropy of the weights on the ~18 N320 sources, hub share "
        "(part of the sources that get half the weight) and the weighted distance to the sources.",
        "Low entropy / low hub share: a sharp head that picks a few sources. Target distance below the equal-weight "
        "value: the head prefers near sources."),
    "encoder.entropy_maps": (
        "The entropy of each O96 node divided by log(its number of edges), mapped for every head, and its "
        "distribution. The number of edges changes with the latitude; this removes its effect (1: equal weights).",
        "Patterns that follow coasts, mountains or weather point to content; smooth bands in latitude point to "
        "the grid layout."),
    "encoder.dirichlet": (
        "For each O96 node, the Dirichlet energy of the N320 weather values among the sources it reads, weighted by "
        "the attention, and its ratio to equal weights.",
        "Ratio < 1: the head puts weight on sources that are alike (smooth); > 1: on sources that differ."),
    "encoder.hub_maps": (
        "The total weight each N320 point receives from all the O96 nodes that read it, divided by the same sum "
        "with equal weights.",
        "> 1: the head prefers this point (a hub); a regular pattern of hubs follows the geometry of the two grids."),
    "encoder.geometry_vs_content": (
        "Two reference heads keep only geometry: the real weights averaged over edges with the same distance, or "
        "the same place east/north of the node. Their Dirichlet energy is compared with the real head's.",
        "Ratio ≈ 1: geometry explains the head. < 1: the head also selects sources that are alike by content."),
    "encoder.head_patterns": (
        "The mean weight of each head by the place of the source (km east/north of the O96 node), how alike the "
        "heads' patterns are, and the encoder run with fixed weights (position-only, distance-only, equal).",
        "Shows which heads are positional stencils; the fixed-weight runs show how much the real weights matter."),
    "encoder.head_redundancy": (
        "Whether heads send the same information: the cosine between what two heads send, between their value "
        "matrices, the effect of removing one head, and of giving a group of heads one set of weights; and the "
        "matrices of the heads from the weights only (size, number of directions, overlap of the output spaces; "
        "as decoder_head_redundancy).",
        "Two heads are redundant only if both their weights and what they send are alike, and removing one changes "
        "little."),
    "decoder.decoder_head_redundancy": (
        "As the encoder's head_redundancy: the size of what each head sends and the cos between two heads, over the "
        "N320 points; and the matrices of the heads from the weights only: the size of OV (output projection x "
        "value matrix) and QK (query x key / sqrt(d)), how many directions each uses (effective number of the "
        "singular values; of 64), and the overlap of the output spaces of two heads.",
        "A head with a small OV, or few directions, can send little. A large overlap: two heads write into the same "
        "output directions, so one can partly replace the other. Random spaces give an overlap of about k / 1024."),
    "encoder.update_size": (
        "The encoder's update at every O96 node: the attention update (projection of the "
        "messages and the self term) and the MLP update; their size, the part that differs from node to node, the "
        "part that is the same along each ring, and maps.",
        "Shows where the mapper changes the state most, and whether it writes bands."),
    "decoder.decoder_update_size": (
        "The decoder's update at every N320 point, as encoder.update_size.",
        "Shows where the decoder writes most, and whether it writes bands."),
    "decoder.decoder_fixed_weights": (
        "The decoder with fixed attention weights (position-only, distance-only, equal), as in encoder.head_patterns: "
        "the size of the output, and its relative change at each N320 point.",
        "A small change with a pattern of fixed weights: a fixed table could replace the decoder attention."),
    "encoder.changed_input": (
        "Runs the encoder again with one part of the input changed: the weather families to their values on another "
        "date (the same changes as input_paths), the parts that are the same on every date (position, learned "
        "numbers, fixed fields, edges) to their mean. Compares the weights and the output with the normal run.",
        "A large change: the encoder relies on that part. The model never saw such inputs: importance, not exact size."),

    # ── decoder ──────────────────────────────────────────────────────────
    "decoder.decoder_entropy": (
        "The same metrics as for the encoder for each decoder head, and the entropy of each N320 point over its "
        "3 O96 sources divided by log 3 (maps and distribution; 1: equal weights, as the encoder maps).",
        "Low entropy: the point reads mostly one O96 source."),
    "decoder.decoder_dirichlet": (
        "The Dirichlet energy of the O96 latent values among the 3 sources of each N320 point, for each head and "
        "for equal weights, and the ratio to equal weights (as encoder.dirichlet).",
        "Ratio < 1: the head puts its weight on sources that are alike."),
    "decoder.decoder_input_paths": (
        "The main patterns (PCA) of the predicted 6-hour change over all output variables, each variable / the std "
        "of its predicted change, and the share of each head in each pattern: what the head writes, P_h (m_h + r_h), "
        "carried to first order through the node MLP and the output layer.",
        "decoder_output_pca: the variables of each pattern; decoder_output_pca_heads: which heads write it; "
        "decoder_output_pca_maps: where it is active."),
    "decoder.decoder_geometry": (
        "For each head, the best distance-only head (weight ∝ distance^−p) and how much of the real weights it explains. Also the weight on the 1st, 2nd and 3rd nearest O96 source against the distance of the point to its nearest O96 node, and the weight against the distance of each source (grids_decoder_weight_by_distance.png).",
        "What it does not explain comes from content."),
    "decoder.decoder_head_patterns": (
        "From which side each head reads (mean weight by the place of the source), whether that side is the same "
        "everywhere, R² against distance- or place-only weights, and the similarity of the heads.",
        "Same side everywhere: a fixed stencil. Groups of heads with correlation > 0.8 do the same job."),
    "decoder.decoder_changed_input": (
        "Runs the decoder again with one part of its input changed, the same changes as decoder_input_paths: each "
        "family of the N320 input (weather to another date; the parts that are the same on every date to the mean "
        "of the 8 nearest points), the processor output to the other date, both together, and the edge attributes "
        "to their mean. Compares the weights and the output with the normal run.",
        "N320 input only against processor output only: which input of the decoder carries a change. Both together "
        "against the two alone: whether the two effects add up. The model never saw such inputs: importance, not "
        "exact size."),

    # ── forecast ─────────────────────────────────────────────────────────
    "forecast.forecast_test": (
        "The full 6-hour forecast with one change (fixed or equal weights, heads removed, learned numbers replaced "
        "or split into stripes / the rest, the edge learned numbers of the encoder or decoder to their mean). As in Beylich et al. 2026: skill = MSE(changed − analysis) / "
        "MSE(persistence − analysis), persistence being the input state (1 = persistence; the first row is the normal "
        "forecast), and corr = correlation of the 6-hour change with the normal forecast's (1 = the same change); "
        "both area-weighted. The 6-hour change in the input: T − 6 h replaced by T "
        "(no change in 6 hours, a realistic state, unlike the mean) in the input of both paths, the encoder only "
        "(the processor route) or the decoder's local path only, by variable family. "
        "Errors are area-weighted (the training loss's node weights).",
        "corr: how much the change of the forecast stays the same. skill: compare with the normal forecast's value; higher is worse. Heads are held at "
        "a fixed mean (exactly a pruned model) and each is compared with a random change of the same size at the "
        "same place: 'specific' > 1 means the head's information matters, ~1 that the rest of the model reacts to "
        "any change of that size; 'amplification' = forecast change / change at the block's own output. One date, "
        "one step, and changes the model never saw in training."),
}
