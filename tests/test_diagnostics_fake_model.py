"""The diagnostics on a small real anemoi model, against the numbers of the notebook code — CPU, no download.

``tests/fake_aifs.py`` builds a seeded model from the real anemoi-models
layers. All 49 steps run on it as functions, and each value in
:data:`COMPARE` must equal the value that the notebook code (the cells of
aifs_laplacian_entrophy.ipynb, as they ran before the conversion to
functions) gave on the same model: ``tests/data/fake_notebook_reference.npz``.
The third entry of each row is the notebook variable that held the value.

If a change of a calculation is intended, the reference must be made
again; otherwise a difference here is a bug.
"""

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")
pytest.importorskip("torch_geometric")
pytest.importorskip("anemoi.models.layers.mapper")
pytest.importorskip("hydra")

import fake_aifs  # noqa: E402

REFERENCE = Path(__file__).parent / "data" / "fake_notebook_reference.npz"

# Not compared, because the calculation was extended after the reference was made (no notebook value):
# forecast.grid_imprint (now the roughness ratio of the gradient), processor.probe_attention entropies at the
# probes (more layers), forecast.forecast_test effects (more changes).
# Not compared, because the calculation was changed on purpose: encoder.geometry_vs_content direction (arrows of
# weight - equal weight), encoder.head_patterns fixed-weight effects (bins of weight / equal weight),
# encoder.changed_input (the weather to another date, the families of input_families). Removed steps:
# encoder.values_by_family and encoder.score_sensitivity (replaced by encoder.input_paths), decoder.decoder_terrain_dirichlet
# (now decoder.decoder_dirichlet, the static-field parts removed; see decoder.decoder_input_paths), and
# decoder.decoder_what_sets_weights (replaced by decoder.decoder_changed_input: other date, output change), and
# encoder.learned_numbers, encoder.learned_stripes, encoder.stripes_vs_connections, processor.attention_vs_stripes
# (replaced by learned.code and learned.paths).
COMPARE = [
    ("capture.graph", lambda r: r.dist_n320_to_o96, "dist_n320_to_o96"),
    ("capture.graph", lambda r: r.isolated_n320_enc, "isolated_n320_enc"),
    ("capture.inputs", lambda r: r.processor_input, "processor_input"),
    ("capture.inputs", lambda r: r.var_order, "var_order"),
    ("capture.encoder_attention", lambda r: r.edge_index, "edge_index_enc"),
    ("capture.encoder_attention", lambda r: r.alpha, "alpha_enc_full"),
    ("encoder.head_measures", lambda r: r.measures["normalized_entropy"], "measures_enc['normalized_entropy']"),
    ("encoder.head_measures", lambda r: r.measures["hub_half_weight_share"], "measures_enc['hub_half_weight_share']"),
    ("encoder.head_measures", lambda r: r.measures["target_distance_km"], "measures_enc['target_distance_km']"),
    ("encoder.entropy_maps", lambda r: r.entropy, "entropy_all"),
    ("encoder.dirichlet", lambda r: r.uniform, "tdirich_enc_uniform"),
    ("encoder.dirichlet", lambda r: r.energy, "tdirich_enc"),
    ("encoder.dirichlet", lambda r: r.ratio, "tdirich_enc_ratio"),
    ("encoder.hub_maps", lambda r: r.ratio, "hub_ratio_enc"),
    ("encoder.geometry_vs_content", lambda r: r.content_table, "content_table_enc"),
    ("encoder.geometry_vs_content", lambda r: r.head_types, "head_type_enc"),
    ("encoder.head_patterns", lambda r: r.pattern, "head_pattern_enc"),
    ("encoder.head_patterns", lambda r: r.similarity, "head_similarity_enc"),
    ("encoder.head_redundancy", lambda r: r.groups, "head_groups_enc"),
    ("encoder.head_redundancy", lambda r: r.head_means, "head_means_enc"),
    ("encoder.head_redundancy", lambda r: r.send_cos, "head_send_cos"),
    ("encoder.head_redundancy", lambda r: r.ov_cos, "head_ov_cos"),
    ("encoder.head_redundancy", lambda r: r.removal_change, "head_removal_change"),
    ("encoder.head_redundancy", lambda r: list(r.group_weights_change.values()), "list(group_weights_change.values())"),
    ("encoder.first_layer_time_steps", lambda r: r["encoder (emb_nodes_src)"]["share_change"],
     "first_layer_time['encoder (emb_nodes_src)']['share_change']"),
    ("encoder.first_layer_time_steps", lambda r: r["column_size"], "column_size_enc"),
    # processor and decoder capture
    ("capture.processor_decoder", lambda r: r.x_latent_proc, "x_latent_proc"),
    ("capture.processor_decoder", lambda r: r.edge_index, "edge_index_dec"),
    ("capture.processor_decoder", lambda r: r.alpha, "alpha_dec_full"),
    ("capture.decoder_chunked", lambda r: r.alpha_base, "alpha_dec_base"),
    ("capture.decoder_chunked", lambda r: r.head_means, "head_means_dec"),
    # decoder
    ("decoder.decoder_entropy", lambda r: r.entropy, "entropy_dec"),
    ("decoder.decoder_entropy", lambda r: r.measures["normalized_entropy"], "measures_dec['normalized_entropy']"),
    ("decoder.decoder_dirichlet", lambda r: r.energy, "tdirich_dec"),
    ("decoder.decoder_dirichlet", lambda r: r.ratio, "tdirich_dec_ratio"),
    ("decoder.decoder_geometry", lambda r: r.power, "geo_power"),
    ("decoder.decoder_geometry", lambda r: r.weight_r2, "geo_weight_r2"),
    ("decoder.decoder_geometry", lambda r: r.entropy_residual, "entropy_dec_residual"),
    ("decoder.decoder_geometry", lambda r: r.residual_corr, "geo_residual_corr"),
    ("decoder.decoder_head_patterns", lambda r: r.r2, "head_r2_dec"),
    ("decoder.decoder_head_patterns", lambda r: r.similarity, "head_similarity_dec"),
    ("decoder.decoder_head_patterns", lambda r: r.head_types, "head_type_dec"),
    ("decoder.decoder_head_patterns", lambda r: r.pattern, "head_pattern_dec"),
    ("decoder.isolated_points", lambda r: r.weight_sent, "weight_sent_n320"),
    ("decoder.processor_vs_local", lambda r: r.forecast_out, "forecast_out"),
    ("decoder.processor_vs_local", lambda r: r.forecast_local_off, "forecast_local_off"),
    ("decoder.processor_vs_local", lambda r: r.proc_share, "proc_share"),
    # processor
    ("processor.probe_attention", lambda r: [r.diagnostics_full[k]["mean_entropy"] for k in sorted(r.diagnostics_full)],
     "[diagnostics_full[k]['mean_entropy'] for k in sorted(diagnostics_full)]"),
    ("processor.probe_attention", lambda r: [r.diagnostics_full[k]["target_dirichlet_ratio"] for k in sorted(r.diagnostics_full)],
     "[diagnostics_full[k]['target_dirichlet_ratio'] for k in sorted(diagnostics_full)]"),
    ("processor.probe_attention", lambda r: [r.diagnostics_full[k]["target_distance_km"] for k in sorted(r.diagnostics_full)],
     "[diagnostics_full[k]['target_distance_km'] for k in sorted(diagnostics_full)]"),
    ("processor.rollout", lambda r: r.column_sums, "column_sums_proc"),
    ("processor.rollout", lambda r: r.rollout, "rollout"),
    ("processor.rollout", lambda r: r.stats["reach_km"], "rollout_stats['reach_km']"),
    ("processor.hub_maps", lambda r: r.hub_share, "hub_share_global"),
    ("processor.three_blocks", lambda r: r["processor"]["target_dirichlet_ratio"], "measures_proc['target_dirichlet_ratio']"),
    ("processor.three_blocks", lambda r: r["decoder"]["target_dirichlet_ratio"], "measures_dec['target_dirichlet_ratio']"),
    # forecast
]


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    import aifs_jlens.loader
    from aifs_jlens.diagnostics import report, runner

    tmp = tmp_path_factory.mktemp("fake_model")
    cache, ckpt = fake_aifs.write_inputs(tmp)
    model = fake_aifs.FakeAIFS().eval()
    mp = pytest.MonkeyPatch()
    mp.setattr(aifs_jlens.loader, "load_aifs_checkpoint", lambda *a, **k: model)
    exposed = {}
    try:
        run_dir = runner.run_date(runner.parse_date(fake_aifs.DATE), tmp / "runs", cache_dir=cache,
                                  options={"ckpt": str(ckpt), "medium_range": False}, expose=exposed)
    finally:
        mp.undo()
    return run_dir, exposed["values"], report.load_manifest(run_dir)


def test_all_steps_ok(run):
    _, _, manifest = run
    status = {s["key"]: s["status"] for s in manifest["steps"]}
    assert len(status) == 59
    assert all(v == "ok" for v in status.values()), {k: v for k, v in status.items() if v != "ok"}
    assert set(manifest["checks"]) == {"capture.encoder", "capture.decoder", "capture.processor"}


# Values computed from the float16 processor output or after it: compared to FP16_TOL x their size.
AFTER_FP16_PROCESSOR = {"capture.processor_decoder", "capture.decoder_chunked"} | {
    k for k, _, _ in COMPARE if k.startswith(("decoder.", "processor.", "forecast."))}
FP16_TOL = 2e-3                       # ~2 float16 steps (2^-10 relative) of the largest value
ARGMAX_BASED = {"head_targets['direction_agreement']"}   # depends on which target is largest: a tiny change can flip it
FLIP_TOL = 0.1


def test_values_match_notebook(run):
    from aifs_jlens.diagnostics.pipeline import to_numpy

    _, values, _ = run
    ref = np.load(REFERENCE)
    meta = json.loads(str(ref["meta"]))
    # The reference also holds values of steps dropped since (it was made once, from the
    # notebook code); every value still compared must be in it.
    where = {(m["step"], m["value"]): i for i, m in enumerate(meta)}
    missing = [(k, e) for k, _, e in COMPARE if (k, e) not in where]
    assert not missing, missing
    bad = []
    for key, get, expr in COMPARE:
        i = where[(key, expr)]
        m = meta[i]
        new = to_numpy(get(values[key]))
        if m["kind"] == "repr":
            if repr(new) != m["repr"]:
                bad.append((key, expr, "different"))
            continue
        a, b = np.asarray(new, dtype=np.float64), ref[f"v{i}"].astype(np.float64)
        if key in AFTER_FP16_PROCESSOR and a.shape == b.shape:
            # the processor runs in float16: its output differs from the reference by 1-2 float16
            # steps (the reference was made with another torch build), and everything after it by
            # about as much relative to its size
            ok_a, ok_b = np.isfinite(a), np.isfinite(b)
            if not (ok_a == ok_b).all():
                bad.append((key, expr, "missing values (nan) at other places"))
                continue
            if not ok_b.any():
                continue
            scale = np.abs(b[ok_b]).max()
            tol = (FLIP_TOL if expr in ARGMAX_BASED else FP16_TOL) * scale + 1e-6
            d = float(np.abs(a[ok_b] - b[ok_b]).max())
            if d > tol:
                bad.append((key, expr, a.shape, b.shape, f"max |diff| {d:.3g} > {tol:.3g}"))
            continue
        if a.shape != b.shape or not np.allclose(a, b, rtol=1e-5, atol=1e-6, equal_nan=True):
            d = float(np.nanmax(np.abs(a - b))) if a.shape == b.shape else np.nan
            bad.append((key, expr, a.shape, b.shape, f"max |diff| {d:.3g}, max |ref| {float(np.nanmax(np.abs(b))):.3g}"))
    assert not bad, "\n".join(map(str, bad))


def test_report(run):
    from aifs_jlens.diagnostics import report

    run_dir, _, _ = run
    html = report.write_run_report(run_dir).read_text(encoding="utf-8")
    assert html.count("<img") == 62
    for stage in ("encoder", "decoder", "processor", "forecast"):
        assert f'id="{stage}"' in html
