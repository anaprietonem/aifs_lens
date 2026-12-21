"""The rollouts of the forecast steps: the model run with anemoi-inference for 5 days with one change, the analyses
for the skill, and the energy spectra (utils/sht.py)."""

from __future__ import annotations

import os
import re
import time

import numpy as np
import torch

from aifs_lens.steps import hooks, metrics
from aifs_lens.steps.capture import EncoderInputs, Graph, LoadedModel, load_state
from aifs_lens.plotting.forecast_figures import SPECTRA_TRUNCATION

_FIXED_MEANS: dict = {}
_WEIGHT_FILES: dict = {}   # "encoder" / "decoder" -> the file of the distance-only weights, set by medium_range
_ANALYSES_CHECKED: set = set()



MEDIUM_RANGE_CONTROL = "control: the normal model again"


# forecast_test's names of the changes that medium_range rolls out under another name
MEDIUM_RANGE_ANALYSIS_EVERY = 24      # hours between the analyses stored for the skill


MEDIUM_RANGE_CHUNKS = 4              # ANEMOI_INFERENCE_NUM_CHUNKS for the rollouts (fewer: faster, more memory)


MEDIUM_RANGE_CHUNKS_SAFE = 16        # used when a first step with MEDIUM_RANGE_CHUNKS runs out of GPU memory


def _head_mechanism(net, graph: Graph, block: str, h: int, mode: str):
    """A mapper head removed (held at its fixed mean) with one part of what follows kept as in the normal model.
    Each step runs the encoder twice: first normal (recorded), then with the head removed.
      "LN frozen": every LayerNorm of the encoder block and of the processor uses the mean and variance of its input
                   in the normal run (the processor also runs twice: on the normal encoder output, recorded, then on
                   the changed one): the LayerNorms do not rescale the vectors after the head is removed.
      "MLP fixed": the node MLP update of the encoder block is the one of the normal run: the MLP does not react.
    Decoder: the same with the decoder block; no processor follows it (LN frozen: only the decoder block's
    LayerNorms). For one step (with FIRST_STEP_ONLY): the recorded statistics belong to the normal forecast of that step."""
    enc = net.encoder if block == "encoder" else net.decoder          # the mapper whose head is removed
    proc = net.processor if block == "encoder" else None
    head_name = f"{block}: head {h} removed"
    st = {"phase": None, "rec": {}, "idx": {}}
    handles = []

    def _use(mod, out, new):
        return new.to(out.dtype)

    def _ln_hook(mod, inp, out):
        if mode != "LN frozen" or st["phase"] is None:
            return None
        x = inp[0].float()
        if st["phase"] == "record":
            st["rec"].setdefault(id(mod), []).append((x.mean(-1, keepdim=True), x.var(-1, unbiased=False, keepdim=True)))
            return None
        i = st["idx"].get(id(mod), 0)
        st["idx"][id(mod)] = i + 1
        mu, var = st["rec"][id(mod)][i]
        y = (x - mu) / torch.sqrt(var + mod.eps)
        if mod.weight is not None:
            y = y * mod.weight.float()
        if mod.bias is not None:
            y = y + mod.bias.float()
        return _use(mod, out, y)

    def _mlp_hook(mod, inp, out):
        if mode != "MLP fixed" or st["phase"] is None:
            return None
        key = id(mod)
        if st["phase"] == "record":
            st["rec"].setdefault(key, []).append(out.detach().clone())
            return None
        i = st["idx"].get(key, 0)
        st["idx"][key] = i + 1
        return st["rec"][key][i]

    for m_ in list(enc.proc.modules()) + (list(proc.modules()) if proc is not None else []):
        if isinstance(m_, torch.nn.LayerNorm):
            handles.append(m_.register_forward_hook(_ln_hook))
    handles.append(enc.proc.node_dst_mlp.register_forward_hook(_mlp_hook))
    enc_orig = enc.forward
    proc_orig = proc.forward if proc is not None else None

    def _enc(*a, **kw):
        # v2: the normal run on the same "heads" path as the run with the head removed, so that the LayerNorm
        # calls come in the same order with the same sizes (v1: no change)
        back = _heads_path(enc)
        st["rec"], st["idx"], st["phase"] = {}, {}, "record"
        try:
            out_n = enc_orig(*a, **kw)
            undo = _medium_range_change(net, graph, head_name)
            st["phase"], st["idx"] = "apply", {}
            try:
                out_c = enc_orig(*a, **kw)
            finally:
                undo()
        finally:
            back()
            st["phase"] = None
        if mode == "LN frozen" and proc is not None:
            st["enc_n"] = out_n[1] if isinstance(out_n, (tuple, list)) else out_n
        return out_c

    def _proc(x, *a, **kw):
        if mode != "LN frozen" or "enc_n" not in st:
            return proc_orig(x, *a, **kw)
        st["phase"] = "record"
        proc_orig(st.pop("enc_n"), *a, **kw)
        st["phase"], st["idx"] = "apply", {}
        try:
            return proc_orig(x, *a, **kw)
        finally:
            st["phase"], st["rec"] = None, {}

    enc.forward = _enc
    if proc is not None:
        proc.forward = _proc

    def _undo():
        for h_ in handles:
            h_.remove()
        enc.__dict__.pop("forward", None)
        if proc is not None:
            proc.__dict__.pop("forward", None)
    return _undo


def _heads_path(mapper):
    """v2 mappers (shard_strategy "edges") do not call shard_output_seq: the mapper and its block use the "heads"
    path (with no process group the same numbers, no sharding). Returns the undo. v1: no shard_strategy, no change."""
    mods = [m for m in (mapper, mapper.proc) if getattr(m, "shard_strategy", None) == "edges"]
    for m in mods:
        m.shard_strategy = "heads"

    def _undo():
        for m in mods:
            m.shard_strategy = "edges"
    return _undo


def _record_fixed_means(runner, state) -> None:
    """The mean over the points of every head's message (encoder, decoder) in a one-step
    normal forecast, into _FIXED_MEANS, for the head changes of the rollouts."""
    net = runner.model.model
    _FIXED_MEANS.clear()
    undo = []
    for key, mapper in (("encoder", net.encoder), ("decoder", net.decoder)):
        blk, orig = mapper.proc, mapper.proc.shard_output_seq

        def _rec(out_, *a, key=key, orig=orig, **kw):
            _FIXED_MEANS.setdefault(key, out_.detach().float().mean(dim=0))
            return orig(out_, *a, **kw)
        blk.shard_output_seq = _rec
        undo.append(lambda blk=blk: blk.__dict__.pop("shard_output_seq", None))
        undo.append(_heads_path(mapper))
    try:
        for _ in runner.run(input_states=state, lead_time="6h"):
            pass
    finally:
        for u in undo:
            u()


def _fixed_weights(net, graph: Graph, block: str, kind: str):
    """(edge_index_ref, alpha [edges, heads] on the GPU) for 'equal', 'distance-only' or 'position-only' weights."""
    g = net._graph_data
    nd, nh = net._graph_name_data, net._graph_name_hidden
    src_t, dst_t = (nd, nh) if block == "encoder" else (nh, nd)
    et = next(e for e in g.edge_types if e[0] == src_t and e[2] == dst_t)
    mapper = net.encoder if block == "encoder" else net.decoder
    n_heads = mapper.proc.num_heads
    dev = next(net.parameters()).device
    if kind == "equal":
        ei = g[et]["edge_index"].cpu().numpy()
        w = 1.0 / np.bincount(ei[1], minlength=int(ei[1].max()) + 1)[ei[1]]
        alpha = np.repeat(w[:, None], n_heads, axis=1)
    elif kind == "position-only" or block == "encoder":                # saved by the encoder / decoder head_patterns
        f = np.load(_WEIGHT_FILES[(block, kind)])
        ei, alpha = f["edge_index"], f["alpha"]
    else:                                       # weight ~ distance^-p of each head, p from decoder_geometry
        power = np.load(_WEIGHT_FILES[("decoder", kind)])
        ei = g[et]["edge_index"].cpu().numpy()
        la, lo = np.radians(graph.data_latlon_deg[:, 0]), np.radians(graph.data_latlon_deg[:, 1])
        hla, hlo = np.radians(graph.hidden_latlon_deg[:, 0]), np.radians(graph.hidden_latlon_deg[:, 1])
        dist = np.maximum(metrics.great_circle_km(la[ei[1]], lo[ei[1]], hla[ei[0]], hlo[ei[0]]), 0.5)
        alpha = np.stack([dist ** -p for p in power], axis=1)
        alpha /= np.stack([np.bincount(ei[1], weights=alpha[:, h], minlength=graph.n_data)[ei[1]]
                           for h in range(alpha.shape[1])], axis=1)
    return mapper, ei, torch.as_tensor(np.asarray(alpha), device=dev, dtype=torch.float32)


def _medium_range_change(net, graph: Graph, name: str):
    """Apply one change to the anemoi-inference model; returns the function that undoes it."""
    if name.endswith(FIRST_STEP_ONLY):                  # the rollout loop undoes it after the first step
        return _medium_range_change(net, graph, name[:-len(FIRST_STEP_ONLY)])
    if " + " in name:                                   # several changes at once: "A + B"
        undos = [_medium_range_change(net, graph, part) for part in name.split(" + ")]
        return lambda: [u() for u in reversed(undos)]
    if name == MEDIUM_RANGE_CONTROL:
        return lambda: None
    if name == INPUT_NOISE:
        # random noise (normal, fixed seed) added to the weather columns of the encoder's N320 input:
        # [weather (normalised), sin/cos lat/lon (4), learned numbers] -> the noise on the weather columns only
        n_w = 2 * net.num_input_channels

        def _pre_noise(module, args, kwargs):
            data = list(args[0])
            x = data[0].clone()
            g = torch.Generator(device=x.device).manual_seed(0)
            x[..., :n_w] += INPUT_NOISE_STD * torch.randn(x[..., :n_w].shape, generator=g, device=x.device, dtype=x.dtype)
            data[0] = x
            return (tuple(data), *args[1:]), kwargs
        h_ = net.encoder.register_forward_pre_hook(_pre_noise, with_kwargs=True)
        return h_.remove
    if name == "decoder: local path off":
        # the decoder state of each N320 point without its local input: h = P attention_out + b
        # (as the decoder state): the self term lin_self(x_dst) gives 0, and the skip
        # x_dst added after the projection is taken off again. x_dst still forms the queries.
        blk = net.decoder.proc
        skip, pos = {}, {"i": 0}

        def _pre_block(module, args, kwargs):
            x = args[0] if args else kwargs["x"]
            skip["x"], pos["i"] = x[1], 0

        def _proj_out(module, inputs, output):          # the projection runs in chunks, in order
            n = output.shape[0]
            o = output - skip["x"][pos["i"]:pos["i"] + n].to(output.dtype)
            pos["i"] += n
            return o
        hs = [blk.register_forward_pre_hook(_pre_block, with_kwargs=True),
              blk.lin_self.register_forward_hook(lambda m, i, o: torch.zeros_like(o)),
              blk.projection.register_forward_hook(_proj_out)]
        return lambda: [h_.remove() for h_ in hs]
    w = re.fullmatch(r"(encoder|decoder): (equal|distance-only|position-only) weights", name)
    if w:
        # the attention weights of all heads fixed (at every step, every call): equal on the
        # sources of each point, or the distance-only pattern fitted to the real weights
        mapper, ei, alpha = _fixed_weights(net, graph, w.group(1), w.group(2))
        cm = hooks.mapper_change(mapper, ei, alpha_fixed=alpha)
        cm.__enter__()
        return lambda: cm.__exit__(None, None, None)
    lnm = re.fullmatch(r"(encoder|decoder): head (\d+) removed, (LN frozen|MLP fixed)", name)
    if lnm:
        return _head_mechanism(net, graph, lnm.group(1), int(lnm.group(2)), lnm.group(3))
    m = re.fullmatch(r"(encoder|decoder): heads? ([\d, ]+) (removed|random, same size)", name)
    if m:
        # each head's message (all points, before the output projection) held at its FIXED mean
        # (_FIXED_MEANS, recorded once from the normal model: exactly a pruned model, the mean
        # folded into the bias), or, as the control, given a random change of the same size at
        # each point; mappers: in shard_output_seq, after the chunks are summed
        random = m.group(3) == "random, same size"
        key = m.group(1)
        blk = (net.encoder if key == "encoder" else net.decoder).proc
        hs = [int(h) for h in m.group(2).split(",")]
        orig = blk.shard_output_seq
        mean = _FIXED_MEANS[key]                                   # [heads, head_dim]

        def _change_heads(out_, *a, **kw):
            out_ = out_.clone()
            for h in hs:
                mh = mean[h].to(device=out_.device, dtype=out_.dtype)
                out_[:, h] = (out_[:, h] + hooks.matched_random(mh - out_[:, h], seed=h) if random else mh).to(out_.dtype)
            return orig(out_, *a, **kw)
        blk.shard_output_seq = _change_heads
        back = _heads_path(net.encoder if key == "encoder" else net.decoder)
        return lambda: (blk.__dict__.pop("shard_output_seq", None), back())
    raise ValueError(f"unknown medium-range change: {name}")


def _find_weight_files(out) -> None:
    """The fixed weights of the mappers (distance-only, position-only) saved by their steps for this date."""
    from aifs_lens.steps import decoder as _dec, encoder as _enc
    _WEIGHT_FILES.clear()
    for block, kind, fname, made_by in (
            ("encoder", "distance-only", _enc.DISTANCE_WEIGHTS_FILE, "encoder.head_patterns"),
            ("encoder", "position-only", _enc.POSITION_WEIGHTS_FILE, "encoder.head_patterns"),
            ("decoder", "distance-only", _dec.DISTANCE_POWERS_FILE, "decoder.decoder_geometry"),
            ("decoder", "position-only", _dec.POSITION_WEIGHTS_FILE, "decoder.decoder_head_patterns")):
        path = os.path.join(os.path.dirname(out.dir), block, fname)
        if os.path.exists(path):
            _WEIGHT_FILES[(block, kind)] = path
        else:
            print(f"{block}: {kind} weights not rolled out: {path} is not there (run {made_by} for this date)")


INPUT_NOISE_STD = 0.01            # in normalised units: 1 % of the normalisation scale of each variable


INPUT_NOISE = f"encoder input: random noise, std {INPUT_NOISE_STD:g} (normalised units)"


def _store_analyses(run, model: LoadedModel, t0, hours: int) -> None:
    """Download and keep the analysis every MEDIUM_RANGE_ANALYSIS_EVERY h of the rollout, as
    aifs_snap_verif_<valid>.pt in the cache (the valid time only); the ones already there or not out yet are skipped."""
    import datetime as _dt
    import os

    from aifs_lens.data import download_real_snapshot, snapshot_is_current

    if run.options.get("download_analyses") is False:
        return
    key = (str(run.cache_dir), t0, hours)
    if key in _ANALYSES_CHECKED:                                        # once per run: both rollout steps use it
        return
    _ANALYSES_CHECKED.add(key)
    latest = _dt.datetime.utcnow() - _dt.timedelta(hours=9)          # open data appears some hours after the time
    for lead in range(MEDIUM_RANGE_ANALYSIS_EVERY, hours + 1, MEDIUM_RANGE_ANALYSIS_EVERY):
        valid = t0 + _dt.timedelta(hours=lead)
        path = os.path.join(run.cache_dir, f"aifs_snap_verif_{valid:%Y%m%d%H}.pt")
        if valid > latest or (os.path.isfile(path) and snapshot_is_current(path)):
            continue
        try:
            download_real_snapshot(path, date=f"{valid:%Y%m%d}", time=f"{valid:%H%M}", ckpt_path=model.ckpt, verbose=False,
                                   single_time=True)
            print(f"stored the analysis of {valid:%Y-%m-%d %H}Z (+{lead} h): {path}")
        except Exception as e:
            print(f"no analysis for {valid:%Y-%m-%d %H}Z (+{lead} h): {str(e).splitlines()[0][:160]}")


def _set_chunks(anemoi_block, n: int) -> None:
    """The mappers in n parts (anemoi-models 0.6 reads a variable of its own for the mappers)."""
    anemoi_block.NUM_CHUNKS_INFERENCE = n
    if hasattr(anemoi_block, "NUM_CHUNKS_INFERENCE_MAPPER"):
        anemoi_block.NUM_CHUNKS_INFERENCE_MAPPER = n


def _with_runner(fn, model: LoadedModel):
    """``fn(SimpleRunner)`` with the GPU free for anemoi-inference and its mappers in chunks."""
    import anemoi.models.layers.block as anemoi_block
    from anemoi.inference.runners.simple import SimpleRunner

    model.net.cpu()                                                    # the GPU for the runner
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    # The mappers in chunks of destination points during the rollouts only (the same
    # result; all 1.6 M decoder edges at once do not fit on a 23 GB GPU). anemoi-models
    # reads ANEMOI_INFERENCE_NUM_CHUNKS once into this module variable, used at each call.
    import inspect
    if "input_states" not in inspect.signature(SimpleRunner.run).parameters:   # anemoi-inference < 0.12 (venv v2)
        class SimpleRunner(SimpleRunner):                                       # noqa: F811
            def run(self, *, input_states, **kw):
                return super().run(input_state=input_states, **kw)
    chunks_before = anemoi_block.NUM_CHUNKS_INFERENCE
    _set_chunks(anemoi_block, MEDIUM_RANGE_CHUNKS)
    try:
        return fn(SimpleRunner)
    finally:
        _set_chunks(anemoi_block, chunks_before)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        model.net.to(model.device)


def _medium_range(run, model: LoadedModel, graph: Graph, inputs: EncoderInputs, SimpleRunner, changes: list[str],
                  hours: int) -> dict:
    """Rollouts to +hours h with anemoi-inference: the normal model, then the model with each change. Returns, per
    change (and "normal") and lead time where an analysis is stored, per variable: skill = MSE(forecast - analysis) /
    MSE(persistence - analysis) (as forecast_test; persistence = the state at the start; area-weighted), and
    rmse_norm = the RMSE against the analysis in normalised units."""
    import datetime as _dt
    import os

    runner = SimpleRunner(model.ckpt, device="cuda" if torch.cuda.is_available() else "cpu")
    imodel = runner.model
    net = imodel.model
    hooks.fix_noise(net)                                  # AIFS-ENS: the same noise in every rollout; 1.1: nothing
    n2i = imodel.data_indices.name_to_index
    norm = next(m for m in imodel.pre_processors.modules() if type(m).__name__ == "InputNormalizer")
    mul_all = norm._norm_mul.detach().cpu().numpy().astype(np.float64)
    add_all = norm._norm_add.detach().cpu().numpy().astype(np.float64)

    t0 = _dt.datetime.fromisoformat(inputs.timestamp)
    x = inputs.x_snapshot[0, :, 0].detach().cpu().numpy().astype(np.float64)   # [2, n_data, vars] normalised
    fields = {v: ((x[:, :, i] - add_all[n2i[v]]) / mul_all[n2i[v]]).astype(np.float32)
              for i, v in enumerate(inputs.var_order)}
    state = dict(date=t0, latitudes=graph.data_latlon_deg[:, 0].astype(np.float64),
                 longitudes=graph.data_latlon_deg[:, 1].astype(np.float64), fields=fields)

    def analysis(valid):
        for name in (f"aifs_snap_verif_{valid:%Y%m%d%H}.pt", f"aifs_snap_{valid:%Y%m%d%H}.pt"):
            p = os.path.join(run.cache_dir, name)
            if os.path.isfile(p):
                d = load_state(p)[0][0, -1, 0].float().numpy()
                return {v: d[:, i] for i, v in enumerate(inputs.var_order)}
        return None

    def rollout(name):
        tm = time.time()
        for s in runner.run(input_states=state, lead_time=f"{hours}h"):
            yield int(round((s["date"] - t0).total_seconds() / 3600)), s["fields"]
        print(f"  {name}: {hours // 6} steps in {time.time() - tm:.0f} s")

    changes = [MEDIUM_RANGE_CONTROL] + [c for c in changes if c != MEDIUM_RANGE_CONTROL]
    # one 6-hour step first: if the mappers in MEDIUM_RANGE_CHUNKS parts do not fit on this GPU, use more
    # parts for every rollout (one step needs about the same memory for every change)
    import anemoi.models.layers.block as anemoi_block
    try:
        for _ in runner.run(input_states=state, lead_time="6h"):
            pass
        print(f"the mappers in {anemoi_block.NUM_CHUNKS_INFERENCE} parts during the rollouts")
    except torch.cuda.OutOfMemoryError:
        _set_chunks(anemoi_block, MEDIUM_RANGE_CHUNKS_SAFE)
        torch.cuda.empty_cache()
        print(f"out of GPU memory with {MEDIUM_RANGE_CHUNKS} parts: the mappers in {MEDIUM_RANGE_CHUNKS_SAFE} parts")
    _store_analyses(run, model, t0, hours)
    if any(" head" in c for c in changes):
        _record_fixed_means(runner, state)
        print("fixed head means recorded from a one-step normal forecast")
    print(f"rollout from {t0:%Y-%m-%d %H}Z to +{hours} h with anemoi-inference")

    def phys(f, v):
        return np.asarray(f[v], dtype=np.float64) * mul_all[n2i[v]] + add_all[n2i[v]]

    def mse(a, b):
        return float(graph.area_mean((a - b) ** 2))

    init = {v: x[-1, :, i] for i, v in enumerate(inputs.var_order)}                # the state at the start
    truth, skill, persist = {}, {}, {}
    leads = []
    for lead, f in rollout("normal"):
        leads.append(lead)
        a = analysis(t0 + _dt.timedelta(hours=lead))
        if a is not None:
            truth[lead] = a
            persist[lead] = {v: mse(init[v], a[v]) for v in f if v in n2i and v in a and v in init}
            skill.setdefault("normal", {})[lead] = {v: mse(phys(f, v), a[v]) / max(p_, 1e-30)
                                                    for v, p_ in persist[lead].items()}
    print(f"analyses in the cache for the lead times: {sorted(truth) or 'none'}")
    for name in changes:
        undo = _medium_range_change(net, graph, name)
        try:
            for lead, f in rollout(name):
                if lead in truth:
                    skill.setdefault(name, {})[lead] = {v: mse(phys(f, v), truth[lead][v]) / max(p_, 1e-30)
                                                        for v, p_ in persist[lead].items()}
                if name.endswith(FIRST_STEP_ONLY) and lead == min(leads):     # the normal model from step 2 on
                    undo()
                    undo = lambda: None                                       # noqa: E731
        finally:
            undo()
    del runner, imodel, net
    print("\nskill = MSE / MSE of persistence (the state at the start), median over the variables")
    for name in ["normal"] + changes:
        print(f" {name:56s}" + "".join(f"  +{l}h {np.median(list(skill[name][l].values())):.3f}"
                                       for l in sorted(skill.get(name, {}))))
    # RMSE against the analysis in normalised units (each variable times its normalisation scale)
    rmse_norm = {n: {l: {v: float(np.sqrt(r * persist[l][v]) * abs(mul_all[n2i[v]])) for v, r in sv.items()}
                     for l, sv in sk.items()} for n, sk in skill.items()}
    return dict(leads=leads, skill=skill, rmse_norm=rmse_norm)


class _Spectra:
    """Power spectra by total wave number l on the N320 grid (spherical-harmonic transform)."""

    def __init__(self, graph: Graph):
        from aifs_lens.utils.sht import SphericalHarmonicTransform

        # spherical-harmonic transform of the reduced Gaussian grid: the points come ring by ring
        # (pole to pole), longitude rising from 0 in each ring
        lat = np.round(graph.data_latlon_deg[:, 0], 6)
        starts = np.flatnonzero(np.r_[True, lat[1:] != lat[:-1]])
        n_ring = np.diff(np.r_[starts, len(lat)])
        assert len(np.unique(lat)) == len(starts), "the N320 points are not stored ring by ring"
        self.sht = SphericalHarmonicTransform(lons_per_lat=[int(n) for n in n_ring],
                                              truncation=min(SPECTRA_TRUNCATION, len(n_ring) - 1))

    def spectrum(self, field) -> np.ndarray:
        """Power by total wave number l (sum over m of |a_lm|^2), l = 0 .. truncation."""
        dev = next(iter(self.sht.buffers()), torch.zeros(0)).device
        c = self.sht(torch.as_tensor(field[None], dtype=torch.float32, device=dev))
        return (c.real ** 2 + c.imag ** 2).sum(-1)[0].double().cpu().numpy()


FIRST_STEP_ONLY = " (first step only)"
