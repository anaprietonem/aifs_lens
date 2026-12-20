"""The encoder and the decoder rebuilt from their layers, for two views of a change of one input part.

A mapper block (encoder: N320 -> O96; decoder: O96 -> N320), for a destination node i with sources j:
    t_i = emb_dst(destination input),  x_j = emb_src(source input) (decoder: the processor output, no embedding)
    k_j, v_j = W_K LN(x_j), W_V LN(x_j);  q_i, r_i = W_Q LN(t_i), W_S LN(t_i);  e_ij = W_E (edge attributes)
    a_ij = softmax_j(q_i . (k_j + e_ij) / sqrt(d)),  m_i = sum_j a_ij (v_j + e_ij)        (each head)
    y_i = P (m_i + r_i) + t_i,  out_i = y_i + MLP(LN(y_i))        (decoder: out_i = extractor(y_i + MLP(LN(y_i))))

1. chain_change: one input part changed, the block run again (exact); how much each link changes, per head:
   the values v_j, the messages m_i, the attention update P_h m_i (encoder: P_h (m_i + r_i), with the self term),
   the self term P_h r_i (decoder) and the node MLP update (all heads together).
2. path_change: the same change, to first order (torch.func.jvp), split into 4 paths that add up exactly to the
   first-order change: values (v and e in the messages), weights (a), self term (r) and skip (t added directly).
   Each path is the derivative with the change stopped (detach) in the other three. Per head: P_h dm (values,
   weights paths), P_h dr (self term path); and the whole block after the MLP. The check: the sum of the paths
   against the exact change of the rerun.
"""
from __future__ import annotations

import numpy as np
import torch

PATHS = ("values", "weights", "self", "skip")
HEAD_SENS = ("values", "weights", "attention_weights", "messages", "update")   # the per-head numbers of path_change


class MapperFunction:
    """One mapper (model.net.encoder or model.net.decoder) as a function of its 3 inputs: the source input, the
    destination input and the edge attributes (in the order of mapper.edge_index_base). chunk: destinations per
    piece (the decoder does not fit at once)."""

    def __init__(self, mapper, encoder: bool, n_dst: int, chunk: int | None = None):
        self.mapper, self.blk, self.encoder = mapper, mapper.proc, encoder
        assert not self.blk.qk_norm, "this function assumes no query/key normalisation"
        self.H, self.d = self.blk.num_heads, self.blk.out_channels_conv
        dev = self.blk.projection.weight.device
        ei = mapper.edge_index_base.to(dev)
        self.src, self.dst = ei[0].long(), ei[1].long()
        self.order = torch.argsort(self.dst, stable=True)
        self.n_dst = n_dst
        starts = list(range(0, n_dst, chunk or n_dst))
        b = torch.searchsorted(self.dst[self.order], torch.tensor(starts + [n_dst], device=dev))
        self.pieces = [(s, min(n_dst, s + (chunk or n_dst)), self.order[b[i]:b[i + 1]]) for i, s in enumerate(starts)]
        self.P = self.blk.projection.weight.detach().float().view(-1, self.H, self.d)        # [C, heads, d]

    def edge_attr(self):
        return self.mapper.trainable(self.mapper.edge_attr, 1).detach().float()

    def sources(self, src_in):
        """k and v of all the sources [n_src, heads, d]."""
        x = self.mapper.emb_nodes_src(src_in) if self.encoder else src_in
        xs = self.blk.layer_norm_attention_src(x)
        return self.blk.lin_key(xs).view(-1, self.H, self.d), self.blk.lin_value(xs).view(-1, self.H, self.d)

    def piece(self, src_in, dst_in, ea, p, keep=None, kv=None, want_a=False):
        """The block for the destinations of piece p. keep: None (no path stopped) or one of PATHS (the change is
        stopped in the other three). kv: (k, v) of all the sources, computed once (then src_in is not used).
        Returns m, r [n, heads, d], the MLP update and the output (want_a: also the weights a [edges, heads])."""
        lo, hi, eidx = self.pieces[p]
        H, d = self.H, self.d
        k, v = self.sources(src_in) if kv is None else kv
        t = self.mapper.emb_nodes_dst(dst_in[lo:hi])
        tn = self.blk.layer_norm_attention_dest(t)
        q, r = self.blk.lin_query(tn).view(-1, H, d), self.blk.lin_self(tn).view(-1, H, d)
        s_, dl = self.src[eidx], self.dst[eidx] - lo
        e = self.blk.lin_edge(ea[eidx]).view(-1, H, d)
        n = hi - lo
        ms, aa = [], []
        for h in range(H):
            sc = (q[dl, h] * (k[s_, h] + e[:, h])).sum(-1) / d ** 0.5
            mx = torch.full((n,), -torch.inf, device=sc.device).scatter_reduce(0, dl, sc.detach(), "amax")
            ex = (sc - mx[dl]).exp()
            a = ex / torch.zeros(n, device=sc.device).index_add(0, dl, ex)[dl]
            val = v[s_, h] + e[:, h]
            if want_a:
                aa.append(a)
            if keep not in (None, "weights"):
                a = a.detach()
            if keep not in (None, "values"):
                val = val.detach()
            ms.append(torch.zeros((n, d), device=sc.device).index_add(0, dl, a[:, None] * val))
        m = torch.stack(ms, dim=1)
        r_ = r if keep in (None, "self") else r.detach()
        t_ = t if keep in (None, "skip") else t.detach()
        y = self.blk.projection((m + r_).reshape(n, H * d)) + t_
        mlp = self.blk.run_node_dst_mlp(y)
        out = y + mlp if self.encoder else self.mapper.node_data_extractor(y + mlp)
        if want_a:
            return m, r_, mlp, out, torch.stack(aa, dim=1)
        return m, r_, mlp, out

    def parts(self, dst_in, ea, p, kv):
        """The pieces of the block for the destinations of piece p (no gradient): the weights a [edges, heads], the
        values v_j + e_ij [edges, heads, d], r [n, heads, d], t, y, the MLP update and the output."""
        lo, hi, eidx = self.pieces[p]
        H, d = self.H, self.d
        k, v = kv
        t = self.mapper.emb_nodes_dst(dst_in[lo:hi])
        tn = self.blk.layer_norm_attention_dest(t)
        q, r = self.blk.lin_query(tn).view(-1, H, d), self.blk.lin_self(tn).view(-1, H, d)
        s_, dl = self.src[eidx], self.dst[eidx] - lo
        e = self.blk.lin_edge(ea[eidx]).view(-1, H, d)
        n = hi - lo
        sc = (q[dl] * (k[s_] + e)).sum(-1) / d ** 0.5                                     # [edges, heads]
        mx = torch.full((n, H), -torch.inf, device=sc.device).scatter_reduce(
            0, dl[:, None].expand(-1, H), sc, "amax")
        ex = (sc - mx[dl]).exp()
        a = ex / torch.zeros((n, H), device=sc.device).index_add(0, dl, ex)[dl]
        val = v[s_] + e
        m = torch.zeros((n, H, d), device=sc.device).index_add(0, dl, a[..., None] * val)
        y = self.blk.projection((m + r).reshape(n, H * d)) + t
        mlp = self.blk.run_node_dst_mlp(y)
        out = y + mlp if self.encoder else self.mapper.node_data_extractor(y + mlp)
        return dict(a=a, val=val, dl=dl, n=n, r=r, t=t, y=y, mlp=mlp, out=out)

    def proj(self, z):
        """P z for z [n, heads, d], all the heads together (the projection without its bias) -> [n, C]."""
        return torch.einsum("chd,nhd->nc", self.P, z)

    def output(self, src_in, dst_in, ea):
        with torch.no_grad():
            return torch.cat([self.piece(src_in, dst_in, ea, p)[3] for p in range(len(self.pieces))])

    def head_sq(self, x):
        """sum over the nodes of |P_h x_h|^2 for each head (x [n, heads, d])."""
        return torch.stack([torch.einsum("cd,nd->nc", self.P[:, h], x[:, h]).pow(2).sum() for h in range(self.H)])


def chain_change(f: MapperFunction, base, new):
    """base, new: (src_in, dst_in, ea). Per head, the change (rms) of: the values, the messages, the attention update
    (encoder: P_h (m + r); decoder: P_h m), the self term P_h r, on common scales so the heads can be compared: the
    values and the messages / the size of those of all the heads together; the update and the self term / the size
    of the block output. The MLP update: / its own normal size (one number). On the scale of the block output (all
    / |block output|): values_out = P_h sum_j a_ij d(v_j + e_ij) (new values, normal weights), messages_out = P_h dm,
    mlp_out = the MLP update change, skip_out = the change of the destination embedding t (the skip path), y_out =
    the change of the state after the attention, y = P (m + r) + t (one number each). Also the output change (one number) and the exact output change of each piece (for path_change)."""
    H = f.H
    acc = {k: torch.zeros(H, device=f.P.device, dtype=torch.float64) for k in
           ("m_d", "m_n", "u_d", "u_n", "s_d", "s_n", "vo_d", "mo_d")}
    mlp_d = mlp_n = out_d = out_n = skip_d = y_d = st_n = 0.0
    exact = []
    with torch.no_grad():
        kv0, kv1 = f.sources(base[0]), f.sources(new[0])
        v0, v1 = kv0[1], kv1[1]
        values = ((v1 - v0).pow(2).sum(-1).sum(0) / v0.pow(2).sum().clamp_min(1e-30)).sqrt()        # / all heads
        del v0, v1
        for p in range(len(f.pieces)):
            # on the scale of the block output: the values with the normal weights, P_h sum_j a_ij d(v_j + e_ij),
            # and the messages, P_h dm
            a0, a1 = f.parts(base[1], base[2], p, kv0), f.parts(new[1], new[2], p, kv1)
            msum = lambda a, val: torch.zeros((a0["n"], f.H, f.d), device=val.device).index_add(  # noqa: E731
                0, a0["dl"], a[..., None] * val)
            acc["vo_d"] += f.head_sq(msum(a0["a"], a1["val"] - a0["val"])).double()
            acc["mo_d"] += f.head_sq(msum(a1["a"], a1["val"]) - msum(a0["a"], a0["val"])).double()
            skip_d += float((a1["t"] - a0["t"]).pow(2).sum()); y_d += float((a1["y"] - a0["y"]).pow(2).sum())
            st_n += float((a0["y"] + a0["mlp"]).pow(2).sum())       # the block state y + MLP(y), before any output layer
            del a0, a1
            m0, r0, l0, o0 = f.piece(*base, p)
            m1, r1, l1, o1 = f.piece(*new, p)
            acc["m_d"] += (m1 - m0).pow(2).sum(-1).sum(0).double(); acc["m_n"] += m0.pow(2).sum(-1).sum(0).double()
            if f.encoder:
                acc["u_d"] += f.head_sq((m1 + r1) - (m0 + r0)).double(); acc["u_n"] += f.head_sq(m0 + r0).double()
            else:
                acc["u_d"] += f.head_sq(m1 - m0).double(); acc["u_n"] += f.head_sq(m0).double()
            acc["s_d"] += f.head_sq(r1 - r0).double(); acc["s_n"] += f.head_sq(r0).double()
            mlp_d += float((l1 - l0).pow(2).sum()); mlp_n += float(l0.pow(2).sum())
            out_d += float((o1 - o0).pow(2).sum()); out_n += float(o0.pow(2).sum())
            exact.append((o1 - o0).detach().cpu())
    # the common scale: the block state y + MLP(y) (encoder: its output; decoder: the state before node_data_extractor)
    msg_all = float(acc["m_n"].sum()); out_all = max(st_n, 1e-30)
    com = lambda a, n: (acc[a] / n).sqrt().cpu().numpy()                                       # noqa: E731
    return dict(values=values.cpu().numpy(), messages=com("m_d", msg_all), update=com("u_d", out_all),
                self=com("s_d", out_all), mlp=float(np.sqrt(mlp_d / max(mlp_n, 1e-30))),
                values_out=com("vo_d", out_all), messages_out=com("mo_d", out_all),
                mlp_out=float(np.sqrt(mlp_d / out_all)), skip_out=float(np.sqrt(skip_d / out_all)),
                y_out=float(np.sqrt(y_d / out_all)),
                output=float(np.sqrt(out_d / max(out_n, 1e-30)))), exact


SENS_FRACTION = 0.1        # path_change: the sensitivities are for this part of each change (first order valid)


def path_change(f: MapperFunction, base, new, exact=None):
    """The first-order change for SENS_FRACTION of the change (input = base + SENS_FRACTION (new - base)), split into
    PATHS. Per head: |P_h dm| (values, weights) / |P_h m| (the head's output), rms over the nodes; the messages,
    |dm| / |m| (values + weights paths), and the attention update, |P_h (dm + dr)| / |P_h (m + r)| (all paths). The whole
    block after the MLP: |d out| / |out| for each path. check: |sum of the paths - the exact change of a rerun with the
    same small change| / |that exact change|. (exact: not used; kept for the callers.)"""
    H = f.H
    base = tuple(b_.detach() for b_ in base)          # no autograd graph through the inputs (they can require grad)
    tang = tuple(SENS_FRACTION * (n_.detach() - b_) for n_, b_ in zip(new, base))
    small = tuple(b_ + t_ for b_, t_ in zip(base, tang))
    acc = {k: torch.zeros(H, device=f.P.device, dtype=torch.float64) for k in
           list(PATHS) + ["head_n", "msg_d", "msg_n", "upd_d", "upd_n", "a_d", "a_n"]}
    block = {k: 0.0 for k in PATHS}
    params = [q for q in f.mapper.parameters() if q.requires_grad]
    for q in params:
        q.requires_grad_(False)
    try:
        # the exact change of the small change (a rerun), per piece, kept on the CPU
        exact_small = []
        with torch.no_grad():
            kv0, kv1 = f.sources(base[0]), f.sources(small[0])
            for p in range(len(f.pieces)):
                exact_small.append((f.piece(None, *small[1:], p, kv=kv1)[3] - f.piece(None, *base[1:], p, kv=kv0)[3]).cpu())
            del kv0, kv1
        torch.cuda.empty_cache()
        # Memory: no autograd graph (the parameters do not need gradients here), and k, v of all the sources and
        # their derivatives computed once (the encoder has 542,080 sources), not again for each piece and path.
        (k0, v0), (dk, dv) = torch.func.jvp(f.sources, (base[0],), (tang[0],))
        kv_t = tuple(t_.detach() for t_ in (k0, v0, dk, dv))
        del k0, v0, dk, dv
        return _path_pieces(f, base, tang, exact_small, kv_t, H, acc, block)
    finally:
        for q in params:
            q.requires_grad_(True)


def _path_pieces(f, base, tang, exact, kv_t, H, acc, block):
    k0, v0, dk, dv = kv_t
    out_n = err = ex_n = tot_n = 0.0
    for p in range(len(f.pieces)):
        total = dm_t = dr_t = None
        for k in PATHS:
            wa = k == "weights"                 # the weights path: the weights a and their full first-order change
            res0, res1 = torch.func.jvp(
                lambda kk, vv, b, c: f.piece(None, b, c, p, keep=k, kv=(kk, vv), want_a=wa),
                (k0, v0, base[1], base[2]), (dk, dv, tang[1], tang[2]))
            (m0, r0, _, o0), (dm, dr, _, do) = res0[:4], res1[:4]
            if wa:
                acc["a_d"] += res1[4].detach().pow(2).sum(0).double()
                acc["a_n"] += res0[4].detach().pow(2).sum(0).double()
            del res0, res1
            if k in ("values", "weights"):
                acc[k] += f.head_sq(dm).double()
            block[k] += float(do.pow(2).sum())
            total = do if total is None else total + do
            dm_t = dm if dm_t is None else dm_t + dm
            dr_t = dr if dr_t is None else dr_t + dr
            if k == "values":
                m0, r0 = m0.detach(), r0.detach()
                acc["head_n"] += f.head_sq(m0).double()
                acc["msg_n"] += m0.pow(2).sum(-1).sum(0).double()
                acc["upd_n"] += f.head_sq(m0 + r0).double()
                out_n += float(o0.detach().pow(2).sum())
            del m0, r0, o0, dm, dr, do
        acc["msg_d"] += dm_t.detach().pow(2).sum(-1).sum(0).double()
        acc["upd_d"] += f.head_sq((dm_t + dr_t).detach()).double()
        tot_n += float(total.detach().pow(2).sum())
        ex = exact[p].to(total.device)
        err += float((total - ex).pow(2).sum()); ex_n += float(ex.pow(2).sum())
        del total, ex, dm_t, dr_t
        torch.cuda.empty_cache()
    rel = lambda a, b: (acc[a] / acc[b].clamp_min(1e-30)).sqrt().detach().cpu().numpy()        # noqa: E731
    # common scales, so the heads can be compared: what a head writes / the size of the block output; its
    # messages / the size of the messages of all the heads together
    com = lambda a, n: (acc[a] / max(n, 1e-30)).sqrt().detach().cpu().numpy()                 # noqa: E731
    hs = {k: com(k, out_n) for k in ("values", "weights")}
    hs["self"] = hs["skip"] = np.full(H, np.nan)
    hs["messages"], hs["update"] = com("msg_d", float(acc["msg_n"].sum())), com("upd_d", out_n)
    hs["attention_weights"] = rel("a_d", "a_n")                     # rms of da / rms of a, over all the edges
    blk = {k: float(np.sqrt(block[k] / max(out_n, 1e-30))) for k in PATHS}
    blk["all"] = float(np.sqrt(tot_n / max(out_n, 1e-30)))           # all the paths together
    return dict(head=hs, block=blk,
                check=float(np.sqrt(err / max(ex_n, 1e-30))) if ex_n > 0 else float("nan"), fraction=SENS_FRACTION)






@torch.no_grad()
def head_sends_messages(f: MapperFunction, base, raw: bool = False):
    """For each head: what each source offers, |P_h v_j| [n_src, heads], and what each destination receives from
    the head, |P_h m_i| [n_dst, heads] (the message after the projection, without the self term). raw: also the same
    sizes without the projection, |v_jh| and |m_ih| (the 64 numbers of the head)."""
    base = tuple(b_.detach() for b_ in base)
    kv = f.sources(base[0])
    v = kv[1]
    sends = torch.stack([torch.einsum("cd,nd->nc", f.P[:, h], v[:, h]).norm(dim=1) for h in range(f.H)], dim=1)
    raw_sends = v.norm(dim=2)                                           # |v_jh|, the 64 numbers, no projection
    msgs, raw_msgs = [], []
    for p in range(len(f.pieces)):
        a = f.parts(base[1], base[2], p, kv)
        m = torch.zeros((a["n"], f.H, f.d), device=v.device).index_add(0, a["dl"], a["a"][..., None] * a["val"])
        msgs.append(torch.stack([torch.einsum("cd,nd->nc", f.P[:, h], m[:, h]).norm(dim=1) for h in range(f.H)],
                                dim=1).cpu())
        raw_msgs.append(m.norm(dim=2).cpu())
        del a, m
    if raw:
        return (sends.cpu().numpy(), torch.cat(msgs).numpy(), raw_sends.cpu().numpy(), torch.cat(raw_msgs).numpy())
    return sends.cpu().numpy(), torch.cat(msgs).numpy()


@torch.no_grad()
def head_updates(f: MapperFunction, base, raw=False):
    """At each destination: for each head, |P_h (m_ih + r_ih)| (the attention update of the head, with its self term)
    and |P_h r_ih| (the self term only) [n_dst, heads]; for all the heads together, |P (m_i + r_i)| (the attention
    update) and |P r_i + t_i| (the destination's own part: the self term and the skip) [n_dst]. No bias.
    raw: also |m_ih + r_ih| [n_dst, heads] (the update of the head without the projection), as a fifth output."""
    base = tuple(b_.detach() for b_ in base)
    kv = f.sources(base[0])
    upd, slf, tot, loc, unp = [], [], [], [], []
    for p in range(len(f.pieces)):
        a = f.parts(base[1], base[2], p, kv)
        m = torch.zeros((a["n"], f.H, f.d), device=kv[1].device).index_add(0, a["dl"], a["a"][..., None] * a["val"])
        r = a["r"]
        upd.append(torch.stack([torch.einsum("cd,nd->nc", f.P[:, h], m[:, h] + r[:, h]).norm(dim=1)
                                for h in range(f.H)], 1).cpu())
        slf.append(torch.stack([torch.einsum("cd,nd->nc", f.P[:, h], r[:, h]).norm(dim=1) for h in range(f.H)], 1).cpu())
        tot.append(f.proj(m + r).norm(dim=1).cpu())
        loc.append((f.proj(r) + a["t"]).norm(dim=1).cpu())
        unp.append((m + r).norm(dim=2).cpu())
        del a, m, r
    res = (torch.cat(upd).numpy(), torch.cat(slf).numpy(), torch.cat(tot).numpy(), torch.cat(loc).numpy())
    return res + (torch.cat(unp).numpy(),) if raw else res


PART_NAMES = ("message P m", "self term P r", "point embedding t", "MLP")


def forward_parts(f: MapperFunction, base):
    """One normal forward pass: the block state y + MLP(y) = P m + P r + b + t + MLP(y) at each destination, split into
    its parts (PART_NAMES; b, the projection bias, is the same at every node and is given apart). Returns the size of
    each part at each node [n_dst, 4], the cosine of each pair at each node [n_dst, 6] (pairs in itertools.combinations
    order) and |b|."""
    import itertools
    base = tuple(b_.detach() for b_ in base)
    sizes, coss = [], []
    with torch.no_grad():
        kv = f.sources(base[0])
        for p in range(len(f.pieces)):
            a = f.parts(base[1], base[2], p, kv)
            m = torch.zeros((a["n"], f.H, f.d), device=kv[1].device).index_add(0, a["dl"], a["a"][..., None] * a["val"])
            parts = [f.proj(m), f.proj(a["r"]), a["t"], a["mlp"]]
            nrm = [x.norm(dim=1) for x in parts]
            sizes.append(torch.stack(nrm, 1).cpu())
            coss.append(torch.stack([(parts[i] * parts[j]).sum(1) / (nrm[i] * nrm[j]).clamp_min(1e-12)
                                     for i, j in itertools.combinations(range(4), 2)], 1).cpu())
            del a, m, parts
    b = f.blk.projection.bias
    return torch.cat(sizes).numpy(), torch.cat(coss).numpy(), float(b.norm()) if b is not None else 0.0
