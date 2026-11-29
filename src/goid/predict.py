"""Unified predictor: per-set game embeddings/features from several models -> centroid similarity
-> weighted z-score ensemble -> optional re-ranking -> top-5. Also runs the same pipeline in
size-matched pool CV, so local validation and test-time prediction share one code path.

python -m goid.predict --models bow:runs/b015_tok5_attn/best.pt:1 --models2 $(cat configs/fusion_v2_components.txt) \
    --rerank1 sinkhorn:0.2 --rerank2 scgibbs:0.9:120:1.3 --out outputs/submission_player.csv [--cv]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .data import SETS, load_candidates, load_queries
from .nn.evalcv import matched_centroid_cv
from .poolcv import make_split, topk_score
from .prep import PROC
from .rerank import dual_softmax, sinkhorn, zrow
from .submission import validate_submission, write_submission
from .tfidf_baseline import game_tokens

_CACHE: dict = {}
DEV = os.environ.get("GOID_DEVICE", "cuda:0")  # shared GPUs: pick the one with free memory


def feats_tfidf(p: str, meta: int = 1):
    """Returns (cand_feats, query_feats) dense L2-normalised (fit on cands+queries of the set)."""
    key = ("tfidf", p, meta)
    if key not in _CACHE:
        c = load_candidates(p)
        q = load_queries(p)
        cd = [game_tokens(s, col, meta=meta) for s, col in zip(c["sgf_content"], c["color"])]
        qd = [game_tokens(s, col, meta=meta) for qq in q for s, col in qq["games"]]
        vec = TfidfVectorizer(analyzer=lambda d: d, sublinear_tf=True, min_df=2, dtype=np.float32).fit(cd + qd)
        _CACHE[key] = (normalize(vec.transform(cd)).toarray(), normalize(vec.transform(qd)).toarray())
    return _CACHE[key]


def feats_bow(p: str, ckpt: str, device=None, pre=False):
    device = device or DEV
    from .bow.train import Bow, BowNet, embed
    key = ("bow", p, ckpt, pre)
    if key not in _CACHE:
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        a = ck["args"]
        m = BowNet(ck["vocab"], a["d"], a["emb"], a["hidden"], pool=a.get("pool", "mean")).to(device)
        m.load_state_dict(ck["model"])
        tag = a.get("tag", "bow")
        _CACHE[key] = (embed(m, Bow(f"cand_{p}", tag), device, pre=pre), embed(m, Bow(f"query_{p}", tag), device, pre=pre))
    return _CACHE[key]


def feats_tf(p: str, ckpt: str, device=None, tta=8):
    device = device or DEV
    from .nn.data import load
    from .nn.evalcv import embed
    from .nn.model import GoStyleFormer
    key = ("tf", p, ckpt, tta)
    if key not in _CACHE:
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        a = ck["args"]
        m = GoStyleFormer(a["d"], a["layers"], a["heads"], 4 * a["d"], a["L"], a["emb"], a["drop"]).to(device)
        m.load_state_dict(ck["model"])
        _CACHE[key] = (embed(m, load(f"cand_{p}"), a["L"], device, tta=tta),
                       embed(m, load(f"query_{p}"), a["L"], device, tta=tta))
    return _CACHE[key]


def feats_bowopp(p: str, ckpt: str, device=None):
    """Opponent-perspective embeddings (weak repeated-opponent signal)."""
    device = device or DEV
    from .analysis.opp_side import opp_bow
    from .bow.train import BowNet, embed
    key = ("bowopp", p, ckpt)
    if key not in _CACHE:
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        a = ck["args"]; tag = a.get("tag", "bow")
        tokset = {"bow": 1, "bow2": 2, "bow3": 3, "bow4": 4, "bow5": 5, "bow6": 6}[tag]
        vocab = json.loads((PROC / f"{tag}_vocab.json").read_text())
        m = BowNet(ck["vocab"], a["d"], a["emb"], a["hidden"], pool=a.get("pool", "mean")).to(device)
        m.load_state_dict(ck["model"])
        _CACHE[key] = tuple(embed(m, opp_bow(f"{kind}_{p}", vocab, tokset, cache_tag=f"opp{tag}"), device)
                            for kind in ("cand", "query"))
    return _CACHE[key]


def feats_cnn(p: str, ckpt: str, device=None, K=64):
    """GoStyleCNN full-board decision embeddings (goid.nn.boardcnn)."""
    device = device or DEV
    from .nn.boardcnn import GoStyleCNN, Store, embed
    key = ("cnn", p, ckpt, K)
    if key not in _CACHE:
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        a = ck["args"]
        m = GoStyleCNN(a["c"], a["blocks"], a["d"], a["emb"], coord=bool(a.get("coord", 0))).to(device).to(memory_format=torch.channels_last)
        m.load_state_dict(ck["model"])
        _CACHE[key] = tuple(embed(m, Store(f"{kind}_{p}"), device, K, a["tmax"]) for kind in ("cand", "query"))
    return _CACHE[key]


def feats_msf(p: str, ckpt: str, device=None, tta=8, mcd=0, pre=False, sep=False):
    """MoveSeqFormer embeddings (goid.nn.msf). mcd: MC-dropout passes (spec suffix @mcd<k>); pre: pre-projection
    features (@pre)."""
    device = device or DEV
    from .nn.msf import MSF, MSFStore, embed
    key = ("msf", p, ckpt, tta, mcd, pre, sep)
    if key not in _CACHE:
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        a = ck["args"]
        m = MSF(ck["npat"], ck["ndia"], a["d"], a["layers"], a["heads"], max(a["L"], a.get("maxply", 0)), a["emb"], a["drop"], a.get("patch", 0)).to(device)
        m.load_state_dict(ck["model"])
        tta = 1 if a.get("nosym", 0) else tta
        cq = tuple(embed(m, MSFStore(f"{kind}_{p}", a.get("patch", 0)), a["L"], device, tta=tta, crops=a.get("crops"),
                         mcd=mcd, pre=pre, sep=sep and kind == "cand") for kind in ("cand", "query"))
        _CACHE[key] = _sep_out(cq) if sep else cq
    return _CACHE[key]


def _sep_out(cq):
    """((cand mean, per-pass cand (n, K, d) f16), query) -> (cand mean, query, per-pass cand)."""
    (c, ca), q = cq
    return c, q, ca


def feats_msfopp(p: str, ckpt: str, device=None):
    """MSF embedding of the OPPONENT's play in each game (pcol flipped): repeated-opponent / club signal."""
    device = device or DEV
    from .nn.msf import MSF, MSFStore, embed
    key = ("msfopp", p, ckpt)
    if key not in _CACHE:
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        a = ck["args"]
        m = MSF(ck["npat"], ck["ndia"], a["d"], a["layers"], a["heads"], max(a["L"], a.get("maxply", 0)), a["emb"], a["drop"], a.get("patch", 0)).to(device)
        m.load_state_dict(ck["model"])
        out = []
        for kind in ("cand", "query"):
            st = MSFStore(f"{kind}_{p}", a.get("patch", 0))
            st.pcol = 1 - st.pcol
            out.append(embed(m, st, a["L"], device, tta=1 if a.get("nosym", 0) else 8))
        _CACHE[key] = tuple(out)
    return _CACHE[key]


def feats_ttt(p: str, kind: str, ckpt: str, steps: int, lr: float, cv_seed=None, device=None, tseed: int = 0, mcd: int = 0,
              head: bool = False, lp: int = 0, pre: bool = False, tpre: bool = False, sep: bool = False, tcrop: int = 0):
    """Test-time-adapted embeddings: fine-tune on this pool's labelled candidate games (goid.nn.ttt), then embed.
    cv_seed: exclude that pool-CV split's held-out pseudo-query games (leak-free CV); None = all games (submission).
    head: also return the trained CosFace head (one L2-normalised prototype per candidate, rows = sorted owner ids)."""
    device = device or DEV
    from .nn.ttt import finetune, finetune_bow, load_msf, pool_labels
    torch.manual_seed(tseed)
    if kind == "msfttt":
        from .nn.msf import MSFStore, embed
        model, a = load_msf(ckpt, device)
        st = MSFStore(f"cand_{p}", a.get("patch", 0))
        tr, lab, n = pool_labels(st.owner, p, cv_seed)
        o = {}
        finetune(model, a, st, tr, lab, n, device, [steps], lr, 1e-3, 128, m=0.2, seed=tseed, out=o, lp_steps=lp, pre=tpre,
                 tcrop=tcrop)
        tta = 1 if a.get("nosym", 0) else 8
        cq = tuple(embed(model, MSFStore(f"{k}_{p}", a.get("patch", 0)), a["L"], device, tta=tta, crops=a.get("crops"),
                         mcd=mcd, pre=pre, sep=sep and k == "cand") for k in ("cand", "query"))
        if sep:
            return _sep_out(cq)
        return cq + (o["W"],) if head else cq
    from .bow.train import Bow, BowNet, embed as bembed
    ck = torch.load(ckpt, map_location="cpu", weights_only=False); a = ck["args"]
    model = BowNet(ck["vocab"], a["d"], a["emb"], a["hidden"], pool=a.get("pool", "mean")).to(device)
    model.load_state_dict(ck["model"])
    tag = a.get("tag", "bow")
    bow = Bow(f"cand_{p}", tag)
    owner = np.load(PROC / f"cand_{p}.npz")["owner"]
    tr, lab, n = pool_labels(owner, p, cv_seed)
    finetune_bow(model, bow, tr, lab, n, device, steps, lr)
    return bembed(model, bow, device), bembed(model, Bow(f"query_{p}", tag), device)


def feats_pf(p: str):
    """p001 policy 'typicality' summaries of the player's own moves (goid.nn.polfeat + analysis.polfeat_cv),
    z-scored over the set's candidate+query games. Needs data/proc/pf_{cand,query}_<p>.npz."""
    from .analysis.polfeat_cv import summary
    key = ("pf", p)
    if key not in _CACHE:
        C, Q = summary(f"cand_{p}"), summary(f"query_{p}")
        A = np.concatenate([C, Q]); mu, sd = np.nanmean(A, 0), np.nanstd(A, 0) + 1e-6
        _CACHE[key] = tuple(np.nan_to_num((X - mu) / sd).astype(np.float32) for X in (C, Q))
    return _CACHE[key]


def feats_kgh(p: str, tag: str = ""):
    """KataGo human-SL move-likelihood profile of the player's moves per game (goid.kgh; needs
    data/featcache/kgh_<p><tag>_p*.npz), z-scored over the set's candidate+question games."""
    from .kgh import game_feats
    key = ("kgh", p, tag)
    if key not in _CACHE:
        F, ncg = game_feats(p, tag)
        F = np.nan_to_num((F - F.mean(0)) / (F.std(0) + 1e-6)).astype(np.float32)
        _CACHE[key] = (F[:ncg], F[ncg:])
    return _CACHE[key]


def feats_orient(p: str):
    """Raw (NOT symmetry-canonical) opening-orientation TF-IDF (goid.analysis.orient)."""
    from .analysis.orient import raw_tokens
    key = ("orient", p)
    if key not in _CACHE:
        docs = {}
        for kind in ("cand", "query"):
            z = np.load(PROC / f"{kind}_{p}.npz")
            mv, mc, off, pc = z["mv"], z["mc"], z["off"], z["pcol"]
            docs[kind] = [raw_tokens(mv[off[i]:off[i + 1]], mc[off[i]:off[i + 1]], int(pc[i])) for i in range(len(off) - 1)]
        vec = TfidfVectorizer(analyzer=lambda d: d, sublinear_tf=True, min_df=2, dtype=np.float32).fit(docs["cand"] + docs["query"])
        _CACHE[key] = (normalize(vec.transform(docs["cand"])).toarray(), normalize(vec.transform(docs["query"])).toarray())
    return _CACHE[key]


FCACHE = PROC.parent / "featcache"  # gitignored (data/); dense embedding models only


def get_feats(spec: str, p: str):
    """Disk-cached (keyed by spec, set and checkpoint mtime) so experiments in separate processes reuse embeddings."""
    kind, *rest = spec.split(":")
    if kind not in ("bow", "msf", "msfopp", "cnn", "tf", "bowopp", "msfttt", "bowttt", "msftth"):
        return _get_feats(spec, p)
    import hashlib
    ck = Path(rest[0].split("@")[0].split("#")[0])
    tag = hashlib.md5(f"{spec}|{p}|{ck.stat().st_mtime_ns if ck.exists() else 0}".encode()).hexdigest()[:12]
    f = FCACHE / f"{kind}_{p}_{ck.parent.name}_{tag}.npz"
    if f.exists():
        z = np.load(f)
        return (z["c"], z["q"], z["w"]) if "w" in z.files else (z["c"], z["q"], z["ca"]) if "ca" in z.files else (z["c"], z["q"])
    out = _get_feats(spec, p)
    FCACHE.mkdir(parents=True, exist_ok=True)
    if _is_sep(spec):
        np.savez(f, c=out[0], q=out[1], ca=out[2])
        sp2 = _drop_sep(spec)  # the same run also serves the plain (mean-of-passes) spec
        tag2 = hashlib.md5(f"{sp2}|{p}|{ck.stat().st_mtime_ns if ck.exists() else 0}".encode()).hexdigest()[:12]
        f2 = FCACHE / f"{kind}_{p}_{ck.parent.name}_{tag2}.npz"
        if not f2.exists():
            np.savez(f2, c=out[0], q=out[1])
    elif kind == "msftth":
        np.savez(f, c=out[0], q=out[1], w=out[2])
        # the same TTT run also serves the plain centroid spec (one adaptation per model / split)
        sp2 = "msfttt:" + spec.split(":", 1)[1]
        tag2 = hashlib.md5(f"{sp2}|{p}|{ck.stat().st_mtime_ns if ck.exists() else 0}".encode()).hexdigest()[:12]
        f2 = FCACHE / f"msfttt_{p}_{ck.parent.name}_{tag2}.npz"
        if not f2.exists():
            np.savez(f2, c=out[0], q=out[1])
    else:
        np.savez(f, c=out[0], q=out[1])
    return out


def _is_sep(spec: str) -> bool:
    return "sep" in spec.partition("#cv")[0].partition("@")[2].split(",")


def _drop_sep(spec: str) -> str:
    """'msf:x@mcd4,pre,sep#cv0' -> 'msf:x@mcd4,pre#cv0'."""
    head, _, cv = spec.partition("#cv")
    base, _, opt = head.partition("@")
    opt = ",".join(o for o in opt.split(",") if o and o != "sep")
    return base + (f"@{opt}" if opt else "") + (f"#cv{cv}" if cv else "")


def _get_feats(spec: str, p: str):
    spec, _, cv = spec.partition("#cv")
    spec, _, opt = spec.partition("@")  # options (comma-separated): mcd<k> = MC-dropout TTA, lp<n> = LP-FT head steps,
    # pre = pre-projection features (MSF / BoW), tpre = TTT with the pool head on the pre-projection representation,
    # sep = keep the MC-dropout passes of the candidate games separately -> %prb trains on them (augmentation),
    # tcrop<L> = TTT on random L-move windows (augmentation; embeddings still on full games)
    opts = {o.rstrip("0123456789"): int(o[len(o.rstrip("0123456789")):] or 0) for o in opt.split(",") if o}
    mcd, lp, pre = opts.get("mcd", 0), opts.get("lp", 0), "pre" in opts  # pre = pre-projection features
    tpre = "tpre" in opts  # TTT with the pool head on the pre-projection representation (implies pre features)
    pre = pre or tpre
    sep = "sep" in opts  # also keep the individual MC-dropout passes of the candidate games (probe augmentation)
    kind, *rest = spec.split(":")
    if kind in ("msfttt", "bowttt", "msftth"):  # msfttt:<ckpt>:<steps>:<lr>[:<tseed>][@mcd<k>][#cv<seed>]
        # msftth = same adaptation, scored against the trained head prototypes instead of profile centroids
        return feats_ttt(p, "msfttt" if kind == "msftth" else kind, rest[0], int(rest[1]), float(rest[2]),
                         int(cv) if cv else None, tseed=int(rest[3]) if len(rest) > 3 else 0, mcd=mcd,
                         head=kind == "msftth", lp=lp, pre=pre, tpre=tpre, sep=sep, tcrop=opts.get("tcrop", 0))
    if kind == "cnn":
        return feats_cnn(p, rest[0])
    if kind == "msf":
        return feats_msf(p, rest[0], mcd=mcd, pre=pre, sep=sep)
    if kind == "msfopp":
        return feats_msfopp(p, rest[0])
    if kind == "orient":
        return feats_orient(p)
    if kind == "pf":
        return feats_pf(p)
    if kind == "kgh":
        return feats_kgh(p, rest[0] if rest and rest[0] != "all" else "")
    if kind == "tfidf":
        return feats_tfidf(p, int(rest[0]) if rest and rest[0] else 1)
    if kind == "bow":
        return feats_bow(p, rest[0], pre=pre)
    if kind == "bowopp":
        return feats_bowopp(p, rest[0])
    if kind == "tf":
        return feats_tf(p, rest[0])
    raise ValueError(spec)


def parse_models(specs):
    """'kind:arg:weight' -> list of (feature_spec, weight)."""
    out = []
    for s in specs:
        parts = s.split(":")
        w = float(parts[-1])
        out.append((":".join(parts[:-1]), w))
    return out


def apply_rerank(S, rr: str | None, grp=None):
    if not rr or rr == "none":
        return S
    kind, *arg = rr.split(":")
    tau = float(arg[0]) if arg else 1.0
    if kind == "groupcap":
        # v2 questions: owners distinct WITHIN a num_games group, independent across groups (H1, see
        # goid.analysis.v2sim). Per-group Sinkhorn with a free-mass dummy row. No-op without groups (pool-CV).
        if grp is None:
            return S
        from .analysis.v2sim import groupcap
        return groupcap(zrow(S), np.asarray(grp), tau)
    if kind == "scgibbs":
        # v2: average of the two structured assignments (z-scored): structcap(tau, iters) + exact posterior gibbscap(T)
        # scgibbs:<tau>:<iters>:<T>   (final-day bundle eval: seed +0.0011 7/8, cross-pool +0.0006 6/8, priv2 +0.0005)
        if grp is None:
            raise ValueError("scgibbs needs question groups")
        from .analysis.gibbscap import gibbscap
        from .analysis.v2sim import structcap
        tau = float(arg[0]) if arg else 0.9
        it = int(arg[1]) if len(arg) > 1 else 120
        T = float(arg[2]) if len(arg) > 2 else 1.3
        Z = zrow(S); g = np.asarray(grp)
        return zrow(structcap(Z, g, tau, iters=it)) + zrow(gibbscap(Z, g, T))
    if kind == "gibbscap":
        # v2: exact posterior marginals under the same capacity structure (Gibbs + swap moves); gibbscap:<T>[:<sweeps>]
        if grp is None:
            raise ValueError("gibbscap needs question groups")
        from .analysis.gibbscap import gibbscap
        return gibbscap(zrow(S), np.asarray(grp), float(arg[0]) if arg else 1.3, sweeps=int(arg[1]) if len(arg) > 1 else 600)
    if kind == "structcap":
        # v2: capacity sets {q2, q3, q5} and {q1, q3} measured on the real test (goid.analysis.v2sim.structcap)
        if grp is None:
            return S
        from .analysis.v2sim import structcap
        return structcap(zrow(S), np.asarray(grp), tau, iters=int(arg[1]) if len(arg) > 1 else 40)  # structcap:<tau>[:<iters>]
    if kind == "sinkhorn":
        return sinkhorn(S, tau)
    if kind == "dual":
        return dual_softmax(S, tau, float(arg[1]) if len(arg) > 1 else 1.0)
    raise ValueError(rr)


def centroid_S(Cf, Qf, cand_owner, q_owner, nq):
    npl = int(cand_owner.max()) + 1
    P = np.zeros((npl, Cf.shape[1]), np.float32)
    np.add.at(P, cand_owner, Cf)
    P /= np.linalg.norm(P, axis=1, keepdims=True) + 1e-9
    Q = np.zeros((nq, Qf.shape[1]), np.float32)
    np.add.at(Q, q_owner, Qf)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True) + 1e-9
    return Q @ P.T


def combine(Ss, ws):
    return sum(w * zrow(S) for S, w in zip(Ss, ws))


def is_adapted(spec: str) -> bool:
    """Pool-adapted (TTT) specs need the leak-free #cv<seed> feature variant in pool-CV."""
    return spec.split(":")[0] in ("msfttt", "bowttt", "msftth")


def _split_probe(spec: str):
    """'<spec>%prb<steps>' -> (spec, steps); steps 0 = plain spec."""
    base, _, st = spec.partition("%prb")
    return base, int(st) if st else 0


def _probe(F, spec, tr, lab, n, steps, seed):
    """Pool prototype probe on the candidate games tr; `sep` specs train on every MC-dropout pass of those games."""
    from .proto import probe
    if _is_sep(spec):
        ca = F[2][tr].astype(np.float32); K = ca.shape[1]
        X = ca.reshape(-1, ca.shape[2]); X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
        return probe(X, np.arange(len(X)), np.repeat(lab, K), n, steps, seed=seed)
    return probe(F[0], tr, lab, n, steps, seed=seed)


def cv_S(spec: str, p: str, seed: int, owner=None):
    """Size-matched pool-CV similarity (nq, ncand) and truth for one spec and split.
    Scorers: profile centroid (default), trained TTT head (msftth:), frozen-embedding prototype probe (%prb<steps>)."""
    owner = np.load(PROC / f"cand_{p}.npz")["owner"] if owner is None else owner
    spec, prb = _split_probe(spec)
    F = get_feats(f"{spec}#cv{seed}" if is_adapted(spec) else spec, p)
    if prb:
        pids, games_of, qs = make_split(owner, p, seed)
        Q = np.stack([F[0][h].sum(0) for _, h in qs]); Q /= np.linalg.norm(Q, axis=1, keepdims=True) + 1e-9
        truth = np.array([i for i, _ in qs])
        if os.environ.get("GOID_PROBE_CV", "matched") != "matched":  # legacy: one probe, class i trained on 10 - nq_i games
            from .nn.ttt import pool_labels
            tr, lab, n = pool_labels(owner, p, seed)
            return Q @ _probe(F, spec, tr, lab, n, prb, seed).T, truth
        # size-matched (as matched_centroid_cv): one probe per query-size group n, EVERY class trained on exactly
        # 10 - n games (classes whose own pseudo-query has another size may use those games: that query is scored by
        # its own group's probe) -> no "true class has fewer/more training games than the rest" artifact.
        rng = np.random.default_rng(seed + 7)
        nq = np.array([len(h) for _, h in qs]); held = [set(h.tolist()) for _, h in qs]
        S = np.zeros((len(qs), len(pids)), np.float32)
        for n_ in sorted(set(nq.tolist())):
            rows = np.flatnonzero(nq == n_)
            tr, lab = [], []
            for i, gl in enumerate(games_of):
                pool = [g for g in gl if g not in held[i]] if nq[i] == n_ else list(gl)
                pick = rng.choice(pool, size=min(len(pool), len(gl) - n_), replace=False)
                tr += pick.tolist(); lab += [i] * len(pick)
            S[rows] = Q[rows] @ _probe(F, spec, np.array(tr), np.array(lab), len(pids), prb, seed).T
        return S, truth
    if spec.split(":")[0] == "msftth":
        _, _, qs = make_split(owner, p, seed)
        Q = np.stack([F[0][h].sum(0) for _, h in qs]); Q /= np.linalg.norm(Q, axis=1, keepdims=True) + 1e-9
        return Q @ F[2].T, np.array([i for i, _ in qs])
    return matched_centroid_cv(F[0], owner, p, seeds=(seed,), return_S=True)


def test_S(spec: str, p: str, cz, qz, nq: int):
    """Submission similarity (questions x candidates) for one spec."""
    spec, prb = _split_probe(spec)
    F = get_feats(spec, p)
    if prb:
        from .nn.ttt import pool_labels
        tr, lab, n = pool_labels(cz["owner"], p, None)
        Q = np.zeros((nq, F[1].shape[1]), np.float32)
        np.add.at(Q, qz["owner"], F[1]); Q /= np.linalg.norm(Q, axis=1, keepdims=True) + 1e-9
        return Q @ _probe(F, spec, tr, lab, n, prb, 0).T
    if spec.split(":")[0] == "msftth":
        Q = np.zeros((nq, F[1].shape[1]), np.float32)
        np.add.at(Q, qz["owner"], F[1]); Q /= np.linalg.norm(Q, axis=1, keepdims=True) + 1e-9
        return Q @ F[2].T
    return centroid_S(F[0], F[1], cz["owner"], qz["owner"], nq)


def run_cv(models, rerank1, rerank2, seeds=(0, 1)):
    res = {}
    for p in ("pub", "pub2"):
        owner = np.load(PROC / f"cand_{p}.npz")["owner"]
        sc = []
        for seed in seeds:
            Ss, truth = [], None
            for spec, w in models:
                S, truth = cv_S(spec, p, seed, owner)
                Ss.append(S)
            S = apply_rerank(combine(Ss, [w for _, w in models]), rerank2 if p.endswith("2") else rerank1)
            sc.append(topk_score(S, truth)["score"])
        res[p] = float(np.mean(sc))
    res["mean"] = float(np.mean([res["pub"], res["pub2"]]))
    return res


def run_predict(models, rerank1, rerank2, out: Path, v2_trivial=False):
    rows = {}
    for p in SETS:
        cz = np.load(PROC / f"cand_{p}.npz")
        qz = np.load(PROC / f"query_{p}.npz")
        pids, qids = cz["players"], qz["qids"]
        Ss = []
        for spec, w in models:
            Ss.append(test_S(spec, p, cz, qz, len(qids)))
        S = apply_rerank(combine(Ss, [w for _, w in models]), rerank2 if p.endswith("2") else rerank1)
        if v2_trivial and p.endswith("2"):
            S = np.zeros_like(S); S[:, :5] = np.arange(5, 0, -1)
        top = np.argsort(-S, axis=1)[:, :5]
        for i, q in enumerate(qids):
            rows[str(q)] = [str(x) for x in pids[top[i]]]
    write_submission(rows, out)
    return validate_submission(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="kind[:arg]:weight, e.g. tfidf:1:1 bow:runs/b001/best.pt:1")
    ap.add_argument("--models2", nargs="+", default=None, help="separate model list for v2 sets (default = --models)")
    ap.add_argument("--rerank1", default="none")
    ap.add_argument("--rerank2", default="none")
    ap.add_argument("--xrr", default=None, help="v2 cross-encoder re-rank '<xenc ckpt>:<K>:<w>' (before rerank2)")
    ap.add_argument("--rr2", default=None, help="v2 learning-to-rank stage '<model>[,<model>...]:<K>:<alpha>' (goid.rr; LightGBM .txt and neural .pt, several = bag), before rerank2")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--cv", action="store_true")
    a = ap.parse_args()
    m1 = parse_models(a.models)
    m2 = parse_models(a.models2) if a.models2 else m1
    if a.cv:
        r1 = run_cv(m1, a.rerank1, a.rerank2)
        r2 = run_cv(m2, a.rerank1, a.rerank2) if a.models2 else r1
        res = {"pub": r1["pub"], "pub2": r2["pub2"]}
        res["mean"] = (res["pub"] + res["pub2"]) / 2
        print("CV", json.dumps({k: round(v, 4) for k, v in res.items()}))
    if a.out:
        print(run_predict_split(m1, m2, a.rerank1, a.rerank2, a.out, a.xrr, a.rr2))


def cross_rerank(S, p, xspec):
    """xspec = '<xenc ckpt>:<K>:<w>': re-score each query's top-K candidates with the cross-encoder (goid.nn.xenc):
    mean same-player logit over all (query game, candidate game) pairs, added as w * sd_K(S) * z_K(cross)."""
    from .analysis.rerank_cv import zk
    from .nn.msf import MSFStore
    from .nn.xenc import load_xenc, score_pairs
    ck, K, w = xspec.rsplit(":", 2); K, w = int(K), float(w)
    model, _, ea = load_xenc(ck, DEV)
    cs, qs = MSFStore(f"cand_{p}", 0), MSFStore(f"query_{p}", 0)
    games_c = [np.flatnonzero(cs.owner == j) for j in range(S.shape[1])]
    games_q = [np.flatnonzero(qs.owner == i) for i in range(S.shape[0])]
    top = np.argsort(-S, 1)[:, :K]
    ia, ib, key = [], [], []
    for i in range(S.shape[0]):
        for kc, c in enumerate(top[i]):
            for g in games_q[i]:
                for h in games_c[c]:
                    ia.append(g); ib.append(h); key.append(i * K + kc)
    lg = score_pairs(model, qs, np.array(ia), cs, np.array(ib), ea["L"], DEV)
    key = np.array(key)
    X = (np.bincount(key, weights=lg, minlength=S.shape[0] * K) /
         np.maximum(np.bincount(key, minlength=S.shape[0] * K), 1)).reshape(S.shape[0], K)
    out = S.copy(); base = np.take_along_axis(S, top, 1)
    np.put_along_axis(out, top, base + w * base.std(1, keepdims=True) * zk(X), 1)
    return out


def run_predict_split(m1, m2, rerank1, rerank2, out, xrr=None, rr2=None):
    rows = {}
    for p in SETS:
        models = m2 if p.endswith("2") else m1
        cz = np.load(PROC / f"cand_{p}.npz")
        qz = np.load(PROC / f"query_{p}.npz")
        pids, qids = cz["players"], qz["qids"]
        Ss = []
        for spec, w in models:
            Ss.append(test_S(spec, p, cz, qz, len(qids)))
        grp = np.bincount(qz["owner"], minlength=len(qids))  # num_games per question
        S = combine(Ss, [w for _, w in models])
        if rr2 and p.endswith("2"):  # learning-to-rank second stage (goid.rr) on the fused top-K
            from . import rr
            path, K, alpha = rr2.rsplit(":", 2)
            Zc = np.stack([zrow(s).astype(np.float32) for s in Ss])
            S, top, X = rr.features(Zc, np.array([w for _, w in models], np.float32), int(K), *rr.qfeats(qz, len(qids)))
            S = rr.blend(S, top, rr.predict_bag(rr.load_models(path.split(",")), X), float(alpha))
        if xrr and p.endswith("2"):
            S = cross_rerank(S, p, xrr)
        S = apply_rerank(S, rerank2 if p.endswith("2") else rerank1, grp)
        top = np.argsort(-S, axis=1)[:, :5]
        for i, q in enumerate(qids):
            rows[str(q)] = [str(x) for x in pids[top[i]]]
    write_submission(rows, out)
    return validate_submission(out)


if __name__ == "__main__":
    main()
