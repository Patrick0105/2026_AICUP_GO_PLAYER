"""Second-stage learning-to-rank re-ranker for the v2 sets (LightGBM lambdarank over the fused top-K candidates).

The learned linear fusion (`goid.ens_opt lr`) sums row-z-scored component similarities.  This stage re-scores each
question's top-K fused candidates with gradient-boosted trees on
  fused score, gap to the question's best, log position, deviation from the top-K mean,
  every component's row z-score and log rank (1 = that component's best candidate),
  question size, black share and log mean length of the query games,
trained on the size-matched pool-CV splits (pub2/priv2 x seeds 0-3, the same cached z-scored matrices the fusion uses).
Final score on the top-K = zrow(fused) + alpha * (pred - mean_K(pred)) (alpha <= 0: pure re-rank); then groupcap.

python -m goid.rr --base submissions/<ver>/models2.txt --out submissions/<ver>/rr2.txt [--K 30 --rounds 600 --leaves 63]
python -m goid.rr --base submissions/<ver>/models2.txt --out submissions/<ver>/rr2_nn16.pt --nn 16    (neural set rankers, CPU)
predict: --rr2 submissions/<ver>/rr2.txt[,<more models>]:30:<alpha>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

PARAMS = dict(objective="lambdarank", metric="ndcg", verbose=-1, num_threads=12, lambdarank_truncation_level=10,
              label_gain=[0, 1], seed=0, deterministic=True, force_row_wise=True)


def qfeats(z: dict, n: int):
    """Per-question size, black share and mean length of its games (z = cand/query npz; owner = question index)."""
    own, pcol, glen = z["owner"], z["pcol"], np.diff(z["off"])
    nq = np.bincount(own, minlength=n).astype(np.float32)
    qcol = np.bincount(own, weights=(pcol == 0), minlength=n) / np.maximum(nq, 1)
    qlen = np.bincount(own, weights=glen, minlength=n) / np.maximum(nq, 1)
    return nq, qcol.astype(np.float32), qlen.astype(np.float32)


def features(Zc: np.ndarray, ws: np.ndarray, K: int, nq, qcol, qlen):
    """Zc (C, n, ncand) row-z-scored component similarities, ws (C,) fusion weights.
    Returns fused S (n, ncand), top (n, K) candidate indices, X (n, K, F)."""
    S = np.tensordot(ws, Zc, 1).astype(np.float32)
    n = S.shape[0]
    rows = np.arange(n)[:, None]
    top = np.argsort(-S, 1)[:, :K]
    Zt = Zc[:, rows, top]
    Rk = np.stack([(Zc[c][:, None, :] > Zt[c][:, :, None]).sum(2) + 1 for c in range(len(Zc))]).astype(np.float32)
    Ft = S[rows, top]
    f = [Ft[..., None], (Ft - Ft[:, :1])[..., None], np.log(np.arange(1, K + 1, dtype=np.float32))[None, :, None].repeat(n, 0),
         np.moveaxis(Zt, 0, -1), np.log(np.moveaxis(Rk, 0, -1)), (Ft - Ft.mean(1, keepdims=True))[..., None]]
    for v in (nq, qcol, np.log(np.maximum(qlen, 1))):
        f.append(np.repeat(np.asarray(v, np.float32)[:, None, None], K, 1))
    return S, top, np.concatenate(f, -1).astype(np.float32)


def blend(S, top, pred, alpha):
    """Row-z-scored fused score + alpha * (pred - mean_K pred) on the top-K (alpha <= 0: pure re-rank of the top-K)."""
    out = ((S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-9)).astype(np.float32)
    rows = np.arange(len(S))[:, None]
    if alpha <= 0:
        out[rows, top] = 1e3 + pred
    else:
        out[rows, top] += alpha * (pred - pred.mean(1, keepdims=True))
    return out


def cv_data(specs, ws, K, seeds=(0, 1, 2, 3)):
    """Feature tensors of every CV split, built from the cached z-scored CV matrices (goid.ens_opt.load_Z)."""
    from .ens_opt import load_Z
    from .poolcv import make_split
    from .prep import PROC
    out = []
    for st in ("pub2", "priv2"):
        cz = np.load(PROC / f"cand_{st}.npz")
        owner, pcol, glen = cz["owner"], cz["pcol"], np.diff(cz["off"])
        for sd in seeds:
            Zc, t = [], None
            for sp in specs:
                z, t = load_Z(sp, st, sd, owner)
                Zc.append(z.astype(np.float32))
            _, _, qs = make_split(owner, st, sd)
            nq = np.array([len(h) for _, h in qs], np.float32)
            qcol = np.array([np.mean(pcol[h] == 0) for _, h in qs], np.float32)
            qlen = np.array([np.mean(glen[h]) for _, h in qs], np.float32)
            S, top, X = features(np.stack(Zc), ws, K, nq, qcol, qlen)
            out.append(dict(st=st, sd=sd, S=S, t=t, top=top, X=X, y=(top == t[:, None]).astype(np.int32), nq=nq))
    return out


def train(data, K, params, rounds):
    import lightgbm as lgb
    X = np.concatenate([d["X"].reshape(-1, d["X"].shape[-1]) for d in data])
    y = np.concatenate([d["y"].ravel() for d in data])
    grp = np.full(sum(len(d["y"]) for d in data), K)
    return lgb.train(dict(PARAMS, **params), lgb.Dataset(X, y, group=grp), num_boost_round=rounds)


NN_CFG = dict(h=192, layers=2, heads=4, drop=0.2, fdrop=0.1, epochs=40, lr=1e-3, wd=0.02, bs=128)


def _set_ranker(f, c):
    """Permutation-equivariant scorer of a question's top-K candidates: MLP encoder + self-attention (SetRank-style)."""
    import torch.nn as tn

    class SetRanker(tn.Module):
        def __init__(self):
            super().__init__()
            self.inp = tn.Sequential(tn.Linear(f, c["h"]), tn.GELU(), tn.Dropout(c["drop"]), tn.Linear(c["h"], c["h"]), tn.GELU())
            self.enc = tn.TransformerEncoder(tn.TransformerEncoderLayer(c["h"], c["heads"], 2 * c["h"], c["drop"], "gelu",
                                                                        batch_first=True, norm_first=True), c["layers"],
                                             enable_nested_tensor=False)
            self.out = tn.Sequential(tn.LayerNorm(c["h"]), tn.Dropout(c["drop"]), tn.Linear(c["h"], 1))

        def forward(self, x):
            h = self.inp(x)
            return self.out(h + self.enc(h)).squeeze(-1)

    return SetRanker()


def train_nn(data, seed, threads=12, device="cpu"):
    """One neural set ranker (softmax cross-entropy over the top-K, feature dropout). CPU and CUDA runs are each repeatable
    (deterministic algorithms, fixed seeds, CUBLAS_WORKSPACE_CONFIG set by main before the first GPU operation)."""
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    torch.set_num_threads(threads)
    if device != "cpu":
        torch.use_deterministic_algorithms(True, warn_only=True)
    torch.manual_seed(seed)
    c = NN_CFG
    X = np.concatenate([d["X"] for d in data])
    y = np.concatenate([d["y"] for d in data])
    F = X.shape[-1]
    flat = X.reshape(-1, F)
    mu, sd = flat.mean(0), flat.std(0) + 1e-6
    keep = y.sum(1) > 0
    Xn = torch.from_numpy(np.clip((X[keep] - mu) / sd, -6, 6)).float().to(device)
    lab = torch.from_numpy(y[keep].argmax(1)).to(device)
    net = _set_ranker(F, c).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=c["lr"], weight_decay=c["wd"])
    per = len(Xn) // c["bs"]
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, c["lr"], total_steps=c["epochs"] * per, pct_start=0.1)
    net.train()
    # the default GPU attention kernel (memory-efficient) varies between runs; the plain math kernel repeats exactly
    with sdpa_kernel(SDPBackend.MATH):
        for _ in range(c["epochs"]):
            perm = torch.randperm(len(Xn), device=device)
            for i in range(per):
                idx = perm[i * c["bs"]:(i + 1) * c["bs"]]
                xb = Xn[idx]
                mask = (torch.rand(xb.shape[0], 1, F, device=device) > c["fdrop"]).float()
                loss = torch.nn.functional.cross_entropy(net(xb * mask), lab[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sch.step()
    return dict(state={k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, mu=torch.from_numpy(mu),
                sd=torch.from_numpy(sd), F=F, cfg=dict(c))


def predict_nn(m, X, threads=12):
    import torch
    torch.set_num_threads(threads)
    net = _set_ranker(m["F"], m["cfg"])
    net.load_state_dict(m["state"])
    net.eval()
    x = torch.from_numpy(np.clip((np.asarray(X)[..., :m["F"]] - m["mu"].numpy()) / m["sd"].numpy(), -6, 6)).float()
    with torch.no_grad():
        return torch.cat([net(x[i:i + 512]) for i in range(0, len(x), 512)]).numpy()


def load_models(paths):
    """Second-stage members in file order: LightGBM model files, and .pt files holding a list of neural rankers."""
    out = []
    for f in paths:
        if f.endswith(".pt"):
            import torch
            out.extend(torch.load(f, map_location="cpu", weights_only=True))
        else:
            import lightgbm as lgb
            out.append(lgb.Booster(model_file=f))
    return out


def predict(booster, X):
    """Question features are the last 3 columns: a model trained without them (--qf 0) expects fewer features."""
    if isinstance(booster, dict):
        return predict_nn(booster, X, PARAMS["num_threads"])
    X = X[..., :booster.num_feature()]
    return booster.predict(X.reshape(-1, X.shape[-1]), num_threads=PARAMS["num_threads"]).reshape(X.shape[:2])


def predict_bag(boosters, X):
    """Average of row-standardised predictions of several re-rankers (seed bagging), rescaled to the first model's row
    std so that the blend weight alpha keeps its meaning. One booster = plain predict()."""
    ps = [predict(b, X) for b in boosters]
    if len(ps) == 1:
        return ps[0]
    std = lambda p: (p - p.mean(1, keepdims=True)) / (p.std(1, keepdims=True) + 1e-9)
    return np.mean([std(p) for p in ps], 0) * ps[0].std(1, keepdims=True)


def parse_base(path):
    toks = Path(path).read_text().split()
    specs = [t.rsplit(":", 1)[0] for t in toks]
    ws = np.array([float(t.rsplit(":", 1)[1]) for t in toks], np.float32)
    keep = ws > 0
    return [s for s, k in zip(specs, keep) if k], ws[keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="models2.txt (spec:weight tokens) of the fused ensemble")
    ap.add_argument("--out", required=True)
    ap.add_argument("--K", type=int, default=30)
    ap.add_argument("--rounds", type=int, default=600)
    ap.add_argument("--leaves", type=int, default=63)
    ap.add_argument("--min_leaf", type=int, default=50)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--ff", type=float, default=0.5)
    ap.add_argument("--l2", type=float, default=1.0)
    ap.add_argument("--qf", type=int, default=1, help="0: drop the 3 question features (size / colour / length)")
    ap.add_argument("--trunc", type=int, default=10, help="lambdarank_truncation_level (3 = focus on the top-3 swaps)")
    ap.add_argument("--seed", type=int, default=0, help="LightGBM seed (feature_fraction sampling) - for seed bagging")
    ap.add_argument("--nn", type=int, default=0, help="train this many neural set rankers (seeds --seed ...) into a .pt file")
    ap.add_argument("--nn_device", default="cpu", help="device for the neural rankers (e.g. cuda:0)")
    a = ap.parse_args()
    specs, ws = parse_base(a.base)
    params = dict(num_leaves=a.leaves, min_data_in_leaf=a.min_leaf, learning_rate=a.lr, feature_fraction=a.ff, lambda_l2=a.l2,
                  lambdarank_truncation_level=a.trunc, seed=a.seed)
    data = cv_data(specs, ws, a.K)
    if not a.qf:
        data = [dict(d, X=d["X"][..., :-3]) for d in data]
    if a.nn:
        import os
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch
        torch.save([train_nn(data, a.seed + s, PARAMS["num_threads"], a.nn_device) for s in range(a.nn)], a.out)
        print(f"saved {a.out}: {a.nn} neural rankers (seeds {a.seed}..{a.seed + a.nn - 1}), {len(specs)} components, K {a.K}, qf {a.qf}")
        return
    bst = train(data, a.K, params, a.rounds)
    bst.save_model(a.out)
    print(f"saved {a.out}: {len(specs)} components, K {a.K}, qf {a.qf}, {bst.num_feature()} features, {params}, rounds {a.rounds}")


if __name__ == "__main__":
    main()
