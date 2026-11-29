"""Check exact-game overlap between the training set and the test pools/queries."""
from __future__ import annotations

import hashlib
import re
from collections import Counter

import pandas as pd

from goid.data import ROOT, SETS, load_candidates, load_queries

TRAIN = ROOT / "data" / "raw" / "train_v1.1" / "training"
RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]


def key(sgf: str) -> str:
    moves = ";".join(re.findall(r";[BW]\[[a-s]{0,2}\]", sgf))
    return hashlib.md5(moves.encode()).hexdigest()


def load_train() -> pd.DataFrame:
    dfs = [pd.read_csv(TRAIN / f"train_{r}.csv", dtype=str, keep_default_na=False) for r in RANKS]
    return pd.concat(dfs, ignore_index=True)


def main():
    tr = load_train()
    tr["k"] = [key(s) for s in tr["sgf_content"]]
    print("train games", len(tr), "unique move-seqs", tr["k"].nunique(), "players", tr["player_id"].nunique())
    print("games/player:", tr.groupby("player_id").size().describe().round(1).to_dict())
    tk = set(tr["k"])
    for p in SETS:
        c = load_candidates(p)
        ck = [key(s) for s in c["sgf_content"]]
        q = load_queries(p)
        qk = [key(s) for qq in q for s, _ in qq["games"]]
        hit_c = sum(k in tk for k in ck)
        hit_q = sum(k in tk for k in qk)
        print(f"[{p}] cand games {len(ck)} in-train {hit_c} ({hit_c/len(ck):.1%}) | query games {len(qk)} in-train {hit_q} ({hit_q/max(1,len(qk)):.1%})"
              f" | dup within cand {len(ck)-len(set(ck))} | cand∩query {len(set(ck)&set(qk))}")


if __name__ == "__main__":
    main()
