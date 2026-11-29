"""Loading the four test sets (pub, priv, pub2, priv2) and their candidate pools."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TEST_DIR = ROOT / "data" / "raw" / "tests_v2" / "tests"

SETS = {
    # prefix: (test file, candidate file)
    "pub": ("player_identification_test_public.csv", "player_identification_candidates_public.csv"),
    "priv": ("player_identification_test_private.csv", "player_identification_candidates_private.csv"),
    "pub2": ("player_identification_test2_public.csv", "player_identification_candidates2_public.csv"),
    "priv2": ("player_identification_test2_private.csv", "player_identification_candidates2_private.csv"),
}


def load_candidates(prefix: str) -> pd.DataFrame:
    df = pd.read_csv(TEST_DIR / SETS[prefix][1], dtype=str, keep_default_na=False)
    return df[["game_id", "player_id", "sgf_content", "color"]]


def load_queries(prefix: str):
    """Return list of dicts: {question_id, games: [(sgf, color), ...]}."""
    df = pd.read_csv(TEST_DIR / SETS[prefix][0], dtype=str, keep_default_na=False)
    out = []
    for _, r in df.iterrows():
        n = int(r["num_games"])
        games = [(r[f"sgf_{i}"], r[f"color_{i}"]) for i in range(1, n + 1)]
        out.append({"question_id": r["question_id"], "games": games})
    return out
