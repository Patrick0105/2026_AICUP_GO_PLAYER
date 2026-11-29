"""Write + strictly validate submission_player.csv (1,600 rows, 4 prefixes)."""
from __future__ import annotations

import csv
from pathlib import Path

from .data import SETS, load_candidates, load_queries


def write_submission(rows: dict[str, list[str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["question_id", "top_1", "top_2", "top_3", "top_4", "top_5"])
        for qid, tops in rows.items():
            w.writerow([qid] + list(tops))


def validate_submission(path: Path) -> dict:
    """Raise AssertionError on any rule violation. Returns a small summary."""
    expected_q = {}
    cand_ids = {}
    for p in SETS:
        for q in load_queries(p):
            expected_q[q["question_id"]] = p
        cand_ids[p] = set(load_candidates(p)["player_id"])
    seen = set()
    with open(path, encoding="utf-8") as f:
        r = csv.reader(f)
        header = next(r)
        assert header == ["question_id", "top_1", "top_2", "top_3", "top_4", "top_5"], header
        for row in r:
            assert len(row) == 6, row
            qid, tops = row[0], row[1:]
            assert qid in expected_q, f"unknown qid {qid}"
            assert qid not in seen, f"dup qid {qid}"
            seen.add(qid)
            p = expected_q[qid]
            assert len(set(tops)) == 5, f"dup/missing tops {row}"
            for t in tops:
                assert t.startswith(p + "_p_"), f"prefix mismatch {row}"
                assert t in cand_ids[p], f"not in candidate pool {row}"
    assert seen == set(expected_q), f"missing {len(set(expected_q) - seen)} qids"
    return {"rows": len(seen), "ok": True}
