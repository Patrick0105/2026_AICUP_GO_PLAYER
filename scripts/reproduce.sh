#!/usr/bin/env bash
# TEAM_12379 - AI CUP 2026 Go competition, Task 1 (player identification): reproduce the final submission.
#
#   bash scripts/reproduce.sh               full pipeline: preprocessing -> training -> features -> re-rankers -> prediction
#   bash scripts/reproduce.sh --skip-train  use the released weights (runs/, rerankers/, data/) and run inference only
#
# Inputs : official test package (TESTZIP, default name below) in the repository root; the training set and the OGS
#          archive are downloaded automatically.
# Output : outputs/submission_player.csv (1,600 rows: question_id, top_1 ... top_5)
# Environment variables: GPU (default cuda:0), TESTZIP.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python -I"
GPU="${GPU:-cuda:0}"
TESTZIP="${TESTZIP:-aicup2026_player_identification_v2_tests_20261108_fix_readme.zip}"
SKIP_TRAIN=0; [ "${1:-}" = "--skip-train" ] && SKIP_TRAIN=1

# ---------------------------------------------------------------- 0. environment
[ -x .venv/bin/python ] || python3 -m venv .venv
.venv/bin/pip install -q -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
.venv/bin/pip install -q -e .

# ---------------------------------------------------------------- 1. data
mkdir -p data/raw/tests_v2 data/raw/train_v1.1 data/dl data/ext/ogs outputs rerankers
[ -d data/raw/tests_v2/tests ] || unzip -q -o "$TESTZIP" -d data/raw/tests_v2
if [ ! -d data/raw/train_v1.1/training ]; then
  curl -sL -o data/dl/aicup2026_go_training_v1.1.tar.xz \
    https://github.com/AILAB-NDHU/aicup2026-go-dataset/releases/download/v1.1/aicup2026_go_training_v1.1.tar.xz
  tar -xJf data/dl/aicup2026_go_training_v1.1.tar.xz -C data/raw/train_v1.1
fi

# ---------------------------------------------------------------- 2. preprocessing (SGF -> arrays, board features, tokens)
$PY -m goid.prep                    # data/proc/{train,cand_*,query_*}.npz
$PY -m goid.bow.tokens 2            # token sets for the bag-of-tokens encoders
$PY -m goid.bow.tokens 3
$PY -m goid.bow.tokens 5            # set 3 + absolute board-orientation tokens
$PY -m goid.movefeat                # per-move categorical features (patterns, liberties, ...)
$PY -m goid.movefeat_ext --lut      # radius-2 pattern lookup table

if [ "$SKIP_TRAIN" = 0 ]; then
  # ------------------------------------------------------------ 3. external identities (OGS) and packed training stores
  [ -f data/ext/ogs/sgfs-by-date.tar.gz ] || $PY tools/pdl.py \
    https://archive.org/download/ogs2021/sgfs-by-date.tar.gz data/ext/ogs/sgfs-by-date.tar.gz --conns 12
  $PY -m goid.ext.ogs --min_games 40 --cap 150 --max_players 12000                  # 12,000 OGS players
  $PY -m goid.ext.ogs --min_games 40 --cap 150 --max_players 30000 --out ogs28k     # all 28,430 qualifying players
  $PY -m goid.movefeat_ext --names ogs ogs28k
  $PY -m goid.nn.packed --out trainxo --stores train cand_pub cand_priv ogs
  $PY -m goid.nn.packed --out trainxo28 --stores train cand_pub cand_priv ogs28k
  $PY -m goid.nn.packed --out trainxo320 --lmax 320 --stores train cand_pub cand_priv ogs
  $PY -m goid.nn.packed --out trainxo28_320 --lmax 320 --stores train cand_pub cand_priv ogs28k
  $PY -m goid.nn.packed --out trainxv320 --lmax 320 --stores train cand_pub cand_priv   # in-domain fine-tuning store

  # ------------------------------------------------------------ 4. bag-of-tokens encoders
  B="$PY -m goid.bow.train --pool attn --device $GPU --steps 6000 --eval_every 1000"
  $B --name b004_tok2_attn --tag bow2
  $B --name b005_tok3_attn --tag bow3
  $B --name b015_tok5_attn --tag bow5
  $B --name b017_tok5_attn_s2 --tag bow5 --seed 2
  $B --name b020_tok5_wide --tag bow5 --d 512 --hidden 2048

  # ------------------------------------------------------------ 5. MoveSeqFormer (stage 1: identity pre-training)
  M="$PY -m goid.nn.msf --device $GPU --nosym 1"
  C="--ckpt_every 1000 --accum 4 --patch 48 --evsets pub2 priv2 --lr 5e-4 --warmup 1000 --m_warm 0"
  $M --name m003_msf4x256_nosym --steps 14000 --eval_every 2000 --accum 2
  $M --name m004_msf4x256_nosym_s1_24k --steps 24000 --eval_every 3000 --seed 1 --accum 2
  $M --name m008_msf4x256_nosym_s3_extra --steps 24000 --eval_every 3000 --seed 3 --accum 2 --extra cand_pub cand_priv --evsets pub2 priv2
  $M --name m010_msf_patch48 --steps 16000 --eval_every 4000 --seed 5 --accum 2 --patch 48
  $M --name m012_msf_ogs_32k --steps 32000 --eval_every 4000 --seed 7 --accum 2 --extra cand_pub cand_priv ogs --evsets pub2 priv2
  $M --name m013_msf_patch48_extra --steps 24000 --eval_every 4000 --seed 9 --accum 2 --patch 48 --extra cand_pub cand_priv --evsets pub2 priv2
  $M --name m014_msf_patch_ogs --steps 28000 --eval_every 4000 --seed 13 --accum 2 --patch 48 --extra cand_pub cand_priv ogs --evsets pub2 priv2
  $M --name m015_msf_patch_ogs_48k --steps 48000 --eval_every 4000 --ckpt_every 1000 --seed 15 --accum 4 --patch 48 \
     --packed trainxo --evsets pub2 priv2
  $M --name m016_msf_patch_ogs28_56k --steps 56000 --eval_every 4000 --ckpt_every 1000 --seed 16 --accum 4 --patch 48 \
     --packed trainxo28 --evsets pub2 priv2
  # warm restarts and the 320-move context
  $M --name m017_msf_m015_restart32k --steps 32000 --eval_every 4000 --seed 17 --packed trainxo $C --init runs/m015_msf_patch_ogs_48k/resume.pt
  $M --name m019_msf_L320_from_m017 --steps 20000 --eval_every 4000 --seed 19 --packed trainxo320 --L 320 $C --init runs/m017_msf_m015_restart32k/resume.pt
  $M --name m021_msf_L320_m019_restart --steps 20000 --eval_every 4000 --seed 21 --packed trainxo320 --L 320 $C --init runs/m019_msf_L320_from_m017/resume.pt
  $M --name m020_msf_L320_from_m016 --steps 20000 --eval_every 4000 --seed 20 --packed trainxo28_320 --L 320 $C --init runs/m016_msf_patch_ogs28_56k/resume.pt
  $M --name m022_msf_L320_6L_from_m021 --steps 18000 --eval_every 3000 --seed 22 --packed trainxo320 --L 320 --layers 6 $C --init runs/m021_msf_L320_m019_restart/resume.pt
  $M --name m023_msf_L320_m020_restart --steps 20000 --eval_every 4000 --seed 23 --packed trainxo28_320 --L 320 $C --init runs/m020_msf_L320_from_m016/resume.pt
  $M --name m024_msf_L320_6L_m022_restart --steps 24000 --eval_every 4000 --seed 24 --packed trainxo320 --L 320 --layers 6 $C --init runs/m022_msf_L320_6L_from_m021/resume.pt
  $M --name m025_msf_L320_6L_from_m023 --steps 24000 --eval_every 4000 --seed 25 --packed trainxo28_320 --L 320 --layers 6 $C --init runs/m023_msf_L320_m020_restart/resume.pt
  $M --name m026_msf_L320_6L_m024_restart --steps 24000 --eval_every 4000 --seed 26 --packed trainxo320 --L 320 --layers 6 $C --init runs/m024_msf_L320_6L_m022_restart/resume.pt
  $M --name m027_msf_L320_6L_m025_restart --steps 24000 --eval_every 4000 --seed 27 --packed trainxo28_320 --L 320 --layers 6 $C --init runs/m025_msf_L320_6L_from_m023/resume.pt
  $M --name m033_msf_L320_6L_m025_indomain --steps 14000 --eval_every 3500 --seed 33 --packed trainxo28_320 --L 320 --layers 6 $C \
     --extra_w 0.33 --init runs/m025_msf_L320_6L_from_m023/resume.pt   # OGS sampled with weight 0.33 (more in-domain data)

  # ------------------------------------------------------------ 6. MoveSeqFormer (stage 2: in-domain fine-tuning, 1,500 steps)
  X="--steps 1500 --eval_every 300 --ckpt_every 0 --accum 4 --patch 48 --packed trainxv320 --L 320 --evsets pub2 priv2 --init_head_prefix 1 --lr 2e-4 --warmup 50 --m_warm 0"
  for R in m019_msf_L320_from_m017:m019xv_1500 m021_msf_L320_m019_restart:m021xv_1500 m020_msf_L320_from_m016:m020xv_1500 \
           m023_msf_L320_m020_restart:m023_msf_L320_m020_restart_xv; do
    $M --name "${R#*:}" $X --init "runs/${R%%:*}/resume.pt"
  done
  for R in m022_msf_L320_6L_from_m021 m024_msf_L320_6L_m022_restart m025_msf_L320_6L_from_m023 m026_msf_L320_6L_m024_restart \
           m027_msf_L320_6L_m025_restart m033_msf_L320_6L_m025_indomain; do
    $M --name "${R}_xv" $X --layers 6 --init "runs/$R/resume.pt"
  done
fi

# ---------------------------------------------------------------- 7. KataGo human-SL move-likelihood features (v2 pools)
bash tools/katago/setup.sh
[ -f data/featcache/kgh_priv2_p0.npz ] || $PY -m goid.kgh --sets pub2 priv2 --profiles rank_12k rank_2d --device 0 --stride 2 --maxply 300 --tag _p0
[ -f data/featcache/kgh_priv2_p1.npz ] || $PY -m goid.kgh --sets pub2 priv2 --profiles rank_4k rank_6d --device 0 --stride 2 --maxply 300 --tag _p1

# ---------------------------------------------------------------- 8. second-stage re-rankers (LightGBM x8 + neural set rankers x32)
# Trained on simulated questions from the candidate pools; the first file sets the scale of the bag, so keep this order.
BASE=configs/fusion_v2_components.txt
RR=""
for ts in 3:0 3:1 3:2 10:0 3:3 3:4 3:5 10:1; do
  F=rerankers/rr2_t${ts%:*}s${ts#*:}.txt
  [ -f "$F" ] || OMP_NUM_THREADS=12 $PY -m goid.rr --base $BASE --out "$F" \
    --K 30 --rounds 600 --leaves 63 --min_leaf 50 --lr 0.05 --ff 0.5 --l2 1.0 --qf 1 --trunc ${ts%:*} --seed ${ts#*:}
  RR=${RR:+$RR,}$F
done
for sd in 0 16; do
  F=rerankers/rr2_nn16s$sd.pt
  [ -f "$F" ] || OMP_NUM_THREADS=12 $PY -m goid.rr --base $BASE --out "$F" --K 30 --qf 1 --nn 16 --seed $sd --nn_device $GPU
  RR=$RR,$F
done

# ---------------------------------------------------------------- 9. prediction (v1: Sinkhorn; v2: fusion -> re-ranking -> structured assignment)
V1="bow:runs/b015_tok5_attn/best.pt:1 bow:runs/b017_tok5_attn_s2/best.pt:0.15 bow:runs/b005_tok3_attn/best.pt:0.7 \
bow:runs/b004_tok2_attn/best.pt:0.7 msf:runs/m003_msf4x256_nosym/best.pt:0.1 msf:runs/m025_msf_L320_6L_from_m023_xv/best.pt@mcd4:1 \
msf:runs/m021xv_1500/best.pt@mcd4:1 msf:runs/m033_msf_L320_6L_m025_indomain_xv/best.pt@mcd4:1 msf:runs/m022_msf_L320_6L_from_m021_xv/best.pt@mcd4:1"
$PY -m goid.predict --models $V1 --models2 $(cat $BASE) \
  --rerank1 sinkhorn:0.2 --rerank2 scgibbs:0.9:120:1.3 --rr2 "$RR:30:1.0" --out outputs/submission_player.csv
echo "done -> outputs/submission_player.csv"
