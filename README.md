# AI CUP 2026 圍棋棋力與風格預測競賽—競賽一：從圍棋棋譜集辨識玩家（TEAM_12379）

本儲存庫為 TEAM_12379 之完整程式碼，包含資料處理、模型訓練與預測流程。最終上傳檔之 Private Leaderboard 分數為 0.8950904，Rank 14 / 136 ( 10.29% )。

## 1. 方法概述
1. **資料處理**：解析 SGF 棋譜，以自行實作之 Numba 圍棋棋盤模擬器計算每一手之棋形與戰術特徵，並產生詞袋（bag-of-tokens）token。
2. **嵌入模型**：詞袋式編碼器（3 個）與 MoveSeqFormer 走子序列 Transformer（28 個），以 CosFace 度量學習訓練，輸出每盤棋之 256 維棋風嵌入。
3. **計分成分**：候選平均向量餘弦、池內 probe、候選池測試時訓練（TTT）、MC-dropout 測試時增強與 KataGo human-SL 走子似然特徵，共 234 個成分。
4. **融合與重排**：學習式加權融合，再以 LightGBM LambdaRank ×8 與神經集合排序器 ×32 重排每題前 30 名候選。
5. **指派**：原測試集使用 Sinkhorn；新增測試集使用容量限制指派（structcap）與 Gibbs 精確後驗之平均。

## 2. 執行環境
- Ubuntu 24.04、Python 3.12、NVIDIA GPU（CUDA 12.8；開發時使用 RTX 4060 Ti 16 GB、RTX 3090 24 GB 與 RTX A6000 48 GB）。
- 建議 RAM 64 GB 以上、磁碟空間約 150 GB（完整重訓）；推論時之特徵快取亦需數十 GB。
- KataGo 需要 OpenCL 執行環境（`tools/katago/setup.sh` 會下載官方 v1.18.1 版與 `b18c384nbt-humanv0` 網路）。

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
.venv/bin/pip install -e .
```

## 3. 資料
競賽資料（官方訓練集與測試集）與外部資料（OGS 對局庫）皆不包含於本儲存庫及權重包中，請依下表自官方來源取得並放在對應位置（`data/` 已列於 `.gitignore`）。KataGo 程式與網路亦不隨附，由 `tools/katago/setup.sh` 自官方發布頁下載。

| 資料 | 取得方式 | 位置 |
|---|---|---|
| 官方測試資料 | 競賽提供之 `aicup2026_player_identification_v2_tests_20261108_fix_readme.zip`，放在儲存庫根目錄 | 解壓至 `data/raw/tests_v2/` |
| 官方訓練資料 v1.1 | 自動下載（https://github.com/AILAB-NDHU/aicup2026-go-dataset/releases/tag/v1.1） | `data/raw/train_v1.1/` |
| OGS 對局庫（外部資料） | 自動下載（https://archive.org/details/ogs2021 ，約 6.6 GB；資料頁 https://za3k.com/ogs ） | `data/ext/ogs/` |

## 4. 模型權重
權重放在本儲存庫之 GitHub Release：https://github.com/Patrick0105/2026_AICUP_GO_PLAYER/releases/tag/v1.0 。GitHub 單一檔案上限為 2 GB，因此各壓縮檔分割為數個檔案（`.001`、`.002`…），下載後先依序合併再解壓。

| 檔案 | 內容 | 分割檔 |
|---|---|---|
| `TEAM_12379_weights.zip`（約 5.0 GB）| 推論所需之全部權重：`runs/`（34 個嵌入模型）、`rerankers/`（第二階段重排器），以及嵌入模型對應之 token 詞彙表與棋形查表（`data/proc/`，由訓練資料建立，不含棋譜）| `.001`–`.003` |
| `TEAM_12379_training_checkpoints.zip`（約 4.2 GB，選用）| 10 個接續訓練用之 `runs/<name>/resume.pt`（含優化器狀態），可只重新訓練部分 warm restart 階段 | `.001`–`.002` |

於儲存庫根目錄執行（解壓後之目錄結構與程式預期相同）：
```bash
BASE=https://github.com/Patrick0105/2026_AICUP_GO_PLAYER/releases/download/v1.0
for i in 001 002 003; do curl -fL -O "$BASE/TEAM_12379_weights.zip.$i"; done
cat TEAM_12379_weights.zip.001 TEAM_12379_weights.zip.002 TEAM_12379_weights.zip.003 > TEAM_12379_weights.zip
unzip TEAM_12379_weights.zip            # 解壓出 runs/、rerankers/、data/proc/
sha256sum -c SHA256SUMS.weights         # 逐檔檢查
```
- 權重包僅含模型檔案，不含任何競賽資料或外部資料；KataGo 特徵於 `scripts/reproduce.sh` 第 7 步以官方 KataGo 重新計算。
- 選用之訓練檢查點作法相同（`TEAM_12379_training_checkpoints.zip.001`、`.002`；解壓後以 `sha256sum -c SHA256SUMS.checkpoints` 檢查）。
- Windows 可用 `copy /b TEAM_12379_weights.zip.001+TEAM_12379_weights.zip.002+TEAM_12379_weights.zip.003 TEAM_12379_weights.zip` 合併，或以 7-Zip 直接開啟 `.001` 檔解壓。
- 各分割檔與合併後壓縮檔之 SHA-256 列於 Release 中之 `SHA256SUMS.txt`。
- 完整重新訓練（`bash scripts/reproduce.sh`）不需要上述檔案。

## 5. 執行方式
```bash
bash scripts/reproduce.sh               # 完整流程：前處理 → 訓練 → 特徵 → 重排器 → 預測
bash scripts/reproduce.sh --skip-train  # 使用提供之權重，只執行推論
```
- 輸出：`outputs/submission_player.csv`（1,600 列，`question_id, top_1 … top_5`）。
- 環境變數：`GPU`（預設 `cuda:0`）、`TESTZIP`（測試資料壓縮檔名稱）。
- 最終上傳檔之 SHA-256 為 `28fbcd50f7963ed226a1ef8bed0561a318ba4d23ac07896ad1b783ab70242832`，可用 `sha256sum outputs/submission_player.csv` 比對。本隊於相同環境以提供之權重與重排器執行推論，輸出與最終上傳檔逐位元相同；於不同 GPU 上重新計算特徵（含測試時訓練與 KataGo 特徵）時，浮點運算之差異可能使少數題目之排序略有不同。
- 推論時須為每個成分計算候選池特徵（含測試時訓練），單張 GPU 約需數十小時；特徵會快取於 `data/featcache/`。
- 重排器訓練請維持 `OMP_NUM_THREADS=12`（執行緒數會影響浮點運算之末位）。
- 完整重新訓練時，GPU 浮點運算之非決定性會使新訓練之權重與提供之權重略有差異，分數會在小範圍內波動；如需最接近最終上傳檔之結果，請使用提供之權重（`--skip-train`）。

## 6. 程式結構與模組輸入／輸出
| 模組 | 功能 | 輸入 | 輸出 |
|---|---|---|---|
| `goid.prep` | 解析官方 CSV 與 SGF | `data/raw/` | `data/proc/{train,cand_*,query_*}.npz`（落點、黑白、讓子、玩家編號）|
| `goid.board`、`goid.movefeat`、`goid.movefeat_ext` | 圍棋棋盤模擬與每手特徵 | `data/proc/*.npz` | `data/proc/mf_*.npz`、`mf_dia_lut.npz` |
| `goid.nn.patch` | 每手 9×9 局部棋盤平面 | 落子序列 | 局部棋盤張量（訓練時即時產生）|
| `goid.bow.tokens` | 詞袋 token（set 2、3、5）| `data/proc/*.npz` | `data/proc/bow*_*.npz`、`bow*_vocab.json` |
| `goid.ext.ogs` | 篩選 OGS 外部對局 | `data/ext/ogs/sgfs-by-date.tar.gz` | `data/proc/ogs.npz`、`ogs28k.npz` |
| `goid.nn.packed` | 低記憶體封包訓練資料 | `data/proc/` | `data/packed/<name>/` |
| `goid.bow.train` | 訓練詞袋式編碼器 | token 檔 | `runs/<name>/best.pt` |
| `goid.nn.msf` | 訓練 MoveSeqFormer | 封包資料 | `runs/<name>/{best,last,resume}.pt`、`log.txt` |
| `goid.nn.ttt`、`goid.proto` | 候選池測試時訓練、池內 probe | 嵌入模型、候選池 | 候選與題目特徵（由 `goid.predict` 呼叫）|
| `goid.kgh` | KataGo human-SL 走子似然特徵 | 新增測試集候選與題目 | `data/featcache/kgh_*.npz` |
| `goid.ens_opt` | 學習融合權重 | 模擬題之計分矩陣 | 融合設定（`configs/fusion_v2_components.txt`）|
| `goid.rr` | 訓練第二階段重排器 | 融合設定、模擬題 | `rerankers/*.txt`、`*.pt` |
| `goid.rerank`、`goid.analysis.v2sim`、`goid.analysis.gibbscap` | Sinkhorn、容量限制指派、Gibbs 後驗 | 分數矩陣 | 指派後分數 |
| `goid.predict` | 特徵計算與快取、計分、融合、重排、指派、輸出 | 權重、設定 | `outputs/submission_player.csv` |
| `goid.poolcv`、`goid.nn.evalcv` | 候選池模擬題（size-matched 交叉驗證）| 候選池 | 驗證分數 |
| `goid.submission` | 上傳檔格式檢查 | CSV | 檢查結果 |

融合設定之每一行為 `種類:checkpoint[@選項][%prb步數]:權重`，例如 `msfttt:runs/m015_msf_patch_ogs_48k/best.pt:150:5e-5@mcd4:0.99` 表示以 m015 模型於候選池測試時訓練 150 步（學習率 5e-5）、以 MC-dropout 4 次推論，融合權重為 0.99。

## 7. 除錯與驗證
- 各訓練程式每隔固定步數輸出 size-matched 交叉驗證分數（`EVAL` 行），並記錄於 `runs/<name>/log.txt`。
- `python -m goid.predict --models <設定> --cv` 可在候選池模擬題上計算任一模型組合之驗證分數。
- `goid.submission.validate_submission` 檢查輸出檔之題數、前綴與候選池合法性。

## 8. 外部資源與授權
- KataGo（https://github.com/lightvector/KataGo ，MIT License）：只用於推論時抽取特徵。
- OGS 對局資料（https://za3k.com/ogs ）：經 online-go.com 同意再散布，可用於人工智慧訓練與研究。
