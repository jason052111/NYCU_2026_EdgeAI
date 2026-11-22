# Lab 3 — KV Cache Compression

量測 KV cache 對生成時間與記憶體容量的影響，實作四種 token 選取方法，再以固定 RULER 子集比較壓縮後的回答品質。

- 學號：314551147
- GPU：NVIDIA Tesla T4，14.6 GiB 可用記憶體
- 環境：Python 3.11.18、PyTorch 2.6.0+cu124、Transformers 5.2.0
- [報告 PDF](report.pdf) · [報告 Markdown](report_314551147.md) · [Overleaf 原始碼](Lab3_314551147_overleaf/main.tex)

## 作業內容與目錄

| 部分 | 內容 | 主要檔案 |
| --- | --- | --- |
| Part 1 | 生成時間、MHA／GQA／MQA、KV cache 容量 | `part1/time_generation.py`、`part1/profile_models.py` |
| Part 2 | 壓縮方法、單元測試、容量量測、RULER 評測 | `part2/my_presses.py`、`part2/measure_cache.py` |
| Part 3 | RocketKV 論文閱讀與分析 | `report_314551147.md`、`report.pdf` |

```text
Lab3/
├── check_env.py / common.py       # 環境檢查與共用工具
├── pyproject.toml / uv.lock       # 套件與鎖定版本
├── kvpress/ / evaluation/         # 老師提供的框架快照
├── part1/                        # 實驗腳本與兩張結果圖
├── part2/
│   ├── my_presses.py
│   ├── measure_cache.py
│   ├── tests/
│   ├── data/ruler_4k_subset.json
│   ├── results_reference/        # 老師提供的參考結果
│   └── results/                  # 本次四組完整評測結果
├── Lab3_314551147_overleaf/       # LaTeX 原始碼與圖片
├── report_template.md            # 老師的空白模板
├── report_314551147.md
└── report.pdf
```

## 環境設定

以下推論指令在 Linux GPU server 的 Lab3 根目錄執行。本機編輯後將修改傳至 server；模型權重由 Hugging Face 下載快取，不放入 Git。

若尚未安裝 `uv`：

```bash
wget -qO- https://astral.sh/uv/install.sh | sh
. "$HOME/.local/bin/env"
```

建立環境：

```bash
cd ~/Lab3
uv sync
. .venv/bin/activate
```

取得模型頁面的存取權後，登入 Hugging Face 並檢查環境：

```bash
hf auth login
python check_env.py
```

`CUDA_VISIBLE_DEVICES=0` 指定第一張 GPU。

## Part 1：時間與容量

```bash
CUDA_VISIBLE_DEVICES=0 python part1/time_generation.py
CUDA_VISIBLE_DEVICES=0 python part1/profile_models.py
```

### 生成時間

Llama-3.2-1B-Instruct，batch size 1、FP16、greedy decoding，每次生成 64 個新 tokens。計時包含 prefill 與 decode，不包含下載及模型載入。

| Prompt tokens | 使用 cache（秒） | 不使用 cache（秒） | 加速比 |
| ---: | ---: | ---: | ---: |
| 256 | 1.43 | 3.16 | 2.2× |
| 1024 | 1.61 | 18.01 | 11.2× |
| 2048 | 2.15 | 52.09 | 24.2× |
| 4096 | 4.68 | 184.92 | 39.5× |

![Generation time](part1/generation_time.png)

### KV cache 容量

公式：`2 × layers × batch × tokens × KV_heads × head_dim × bytes_per_element`。第一個 2 計算 K、V 各一份，FP16 每個元素為 2 bytes。以下為 batch size 1、1024 tokens 的量測：

| Model | Attention | KV heads | KV cache（MiB） |
| --- | --- | ---: | ---: |
| Llama-3.2-3B-Instruct | GQA | 8 | 112 |
| google/gemma-2b | MQA | 1 | 18 |
| SmolLM2-1.7B-Instruct | MHA | 32 | 192 |
| Llama-3.2-1B-Instruct | GQA | 8 | 32 |

![KV cache size](part1/kv_cache_size.png)

## Part 2：方法與驗證

主要實作位於 `part2/my_presses.py`，保留老師提供的類別名稱與函式介面。

| 方法 | 選取規則 |
| --- | --- |
| `MyKeyDiffPress` | 正規化 Keys，保留與平均方向 cosine similarity 較低的位置 |
| `KeepFirstLastPress` | 直接保留前後指定數量的位置，避免重疊 |
| `MySnapKVPress` | 聚合結尾視窗的 attention、平滑分數、合併 GQA 群組，優先保留視窗 |
| `MyPyramidKVPress` | 沿用 SnapKV 評分，前面層分配較多 tokens、後面層較少，維持總預算 |

`compression_ratio` 是**移除比例**：例如 `0.8` 約保留 20%。

### 測試與 running example

```bash
python -m pytest part2/tests -q
CUDA_VISIBLE_DEVICES=0 python part2/compare_presses.py
CUDA_VISIBLE_DEVICES=0 python part2/try_my_presses.py
CUDA_VISIBLE_DEVICES=0 python part2/measure_cache.py
```

本次 server 測試結果為 **35 passed**，涵蓋四種方法與 `formula_bytes()`。

### 記憶體量測

Llama-3.2-3B-Instruct，context 為 1483 tokens；量測在 context prefill 與壓縮之後、問題處理之前。

| 方法 | 每層保留 tokens | 公式（MiB） | 實測（MiB） | Cache 節省比例 |
| --- | ---: | ---: | ---: | ---: |
| Full cache | 1483 | 162.2031 | 162.2031 | 0% |
| KeyDiff(0.5) | 741 | 81.0469 | 81.0469 | 50.03% |
| KeepFirstLast(4, 252) | 256 | 28.0000 | 28.0000 | 82.74% |

此處只計算 K、V tensor 大小，不是整個程式的 GPU 記憶體用量。

### RULER 評測

使用老師提供的 RULER 4K 固定子集，共 64 筆；模型為 Llama-3.2-3B-Instruct，FP16，seed 42。依序執行四組評測：

```bash
CUDA_VISIBLE_DEVICES=0 python part2/run_ruler.py --press_name my_keydiff --compression_ratio 0.5
CUDA_VISIBLE_DEVICES=0 python part2/run_ruler.py --press_name my_snapkv --compression_ratio 0.5
CUDA_VISIBLE_DEVICES=0 python part2/run_ruler.py --press_name my_keydiff --compression_ratio 0.5 --query_aware
CUDA_VISIBLE_DEVICES=0 python part2/run_ruler.py --press_name my_snapkv --compression_ratio 0.5 --query_aware
python part2/show_results.py
```

`query_aware` 將問題接在 context 後一起 prefill 再壓縮；未指定時，先壓縮 context，再處理問題。

以下為 string-match 分數（%）。Full cache、Knorm 為老師提供的同子集基準，其餘四欄為本次實測；平均為四項任務的算術平均。

| Task | Full cache（TA） | Knorm（TA） | KeyDiff | SnapKV | KeyDiff aware | SnapKV aware |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fwe | 93.75 | 87.50 | 85.42 | 87.50 | 81.25 | 87.50 |
| niah_single_2 | 100.00 | 68.75 | 100.00 | 50.00 | 100.00 | 100.00 |
| qa_1 | 87.50 | 50.00 | 75.00 | 87.50 | 81.25 | 87.50 |
| vt | 87.50 | 85.00 | 85.00 | 23.75 | 85.00 | 65.00 |
| average | 92.19 | 72.81 | 86.36 | 62.19 | 86.88 | 85.00 |

本子集中 KeyDiff 一般模式的平均分數較高；SnapKV 加入問題後改善較大。各任務趨勢不同，詳細原因與限制見報告。

每個 `part2/results/<run_name>/` 均保留原始 `config.yaml`、`metrics.json`、`predictions.csv`，分別記錄設定、任務分數與逐筆回答。

## Part 3：RocketKV

**RocketKV: Accelerating Long-Context LLM Inference via Two-Stage KV Cache Compression**，Payman Behnam et al.，ICML 2025。

- [論文 PDF（v3）](https://arxiv.org/pdf/2502.14051v3)
- [正式出版頁](https://proceedings.mlr.press/v267/behnam25a.html)
- [作者程式碼](https://github.com/NVlabs/RocketKV)

分析 SnapKV 永久刪除與 HSA 動態選取的分工，區分儲存容量、每步讀取流量與實際延遲，並討論多輪對話、公平比較及部署限制。本部分為文獻閱讀，未重現論文實驗。

## 報告與繳交

Markdown 與 PDF 是目前繳交內容；Overleaf 資料夾另保留 LaTeX 來源。不同格式的排版不同，編輯時需同步核對內容與數據。

```text
Lab3_314551147.zip
├── report.pdf
└── part2/
    ├── my_presses.py
    ├── measure_cache.py
    └── results/
        └── four complete run folders
```

ZIP 共 15 個檔案，不多包一層父目錄。Git 保留程式、測試資料、報告、圖片及結果；本機 ZIP 與舊版 `report/` 草稿由 `.gitignore` 排除。

## 第三方來源與授權

本作業包含老師提供的 [kvpress](https://github.com/NVIDIA/kvpress) 固定快照：`kvpress/`、`evaluation/`，commit `0cb673a`，採 Apache License 2.0，詳見 [LICENSE](LICENSE)。共用工具、題目腳本、測試與基準由作業提供；本次主要實作為 `part2/my_presses.py`、`part2/measure_cache.py` 的指定區塊。
