# 理論：Retrieval Evaluation

> 配合 `eval/golden.yaml`、`eval/NOTES.md` 同 `uv run rag eval` 一齊睇。

## 1. 點解要 evaluate

改咗 chunk size、threshold、換 model、加 hybrid 之後，「感覺好咗」唔算數。Evaluation 就係用**同一份固定題目**，每次改動都跑一次，用數字比較「有冇真係好咗」。

沒有 eval，每次調參都係估；有咗 eval，每次改動都係一個可以 commit 嘅實驗。

## 2. Golden set：評估嘅基礎

Golden set = 一組「問題 + 標準答案位置」。本項目格式（`eval/golden.yaml`）：

```yaml
- question: How many parallel attention heads does the Transformer use?
  doc: attention.pdf
  expected_pages: [5]          # 答案喺邊頁（1-based）
- question: ...
  out_of_scope: true           # 文件入面冇答案，系統應該拒答
```

設計原則：

- **標準答案要驗證過**：`expected_pages` 要人手對過 PDF，唔係估。
- **要有「應該拒答」嘅題**：測 gate 同 prompt 有冇防住亂答。`golden.yaml` 特別揀咗唔會喺 paper 入面出現嘅題目。
- **題目要覆蓋唔同難度**：語意題、精確字眼題（數字、型號）、跨頁題、中文題（`golden-zh.yaml`）。
- **標籤粒度係頁，唔係 chunk**：好處係改 chunk 設定後標準答案依然有效；壞處係「同一頁但唔同 chunk」會算命中。

## 3. 指標（Metrics）

分兩層：**retrieval 層**（搵啱 chunk 未）同 **end-to-end 層**（最終答案可唔可信）。

### 3.1 Retrieval 層

設 `k` = 取回嘅 chunk 數（本項目 `top_k = 4`）。

| 指標 | 定義 | 回答咩問題 |
| --- | --- | --- |
| **hit@k**（本項目已有） | 有正確答案嘅題目入面，top-k 包含預期頁嘅比例 | 答案有冇入到 LLM 嘅視線 |
| recall@k | top-k 取回咗幾多成相關內容 | 當一題有多頁相關時，搵到幾多 |
| precision@k | top-k 入面幾多比例係相關 | 垃圾 chunk 多唔多 |
| **MRR** | 第一個正確結果排名嘅倒數，取平均 | 正確答案排得前唔前 |
| nDCG@k | 考慮排名位置同相關程度嘅分數 | 整體排序質素 |

**hit@k 同 MRR 嘅分別**，用 3 條題做例：

| 題目 | 第一個正確 chunk 排名 | hit@3 | 倒數排名 |
| --- | --- | --- | --- |
| Q1 | 1 | 命中 | 1 |
| Q2 | 3 | 命中 | 1/3 |
| Q3 | 無 | 唔中 | 0 |

`hit@3 = 2/3 ≈ 0.67`；`MRR = (1 + 1/3 + 0) / 3 ≈ 0.44`。

hit@k 只問「有冇入到 top-k」，唔理排第幾；MRR 會獎勵排第 1。**所以 re-ranking 呢類「改排序」嘅改動，要用 MRR 或 hit@1 先睇到效果**，淨係睇 hit@k 可能完全冇變。

### 3.2 End-to-end 層（本項目已有）

| 指標 | 定義（`core/eval.py`） | 目標（`services/eval.py` `TARGETS`） |
| --- | --- | --- |
| hit@k | 見上 | ≥ 0.80 |
| **citation validity**（North Star） | 有嘗試作答嘅題目入面，狀態係 `ANSWERED`（所有引用都喺取回 chunk 內）嘅比例 | ≥ 0.90 |
| **refusal correctness** | 應該拒答嘅題目入面，真係回 `NOT_FOUND` 嘅比例 | ≥ 0.80 |
| latency p50 / p95 | 每題耗時嘅中位數同第 95 百分位 | 只記錄，唔卡 |

注意兩個細節：

- **單題出錯一律當 miss**（`error is not None`），一條壞題唔會令成個 run 中斷（`EvalService._score`）。
- `retrieved_pages` 記錄嘅係 **gate 之前**嘅原始 top-k 排序，所以可以直接用嚟計 MRR，唔使改 `ItemResult`。

Citation validity 只證明「引用嘅頁碼係取回過嘅頁」，**唔證明答案內容正確**。例如 `eval/NOTES.md` 就記錄過一題引用咗 p. 10 而唔係預期嘅 p. 8，引用有效但可能引錯位置，要人手睇答案文字。

## 4. 樣本細嘅問題：雜訊

`eval/NOTES.md` 清楚寫低：golden set 有 25 條應答題同 5 條應拒答題。

- 一條應答題 = hit@4 變 4 個百分點；
- 一條應拒答題 = refusal 變 20 個百分點。

所以：**4 點嘅變動係「一條題」，唔係「趨勢」**。比較兩個 variant 時要問：差異係咪大過一兩條題嘅雜訊？

## 5. 點樣做公平比較

```mermaid
flowchart TD
    B["Baseline<br/>跑 rag eval，commit 結果 JSON"] --> V["改一樣嘢<br/>(--set key=value)"]
    V --> R["再跑 rag eval"]
    R --> C{"逐指標<br/>比 baseline"}
    C -->|"達標 + 有改善"| A["可成為 default"]
    C -->|"未達 Phase 1 目標"| X["唔可以做 default<br/>(anti-gate)"]
```

規則（見 `eval/NOTES.md`）：

1. **一次改一樣嘢**，否則唔知邊樣起作用。
2. 每次結果 JSON 都 commit 入 `eval/results/`，JSON 入面 `config` 記錄當時設定。
3. 逐指標寫 yes / tie / no，唔用綜合分數。
4. 任何 variant 未達 Phase 1 目標，唔可以做 default（anti-gate）。
5. **延遲要 back-to-back 跑先比得**：同一部機相隔幾日，p50 可以由 4.4 秒變 21 秒。

## 6. 本項目真實數據（來自 `eval/NOTES.md`）

| Variant | hit@4 | Citation validity | Refusal |
| --- | --- | --- | --- |
| Baseline（vector，threshold 0.55） | 88%（22/25） | 100% | 100%（5/5） |
| Hybrid（vector + BM25，RRF k=60） | **100%（25/25）** | 100% | 100% |

Baseline 3 條 hit@4 失敗都係「精確字眼」題（beam size、Wikipedia index 文件數、label smoothing 值），正正係 BM25 擅長嘅類型，所以 hybrid 一加就全中。呢個係「用 eval 驗證一個假設」嘅好例子。

## 7. 常見陷阱

| 陷阱 | 說明 |
| --- | --- |
| **Golden set 飽和** | Hybrid 已經 hit@4 = 100%，之後再加任何 retrieval 改進，呢套指標都睇唔到差異。要加更難嘅題先量得到進步 |
| **對測試集過度調參** | 用同一批題反覆調 threshold，最後只係背熟咗呢 30 題。留一批「從未調參時睇過」嘅題做 hold-out |
| **標籤粒度粗** | 以頁做單位，唔分辨同頁唔同 chunk |
| **只睇平均** | 平均 100% 可能隱藏「全部排第 4」。加 MRR / hit@1 睇排序 |
| **Citation ≠ 正確** | 有效引用唔代表答案啱，仍然需要抽查答案文字 |
| **延遲雜訊** | 本機 LLM 延遲波動大，單次 run 唔可靠 |

## 8. 其他方法（本項目未用）

- **LLM-as-judge**：叫另一個 LLM 評答案質素。靈活但有 bias，要抽樣人手校準。
- **Faithfulness / answer relevance**：RAGAS 等框架嘅指標，量度答案有冇忠於 context。
- **線上 feedback**：真實用戶 👍/👎。

## 9. 對應項目 code

| 概念 | 檔案 |
| --- | --- |
| 指標計算（純邏輯） | `src/rag/core/eval.py` |
| 跑題、解析 golden、目標值 | `src/rag/services/eval.py` |
| 題目 | `eval/golden.yaml`、`eval/golden-zh.yaml` |
| 實驗紀錄 | `eval/NOTES.md`、`eval/results/*.json` |
| 指令 | `uv run rag eval [--set score_threshold=0.5]` |

## 10. 練習

1. 手算：5 條題嘅第一個正確排名係 `[1, 2, 5, 無, 1]`，`k=3`，求 hit@3 同 MRR。
2. 打開 `eval/results/` 最新一個 JSON，搵出有冇題目 `retrieved_pages` 入面預期頁唔係排第 1。
3. 喺 `core/eval.py` 加 `mrr(results)`（先寫 failing test，再實作；純函數，唔加 I/O）。
4. 為 `golden.yaml` 設計 3 條「hybrid 都未必搵到」嘅難題，例如要結合兩頁資訊先答到。
5. 想想：點解 citation validity 達 100% 都唔代表系統完美？
