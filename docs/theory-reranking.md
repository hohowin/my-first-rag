# 理論：Re-ranking，同本項目嘅實作計劃

> Part 1 係理論，Part 2 係針對本項目嘅計劃（**尚未實作**）。現況：項目有 hybrid（vector + BM25 + RRF），**冇** re-ranker。

# Part 1：理論

## 1. 一句講晒

**Re-ranking = 先用快嘅方法撈一大批候選，再用慢但準嘅 model 重新排序，揀最頂嘅幾個。**

即係兩段式 retrieval：

```mermaid
flowchart LR
    Q["問題"] --> S1["第一段：快速撈候選<br/>vector + BM25<br/>(例如 20 條)"]
    S1 --> S2["第二段：Re-ranker<br/>逐條同問題精細打分"]
    S2 --> T["Top-k<br/>(例如 4 條)"]
    T --> L["LLM"]
```

第一段重 **recall**（唔好漏咗正確答案），第二段重 **precision**（令正確答案排最前）。

## 2. 點解 embedding 搜尋唔夠準

Embedding 搜尋用嘅係 **bi-encoder**：問題同文件**各自獨立**變成 vector，再比 cosine。

```mermaid
flowchart LR
    Q["問題"] --> EQ["Encoder"] --> VQ["vector q"]
    D["文件 chunk"] --> ED["Encoder"] --> VD["vector d"]
    VQ --> C["cosine(q, d)"]
    VD --> C
```

好處係文件 vector 可以**預先算好**、建 index，搜尋極快。壞處係整段文字要壓縮成一條 vector，問題同文件之間**冇機會互相睇對方**，細節（否定、數字、指代）會丟失。

## 3. Cross-encoder：re-ranking 嘅主流做法

**Cross-encoder** 將「問題 + 文件」**拼埋一齊**入同一個 Transformer，直接輸出一個相關度分數：

```mermaid
flowchart LR
    P["[問題] + [文件 chunk]<br/>拼成一個輸入"] --> M["Transformer<br/>全程 attention 互看"] --> S["相關度分數"]
```

Transformer 內部問題同文件每個 token 都可以互相 attention，所以識分辨「呢段真係答咗問題」定「只係用字相似」。

| | Bi-encoder（embedding） | Cross-encoder（re-ranker） |
| --- | --- | --- |
| 輸入 | 問題、文件**分開** | 問題 + 文件**拼埋** |
| 文件預先計算 | 可以 | **唔可以**（要睇到問題先計） |
| 準確度 | 中 | 高 |
| 速度 | 極快 | 慢（每個候選一次 forward pass） |
| 適用 | 第一段撈候選 | 第二段精排小批候選 |

**成本**：N 個候選 = N 次 model 運算。所以 re-ranker 只可以俾細批候選（常見 20–100 條），唔可以掃晒成個資料庫。

## 4. Re-ranker 嘅幾種類型

| 類型 | 做法 | 優點 | 缺點 |
| --- | --- | --- | --- |
| **Cross-encoder** | 專用細 model（如 bge-reranker 系列、jina-reranker 系列）逐條打分 | 準、快過 LLM、可跑 CPU | 要揀支援中英嘅 model；多一個 model 依賴 |
| **LLM pointwise** | 用 LLM 逐條問「呢段同問題相關嗎？」 | 唔使新 model | 慢（N 次 LLM call）、分數不穩定 |
| **LLM listwise** | 一次過俾 LLM 全部候選，叫佢排序 | 一次 call | 受 context 長度限制、輸出格式易出錯 |
| **Late interaction（ColBERT）** | 每個 token 一條 vector，細粒度比對 | 準度同速度折衷 | 儲存量大、基建複雜 |

對一部 4 GB VRAM、LLM 已經要 20 秒左右嘅本機項目，**cross-encoder 通常係最現實嘅選擇**，LLM-based 太慢。

## 5. RRF 唔係 re-ranking

本項目已有嘅 RRF（`core/retrieval.py` `rrf_fuse`）容易同 re-ranking 混淆：

| | RRF（已有） | Re-ranking（未有） |
| --- | --- | --- |
| 做咩 | 將**多個排名**融合成一個 | 用**另一個 model** 對候選重新打分 |
| 用乜資訊 | 只用排名（rank），唔睇文字內容 | 睇問題同 chunk **完整文字** |
| 成本 | 幾乎 0 | N 次 model 運算 |

兩者可以**同時用**：RRF 融合出候選池，再交俾 re-ranker 精排。

## 6. 幾時有用、幾時冇用

**有用**：

- 正確答案喺候選池入面，但排得唔夠前（例如排第 6，top-4 截走咗）。
- 有好多「字面相似、意思唔啱」嘅干擾 chunk。
- Top-k 細（本項目 `top_k = 4`），排序錯一位就影響大。

**冇用／要小心**：

- 正確答案**根本冇入候選池**，re-ranker 救唔到（所以第一段要夠 recall，候選數 N 要夠大）。
- 候選已經排得好好，額外延遲換唔到收益。
- Re-ranker 分數同 cosine **唔同尺度**，唔可以直接用同一個 threshold（見下面計劃）。

## 7. 點量度有冇幫助

見 [theory-retrieval-evaluation.md](theory-retrieval-evaluation.md)。要點：re-ranking 改嘅係**排序**，所以要睇 **MRR / hit@1**，淨係睇 hit@k 未必見到變化。

## 8. 練習（理論）

1. 解釋：點解 cross-encoder 唔可以預先算好文件分數？
2. 候選 20 條、每條 re-ranker 要 50 ms，re-rank 一次要幾耐？對比 LLM 生成嘅 20 秒，值唔值？
3. 舉一個例子，bi-encoder 會將兩句相似，但 cross-encoder 能分辨。（提示：否定句）
4. RRF 同 re-ranking 邊個可以處理「vector 同 BM25 分數唔同量級」？邊個唔可以？

---

# Part 2：本項目實作計劃

> 狀態：**計劃，未實作**。以下按 `CLAUDE.md` 嘅規矩排：failing test 先行、Hexagonal 分層、先 eval 再決定 default。

## 2.1 現況（從 code 同 `eval/NOTES.md` 讀到）

- `AskService._retrieve`（`services/ask.py`）：embed → vector search → （hybrid）BM25 → `hybrid_top_k` 融合成 `top_k`（預設 4）。
- Gate（`passes_gate`）讀 **cosine** 分；每個融合後嘅 chunk 都帶 cosine 分，而且 `hybrid_top_k` 保證「最好嘅 vector hit 一定保留」，令 hybrid 同 vector 模式嘅 gate 意思一致。
- Hybrid 喺 golden set 已經 **hit@4 = 100%（25/25）**，所以現有 metric **量唔到** re-ranking 嘅進步。
- 機器：4 GB VRAM，embedder 可以放 CPU（`embed_on_cpu`），LLM p50 約 20 秒。多一個 model 要慎防搶 VRAM 同加延遲。

## 2.2 目標同成功準則

**目標**：喺唔令 Phase 1 目標退步嘅前提下，令正確 chunk 排得更前，特別係 hybrid 都排唔好嘅難題。

成功準則（全部要符合先可以做 default）：

1. 仍然達標：hit@4 ≥ 80%、citation validity ≥ 90%、refusal ≥ 80%（anti-gate，見 `eval/NOTES.md`）。
2. **MRR 或 hit@1 優於 baseline（hybrid）**，而且差異大過 1 至 2 條題嘅雜訊。
3. 延遲增加喺可接受範圍（建議：re-rank 步驟 p50 增加 < 1 秒，需要你確認）。

## 2.3 架構設計

遵守 `entrypoints → bootstrap → services → core`、`adapters → core`，core 唔做 I/O。

```mermaid
flowchart LR
    subgraph core["core (純邏輯)"]
        P["RerankerPort<br/>(ports.py)"]
        F["apply_rerank()<br/>純排序函數"]
    end
    subgraph adapters
        R1["CrossEncoderReranker<br/>(真 model)"]
        R2["FakeReranker<br/>(測試)"]
    end
    subgraph services
        A["AskService._retrieve"]
    end
    BS["bootstrap.build()"]
    R1 -. 實作 .-> P
    R2 -. 實作 .-> P
    A --> P
    A --> F
    BS --> R1
    BS --> R2
    BS --> A
```

### 新增介面（core）

```python
# core/ports.py
class RerankerPort(Protocol):
    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        """Relevance score per text, same order. Higher is better."""
        ...
```

只回分數，唔回排序。排序同切 top-k 放喺 core 純函數，易測試：

```python
# core/retrieval.py (純函數)
def rerank_top_k(
    candidates: Sequence[RetrievedChunk], scores: Sequence[float], k: int
) -> list[RetrievedChunk]:
    """Reorder candidates by reranker score (stable on ties), keep k."""
```

### `AskService` 改動

```text
_retrieve:
  1. embed_query → vector_search(n)         (n = rerank_candidates，唔再係 top_k)
  2. hybrid: BM25 → fuse → 取 rerank_candidates 條（唔係 top_k）
  3. 如果有 reranker：
        scores = reranker.score(question, [c.chunk.text for c in candidates])
        hits   = rerank_top_k(candidates, scores, top_k)
     否則：照舊切 top_k
  4. 加 span "rerank"（attributes: rag.candidates, rag.reranker）
```

### Gate 同 re-ranker 分數嘅處理（需要你決定）

Re-ranker 分數尺度同 cosine 唔同，**唔可以用現有 threshold 0.40**。

| 方案 | 做法 | 優點 | 缺點 |
| --- | --- | --- | --- |
| **A（建議）** | Gate 繼續用 **cosine**，re-ranker 只負責排序同切 top-k。Gate 讀**候選池**嘅最高 cosine（rerank 之前） | 唔使重新 calibrate threshold；保留現有 invariant；refusal 行為不變 | `RetrievedChunk.score` 維持 cosine，要留意 UI 顯示嘅分數唔係 re-rank 分數 |
| B | Gate 改用 re-ranker 分數 | 理論上更準 | 要為新 model 重新 calibrate threshold，refusal 指標風險高 |

建議 A：風險最細，而且同項目現有「gate 意思要一致」嘅原則吻合。

### Config（`config.py`）

```text
rerank: Literal["off", "on"] = "off"          # 預設關，eval 證明先開
rerank_model: str = <待揀>
rerank_candidates: int = 20  (ge=top_k, le=100)  # 同 hybrid_candidates 看齊
```

加 validator：`rerank_candidates >= top_k`（仿 `_hybrid_fills_top_k`）。

## 2.4 揀 re-ranker 實作（需要 spike）

候選方向，**以下都未驗證，實作前要做 spike 並寫入 `docs/spike-notes.md`**：

| 選項 | 做法 | 要驗證嘅嘢 |
| --- | --- | --- |
| Ollama 直接跑 reranker model | 用已有 `ollama` client，唔加新依賴 | Ollama 有冇支援 rerank 嘅 API／model？未確認 |
| 輕量 ONNX cross-encoder（CPU） | 加一個依賴，跑 CPU，唔搶 VRAM | 依賴大小、有冇支援中英嘅 model、Windows 安裝 |
| `sentence-transformers` / FlagEmbedding | 生態最成熟 | 會拉入 PyTorch，依賴重，Windows 安裝時間同體積 |
| LLM pointwise（qwen3 現有 model） | 零新依賴 | N 次 LLM call，延遲大概率不可接受 |

揀選準則：支援中英（因為有 `golden-zh.yaml`）、CPU 可跑、依賴輕、延遲達標。

## 2.5 分步任務（TDD，每步先寫 failing test）

| # | 任務 | 層 | 驗收 |
| --- | --- | --- | --- |
| 0 | **先擴 eval**：加 `mrr()` 同 `hit_at_1()` 到 `core/eval.py`，加進 `EvalService._metrics`；加 5–10 條 hybrid 都難搵嘅新題 | core / services / eval | 新指標有單元測試；用現有 hybrid 重跑一次記錄 baseline JSON |
| 1 | `RerankerPort` + `rerank_top_k()` 純函數 | core | 測：穩定排序、k 大過候選數、空輸入、分數長度不符報錯 |
| 2 | `FakeReranker`（deterministic，例如按關鍵字重疊打分） | adapters/fakes | 測試用，供 service 測試 |
| 3 | `AskService` 接受可選 `reranker`，改 `_retrieve` 流程 + `rerank` span | services | 測：off 時行為不變（現有測試全部過）；on 時順序改變；gate 仍用 cosine；`retrieved` 記錄 rerank 後排序 |
| 4 | Config + `bootstrap.build()` 接線，`RAG_RERANK=off` 預設 | config / bootstrap | `lint-imports`、mypy、ruff 全過；fake 模式用 `FakeReranker` |
| 5 | Spike 揀真 model，寫 `docs/spike-notes.md` | docs | 有延遲同記憶體數據 |
| 6 | 真 adapter（`adapters/rerank_*.py`）+ `health` 檢查 model 是否可用 | adapters / bootstrap | `-m integration` 測試；缺 model 時有清晰錯誤（仿 `ModelMissingError`） |
| 7 | 跑 eval：baseline vs rerank，結果 JSON commit，更新 `eval/NOTES.md` 表格 | eval | 按 2.2 準則判斷 |
| 8 | 若達標，先考慮改 default；更新 `PROJECT.md`、`.env.example`、README/學習 doc | docs | 通過 §3 嘅 review 流程 |

所有 entrypoint（CLI、Streamlit、MCP）都經 `AskService`，所以步驟 3 完成後三個入口自動受惠，唔使逐個改；但要各自驗證 adapter 仍然正常（`CLAUDE.md` §2）。

## 2.6 風險同緩解

| 風險 | 緩解 |
| --- | --- |
| Golden set 飽和，量唔到進步 | 步驟 0 先加難題同 MRR |
| 多一個 model 搶 VRAM / 增加延遲 | 優先 CPU 方案；`rerank_candidates` 可調細；預設 off |
| Re-ranker 令 refusal 退步 | 方案 A：gate 不受 re-ranker 影響 |
| 排序只係變壞（re-ranker 比 hybrid 差） | 實驗用 eval 判斷，唔達標唔做 default |
| 新依賴 Windows 難安裝 | Spike 階段先驗證，唔好先 commit 依賴 |
| 對測試集過度調參 | 新難題一半用作 hold-out，調參時唔睇 |

## 2.7 需要你拍板嘅決定

1. **Gate 方案**：A（cosine，建議）定 B（re-ranker 分數）？
2. **延遲預算**：re-rank 步驟可以加幾多？（建議 < 1 秒）
3. **依賴取向**：接受新增一個 Python 依賴（ONNX／sentence-transformers），定只准用 Ollama 現有 model？
4. **範圍**：只做步驟 0（擴 eval、量度現況）作為第一個 PR，定一次過做到步驟 4（用 fake reranker 完成整條接線）？

建議路線：**先做步驟 0 同 5（擴 eval + spike）**，用數據決定值唔值得做，再開始步驟 1–4。
