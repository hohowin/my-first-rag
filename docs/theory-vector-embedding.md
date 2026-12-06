# 理論：Vector Embedding

> 配合 [learning-ingest-and-ask.md](learning-ingest-and-ask.md) 一齊睇：嗰份教 code 點寫，呢份教背後嘅原理。

## 1. 一句講晒

**Embedding = 將一段文字變成一條固定長度嘅數字串（vector），令「意思接近」嘅文字，喺空間入面距離都接近。**

電腦唔識「意思」，只識數字。有咗 embedding，「搜尋意思相近嘅文字」就變成「搵最近嘅點」，呢個係數學問題。

## 2. 直覺：一個 2D 比喻

想像淨係用兩個維度表達詞語：(「係咪動物」, 「大定細」)。

| 詞 | 動物？ | 大細 |
| --- | --- | --- |
| 貓 | 0.9 | 0.2 |
| 老虎 | 0.9 | 0.7 |
| 汽車 | 0.0 | 0.6 |

「貓」同「老虎」好近，「汽車」遠啲。真實 model 唔係人手揀維度，而係喺訓練時自己學出幾百至幾千個維度，每個維度都唔直接對應一個我哋講得出嘅概念，但整體上保留咗語意關係。bge-m3 輸出嘅 vector 有 1024 維（自己用 `len(vec)` 確認）。

## 3. Model 點樣做到

簡化版流程：

```mermaid
flowchart LR
    T["文字"] --> K["Tokenizer<br/>切成 token"]
    K --> E["Transformer encoder<br/>每個 token 一條 vector"]
    E --> P["Pooling<br/>合成一條"]
    P --> N["Normalize<br/>(可選)"]
    N --> V["最終 vector"]
```

1. **Tokenize**：文字切成 token（詞或詞片段）。
2. **Encoder**：Transformer 令每個 token 吸收上下文，所以「銀行」喺「河邊銀行」同「銀行戶口」入面會有唔同 vector。
3. **Pooling**：將一串 token vector 合成一條（常見係取平均，或者用特別嘅 `[CLS]` token）。
4. **Normalize**：有啲 model 會將長度縮成 1，之後 dot product 就等於 cosine。

**訓練方式（contrastive learning）**：俾 model 睇好多「相關對」（問題 + 答案、標題 + 內文），拉近佢哋嘅 vector；同時推遠「唔相關對」。所以 embedding model 學到嘅係「邊啲文字會一齊出現／回答對方」，唔係字面相似。

## 4. 點樣量度「近」

三個常見量度：

```text
cosine(a, b)  = (a · b) / (|a| · |b|)        只睇方向，範圍 -1 ~ 1
dot(a, b)     = a · b                         如果已 normalize，等於 cosine
L2(a, b)      = sqrt(Σ (aᵢ - bᵢ)²)           直線距離
```

本項目用 **cosine**：Chroma collection 建立時設 `hnsw.space = cosine`，Chroma 回傳 `distance = 1 - cosine`，所以 `score = 1 - distance` 就係 cosine similarity（`adapters/store_chroma.py`）。

點解 cosine 比 L2 常用：文字長短會影響 vector 長度，但意思主要由**方向**決定。

## 5. 點解唔使逐條比：ANN 同 HNSW

100 萬條 vector 逐條計 cosine 太慢。向量 DB 用 **Approximate Nearest Neighbor（ANN）**：犧牲少少準確度，換大幅提速。Chroma 用 **HNSW**（Hierarchical Navigable Small World）：

- 將 vector 建成多層嘅「朋友圈」圖；
- 搜尋時由頂層粗略跳，逐層落去細搜；
- 結果係「幾乎」最近嘅 k 個，唔係保證 100%。

呢個項目文件量細，差異唔明顯，但原理要知：**vector search 結果本質上係近似嘅**。

## 6. 實戰要點同常見陷阱

| 陷阱 | 後果 | 項目點處理 |
| --- | --- | --- |
| 問題同文件用唔同 model | 座標系唔同，分數無意義 | `ChromaStore` 喺 collection metadata 記低 `embedder`，唔一致就拋 `StoreError` |
| 忘記 query / document 前綴 | nomic 類 model 準確度跌 | `EmbedderPort` 分 `embed_documents` 同 `embed_query` |
| Chunk 太大／太細 | 太大：一個 vector 混幾個話題；太細：失去上下文 | `chunk_size=400`、`overlap=60`，見 `core/chunking.py` |
| 分數 threshold 跨 model 通用 | 換 model 後 gate 失靈 | `CALIBRATED_THRESHOLDS` 每個 model 各自 calibrate（bge-m3 = 0.40） |
| 語言唔支援 | 中文搜唔到 | 揀 bge-m3（英中都支援） |
| 精確字眼（型號、人名、縮寫）搜唔準 | vector 擅長意思，唔擅長字面 | 加 BM25 做 hybrid（見 `theory-reranking.md` 同 learning doc Block B） |

## 7. Embedding 做唔到嘅嘢

- **唔懂否定同細節**：「呢個 model 支援 X」同「呢個 model 唔支援 X」vector 好近。
- **一個 vector 代表晒一整塊文字**：塊入面某句至關重要都可能被稀釋。
- **只係 retrieval，唔係答案**：搵到相關 chunk 之後，仲要 LLM 讀同引用。

呢啲限制就係點解之後有 hybrid、re-ranking 同 grounding 檢查。

## 8. 對應項目 code

| 概念 | 檔案 |
| --- | --- |
| Embedder 介面 | `src/rag/core/ports.py` `EmbedderPort` |
| Ollama 實作 | `src/rag/adapters/embed_ollama.py` |
| 切 chunk | `src/rag/core/chunking.py` |
| 儲存 + cosine 搜尋 | `src/rag/adapters/store_chroma.py` |
| cosine 純函數 | `src/rag/core/retrieval.py` `cosine()` |
| 分數 threshold | `src/rag/config.py` `CALIBRATED_THRESHOLDS` |

## 9. 練習

1. 喺 Python REPL 用 `OllamaEmbedder` embed 「貓喺屋頂」「The cat is on the roof」「股票大跌」，手寫 `cosine()` 比較三對，預期邊對最近？
2. 加一個無關但字面相似嘅句子（例如「貓王去世」），睇 cosine 係咪高過你預期。呢個就係 embedding 嘅局限。
3. 將 `RAG_EMBED_MODEL` 換成另一個 model，再 `rag ingest`，睇到咩錯誤？點解係好事？
4. 手算：兩條已 normalize 嘅 vector，dot = 0.8，L2 距離係幾多？（提示：`L2² = 2 - 2·dot`）
