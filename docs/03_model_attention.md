# 03. 3空間パーティションAttention・非対称RoPE・比較ベースライン実装仕様書

## 1. コーディングAIへの指示（役割と実装対象）
あなたは本プロジェクトのニューラルネットワーク設計・実装を担当するリードエンジニアである。
`docs/01_architecture_spec.md` の定数（`src/constants.py`）およびデータ契約（`src/contracts.py`）に基づき、以下の6ファイルを実装すること：
1. `src/model/layers.py`：`RMSNorm`、SwiGLU FFN、空間間相互作用ゲート（`CrossSubspaceInteractionGate`）
2. `src/model/rope.py`：標準RoPE（`StandardRoPE`）および 3空間別非対称RoPE（`AsymmetricJapaneseRoPE`）
3. `src/model/attention.py`：3空間パーティションマスク生成関数（`build_partitioned_masks`）および `JapanesePartitionedAttention`
4. `src/model/proposed_lm.py`：提案モデル本体（`ProposedJapaneseBlock`, `ProposedJapaneseLM`）
5. `src/model/baseline_lm.py`：比較実験用・標準Llama型モデル（`BaselineLlamaBlock`, `BaselineLlamaLM`）
6. `tests/test_attention_masks.py`：マスク遮断ルール・直交性・NaN防止・形状契約を検証する単体テスト

実装にあたっては、以下の原則を厳守すること：
- **数値安定性（`bfloat16` / `fp16` 互換）**：アテンションマスクの遮断値には `-float("inf")` ではなく必ず `torch.finfo(dtype).min` を使用し、ソフトマックス計算時の `NaN` 発生を防ぐこと。
- **FlashAttention / SDPA 互換**：`return_attn_weights=False` のときは PyTorch 標準の `F.scaled_dot_product_attention` を使用して高速化し、`return_attn_weights=True` のときのみ明示的な行列積で重み `(B, L, L)` を抽出すること。
- **フェアな比較条件**：`BaselineLlamaLM` と `ProposedJapaneseLM` は、同一の `vocab_size`・`hidden_size`・`num_layers`・`ffn_size` を指定した際に総パラメータ数が概ね一致する（差が5%以内）ように設計すること。

---

## 2. モジュール1：`src/model/layers.py` 詳細仕様

### 2.1 `RMSNorm`
```python
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6): ...
    def forward(self, x: torch.Tensor) -> torch.Tensor: ...

```

* 計算精度を保つため、二乗平均の計算は内部で `x.float()` にキャストして行い、最後に元の `x.dtype` に戻すこと。

### 2.2 `SwiGLUFFN`

```python
class SwiGLUFFN(nn.Module):
    def __init__(self, hidden_size: int, ffn_size: int): ...
    def forward(self, x: torch.Tensor) -> torch.Tensor: ...

```

* `bias=False` の3つの線形層 `w1`（gate_proj）、`w3`（up_proj）、`w2`（down_proj）を用い、`self.w2(F.silu(self.w1(x)) * self.w3(x))` を返す。

### 2.3 `CrossSubspaceInteractionGate`（空間間相互作用ゲート）

3つの独立空間（`V_fact`, `V_social`, `V_modality`）の直交座標系を破壊せずに、「〜する運びとなりました」のような複合ニュアンスを緩やかに相互作用させる軽量ゲート機構。

```python
class CrossSubspaceInteractionGate(nn.Module):
    def __init__(self, hidden_size: int, bottleneck_dim: int = 128, scale: float = 0.2): ...
    def forward(self, x: torch.Tensor) -> torch.Tensor: ...

```

* `summary = F.silu(self.down_proj(x))`（`hidden_size -> bottleneck_dim`, `bias=False`）
* `gate = torch.sigmoid(self.up_proj(summary))`（`bottleneck_dim -> hidden_size`, `bias=False`）
* 出力：`x * (1.0 + self.scale * (gate - 0.5))`
* 初期化時：学習初期の安定性を高めるため、`up_proj.weight` はゼロ初期化（`nn.init.zeros_`）とし、初期状態では恒等写像（`x * 1.0`）として振る舞うようにすること。

---

## 3. モジュール2：`src/model/rope.py` 詳細仕様

### 3.1 `StandardRoPE`（ベースライン用）

* 通常の連番位置 `0, 1, ..., L-1` と単一の基底周波数 `theta = 10000.0` で Query と Key に回転位置埋め込みを適用する。

### 3.2 `AsymmetricJapaneseRoPE`（提案モデル用・非対称スケールRoPE）

3空間ごとに異なる距離減衰特性を付与する：

```python
class AsymmetricJapaneseRoPE(nn.Module):
    def __init__(
        self,
        head_dim: int,
        theta_fact: float = 1_000_000.0,   # V_fact用：超長距離・緩減衰
        theta_social: float = 50_000.0,    # V_social用：節内の局所精密追従
    ):

```

* `forward(q_f, k_f, q_s, k_s, q_m, k_m, token_pos_ids, clause_span_ids)`：
1. **`V_fact`（`q_f, k_f`）**：位置座標として `clause_span_ids`（節の論理位置）を使用し、`theta_fact` で回転を適用する。これにより同一節内の長い修飾語による位置押し出しを防ぐ。
2. **`V_social`（`q_s, k_s`）**：位置座標として `token_pos_ids`（物理トークン位置）を使用し、`theta_social` で回転を適用する。
3. **`V_modality`（`q_m, k_m`）**：**NoPE（No Positional Embedding）** を採用し、位置回転を一切かけずにそのまま返すことで、コンテキスト長に関わらず文体・空気・前提を減衰ゼロで維持する。



---

## 4. モジュール3：`src/model/attention.py` 詳細仕様

### 4.1 `build_partitioned_masks`

`01_architecture_spec.md` セクション6の契約に従い、`role_ids` `(B, L)` と `clause_span_ids` `(B, L)` から3つの加算バイアスマスク `(fact_mask, social_mask, modality_mask)`（各 shape `(B, 1, L, L)`）を生成する。

* **厳守すべきエッジケース処理**：
1. すべての行 $i \in [0, L-1]$ において、最低限対角成分（$j == i$）は必ず許可（`0.0`）すること。これにより、文頭に助詞やパディングが来た場合でも行全体が `-inf` になってソフトマックスが `NaN` になる現象を完全に防止する。
2. `PAD_ID`（`role_ids == 0`）のトークンは、`ROLE_CONTENT` 等のビットを持たないため、対角成分を除き他のトークンから自動的に遮断される。



### 4.2 `JapanesePartitionedAttention`

```python
class JapanesePartitionedAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int = 768,
        num_heads: int = 12,
        fact_ratio: float = 0.5,      # 6 heads (384 dim)
        social_ratio: float = 0.25,   # 3 heads (192 dim)
        modality_ratio: float = 0.25, # 3 heads (192 dim)
        theta_fact: float = 1_000_000.0,
        theta_social: float = 50_000.0,
    ):

```

* **計算フロー**：
1. `q_proj`, `k_proj`, `v_proj`（各 `hidden_size -> hidden_size`, `bias=False`）で一括射影し、`(B, num_heads, L, head_dim)` に変形する。
2. ヘッド次元（`dim=1`）に沿って `[h_fact, h_social, h_modality]` に `torch.split` する。
3. `AsymmetricJapaneseRoPE` を適用する。
4. 各空間専用のマスク（`fact_mask`, `social_mask`, `modality_mask`）を渡してアテンションを計算する。
5. **ブロック対角な出力射影（直交性維持）**：空間ごとに独立した線形層 `o_proj_fact`（`384->384`）、`o_proj_social`（`192->192`）、`o_proj_modality`（`192->192`）を通した後に `torch.cat(..., dim=-1)` で結合する。
6. `return_attn_weights=True` の場合、各空間のヘッド平均アテンション行列 `{"V_fact": (B, L, L), "V_social": (B, L, L), "V_modality": (B, L, L)}` を辞書で返す。



---

## 5. モジュール4・5：モデル本体（`proposed_lm.py` / `baseline_lm.py`）

### 5.1 `ProposedJapaneseLM`（`src/model/proposed_lm.py`）

* **入力**：`batch: ModelInputBatch`（`src/contracts.py`）、`return_attn_weights: bool = False`
* **出力**：`ModelOutput`（`src/contracts.py`）
* **構成要素**：
1. `token_embed`: `nn.Embedding(vocab_size, hidden_size, padding_idx=PAD_ID)`
2. `role_embed`: `nn.Embedding(256, hidden_size)`（`0.1 * role_embed(role_ids.long())` として加算）
3. `layers`: `num_layers` 個の `ProposedJapaneseBlock`。各ブロック内では**パーティション別RMSNorm**（`norm_fact(384)`, `norm_social(192)`, `norm_modality(192)` を個別適用して結合）→ `JapanesePartitionedAttention` → 残差接続 → `CrossSubspaceInteractionGate` → `RMSNorm` + `SwiGLUFFN` → 残差接続 の順で処理する。
4. `final_norm`: `RMSNorm(hidden_size)`
5. `lm_head`: `nn.Linear(hidden_size, vocab_size, bias=False)`（`token_embed.weight` と Weight Tying）


* ※ アテンションマスク（`build_partitioned_masks`）は `forward` の冒頭で**1回だけ計算**し、全レイヤーに使い回すこと。



### 5.2 `BaselineLlamaLM`（`src/model/baseline_lm.py`）

* **入力**：`input_ids: torch.Tensor` `(B, L)`
* **出力**：`logits: torch.Tensor` `(B, L, vocab_size)`
* **構成要素**：標準的なPre-Norm Llama構造（`nn.Embedding` → `BaselineLlamaBlock` × `num_layers`（`RMSNorm` + `StandardRoPE`付きCausal Self-Attention + `RMSNorm` + `SwiGLUFFN`） → `RMSNorm` → Weight Tying済み `lm_head`）。

---

## 6. 単体テスト仕様（`tests/test_attention_masks.py`）

コーディングAIは `pytest` で全件パスする以下のテストケースを実装すること：

1. **`test_mask_causal_and_no_nan`**：
* パディングや特殊トークンを含むダミーの `role_ids` / `clause_span_ids` に対して `build_partitioned_masks` を実行し、未来位置（$j > i$）がすべて遮断値であること、および全行の合計が0にならない（ソフトマックス後に `NaN` が一切含まれない）ことを検証する。


2. **`test_fact_mask_blocks_pure_particles`**：
* `ROLE_CONTENT`（内容語）と `ROLE_FUNCTION` のみ（純粋な助詞）が並ぶ系列において、`fact_mask` の非対角成分が助詞位置へのアテンションを完全に遮断し、内容語位置のみを許可することを検証する。


3. **`test_social_mask_cross_clause_filtering`**：
* 節1（`clause_span_id = 1`）に「主語スロット（`ROLE_SUBJ_SLOT`）」「敬語（`ROLE_HONORIFIC`）」「一般助詞（`ROLE_FUNCTION`）」「内容語（`ROLE_CONTENT`）」を配置し、節2（`clause_span_id = 2`）のトークンから節1を見たとき、**`ROLE_SUBJ_SLOT` と `ROLE_BOUNDARY` のみが許可され、節1の一般助詞や敬語は遮断される**ことを検証する。


4. **`test_block_diagonal_orthogonality_isolation`**：
* `JapanesePartitionedAttention` の入力テンソルにおいて、`V_fact` 部分（`0:384`）の値を大きく変化させたとき、`V_social`（`384:576`）および `V_modality`（`576:768`）の出力が一切変化しない（厳密な部分空間独立性が保たれている）ことを検証する。


5. **`test_proposed_and_baseline_forward_shapes`**：
* `ModelInputBatch` を `ProposedJapaneseLM(..., return_attn_weights=True)` に通し、返却された `ModelOutput` の `logits` `(B, L, V)`、`hidden_states` `(B, L, D)`、および `attn_weights["V_fact"]` `(B, L, L)` の形状と dtype を検証する。また、`BaselineLlamaLM` とパラメータ数が概ね一致していることを確認する。



```