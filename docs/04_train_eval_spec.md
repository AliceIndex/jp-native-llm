# 04. 複合損失関数・学習パイプライン・評価ベンチマーク実装仕様書

## 1. コーディングAIへの指示（役割と実装対象）
あなたは本プロジェクトの学習基盤・評価ベンチマーク・可視化パイプラインを担当するリードエンジニアである。
`docs/01_architecture_spec.md`〜`03_model_attention.md` で実装されたモジュール（`src/constants.py`, `src/contracts.py`, `src/tokenizer/`, `src/model/`）を統合し、以下の8ファイルを実装すること：
1. `configs/baseline_135m.yaml`：標準Llama型ベースライン用設定ファイル
2. `configs/proposed_135m.yaml`：提案モデル（135M PoC）用設定ファイル
3. `src/loss/composite_loss.py`：NTP損失 ＋ 空間間直交正則化 ＋ `<SUBJ>`主語復元補助損失
4. `scripts/train_compare.py`：RTX 3060最適化済みのストリーミング学習およびBPC比較スクリプト
5. `scripts/eval_zero_pronoun.py`：ゼロ代名詞補完精度および3空間分離度（コサイン類似度差）評価スクリプト
6. `scripts/visualize_attn.py`：3空間アテンションヒートマップ出力スクリプト
7. `tests/test_forward_backward.py`：1ステップ順伝播・逆伝播・勾配更新・Loss減少を検証する統合テスト

実装にあたっては、以下の原則を厳守すること：
- **ハードウェア最適化（RTX 3060 12GB基準）**：`torch.set_float32_matmul_precision("high")`、`bfloat16` 自動混合精度（またはネイティブ `bfloat16`）、および勾配累積（`grad_accum_steps`）を標準装備し、ピークVRAM消費量を8GB以下に抑えること。
- **トークナイザ非依存の公平比較**：異なるトークナイザ（BPE vs IME分割）間で言語モデリング性能を公平に評価するため、必ず**文字単位BPC（Bits-per-Character）**を算出・記録すること。
- **再現性と再開性**：`seed` 固定に加え、チェックポイント保存時にモデル重み・Optimizer状態・語彙辞書（`vocab.json`）をセットで出力すること。

---

## 2. 設定ファイル仕様（`configs/`）

`PyYAML` で読み込める以下の2つのYAMLファイルを作成すること。

### 2.1 `configs/baseline_135m.yaml`
```yaml
experiment_name: "baseline_llama_135m"
seed: 42
dataset:
  name: "izumi-lab/wikipedia-ja-20230720"
  split: "train"
  text_column: "text"
  val_samples: 64
  skip_train_samples: 200
  max_chars_per_doc: 1200
tokenizer:
  type: "huggingface"
  pretrained_name: "rinna/japanese-gpt-neox-3.6b"
model:
  hidden_size: 768
  num_layers: 16
  num_heads: 12
  ffn_size: 2048
  max_seq_len: 512
training:
  micro_batch_size: 4
  grad_accum_steps: 8
  max_steps: 1000
  eval_interval: 100
  save_interval: 500
  lr: 3.0e-4
  weight_decay: 0.01
  grad_clip: 1.0
output_dir: "outputs/baseline_135m"

```

### 2.2 `configs/proposed_135m.yaml`

```yaml
experiment_name: "proposed_japanese_135m"
seed: 42
dataset:
  name: "izumi-lab/wikipedia-ja-20230720"
  split: "train"
  text_column: "text"
  val_samples: 64
  skip_train_samples: 200
  max_chars_per_doc: 1200
tokenizer:
  type: "ime_japanese"
  max_vocab_size: 32000
  split_mode: "A"
model:
  hidden_size: 768
  num_layers: 16
  num_heads: 12
  ffn_size: 2048
  max_seq_len: 512
  fact_ratio: 0.5
  social_ratio: 0.25
  modality_ratio: 0.25
  theta_fact: 1000000.0
  theta_social: 50000.0
loss:
  lambda_ortho: 0.05
  lambda_subj: 0.15
training:
  micro_batch_size: 4
  grad_accum_steps: 8
  max_steps: 1000
  eval_interval: 100
  save_interval: 500
  lr: 3.0e-4
  weight_decay: 0.01
  grad_clip: 1.0
output_dir: "outputs/proposed_135m"

```

---

## 3. モジュール：`src/loss/composite_loss.py` 詳細仕様

`JapaneseCompositeLoss(nn.Module)` クラスを実装する。

### 3.1 構成と補助ヘッド

* `__init__(self, vocab_size: int, hidden_size: int = 768, lambda_ortho: float = 0.05, lambda_subj: float = 0.15)`:
* `V_fact`（`hidden_size // 2`）と `V_social`（`hidden_size // 4`）の結合ベクトルから省略主語語彙を予測する学習専用ヘッド `self.subj_predictor = nn.Linear(int(hidden_size * 0.75), vocab_size, bias=False)` を保持する。



### 3.2 損失計算ロジック（`forward`）

```python
def forward(
    self,
    logits: torch.Tensor,                        # (B, L, V)
    hidden_states: torch.Tensor,                 # (B, L, D)
    input_ids: torch.Tensor,                     # (B, L)
    subj_target_ids: Optional[torch.Tensor] = None,  # (B, L) 擬似主語ID (-100は無視)
) -> dict[str, torch.Tensor]:

```

1. **`loss_ntp`（標準次トークン予測損失）**：
* `logits[:, :-1, :]` と `input_ids[:, 1:]` を比較する。
* ターゲット側の `PAD_ID`、`SUBJ_ID`、`FIELD_ID` は必ず `-100` に置換し、`F.cross_entropy(..., ignore_index=-100)` で計算する（構造スロット自体は予測対象から除外）。


2. **`loss_ortho`（3空間間直交正則化損失）**：
* `hidden_states` を `(B * L, D)` に平坦化（計算効率のため最大2,048トークンにランダムサンプリング可）し、チャネル方向（`dim=0`）に `F.normalize` した上で `h_fact`・`h_social`・`h_modality` に分割する。
* 3空間ペア間の相互相関行列の二乗平均（フロベニウスノルム平均）：
`loss_ortho = (h_fact.T @ h_social).pow(2).mean() + (h_fact.T @ h_modality).pow(2).mean() + (h_social.T @ h_modality).pow(2).mean()`


3. **`loss_subj`（`<SUBJ>` 透明主語復元損失）**：
* `subj_target_ids is not None` かつ `(input_ids == SUBJ_ID) & (subj_target_ids != -100)` に該当する要素が1つ以上ある場合、該当位置の `h_fact` と `h_social` を結合して `self.subj_predictor` に通し、クロスエントロピー損失を計算する。該当要素がない場合は `0.0` とする。


4. **戻り値辞書**：
* `{"loss": total_loss, "loss_ntp": loss_ntp.detach(), "loss_ortho": loss_ortho.detach(), "loss_subj": loss_subj.detach()}`



---

## 4. 学習・評価・可視化スクリプト仕様（`scripts/`）

### 4.1 `scripts/train_compare.py`

CLI引数（`argparse`）で `--mode [all|baseline|proposed]` と `--max_steps` を上書き可能にする。

* **ストリーミング供給**：Hugging Face `datasets.load_dataset(..., streaming=True)` を用い、指定文字数未満のノイズ記事をスキップしつつバッチ供給する。
* **公平な検証評価（BPC計算）**：
* 先頭 `val_samples` 件のテキストを固定検証セットとして保持する。
* 評価関数では、全検証テキストに対する総クロスエントロピー損失（`reduction="sum"`, 単位: Nats）を、元の日本語テキストの総文字数（`raw_char_counts` の合計）および $\ln(2)$ で割り、**文字単位BPC**：

$$\text{BPC} = \frac{\sum \mathcal{L}_{\text{nats}}}{\sum N_{\text{chars}} \cdot \ln(2)}$$



を算出する。


* **出力物**：
* チェックポイント：`model_step{step}.pt` および提案モデルの場合は `vocab.json`
* 比較メトリクスCSV：`outputs/comparison_metrics.csv`（列：`model, step, train_loss, val_loss, val_bpc, elapsed_sec`）
* 比較グラフ画像：`outputs/comparison_bpc.png`（左にToken-level Val Loss、右にVal BPCの推移プロット）



### 4.2 `scripts/eval_zero_pronoun.py`

学習済みチェックポイント（ベースラインおよび提案モデル）を読み込み、以下の2つの言語学的ベンチマークを実行してスコアをJSONおよび標準出力に表示する。

1. **ベンチマーク1：ゼロ代名詞（省略主語）補完テスト**
* 前文で主語が提示され、接続詞・読点の後に主語が省略されたテスト文ペア（最低10組の内蔵テストスイートをスクリプト内に定義）を入力する。
* 提案モデルでは `<SUBJ>` スロット位置、ベースラインでは接続詞直後位置の隠れ状態（または述語直前の予測分布）を用い、正解の主語候補と誤答の主語候補の尤度・類似度比較による正答率（Accuracy）を算出する。


2. **ベンチマーク2：3空間分離度テスト（事実一致 × ニュアンス分離）**
* 「客観的事実は同一だが、敬語・対人態度や心的態度が異なる最小対立ペア（Minimal Pairs）」を最低8組内蔵する（例：`「新システムを導入すると決めた。」` vs `「新システムを導入する運びとなりました。」`、`「約束の時間が来た。」` vs `「約束のときが来た。」`）。
* 節末アンカー `<FIELD>` 位置における隠れ状態を取り出し、ペア間のコサイン類似度を空間別に計測する：
* `Sim(V_fact)`：事実空間の類似度（**高いほど良い**）
* `Sim(V_social + V_modality)`：対人・心的態度空間の類似度（**低いほど良い**）
* **分離スコア（Disentanglement Gap）** = `Sim(V_fact) - Sim(V_social + V_modality)`（**正の値が大きいほど空間分離が成功している**）





### 4.3 `scripts/visualize_attn.py`

任意の日本語文（CLI引数 `--text` で指定可能、デフォルトは主語省略と敬語を含む例文）を提案モデルに入力し、`return_attn_weights=True` で取得した `V_fact`、`V_social`、`V_modality` の3つのアテンション行列 `(L, L)` を横並びのヒートマップ画像（`outputs/attn_3spaces.png`）として保存する。

* **フォント文字化け対策**：環境依存の日本語フォントエラーを防ぐため、Y軸ラベルには `f"{idx}:{token}"` 形式でインデックスを併記し、利用可能な日本語フォント（Noto Sans CJK / Meiryo / IPAexGothic等）が存在すれば自動設定し、存在しない場合でもエラーなく描画が完了するように実装すること。

---

## 5. 統合テスト仕様（`tests/test_forward_backward.py`）

コーディングAIは `pytest` で全件パスする以下の統合テストを実装すること：

1. **`test_end_to_end_training_step_proposed`**：
* `ProposedIMETokenizer` で日本語サンプル3文をエンコードし、小型構成（`hidden_size=128, num_layers=2, num_heads=4`）の `ProposedJapaneseLM` と `JapaneseCompositeLoss` で5ステップの学習ループ（`forward` → `backward` → `optimizer.step()`）を実行する。
* すべてのパラメータに有効な勾配（`grad is not None` かつ `not torch.isnan(grad).any()`）が流れていること、および1ステップ目より5ステップ目の `loss` が減少していることを検証する。


2. **`test_end_to_end_training_step_baseline`**：
* 同様に小型構成の `BaselineLlamaLM` で順伝播・逆伝播・パラメータ更新がエラーなく完了することを検証する。


3. **`test_bpc_calculation_consistency`**：
* ダミーのNats損失と文字数からBPC計算関数を呼び出し、理論値と一致することを検証する。
