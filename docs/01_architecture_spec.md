# 01. アーキテクチャ全体設計およびモジュール間インターフェース仕様書（マスター指示書）

## 1. コーディングAIへの指示（役割と基本原則）
あなたは本プロジェクトの実装を担当するリードAIエンジニアである。
本ドキュメントは、日本語の言語学的構造（詞・辞の分離、ゼロ代名詞の主語省略、場面・敬語・心的態度の3軸構造）を組み込んだ独自Transformerアーキテクチャの**全体構造およびモジュール間のデータ契約（Interface Contract）**を定義するものである。

実装にあたっては、以下の原則を厳守すること：
1. **関心の分離（Separation of Concerns）**：トークナイザ、モデル本体（Attention/RoPE）、損失関数、学習・評価スクリプトを明確に分離し、単一ファイルへの肥大化を避けること。
2. **厳密な型とテンソル契約**：モジュール間で受け渡されるテンソルの `dtype`・`shape`・`device` は本仕様書の定義に100%従うこと。
3. **再現性とテスト駆動**：すべての定数・ハイパーパラメータはハードコーディングを避け、設定クラス（Dataclass / YAML）または定数モジュールから参照し、単体テスト（`pytest`）で形状と境界条件を検証できる構造にすること。

---

## 2. プロジェクト概要と目的
- **目的**：英語前提のByte-level BPEおよび均一ベクトル空間Transformerの限界を克服するため、以下の4要素を統合した日本語ネイティブLLMアーキテクチャの理論実証（PoC）を行う。
  1. **IME型形態素トークナイザ**：日本語を最小意味単位に分割し、文法的役割と節構造を抽出する。
  2. **透明構造スロット**：省略された主語の受け皿 `<SUBJ>` と、場面・文脈のアンカー `<FIELD>` を自動挿入する。
  3. **3基底ベクトル空間パーティション**：隠れ状態を `V_fact`（事実）・`V_social`（対人・敬意）・`V_modality`（心的態度）に直交分割し、専用Attentionマスクを適用する。
  4. **非対称RoPE / NoPE ハイブリッド**：3空間それぞれに異なる距離減衰スケールを適用し、長文コンテキストでの文脈維持を図る。
- **ターゲット実行環境**：
  - Python 3.10〜3.12（`.venv` 仮想環境）
  - PyTorch 2.x（CUDA 12.x / `bfloat16` / TF32有効 / NVIDIA RTX 3060 12GB VRAM 基準）

---

## 3. リポジトリのディレクトリ構造（初期構築対象）

コーディングAIは、まず以下のディレクトリおよび空の雛形ファイル（`__init__.py` を含む）を作成すること。

```text
kotoba-field-transformer/
├── .gitignore
├── requirements.txt
├── README.md
├── configs/
│   ├── baseline_135m.yaml        # 標準Llama型ベースライン用設定
│   └── proposed_135m.yaml        # 提案モデル（135M PoC）用設定
├── docs/
│   ├── 01_architecture_spec.md   # 本仕様書（マスター指示書）
│   ├── 02_tokenizer_spec.md      # トークナイザ詳細仕様書
│   ├── 03_model_attention.md     # 3空間Attention・RoPE詳細仕様書
│   └── 04_train_eval_spec.md     # 学習・BPC評価ベンチマーク仕様書
├── src/
│   ├── __init__.py
│   ├── constants.py              # 特殊トークンID・ビットマスク・次元比率の単一情報源
│   ├── contracts.py              # モジュール間で受け渡すDataclass（テンソル契約）定義
│   ├── tokenizer/
│   │   ├── __init__.py
│   │   ├── ime_tokenizer.py      # SudachiPyベースの4テンソル出力トークナイザ
│   │   └── rules.py              # 品詞判定および <SUBJ>/<FIELD> 挿入ロジック
│   ├── model/
│   │   ├── __init__.py
│   │   ├── layers.py             # RMSNorm、SwiGLU FFN 等の共通レイヤー
│   │   ├── rope.py               # 標準RoPE および 非対称RoPE（AsymmetricJapaneseRoPE）
│   │   ├── attention.py          # 3空間パーティションマスク生成 ＆ PartitionedAttention
│   │   ├── proposed_lm.py        # 提案モデル本体（ProposedJapaneseLM）
│   │   └── baseline_lm.py        # 比較対象：標準Llama型モデル（BaselineLlamaLM）
│   └── loss/
│       ├── __init__.py
│       └── composite_loss.py     # NTP ＋ 空間間直交正則化 ＋ <SUBJ>主語復元ロス
├── scripts/
│   ├── train_compare.py          # ストリーミング学習およびBPC比較実行スクリプト
│   ├── eval_zero_pronoun.py      # ゼロ代名詞補完・3空間分離度評価スクリプト
│   └── visualize_attn.py         # 3空間アテンションヒートマップ出力スクリプト
├── tests/
│   ├── __init__.py
│   ├── test_tokenizer.py         # トークナイザ出力テンソル・特殊スロット挿入テスト
│   ├── test_attention_masks.py   # 3空間マスクの遮断ルール・形状・NaN防止テスト
│   └── test_forward_backward.py  # 1ステップ順伝播・逆伝播・VRAM収束テスト
└── outputs/                      # チェックポイント・CSV・可視化画像出力先（.gitignore対象）

```

---

## 4. 単一情報源の定数定義（`src/constants.py` 仕様）

すべてのモジュールは、特殊トークンIDおよび役割ビットマスクを `src/constants.py` からインポートして使用しなければならない。

### 4.1 特殊トークンID予約領域（`0` 〜 `31`）

| 定数名 | ID | 意味・役割 | 損失計算（NTP）対象 |
| --- | --- | --- | --- |
| `PAD_ID` | `0` | パディングトークン | 除外（`-100`） |
| `BOS_ID` | `1` | 系列開始トークン（`<BOS>`） | 対象 |
| `EOS_ID` | `2` | 系列終了トークン（`<EOS>`） | 対象 |
| `SUBJ_ID` | `3` | 透明主語スロット（`<SUBJ>`：省略主語の受け皿） | 除外（`-100`） |
| `FIELD_ID` | `4` | 場面アンカー（`<FIELD>`：節末・文脈状態の集約点） | 除外（`-100`） |
| `UNK_ID` | `5` | 未知語トークン（`<UNK>`） | 対象 |
| `RESERVED_OFFSET` | `32` | 通常語彙IDの開始オフセット（`32` 〜 `vocab_size - 1`） | 対象 |

### 4.2 文法的役割ビットマスク（`role_ids`: `uint8` / 8ビットフラグ）

複数の属性をビット論理和（`|`）で重ね合わせ可能とする。

| 定数名 | 16進値 | 2進表現 | 対象となる言語要素 |
| --- | --- | --- | --- |
| `ROLE_CONTENT` | `0x01` | `0000_0001` | **詞（内容語）**：自立名詞、動詞語幹、形容詞、副詞 |
| `ROLE_FUNCTION` | `0x02` | `0000_0010` | **辞（機能語）**：格助詞、係助詞、助動詞、非自立語 |
| `ROLE_SUBJ_SLOT` | `0x04` | `0000_0100` | **主語スロット**：`<SUBJ>` および「〜は」「〜が」直前の主格名詞 |
| `ROLE_HONORIFIC` | `0x08` | `0000_1000` | **敬語・対人表現**：尊敬語、謙譲語、丁寧語（です・ます）、授受動詞 |
| `ROLE_BOUNDARY` | `0x10` | `0001_0000` | **構造境界**：句読点（、。）、接続詞、`<BOS>`、`<EOS>`、`<FIELD>` |

### 4.3 隠れ状態の3空間パーティション比率

隠れ状態次元 $D$（135M PoCでは $D = 768$、フルスケール設計では $D = 8192$）は、必ず以下の比率でヘッド次元 $d_h$ の整数倍に分割する。

* **`V_fact`（客観的事実・動作空間）**：全体の **50%**（$D=768$ の場合は `384` 次元 / 6ヘッド）
* **`V_social`（対人・敬意・ウチソト空間）**：全体の **25%**（$D=768$ の場合は `192` 次元 / 3ヘッド）
* **`V_modality`（主体性・心的態度・空気空間）**：全体の **25%**（$D=768$ の場合は `192` 次元 / 3ヘッド）

---

## 5. モジュール間のデータ契約（`src/contracts.py` 仕様）

トークナイザからモデルへ渡される入力データ、およびモデルから損失関数・評価器へ返される出力データは、以下のPython `dataclass` として厳密に定義すること。

### 5.1 トークナイザ出力契約：`ModelInputBatch`

バッチサイズを $B$、バッチ内の最大系列長を $L$ とする。

```python
from dataclasses import dataclass
from typing import List, Optional
import torch

@dataclass
class ModelInputBatch:
    """
    IMEトークナイザが出力し、ProposedJapaneseLM が受け取る4テンソル契約。
    すべてのテンソルは同一の device 上に配置され、第1・第2次元は (B, L) で完全に一致すること。
    """
    input_ids: torch.Tensor        # shape: (B, L), dtype: torch.int64 (long)
    role_ids: torch.Tensor         # shape: (B, L), dtype: torch.uint8
    phrase_span_ids: torch.Tensor  # shape: (B, L), dtype: torch.int32
    clause_span_ids: torch.Tensor  # shape: (B, L), dtype: torch.int32
    raw_char_counts: List[int]     # 長さ B のリスト（BPC計算用の元テキスト文字数）
    tokens_str: Optional[List[List[str]]] = None  # デバッグ・アテンション可視化用の表層文字列

```

### 5.2 モデル出力契約：`ModelOutput`

```python
@dataclass
class ModelOutput:
    """
    ProposedJapaneseLM の forward パス出力契約。
    """
    logits: torch.Tensor           # shape: (B, L, vocab_size), dtype: float32 or bfloat16
    hidden_states: torch.Tensor    # shape: (B, L, hidden_size), 最終層正規化後の隠れ状態
    attn_weights: Optional[dict[str, torch.Tensor]] = None
    # attn_weights を返す場合のキーは "V_fact", "V_social", "V_modality" とし、
    # 各テンソルの shape は (B, L, L)（ヘッド平均済み）とする。

```

---

## 6. 3空間アテンションマスクの仕様契約

`src/model/attention.py` が生成する3種類の因果的（Causal）アテンションマスクは、`torch.nn.functional.scaled_dot_product_attention`（SDPA）の `attn_mask` 引数に直接渡せる加算バイアス形式（許可位置は `0.0`、遮断位置は `torch.finfo(dtype).min`）で出力すること。

1. **`fact_mask`（`V_fact` 用）**：
* 因果マスク（$j \le i$）を満たし、かつ Key 側（$j$）が `ROLE_CONTENT` または `ROLE_BOUNDARY` である位置、および対角成分（$j == i$）のみを許可する。純粋な助詞（`ROLE_FUNCTION` のみ）へのアテンションを遮断する。


2. **`social_mask`（`V_social` 用）**：
* 因果マスク（$j \le i$）を満たし、以下のいずれかに該当する位置を許可する：
* Query（$i$）と Key（$j$）が同一節（`clause_span_ids[i] == clause_span_ids[j]`）であり、Key が `ROLE_SUBJ_SLOT | ROLE_HONORIFIC | ROLE_FUNCTION | ROLE_BOUNDARY` のいずれかを持つ。
* Query（$i$）と Key（$j$）が異なる節（過去節）であり、Key が `ROLE_SUBJ_SLOT` または `ROLE_BOUNDARY`（`<FIELD>` 等）である。
* 対角成分（$j == i$）。




3. **`modality_mask`（`V_modality` 用）**：
* 因果マスク（$j \le i$）を満たし、Key が `ROLE_HONORIFIC | ROLE_FUNCTION | ROLE_CONTENT | ROLE_BOUNDARY` のいずれか、または対角成分（$j == i$）である位置を許可する（位置エンコーディングは NoPE を適用）。



---

## 7. ステップ1（初期構築）の完了基準（Acceptance Criteria）

コーディングAIによる初期プロジェクト構築は、以下の条件がすべて満たされた時点で完了とする：

1. セクション3のディレクトリ構成および `.gitignore`、`requirements.txt` が作成されていること。
2. `src/constants.py` および `src/contracts.py` が本仕様書通りに実装され、インポートエラーがないこと。
3. 形状バリデーション機能（`ModelInputBatch.__post_init__` 等）により、4テンソルの `shape` や `dtype` が契約に違反した場合に即座に `AssertionError` / `ValueError` を送出できること。
