# 日本語ネイティブLLMアーキテクチャ 第3回実験レポート：アブレーション実験（要素別寄与度の定量検証）

- **実験環境**: Windows 10 / PyTorch 2.6.0+cu124 / NVIDIA GeForce RTX 3060
- **実行日時**: 2026-12-08 17:23:38
- **学習データセット（混合ストリーム）**:
  - `izumi-lab/wikipedia-ja-20230720`: **50%**
  - `globis-university/aozorabunko-clean`: **35%**
  - `izumi-lab/wikinews-ja-20230728`: **15%**
- **評価ベンチマーク**: `data\eval_benchmark_ja.json`
- **共通ハイパーパラメータ**: Steps = **500** / Seed = **42** / 次元配分 = `V_fact: 384 / V_social: 192 / V_modality: 192` （計 768次元）

---

## 1. 実験概要

本実験では、提案モデル（3空間分離Transformer・非対称RoPE・`V_social` 節末Pointer機構）を構成する各コンポーネントの寄与度を定量的に切り分けるため、同一のランダムシード・同一の混合コーパスストリーム・同一ステップ数の条件下で4パターンのアブレーション比較を実施した。

### 検証条件（4パターン）

1. **Full Proposed (`full`)**: 全提案機構を有効化（直交正則化 + 非対称RoPE + 文脈内Pointer）
2. **w/o Orthogonal Reg (`no_ortho`)**: 空間間の直交正則化ロスを無効化（`use_ortho_reg=False`）
3. **w/o Asymmetric RoPE (`sym_rope`)**: 非対称RoPEを無効化し、全次元に標準対称RoPEを適用（`use_asymmetric_rope=False`）
4. **w/o Pointer Copy (`no_pointer`)**: 文脈内Pointer機構をバイパスし、LM Headのみで`<SUBJ>`を予測（`use_pointer_copy=False`）

---

## 2. 定量比較テーブル

| 条件名 | `zero_pronoun_accuracy` | `Δ Accuracy` | `disentanglement_gap` | `Δ Gap` | `Train Loss` | `Val Loss` | `Val BPC` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full Proposed (`full`)** | 0.3000 | 0.0000 (ref) | 0.0789 | 0.0000 (ref) | 6.0366 | 4.9950 | 4.4598 |
| **w/o Orthogonal Reg (`no_ortho`)** | 0.6000 | +0.3000 | 0.0906 | +0.0117 | 6.0243 | 4.9988 | 4.4632 |
| **w/o Asymmetric RoPE (`sym_rope`)** | 0.4000 | +0.1000 | 0.0782 | -0.0007 | 5.9458 | 4.9169 | 4.3901 |
| **w/o Pointer Copy (`no_pointer`)** | 0.4000 | +0.1000 | 0.0688 | -0.0101 | 6.0177 | 5.0206 | 4.4827 |

---

## 3. コンポーネント別寄与度分析（自動サマリー）

- **ゼロ代名詞復元（`zero_pronoun_accuracy`）への最大寄与コンポーネント**: **w/o Asymmetric RoPE (`sym_rope`)**（Full比 `+0.1000`、`0.3000 → 0.4000`）
- **3空間の表現分離（`disentanglement_gap`）への最大寄与コンポーネント**: **w/o Pointer Copy (`no_pointer`)**（Full比 `-0.0101`、`0.0789 → 0.0688`）

### 各機構の定量的インパクト詳細

- **w/o Orthogonal Reg (`no_ortho`)**: `zero_pronoun_accuracy` は `+0.3000`（向上）、`disentanglement_gap` は `+0.0117`（拡大）、`Train Loss` は `6.0243`（Full: `6.0366`）となった。
- **w/o Asymmetric RoPE (`sym_rope`)**: `zero_pronoun_accuracy` は `+0.1000`（向上）、`disentanglement_gap` は `-0.0007`（低下）、`Train Loss` は `5.9458`（Full: `6.0366`）となった。
- **w/o Pointer Copy (`no_pointer`)**: `zero_pronoun_accuracy` は `+0.1000`（向上）、`disentanglement_gap` は `-0.0101`（低下）、`Train Loss` は `6.0177`（Full: `6.0366`）となった。
