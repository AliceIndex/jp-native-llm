# 日本語ネイティブLLMアーキテクチャ 第4回実験レポート：スケールアップ学習と収束逆転（Crossover）検証

- **実験環境**: Windows 10 / PyTorch 2.6.0+cu124 / NVIDIA GeForce RTX 3060 (`bfloat16`)
- **実行日時**: 2026-12-08 23:58:07
- **学習設定**: Steps = **20** / Eval Interval = **10** / Micro BS = **4** / Grad Accum = **8** / Warmup = **8%** (Cosine Annealing) / Seed = **42**
- **評価ベンチマーク**: `data\eval_benchmark_ja.json`

---

## 1. 最終ステップ & ベストステップ比較サマリー

### 1.1 最終ステップのスコア

| 条件名 | Final Step | `val_ppl` | `val_bpc` | `zero_pronoun_accuracy` | `zero_pronoun_seq_accuracy` | `disentanglement_gap` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full Proposed (`full`)** | 20 | 1126.86 | 6.7806 | 0.6000 | 0.5000 | 0.0235 |
| **Hybrid Asymmetric RoPE (`hybrid`)** | 20 | 1145.47 | 6.7964 | 0.6000 | 0.5000 | 0.0180 |
| **w/o Asymmetric RoPE (`sym_rope`)** | 20 | 1148.43 | 6.7989 | 0.6000 | 0.5000 | 0.0154 |

### 1.2 ベストステップのスコア（`checkpoint_best.pt`：`zp_acc` 優先＋`disentanglement_gap` タイブレーク）

| 条件名 | Best Step | `val_ppl` | `val_bpc` | `zero_pronoun_accuracy` | `zero_pronoun_seq_accuracy` | `disentanglement_gap` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full Proposed (`full`)** | 20 | 1126.86 | 6.7806 | 0.6000 | 0.5000 | 0.0235 |
| **Hybrid Asymmetric RoPE (`hybrid`)** | 20 | 1145.47 | 6.7964 | 0.6000 | 0.5000 | 0.0180 |
| **w/o Asymmetric RoPE (`sym_rope`)** | 20 | 1148.43 | 6.7989 | 0.6000 | 0.5000 | 0.0154 |

---

## 2. 収束逆転（Crossover）自動判定

- **`val_ppl` 逆転（Full < sym_rope）**: **Step 10** で `Full Proposed` が `sym_rope` を下回り逆転達成。
- **`zero_pronoun_accuracy` 優位（Full > sym_rope）**: 今回のステップ範囲内では `sym_rope` を上回るステップは未観測。
- **`zero_pronoun_seq_accuracy` 優位（Full > sym_rope）**: 今回のステップ範囲内では `sym_rope` を上回るステップは未観測。

---

## 3. 学習曲線プロット

![Scale-up Learning Curves](./05_colab_scaleup_curves.png)

---

## 4. ステップ別推移ログ

| 条件名 | Step | LR | `train_loss` | `val_ppl` | `zero_pronoun_accuracy` | `zero_pronoun_seq_accuracy` | `disentanglement_gap` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `full` | 10 | 1.88e-04 | 9.9410 | 1794.75 | 0.5000 | 0.6000 | 0.0386 |
| `full` | 20 | 3.00e-05 | 9.3490 | 1126.86 | 0.6000 | 0.5000 | 0.0235 |
| `hybrid` | 10 | 1.88e-04 | 9.9456 | 1804.42 | 0.5000 | 0.6000 | 0.0377 |
| `hybrid` | 20 | 3.00e-05 | 9.3640 | 1145.47 | 0.6000 | 0.5000 | 0.0180 |
| `sym_rope` | 10 | 1.88e-04 | 9.9457 | 1805.07 | 0.5000 | 0.6000 | 0.0337 |
| `sym_rope` | 20 | 3.00e-05 | 9.3663 | 1148.43 | 0.6000 | 0.5000 | 0.0154 |
