# 日本語ネイティブLLMアーキテクチャ 第4回実験レポート：スケールアップ学習と収束逆転（Crossover）検証

- **実験環境**: Linux 6.6.159+ / PyTorch 2.14.1+cu130 / NVIDIA A100-SXM4-80GB (`bfloat16`)
- **実行日時**: 2026-12-09 19:56:37
- **学習設定**: Steps = **20** / Eval Interval = **10** / Micro BS = **16** / Grad Accum = **2** / Warmup = **8%** (Cosine Annealing) / Seed = **42**
- **評価ベンチマーク**: `data/eval_benchmark_ja.json`

---

## 1. 最終ステップ & ベストステップ比較サマリー

### 1.1 最終ステップのスコア

| 条件名 | Final Step | `val_ppl` | `val_bpc` | `zero_pronoun_accuracy` | `zero_pronoun_seq_accuracy` | `disentanglement_gap` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full Proposed (`full`)** | 20 | 1126.51 | 6.7803 | 0.5000 | 0.5000 | 0.0218 |
| **w/o Asymmetric RoPE (`sym_rope`)** | 20 | 1149.03 | 6.7994 | 0.5000 | 0.5000 | 0.0144 |

### 1.2 ベストステップのスコア（`checkpoint_best.pt`：`zp_acc` 優先＋`disentanglement_gap` タイブレーク）

| 条件名 | Best Step | `val_ppl` | `val_bpc` | `zero_pronoun_accuracy` | `zero_pronoun_seq_accuracy` | `disentanglement_gap` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full Proposed (`full`)** | 10 | 1797.21 | 7.2310 | 0.5000 | 0.6000 | 0.0384 |
| **w/o Asymmetric RoPE (`sym_rope`)** | 10 | 1808.18 | 7.2369 | 0.5000 | 0.6000 | 0.0328 |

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
| `full` | 10 | 1.88e-04 | 9.9419 | 1797.21 | 0.5000 | 0.6000 | 0.0384 |
| `full` | 20 | 3.00e-05 | 9.3556 | 1126.51 | 0.5000 | 0.5000 | 0.0218 |
| `sym_rope` | 10 | 1.88e-04 | 9.9466 | 1808.18 | 0.5000 | 0.6000 | 0.0328 |
| `sym_rope` | 20 | 3.00e-05 | 9.3734 | 1149.03 | 0.5000 | 0.5000 | 0.0144 |
