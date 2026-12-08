# 日本語ネイティブLLMアーキテクチャ 第4回実験レポート：スケールアップ学習と収束逆転（Crossover）検証

- **実験環境**: Windows 10 / PyTorch 2.6.0+cu124 / NVIDIA GeForce RTX 3060 (`bfloat16`)
- **実行日時**: 2026-12-08 17:34:02
- **学習設定**: Steps = **20** / Eval Interval = **10** / Micro BS = **4** / Grad Accum = **8** / Warmup = **8%** (Cosine Annealing) / Seed = **42**
- **評価ベンチマーク**: `data\eval_benchmark_ja.json`

---

## 1. 最終ステップ比較サマリー

| 条件名 | Step | `val_ppl` | `val_bpc` | `zero_pronoun_accuracy` | `zero_pronoun_seq_accuracy` | `disentanglement_gap` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full Proposed (`full`)** | 20 | 1357.91 | 6.4408 | 0.1000 | 0.3000 | 0.0001 |
| **w/o Asymmetric RoPE (`sym_rope`)** | 20 | 1368.87 | 6.4480 | 0.1000 | 0.3000 | 0.0005 |

---

## 2. 収束逆転（Crossover）自動判定

- **`val_ppl` 逆転（Full < sym_rope）**: **Step 10** で `Full Proposed` が `sym_rope` を下回り逆転達成。
- **`zero_pronoun_accuracy` 優位（Full > sym_rope）**: **Step 10** 以降で `Full Proposed` が上回った。
- **`zero_pronoun_seq_accuracy` 優位（Full > sym_rope）**: 今回のステップ範囲内では `sym_rope` を上回るステップは未観測。

---

## 3. 学習曲線プロット

![Scale-up Learning Curves](./04_colab_scaleup_curves.png)

---

## 4. ステップ別推移ログ

| 条件名 | Step | LR | `train_loss` | `val_ppl` | `zero_pronoun_accuracy` | `zero_pronoun_seq_accuracy` | `disentanglement_gap` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `full` | 10 | 1.88e-04 | 9.4825 | 2028.71 | 0.2000 | 0.3000 | -0.0074 |
| `full` | 20 | 3.00e-05 | 8.9044 | 1357.91 | 0.1000 | 0.3000 | 0.0001 |
| `sym_rope` | 10 | 1.88e-04 | 9.4848 | 2033.10 | 0.1000 | 0.3000 | -0.0010 |
| `sym_rope` | 20 | 3.00e-05 | 8.9113 | 1368.87 | 0.1000 | 0.3000 | 0.0005 |
