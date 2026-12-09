"""Visualize 3-subspace attention heatmaps (V_fact, V_social, V_modality)."""

import argparse
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import torch

from src.constants import SUBSPACE_NAMES
from src.model.proposed_lm import ProposedJapaneseLM
from src.tokenizer.ime_tokenizer import ProposedIMETokenizer


def _configure_japanese_font() -> None:
    preferred = [
        "Noto Sans CJK JP",
        "Noto Sans JP",
        "Meiryo",
        "Yu Gothic",
        "IPAexGothic",
        "MS Gothic",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in preferred:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False


@torch.no_grad()
def visualize_attention(
    text: str,
    ckpt_path: Optional[str],
    vocab_path: Optional[str],
    output_path: str,
) -> None:
    _configure_japanese_font()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if vocab_path and Path(vocab_path).exists():
        tokenizer = ProposedIMETokenizer.load_vocab(vocab_path, freeze_vocab=True)
    else:
        tokenizer = ProposedIMETokenizer(max_vocab_size=32000, split_mode="A", freeze_vocab=False)

    if ckpt_path and Path(ckpt_path).exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        m_cfg = ckpt["config"]["model"]
        state_dict = ckpt["model_state_dict"]
        if "token_embed.weight" in state_dict:
            vocab_size = int(state_dict["token_embed.weight"].shape[0])
        else:
            vocab_size = int(ckpt["config"]["tokenizer"]["max_vocab_size"])
        model = ProposedJapaneseLM(
            vocab_size=vocab_size,
            hidden_size=int(m_cfg["hidden_size"]),
            num_layers=int(m_cfg["num_layers"]),
            num_heads=int(m_cfg["num_heads"]),
            ffn_size=int(m_cfg["ffn_size"]),
            fact_ratio=float(m_cfg["fact_ratio"]),
            social_ratio=float(m_cfg["social_ratio"]),
            modality_ratio=float(m_cfg["modality_ratio"]),
            theta_fact=float(m_cfg["theta_fact"]),
            theta_social=float(m_cfg["theta_social"]),
            use_ortho_reg=bool(m_cfg.get("use_ortho_reg", True)),
            use_asymmetric_rope=bool(m_cfg.get("use_asymmetric_rope", True)),
            use_pointer_copy=bool(m_cfg.get("use_pointer_copy", True)),
            rope_mode=m_cfg.get("rope_mode"),
        ).to(device)
        model.load_state_dict(state_dict, strict=False)
    else:
        model = ProposedJapaneseLM(vocab_size=32000, hidden_size=256, num_layers=2, num_heads=4, ffn_size=512).to(device)

    model.eval()
    batch = tokenizer.batch_encode([text], max_len=128, device=device)
    out = model(batch, return_attn_weights=True)
    assert out.attn_weights is not None
    assert batch.tokens_str is not None

    tokens = batch.tokens_str[0]
    labels = [f"{idx}:{tok}" for idx, tok in enumerate(tokens)]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, subspace in zip(axes, SUBSPACE_NAMES):
        mat = out.attn_weights[subspace][0].float().cpu().numpy()
        im = ax.imshow(mat, cmap="viridis", aspect="auto")
        ax.set_title(subspace)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels([str(i) for i in range(len(labels))], fontsize=7)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_file, dpi=150)
    plt.close(fig)
    print(f"Saved attention heatmap to {out_file}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize 3-subspace attention heatmaps.")
    parser.add_argument(
        "--text",
        type=str,
        default="私は昨日、先生にお会いした。したがって、お礼を申し上げました。",
    )
    parser.add_argument("--ckpt", type=str, default=None)
    parser.add_argument("--vocab", type=str, default=None)
    parser.add_argument("--output", type=str, default="outputs/attn_3spaces.png")
    args = parser.parse_args()

    visualize_attention(args.text, args.ckpt, args.vocab, args.output)


if __name__ == "__main__":
    main()
