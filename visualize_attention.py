import numpy as np
import os
import torch
import hydra
import matplotlib.pyplot as plt
from src.data_utils.corpus import Corpus
from src.retrievers.dpr import DPR


def plot_attention_grid(attn_maps, tokens, title, save_path):
    seq_len = len(tokens)
    layer_indices = [0, len(attn_maps) - 1]
    n_heads = attn_maps[0].shape[1]

    fig, axes = plt.subplots(len(layer_indices), n_heads, figsize=(16, 8))

    for row_idx, layer_idx in enumerate(layer_indices):
        layer_attn = attn_maps[layer_idx][0, :, :seq_len, :seq_len].detach().cpu().numpy()

        for head_idx in range(n_heads):
            ax = axes[row_idx, head_idx]
            ax.imshow(layer_attn[head_idx], cmap="viridis", aspect="auto", vmin=0.0)

            ax.set_xticks(range(seq_len))
            ax.set_yticks(range(seq_len))
            ax.set_xticklabels(tokens, rotation=45, ha="right", fontsize=8)
            ax.set_yticklabels(tokens, fontsize=8)
            ax.set_title(f"Layer {layer_idx + 1} - Head {head_idx + 1}", fontsize=10)

            if head_idx == 0:
                ax.set_ylabel("Query Token")
            if row_idx == len(layer_indices) - 1:
                ax.set_xlabel("Key Token")

    fig.suptitle(title, fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_mean_received_attention(attn_maps, tokens, valid_len, title, save_path, figsize=(10, 7), x_fontsize=9, top_k_labels=None):
    seq_len = len(tokens)
    n_layers = len(attn_maps)
    n_heads = attn_maps[0].shape[1]

    rows = []
    row_labels = []
    for layer_idx in range(n_layers):
        for head_idx in range(n_heads):
            mean_weights = attn_maps[layer_idx][0, head_idx, :valid_len, :seq_len].mean(dim=0).detach().cpu().numpy()
            rows.append(mean_weights)
            row_labels.append(f"L{layer_idx + 1}-H{head_idx + 1}")

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(rows, cmap="magma", aspect="auto", vmin=0.0)

    if top_k_labels is not None:
        top_idx = set(np.mean(rows, axis=0).argsort()[-top_k_labels:])
        x_labels = [tok if i in top_idx else "" for i, tok in enumerate(tokens)]
    else:
        x_labels = tokens

    ax.set_xticks(range(seq_len))
    ax.set_xticklabels(x_labels, rotation=45, ha="right", fontsize=x_fontsize)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=8)
    ax.set_xlabel("Key Token")
    ax.set_ylabel("Layer - Head")
    ax.set_title(title, fontsize=12)

    plt.colorbar(im, ax=ax, label="Mean Attention Received")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


@hydra.main(config_path="config", config_name="fiqa_experiment.yaml", version_base=None)
def main(cfg):
    out_dir = "outputs/attention_maps"
    os.makedirs(out_dir, exist_ok=True)

    corpus = Corpus(dataset_name=cfg.dataset.name, base_dir=f"{cfg.base_path}/retrieval_data")
    dpr = DPR(cfg=cfg, documents=corpus.all_documents, build_index=False)

    sample_idx = 25
    query_id = corpus.test["query_id"][sample_idx]
    query_text = corpus.test["question"][sample_idx]

    rel_doc_ids = list(corpus.relevant_ids[query_id])
    all_docs = dpr.index.GetDocuments()
    doc_lookup = {doc.GetId(): doc.GetText() for doc in all_docs}
    doc_text = doc_lookup[rel_doc_ids[0]]

    print("Query:", query_text)
    print("Document:", doc_text[:250])

    ckpt_path = f"checkpoints/dpr_{cfg.dataset.name}_mean.pt"
    dpr.dual_encoder.load_state_dict(torch.load(ckpt_path, map_location=dpr.device))
    dpr.dual_encoder.eval()

    with torch.no_grad():
        q_ids, q_mask = dpr.tokenize([query_text])
        dpr.dual_encoder.encode_queries(q_ids, q_mask)
        q_attn_maps = dpr.dual_encoder.query_encoder.get_attention_maps()

        q_len = int(q_mask[0].sum().item())
        q_tokens = dpr.tokenizer.convert_ids_to_tokens(q_ids[0, :q_len].cpu().tolist())

        plot_attention_grid(
            q_attn_maps,
            q_tokens,
            f"Query Self-Attention (Layer 1 vs. Layer {len(q_attn_maps)})",
            os.path.join(out_dir, "query_heads_layer1_vs_last.png"),
        )
        plot_mean_received_attention(
            q_attn_maps,
            q_tokens,
            q_len,
            "Query Mean Received Attention",
            os.path.join(out_dir, "query_mean_attention.png"),
        )

        d_ids, d_mask = dpr.tokenize([doc_text])
        dpr.dual_encoder.encode_documents(d_ids, d_mask)
        d_attn_maps = dpr.dual_encoder.document_encoder.get_attention_maps()

        d_valid_len = int(d_mask[0].sum().item())
        d_len = min(d_valid_len, 56)
        d_tokens = dpr.tokenizer.convert_ids_to_tokens(d_ids[0, :d_len].cpu().tolist())

        plot_mean_received_attention(
            d_attn_maps,
            d_tokens,
            d_valid_len,
            f"Document Mean Received Attention (First {d_len} Tokens)",
            os.path.join(out_dir, "doc_mean_attention.png"),
            figsize=(14, 7),
            x_fontsize=10,
            top_k_labels=12,
        )


if __name__ == "__main__":
    main()