import torch
import hydra
from src.data_utils.corpus import Corpus
from src.retrievers.dpr import DPR


@hydra.main(config_path="config", config_name="fiqa_experiment.yaml", version_base=None)
def main(cfg):
    corpus = Corpus(dataset_name=cfg.dataset.name, base_dir=f"{cfg.base_path}/retrieval_data")
    dpr = DPR(cfg=cfg, documents=corpus.all_documents, build_index=False)

    ckpt_path = f"checkpoints/dpr_{cfg.dataset.name}_mean.pt"
    dpr.dual_encoder.load_state_dict(torch.load(ckpt_path, map_location=dpr.device))
    dpr.dual_encoder.eval()

    sample_idx = 25
    query_id = corpus.test["query_id"][sample_idx]
    query_text = corpus.test["question"][sample_idx]
    rel_doc_ids = set(corpus.relevant_ids[query_id])

    all_docs = dpr.index.GetDocuments()
    doc_ids = [doc.GetId() for doc in all_docs]
    doc_texts = [doc.GetText() for doc in all_docs]

    with torch.no_grad():
        q_ids, q_mask = dpr.tokenize([query_text])
        q_emb = dpr.dual_encoder.encode_queries(q_ids, q_mask)  # (1, d)

        scores = []
        batch_size = 128
        for i in range(0, len(doc_texts), batch_size):
            d_ids, d_mask = dpr.tokenize(doc_texts[i : i + batch_size])
            d_emb = dpr.dual_encoder.encode_documents(d_ids, d_mask)  # (B, d)
            scores.append((d_emb @ q_emb.T).squeeze(-1).cpu())

        all_scores = torch.cat(scores, dim=0)
        sorted_indices = torch.argsort(all_scores, descending=True).tolist()

    for rank, idx in enumerate(sorted_indices, start=1):
        if doc_ids[idx] in rel_doc_ids:
            print(f"Relevant doc_id={doc_ids[idx]} | Rank: {rank} / {len(doc_ids)} | {doc_texts[idx][:60]}")


if __name__ == "__main__":
    main()