import os
import torch
import hydra
from src.data_utils.corpus import Corpus
from src.retrievers.tf_idf import TFIDF
from src.retrievers.bm25 import BM25
from src.retrievers.dpr import DPR
from src.training.trainer import Trainer
from src.data_utils.query import Query
from src.retrievers.utils import retrieveQueryAndGetRelevancies
from src.evaluation.metrics import Evaluate


def get_retriever(cfg, documents):
    """
    Dynamically instantiate the retriever based on configuration.
    """
    method_name = getattr(cfg, "method", None)
    if method_name is None and hasattr(cfg, "retriever"):
        method_name = getattr(cfg.retriever, "method", None)

    method_str = str(method_name).lower() if method_name else "tf-idf"

    if "bm25" in method_str:
        print("[INFO] Initializing BM25 Retriever...")
        k1 = getattr(cfg, "k1", 1.2)
        b = getattr(cfg, "b", 0.75)
        return BM25(documents=documents, k1=k1, b=b)
    elif "dpr" in method_str:
        print("[INFO] Initializing DPR Retriever...")
        # If not training from scratch, auto-load existing checkpoint if present
        is_training = getattr(cfg, "train", False)
        default_ckpt = f"checkpoints/dpr_{cfg.dataset.name}.pt"
        ckpt_path = getattr(cfg, "checkpoint_path", default_ckpt)

        dpr = DPR(cfg=cfg, documents=documents)
        if not is_training and os.path.exists(ckpt_path):
            dpr.dual_encoder.load_state_dict(torch.load(ckpt_path, map_location=dpr.device))
            print(f"[INFO] Loaded trained DPR weights from {ckpt_path}")
            dpr.build_dense_index()
        return dpr
    else:
        print("[INFO] Initializing TF-IDF Retriever...")
        return TFIDF(documents=documents)


@hydra.main(config_path='config', config_name='fiqa_experiment.yaml', version_base=None)
def main(cfg):
    print(f"=== Running Experiment: Dataset={cfg.dataset.name}, top_k={cfg.top_k} ===")

    ### 1. Load dataset
    corpus = Corpus(dataset_name=cfg.dataset.name, base_dir=f'{cfg.base_path}/retrieval_data')

    ### 2. Prepare queries
    train_queries = [
        Query(
            corpus.train['question'][idx], 
            id=corpus.train['query_id'][idx], 
            relevant_document_ids=corpus.relevant_ids[corpus.train['query_id'][idx]]
        ) 
        for idx in range(corpus.train.num_rows)
    ]

    val_queries = [
        Query(
            corpus.val['question'][idx], 
            id=corpus.val['query_id'][idx], 
            relevant_document_ids=corpus.relevant_ids[corpus.val['query_id'][idx]]
        ) 
        for idx in range(corpus.val.num_rows)
    ]
    
    test_queries = [
        Query(
            corpus.test['question'][idx], 
            id=corpus.test['query_id'][idx], 
            relevant_document_ids=corpus.relevant_ids[corpus.test['query_id'][idx]]
        ) 
        for idx in range(corpus.test.num_rows)
    ]
    
    ### 3. Initialize selected retriever
    retriever = get_retriever(cfg, documents=corpus.all_documents)

    ### 3.5 Optional hybrid training step (triggered via +train=true)
    if getattr(cfg, "train", False) and isinstance(retriever, DPR):
        trainer = Trainer(cfg=cfg)
        trainer.train(retriever, train_queries=train_queries, val_queries=val_queries)
    
    ### 4. Retrieve top-k relevant documents
    print(f"Retrieving top-{cfg.top_k} candidates...")
    train_relevancies = retrieveQueryAndGetRelevancies(retriever, train_queries, k=cfg.top_k)
    val_relevancies = retrieveQueryAndGetRelevancies(retriever, val_queries, k=cfg.top_k)
    test_relevancies = retrieveQueryAndGetRelevancies(retriever, test_queries, k=cfg.top_k)

    ### 5. Evaluate Precision, Recall, and MRR
    train_scores = Evaluate(train_relevancies, train_queries, k=cfg.top_k)
    val_scores = Evaluate(val_relevancies, val_queries, k=cfg.top_k)
    test_scores = Evaluate(test_relevancies, test_queries, k=cfg.top_k)

    print("\n" + "=" * 50)
    print(f"--- Final Evaluation Results (top_k={cfg.top_k}) ---")
    print(f"Train results: {train_scores}")
    print(f"Val results:   {val_scores}")
    print(f"Test results:  {test_scores}")
    print("=" * 50 + "\n")


if __name__ == '__main__':
    main()