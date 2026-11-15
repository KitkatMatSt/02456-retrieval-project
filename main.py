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
    method = cfg.method if "method" in cfg else cfg.retriever.method
    method = method.lower()

    if "bm25" in method:
        return BM25(documents=documents)
    elif "dpr" in method:
        is_training = cfg.train if "train" in cfg else False
        ckpt_path = cfg.checkpoint_path if "checkpoint_path" in cfg else f"checkpoints/dpr_{cfg.dataset.name}.pt"

        dpr = DPR(cfg=cfg, documents=documents, build_index=False)
        if not is_training and os.path.exists(ckpt_path):
            dpr.dual_encoder.load_state_dict(torch.load(ckpt_path, map_location=dpr.device))
            dpr.build_dense_index()
        elif not is_training:
            dpr.build_dense_index()
        return dpr
    else:
        return TFIDF(documents=documents)


@hydra.main(config_path='config', config_name='fiqa_experiment.yaml', version_base=None)
def main(cfg):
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
    
    ### 3. Initialize retriever
    retriever = get_retriever(cfg, documents=corpus.all_documents)

    if "train" in cfg and cfg.train and isinstance(retriever, DPR):
        epochs = cfg.epochs if "epochs" in cfg else 5
        lr = cfg.lr if "lr" in cfg else 3e-4
        batch_size = cfg.batch_size if "batch_size" in cfg else 32
        trainer = Trainer(cfg=cfg, lr=lr, batch_size=batch_size, epochs=epochs)
        trainer.train(retriever, train_queries=train_queries, val_queries=val_queries)
    
    ### 4. Retrieve top-k relevant documents
    train_relevancies = retrieveQueryAndGetRelevancies(retriever, train_queries, k=cfg.top_k)
    val_relevancies = retrieveQueryAndGetRelevancies(retriever, val_queries, k=cfg.top_k)
    test_relevancies = retrieveQueryAndGetRelevancies(retriever, test_queries, k=cfg.top_k)

    ### 5. Evaluate
    train_scores = Evaluate(train_relevancies, train_queries, k=cfg.top_k)
    val_scores = Evaluate(val_relevancies, val_queries, k=cfg.top_k)
    test_scores = Evaluate(test_relevancies, test_queries, k=cfg.top_k)

    print(f"Train results: {train_scores}")
    print(f"Val results: {val_scores}")
    print(f"Test results: {test_scores}")


if __name__ == '__main__':
    main()