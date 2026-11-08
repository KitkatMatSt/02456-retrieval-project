# 02456-retrieval-project
This codebase is a starting points for student's project work in the 02456 Deep Learning course (Fall 2026).


02456-retrieval-project-main/
├── config/                  # Experiment configurations (Hydra)
│   ├── dataset/             # fiqa.yaml, squad.yaml
│   └── retriever/           # bm25.yaml, tf_idf.yaml, dpr.yaml
├── src/
│   ├── data_utils/          # [Task 1] Dataset loading & preprocessing
│   ├── retrievers/
│   │   ├── tf_idf.py        # [Task 2] Formula-exact TF-IDF
│   │   ├── bm25.py          # [Task 3] BM25 with length normalization & saturation
│   │   ├── dpr.py           # [Task 5] Dense index & nearest neighbor search
│   │   └── models/
│   │       └── encoder.py   # [Task 4] Custom Multi-Head Attention & Pooling
│   ├── training/
│   │   ├── loss.py          # [Task 6] In-batch negatives contrastive NLL loss
│   │   └── trainer.py       # [Task 7] Training loop & validation checkpoints
│   └── evaluation/
│       └── metrics.py       # [Task 8] Precision@k, Recall@k, MRR
└── main.py                  # Entry point connecting pipeline components
