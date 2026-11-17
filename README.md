## 🗂️ Project Structure

```text
02456-retrieval-project/
├── .vscode/
├── checkpoints/                    # Trained weights (*.pt)
├── config/                         # Hydra configs
│   ├── dataset/                    
│   ├── model/                      
│   ├── retriever/                  
│   └── fiqa_experiment.yaml        # Main experiment config
├── src/
│   ├── data_utils/                 # Data loading & preprocessing
│   │   ├── __init__.py
│   │   ├── corpus.py
│   │   ├── dataset.py
│   │   ├── document.py
│   │   ├── download_retrieval... 
│   │   └── query.py
│   ├── evaluation/
│   │   └── metrics.py              # Precision@k, Recall@k, MRR
│   ├── retrievers/
│   │   ├── models/
│   │   │   ├── __init__.py
│   │   │   └── encoder.py          # Transformer encoder & pooling
│   │   ├── __init__.py
│   │   ├── base_retriever.py       
│   │   ├── bm25.py                 # BM25 scoring
│   │   ├── dpr.py                  # Dense retrieval
│   │   ├── tf_idf.py               # TF-IDF scoring
│   │   └── utils.py
│   ├── training/
│   │   ├── __init__.py
│   │   ├── loss.py                 # Contrastive NLL loss
│   │   └── trainer.py              # Training loop
│   └── __init__.py
├── .gitignore
├── LICENSE
├── README.md
├── main.py                         # Pipeline entry point
├── pyproject.toml
├── requirements.txt
└── visualize_attention.py          # Attention heatmap generator
```