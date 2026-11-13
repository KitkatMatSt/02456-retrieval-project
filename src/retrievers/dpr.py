import os
import torch
import torch.nn as nn
from transformers import AutoTokenizer
from src.retrievers.base_retriever import Retriever
from src.retrievers.models.encoder import TransformerEncoder


class TextEmbedding(nn.Module):
    """
    Maps token IDs (B, L) to contextual input embeddings (B, L, emb_dim)
    using learned token embeddings and positional embeddings.
    """
    def __init__(self, vocab_size: int, emb_dim: int, max_seq_len: int = 256, pad_token_id: int = 0):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_token_id)
        self.position_embedding = nn.Embedding(max_seq_len, emb_dim)
        self.norm = nn.LayerNorm(emb_dim)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, L = input_ids.shape
        positions = torch.arange(L, device=input_ids.device).unsqueeze(0).expand(B, L)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        return self.norm(x)


class DualEncoderModule(nn.Module):
    """
    Holds the shared or separate embedding layers and the two TransformerEncoders
    for queries and documents.
    """
    def __init__(self, cfg, vocab_size: int, pad_token_id: int = 0, max_seq_len: int = 256):
        super().__init__()
        emb_dim = cfg.model.emb_dim
        hidden_dim = cfg.model.hidden_dim
        n_heads = cfg.model.n_heads
        n_layers = cfg.model.n_layers
        feed_forward_dim = cfg.model.feed_forward_dim

        self.query_embedding = TextEmbedding(vocab_size, emb_dim, max_seq_len, pad_token_id)
        self.document_embedding = TextEmbedding(vocab_size, emb_dim, max_seq_len, pad_token_id)

        self.query_encoder = TransformerEncoder(
            n_layers=n_layers,
            n_heads=n_heads,
            emb_dim=emb_dim,
            hidden_dim=hidden_dim,
            feed_forward_dim=feed_forward_dim,
            cfg=cfg,
        )
        self.document_encoder = TransformerEncoder(
            n_layers=n_layers,
            n_heads=n_heads,
            emb_dim=emb_dim,
            hidden_dim=hidden_dim,
            feed_forward_dim=feed_forward_dim,
            cfg=cfg,
        )

    def encode_queries(self, input_ids: torch.Tensor, attention_mask: torch.Tensor = None) -> torch.Tensor:
        x = self.query_embedding(input_ids)
        return self.query_encoder(x, mask=attention_mask)

    def encode_documents(self, input_ids: torch.Tensor, attention_mask: torch.Tensor = None) -> torch.Tensor:
        x = self.document_embedding(input_ids)
        return self.document_encoder(x, mask=attention_mask)


class DPR(Retriever):
    def __init__(self, cfg, documents: list[dict] = None, index_path: str = None, build_index: bool = True):
        self.cfg = cfg
        self.device = torch.device(getattr(cfg, "device", "cpu"))
        self.max_seq_len = cfg.model.get("max_seq_len", 128) if hasattr(cfg, "model") else 128
        tokenizer_name = cfg.model.get("tokenizer_name", "bert-base-uncased") if hasattr(cfg, "model") else "bert-base-uncased"

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.__load_models()

        super().__init__(documents=documents, index_path=index_path)

        self.doc_embeddings = None
        if documents is not None:
            self.build_dense_index()

    def __load_models(self):
        self.dual_encoder = DualEncoderModule(
            cfg=self.cfg,
            vocab_size=self.tokenizer.vocab_size,
            pad_token_id=self.tokenizer.pad_token_id or 0,
            max_seq_len=self.max_seq_len,
        ).to(self.device)

        # Expose direct references matching the original template attributes
        self.query_encoder = self.dual_encoder.query_encoder
        self.document_encoder = self.dual_encoder.document_encoder

        # Optional checkpoint loading (supports full dual_encoder or individual encoder weights)
        checkpoint_path = self.cfg.model.get("checkpoint_path", None) if hasattr(self.cfg, "model") else None
        if checkpoint_path and os.path.exists(checkpoint_path):
            state = torch.load(checkpoint_path, map_location=self.device)
            self.dual_encoder.load_state_dict(state)
            print(f"[INFO] Loaded DPR checkpoint from {checkpoint_path}")

        query_weights_path = self.cfg.model.get("query_encoder_weights_path", None) if hasattr(self.cfg, "model") else None
        if query_weights_path and os.path.exists(query_weights_path):
            self.query_encoder.load_state_dict(torch.load(query_weights_path, map_location=self.device))

        document_weights_path = self.cfg.model.get("document_encoder_weights_path", None) if hasattr(self.cfg, "model") else None
        if document_weights_path and os.path.exists(document_weights_path):
            self.document_encoder.load_state_dict(torch.load(document_weights_path, map_location=self.device))

    def tokenize(self, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_seq_len,
            return_tensors="pt",
        )
        return encoded["input_ids"].to(self.device), encoded["attention_mask"].to(self.device)

    @torch.no_grad()
    def encode_texts(self, texts: list[str], is_query: bool = True, batch_size: int = 64) -> torch.Tensor:
        self.dual_encoder.eval()
        all_embeddings = []
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start : start + batch_size]
            input_ids, attention_mask = self.tokenize(batch_texts)
            if is_query:
                emb = self.dual_encoder.encode_queries(input_ids, attention_mask)
            else:
                emb = self.dual_encoder.encode_documents(input_ids, attention_mask)
            all_embeddings.append(emb.cpu())
        return torch.cat(all_embeddings, dim=0)

    def build_dense_index(self, batch_size: int = 64):
        """
        Pre-computes dense vectors for every document in self.index.
        """
        all_docs = [doc.GetText() for doc in self.index.GetDocuments()]
        print(f"[INFO] Encoding {len(all_docs)} documents into dense index...")
        self.doc_embeddings = self.encode_texts(all_docs, is_query=False, batch_size=batch_size).to(self.device)

    @torch.no_grad()
    def CalculateScores(self, queries: list[str]) -> list[list[float]]:
        """
        Computes dot-product similarity between each query and all indexed documents.
        Returns a 2D list of shape (num_queries, num_documents) expected by Retriever.Lookup().
        """
        if self.doc_embeddings is None:
            self.build_dense_index()

        query_embeddings = self.encode_texts(queries, is_query=True).to(self.device)
        # (num_queries, emb_dim) @ (emb_dim, num_documents) -> (num_queries, num_documents)
        scores = torch.matmul(query_embeddings, self.doc_embeddings.transpose(0, 1))
        return scores.cpu().tolist()