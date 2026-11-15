import torch
import torch.nn as nn
from transformers import AutoTokenizer
from src.retrievers.base_retriever import Retriever
from src.retrievers.models.encoder import TransformerEncoder


class TextEmbedding(nn.Module):
    def __init__(self, vocab_size, emb_dim, max_seq_len=256, pad_token_id=0):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_token_id)
        self.position_embedding = nn.Embedding(max_seq_len, emb_dim)
        self.norm = nn.LayerNorm(emb_dim)

    def forward(self, input_ids):
        B, L = input_ids.shape
        positions = torch.arange(L, device=input_ids.device).unsqueeze(0).expand(B, L)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        return self.norm(x)


class DualEncoderModule(nn.Module):
    def __init__(self, cfg, vocab_size, pad_token_id=0, max_seq_len=256):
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

    def encode_queries(self, input_ids, attention_mask=None):
        x = self.query_embedding(input_ids)
        return self.query_encoder(x, mask=attention_mask)

    def encode_documents(self, input_ids, attention_mask=None):
        x = self.document_embedding(input_ids)
        return self.document_encoder(x, mask=attention_mask)


class DPR(Retriever):
    def __init__(self, cfg, documents: list[dict] = None, index_path: str = None, build_index: bool = True):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.max_seq_len = 128

        self.tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
        self.__load_models()

        super().__init__(documents=documents, index_path=index_path)

        self.doc_embeddings = None
        if documents is not None and build_index:
            self.build_dense_index()

    def __load_models(self):
        self.dual_encoder = DualEncoderModule(
            cfg=self.cfg,
            vocab_size=self.tokenizer.vocab_size,
            pad_token_id=self.tokenizer.pad_token_id or 0,
            max_seq_len=self.max_seq_len,
        ).to(self.device)

        self.query_encoder = self.dual_encoder.query_encoder
        self.document_encoder = self.dual_encoder.document_encoder

    def tokenize(self, texts):
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_seq_len,
            return_tensors="pt",
        )
        return encoded["input_ids"].to(self.device), encoded["attention_mask"].to(self.device)

    @torch.no_grad()
    def encode_texts(self, texts, is_query=True, batch_size=64):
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

    def build_dense_index(self, batch_size=64):
        all_docs = [doc.GetText() for doc in self.index.GetDocuments()]
        self.doc_embeddings = self.encode_texts(all_docs, is_query=False, batch_size=batch_size).to(self.device)

    @torch.no_grad()
    def CalculateScores(self, queries: list[str]):
        if self.doc_embeddings is None:
            self.build_dense_index()

        query_embeddings = self.encode_texts(queries, is_query=True).to(self.device)
        scores = torch.matmul(query_embeddings, self.doc_embeddings.transpose(0, 1))
        return scores.cpu().tolist()