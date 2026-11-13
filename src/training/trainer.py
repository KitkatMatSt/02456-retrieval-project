import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from src.training.loss import DPRLoss


class QueryPassagePairDataset(Dataset):
    """
    Constructs (query_text, positive_document_text) pairs from Query objects
    and the indexed Document objects.
    """
    def __init__(self, queries: list, id_to_text: dict[str, str]):
        self.pairs = []
        for q in queries:
            q_text = q.getQuery()
            for doc_id in q.relevant_document_ids:
                if doc_id in id_to_text:
                    self.pairs.append((q_text, id_to_text[doc_id]))

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[str, str]:
        return self.pairs[idx]


class Trainer:
    def __init__(
        self,
        cfg=None,
        lr: float = 3e-4,
        batch_size: int = 32,
        epochs: int = 5,
        temperature: float = 1.0,
        checkpoint_path: str = None,
    ):
        self.cfg = cfg
        self.lr = getattr(cfg, "lr", lr) if cfg is not None else lr
        self.batch_size = getattr(cfg, "batch_size", batch_size) if cfg is not None else batch_size
        self.epochs = getattr(cfg, "epochs", epochs) if cfg is not None else epochs
        self.temperature = getattr(cfg, "temperature", temperature) if cfg is not None else temperature

        dataset_name = cfg.dataset.name if (cfg is not None and hasattr(cfg, "dataset")) else "fiqa"
        default_ckpt = f"checkpoints/dpr_{dataset_name}.pt"
        self.checkpoint_path = (
            getattr(cfg, "checkpoint_path", default_ckpt) if cfg is not None else (checkpoint_path or default_ckpt)
        )

        self.criterion = DPRLoss(temperature=self.temperature)

    def _build_dataloader(self, queries: list, id_to_text: dict[str, str], shuffle: bool) -> DataLoader:
        dataset = QueryPassagePairDataset(queries, id_to_text)
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=shuffle, drop_last=shuffle)

    @torch.no_grad()
    def evaluate_loss(self, dpr_retriever, val_loader: DataLoader) -> float:
        dpr_retriever.dual_encoder.eval()
        total_loss = 0.0
        num_batches = 0

        for q_texts, d_texts in val_loader:
            q_ids, q_mask = dpr_retriever.tokenize(list(q_texts))
            d_ids, d_mask = dpr_retriever.tokenize(list(d_texts))

            q_emb = dpr_retriever.dual_encoder.encode_queries(q_ids, q_mask)
            d_emb = dpr_retriever.dual_encoder.encode_documents(d_ids, d_mask)

            loss = self.criterion(q_emb, d_emb)
            total_loss += loss.item()
            num_batches += 1

        return total_loss / max(num_batches, 1)

    def train(self, dpr_retriever, train_queries: list, val_queries: list = None):
        """
        Trains the DPR dual-encoder using in-batch negative contrastive loss.
        Saves the best checkpoint based on validation loss and refreshes the dense index.
        """
        id_to_text = {doc.GetId(): doc.GetText() for doc in dpr_retriever.index.GetDocuments()}
        train_loader = self._build_dataloader(train_queries, id_to_text, shuffle=True)
        val_loader = self._build_dataloader(val_queries, id_to_text, shuffle=False) if val_queries else None

        optimizer = torch.optim.AdamW(dpr_retriever.dual_encoder.parameters(), lr=self.lr, weight_decay=1e-4)

        best_val_loss = float("inf")
        os.makedirs(os.path.dirname(self.checkpoint_path), exist_ok=True)

        print(f"\n=== Starting DPR Training (epochs={self.epochs}, batch_size={self.batch_size}, lr={self.lr}) ===")
        print(f"Training pairs: {len(train_loader.dataset)} | Checkpoint path: {self.checkpoint_path}")

        for epoch in range(1, self.epochs + 1):
            dpr_retriever.dual_encoder.train()
            running_loss = 0.0

            for step, (q_texts, d_texts) in enumerate(train_loader, start=1):
                optimizer.zero_grad()

                q_ids, q_mask = dpr_retriever.tokenize(list(q_texts))
                d_ids, d_mask = dpr_retriever.tokenize(list(d_texts))

                q_emb = dpr_retriever.dual_encoder.encode_queries(q_ids, q_mask)
                d_emb = dpr_retriever.dual_encoder.encode_documents(d_ids, d_mask)

                loss = self.criterion(q_emb, d_emb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(dpr_retriever.dual_encoder.parameters(), max_norm=1.0)
                optimizer.step()

                running_loss += loss.item()

            avg_train_loss = running_loss / max(len(train_loader), 1)

            if val_loader is not None:
                val_loss = self.evaluate_loss(dpr_retriever, val_loader)
                print(f"Epoch [{epoch}/{self.epochs}] - Train Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f}")
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    torch.save(dpr_retriever.dual_encoder.state_dict(), self.checkpoint_path)
                    print(f"  -> Saved new best checkpoint to {self.checkpoint_path}")
            else:
                print(f"Epoch [{epoch}/{self.epochs}] - Train Loss: {avg_train_loss:.4f}")
                torch.save(dpr_retriever.dual_encoder.state_dict(), self.checkpoint_path)

        # Load best saved weights before rebuilding dense corpus index for evaluation
        if os.path.exists(self.checkpoint_path):
            dpr_retriever.dual_encoder.load_state_dict(
                torch.load(self.checkpoint_path, map_location=dpr_retriever.device)
            )
            print(f"[INFO] Loaded best DPR weights from {self.checkpoint_path}")

        dpr_retriever.build_dense_index()
        return dpr_retriever