import os
import torch
from torch.utils.data import Dataset, DataLoader
from src.training.loss import DPRLoss


class QueryPassageDataset(Dataset):
    def __init__(self, queries, id_to_text):
        self.pairs = []
        for q in queries:
            q_text = q.getQuery()
            for doc_id in q.relevant_document_ids:
                if doc_id in id_to_text:
                    self.pairs.append((q_text, id_to_text[doc_id]))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        return self.pairs[idx]


class Trainer:
    def __init__(self, cfg=None, lr=3e-4, batch_size=32, epochs=5, temperature=1.0, checkpoint_path=None):
        self.cfg = cfg
        self.lr = lr
        self.batch_size = batch_size
        self.epochs = epochs
        self.temperature = temperature

        if checkpoint_path is not None:
            self.checkpoint_path = checkpoint_path
        elif cfg is not None and "checkpoint_path" in cfg:
            self.checkpoint_path = cfg.checkpoint_path
        else:
            self.checkpoint_path = f"checkpoints/dpr_{cfg.dataset.name}.pt"

        self.criterion = DPRLoss(temperature=self.temperature)

    @torch.no_grad()
    def evaluate_loss(self, dpr_retriever, val_loader):
        dpr_retriever.dual_encoder.eval()
        total_loss = 0.0

        for q_texts, d_texts in val_loader:
            q_ids, q_mask = dpr_retriever.tokenize(list(q_texts))
            d_ids, d_mask = dpr_retriever.tokenize(list(d_texts))

            q_emb = dpr_retriever.dual_encoder.encode_queries(q_ids, q_mask)
            d_emb = dpr_retriever.dual_encoder.encode_documents(d_ids, d_mask)

            loss = self.criterion(q_emb, d_emb)
            total_loss += loss.item()

        return total_loss / len(val_loader)

    def train(self, dpr_retriever, train_queries, val_queries=None):
        id_to_text = {doc.GetId(): doc.GetText() for doc in dpr_retriever.index.GetDocuments()}

        train_dataset = QueryPassageDataset(train_queries, id_to_text)
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True, drop_last=True)

        val_loader = None
        if val_queries:
            val_dataset = QueryPassageDataset(val_queries, id_to_text)
            val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False)

        optimizer = torch.optim.AdamW(dpr_retriever.dual_encoder.parameters(), lr=self.lr, weight_decay=1e-4)

        best_val_loss = float("inf")
        os.makedirs(os.path.dirname(self.checkpoint_path), exist_ok=True)

        for epoch in range(self.epochs):
            dpr_retriever.dual_encoder.train()
            running_loss = 0.0

            for q_texts, d_texts in train_loader:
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

            train_loss = running_loss / len(train_loader)

            if val_loader is not None:
                val_loss = self.evaluate_loss(dpr_retriever, val_loader)
                print(f"Epoch {epoch + 1}/{self.epochs} - train loss: {train_loss:.4f}, val loss: {val_loss:.4f}")
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    torch.save(dpr_retriever.dual_encoder.state_dict(), self.checkpoint_path)
            else:
                print(f"Epoch {epoch + 1}/{self.epochs} - train loss: {train_loss:.4f}")
                torch.save(dpr_retriever.dual_encoder.state_dict(), self.checkpoint_path)

        if os.path.exists(self.checkpoint_path):
            dpr_retriever.dual_encoder.load_state_dict(
                torch.load(self.checkpoint_path, map_location=dpr_retriever.device)
            )

        dpr_retriever.build_dense_index()
        return dpr_retriever