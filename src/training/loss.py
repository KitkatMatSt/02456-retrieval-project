import torch
import torch.nn as nn
import torch.nn.functional as F


class DPRLoss(nn.Module):
    def __init__(self, temperature=1.0):
        super().__init__()
        self.temperature = temperature

    def forward(self, queries: torch.Tensor, documents: torch.Tensor) -> torch.Tensor:
        """
        @param queries: batch_size x embedding_dim
        @param documents: batch_size x embedding_dim

        Returns: A scalar (0d/1d) torch tensor
        """
        scores = torch.matmul(queries, documents.transpose(0, 1)) / self.temperature
        labels = torch.arange(queries.size(0), device=queries.device)
        return F.cross_entropy(scores, labels)