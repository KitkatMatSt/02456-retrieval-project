import torch
import torch.nn as nn
import torch.nn.functional as F


class DPRLoss(nn.Module):
    def __init__(self, temperature: float = 1.0):
        super().__init__()
        self.temperature = temperature

    def forward(self, queries: torch.Tensor, documents: torch.Tensor) -> torch.Tensor:
        """
        @param queries: batch_size x embedding_dim
        @param documents: batch_size x embedding_dim

        Computes in-batch negative cross-entropy loss between queries and positive documents.

        Returns: A scalar (0d/1d) torch tensor representing the mean batch loss.
        """
        # Pairwise similarity matrix: (B, D) @ (D, B) -> (B, B)
        scores = torch.matmul(queries, documents.transpose(0, 1)) / self.temperature

        # Diagonal elements (0, 1, ..., B-1) are the ground-truth positive pairs
        batch_size = queries.size(0)
        labels = torch.arange(batch_size, device=queries.device)

        loss = F.cross_entropy(scores, labels)
        return loss


if __name__ == "__main__":
    # Standalone sanity check
    B, D = 4, 128
    q = torch.randn(B, D, requires_grad=True)
    d = torch.randn(B, D, requires_grad=True)

    criterion = DPRLoss(temperature=1.0)
    loss = criterion(q, d)
    loss.backward()

    print(f"Loss value: {loss.item():.4f} (Expected ~ ln({B}) = {torch.log(torch.tensor(float(B))).item():.4f})")
    assert q.grad is not None and d.grad is not None
    print("Gradient flow check passed!")