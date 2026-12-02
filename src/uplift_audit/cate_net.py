import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class DualHeadCATENet(nn.Module):
    def __init__(self, in_features: int, hidden_dim: int = 64):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
        )
        rep_dim = hidden_dim // 2
        self.head0 = nn.Sequential(
            nn.Linear(rep_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )
        self.head1 = nn.Sequential(
            nn.Linear(rep_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.shared(x)
        y0 = self.head0(z).squeeze(-1)
        y1 = self.head1(z).squeeze(-1)
        return y0, y1


def train_cate_network(
    X: np.ndarray,
    treated: np.ndarray,
    y: np.ndarray,
    epochs: int = 15,
    batch_size: int = 256,
    lr: float = 1e-3,
    seed: int = 42,
) -> tuple[DualHeadCATENet, list[float]]:
    torch.manual_seed(seed)
    x_t = torch.tensor(X, dtype=torch.float32)
    t_t = torch.tensor(treated, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.float32)

    loader = DataLoader(TensorDataset(x_t, t_t, y_t), batch_size=batch_size, shuffle=True)
    model = DualHeadCATENet(in_features=X.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss(reduction="none")

    history = []
    model.train()
    for _ in range(epochs):
        total_loss = 0.0
        total_n = 0
        for bx, bt, by in loader:
            optimizer.zero_grad()
            y0, y1 = model(bx)
            pred = bt * y1 + (1.0 - bt) * y0
            loss = loss_fn(pred, by).mean()
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(bx)
            total_n += len(bx)
        history.append(total_loss / max(total_n, 1))

    return model, history


def predict_cate(model: DualHeadCATENet, X: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        x_t = torch.tensor(X, dtype=torch.float32)
        y0, y1 = model(x_t)
        return (y1 - y0).cpu().numpy()
