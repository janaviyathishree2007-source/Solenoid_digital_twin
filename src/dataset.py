import numpy as np, torch
from torch.utils.data import Dataset, TensorDataset, random_split

class SolenoidDataset(Dataset):
    def __init__(self, X, y, window):
        self.X = torch.from_numpy(X)
        if isinstance(y,torch.Tensor):
            self.y= y.long()
        else:
            self.y= torch.from_numpy(y).long()
        self.window = window
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        x = self.X[i, :self.window, :]
        # Fixed scaling (no mean subtraction, so absolute fault signatures survive)
        # Current: 0 to 1 A -> divide by 1.0
        # Pressure: 1e5 to 6e5 Pa -> divide by 6e5
        scale = torch.tensor([1.0, 600000.0], dtype=torch.float32)
        x = x / scale
        return x.permute(1, 0), self.y[i]   # (C, T) 

def make_splits(X, y, window, seed=42, fractions=(0.7, 0.15, 0.15)):
    ds = SolenoidDataset(X, y, window)
    n = len(ds)
    n_tr = int(fractions[0] * n)
    n_va = int(fractions[1] * n)
    n_te = n - n_tr - n_va
    g = torch.Generator().manual_seed(seed)
    return random_split(ds, [n_tr, n_va, n_te], generator=g)