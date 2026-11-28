import torch, torch.nn as nn

class LSTMClassifier(nn.Module):
    def __init__(self, in_ch=2, hidden=64, layers=2, n_classes=10):
        super().__init__()
        self.lstm = nn.LSTM(in_ch, hidden, num_layers=layers,
                            batch_first=True, dropout=0.2)
        self.head = nn.Sequential(
            nn.Linear(hidden, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, n_classes),
        )
    def forward(self, x):              # x: (B, C, T)
        x = x.permute(0, 2, 1)         # (B, T, C)
        h, _ = self.lstm(x)
        return self.head(h[:, -1])     # last hidden

# PI-LSTM: same backbone, physics loss uses first channel (current).
class PILSTM(LSTMClassifier):
    def forward_with_hidden(self, x):
        x = x.permute(0, 2, 1)
        h, _ = self.lstm(x)
        logits = self.head(h[:, -1])
        return logits, h               # return sequence hidden too if needed