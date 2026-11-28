import torch, numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
from src.dataset import make_splits

def evaluate(model, ds, bs=32):
    model.eval(); preds, true = [], []
    with torch.no_grad():
        for xb, yb in DataLoader(ds, batch_size=bs):
            preds.append(model(xb).argmax(1).numpy()); true.append(yb.numpy())
    return accuracy_score(np.concatenate(true), np.concatenate(preds)), \
           confusion_matrix(np.concatenate(true), np.concatenate(preds))

def noise_test(model, ds, snr_db_list=(20, 10, 5)):
    out = {}
    base_X = ds.dataset.X; base_y = ds.dataset.y
    for snr in snr_db_list:
        Xn = []
        for x in base_X:
            power = (x ** 2).mean()
            sigma = np.sqrt(power / (10 ** (snr / 10)))
            Xn.append(x + np.random.normal(0, sigma, x.shape))
        Xn = np.asarray(Xn, dtype=np.float32)
        from src.dataset import SolenoidDataset
        ds_n = SolenoidDataset(Xn, base_y, ds.dataset.window)
        from torch.utils.data import Subset
        sub = Subset(ds_n, ds.indices)
        acc, _ = evaluate(model, sub)
        out[snr] = acc
    return out

def plot_confusion(cm, labels, out_path):
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max()/2 else "black", fontsize=8)
    plt.colorbar(im); plt.tight_layout(); plt.savefig(out_path, dpi=120); plt.close()