import os, copy, torch, numpy as np
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from src.models import LSTMClassifier, PILSTM
from src.physics_loss import physics_residual, physics_loss
from src.dataset import make_splits

PARAMS = dict(m=0.015, k=120.0, c=1.5, x0=2.0e-3, x_max=0.8e-3,
              F_mag_max=6.0, I_nom=0.5, A_seat=3.14e-6, P_supply=6.0e5)


def _phys_head(hidden_dim):
    # Predict (xdot, xddot) from final hidden state per timestep
    return nn.Linear(hidden_dim, 2)


def train_one(model, train_ds, val_ds, cfg, device="cpu", physics=False):
    tr = DataLoader(train_ds, batch_size=cfg["train"]["batch_size"], shuffle=True)
    va = DataLoader(val_ds,   batch_size=cfg["train"]["batch_size"], shuffle=False)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5)
    ce = nn.CrossEntropyLoss()
    best_val, best_state, patience_ctr = 1e9, None, 0
    phys_head = _phys_head(cfg["train"]["hidden"]).to(device) if physics else None
    if physics:
        opt = torch.optim.Adam(list(model.parameters()) + list(phys_head.parameters()),
                               lr=cfg["train"]["lr"])
    lam = cfg["train"]["lambda_phys"] if physics else 0.0

    for epoch in range(cfg["train"]["epochs"]):
        model.train()
        for xb, yb in tr:
            xb, yb = xb.to(device), yb.to(device)
            if physics:
                logits, h = model.forward_with_hidden(xb)
                pred = phys_head(h)                     # (B, T, 2)
                xd_hat, xdd_hat = pred[..., 0], pred[..., 1]
                i_meas = xb[:, 0, :]
                P_down = xb[:, 1, :]
                # De-normalize for physical units (rough inverse of z-score)
                i_meas = i_meas * 0.5 + 0.5
                P_down = P_down * 2e5 + 4e5
                r = physics_residual(xd_hat, xdd_hat, i_meas, P_down, PARAMS)
                loss = ce(logits, yb) + lam * physics_loss(r)
            else:
                logits = model(xb)
                loss = ce(logits, yb)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()

        model.eval(); vl = 0.0; n = 0
        with torch.no_grad():
            for xb, yb in va:
                xb, yb = xb.to(device), yb.to(device)
                vl += ce(model(xb), yb).item() * len(yb); n += len(yb)
        vl /= n
        sched.step(vl)
        if vl < best_val - 1e-4:
            best_val = vl; patience_ctr = 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            patience_ctr += 1
            if patience_ctr >= cfg["train"]["patience"]:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_val


def run_training(cfg, X, y, physics=False, train_frac=1.0, save_path=None):
    torch.manual_seed(cfg["train"]["seed"]); np.random.seed(cfg["train"]["seed"])
    splits = make_splits(X, y, cfg["train"]["window"], seed=cfg["train"]["seed"])
    tr, va, te = splits
    if train_frac < 1.0:
        n = int(len(tr) * train_frac)
        g = torch.Generator().manual_seed(cfg["train"]["seed"])
        idx = torch.randperm(len(tr), generator=g)[:n].tolist()
        tr = Subset(tr, idx)
    model = (PILSTM if physics else LSTMClassifier)(
        in_ch=2, hidden=cfg["train"]["hidden"],
        layers=cfg["train"]["layers"], n_classes=10)
    model, vl = train_one(model, tr, va, cfg, physics=physics)
    if save_path:
        torch.save(model.state_dict(), save_path)
    return model, tr, va, te