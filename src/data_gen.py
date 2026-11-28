import numpy as np, os, json
from tqdm import tqdm
from src.simulation import ValveParams, simulate_run
from src.faults import FAULT_LABELS, make_params

def generate(cfg, out_dir="data"):
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(cfg["train"]["seed"])
    fs, dur = cfg["sim"]["fs"], cfg["sim"]["duration"]
    base = ValveParams()
    X, y, meta = [], [], []
    for li, label in enumerate(FAULT_LABELS):
        for run in tqdm(range(cfg["sim"]["n_runs_per_condition"]), desc=label):
            p = make_params(base, label)
            p.P_supply = cfg["sim"]["supply_pressure_nom"] * \
                         (1 + rng.uniform(-cfg["sim"]["supply_pressure_jitter"],
                                           cfg["sim"]["supply_pressure_jitter"]))
            p.T_supply = cfg["sim"]["ambient_temp_nom"] + \
                         rng.uniform(-cfg["sim"]["ambient_temp_jitter"],
                                     cfg["sim"]["ambient_temp_jitter"])
            sf = cfg["sim"]["switch_freq_nom"] * \
                 (1 + rng.uniform(-cfg["sim"]["switch_freq_jitter"],
                                  cfg["sim"]["switch_freq_jitter"]))
            sim = simulate_run(p, fs, dur, sf, rng)
            # Feature: 2-channel (current, pressure_down)
            feat = np.stack([sim["current"], sim["pressure_down"]], axis=-1)
            X.append(feat.astype(np.float32))
            y.append(li)
            meta.append({"label": label, "run": run})
    X = np.asarray(X); y = np.asarray(y)
    np.savez_compressed(os.path.join(out_dir, "dataset.npz"), X=X, y=y)
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f)
    return X, y