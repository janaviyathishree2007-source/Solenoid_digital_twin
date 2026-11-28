"""
One-shot pipeline:
  1. Generate dataset (or load if exists)
  2. Train Baseline LSTM (full data, 25% data)
  3. Train PI-LSTM (full data, 25% data, λ ∈ {0.01, 0.1, 1.0})
  4. Evaluate: accuracy, noise robustness, confusion matrix
  5. Save figures and metrics JSON to results/
"""
import os, json, yaml, numpy as np, torch
from src.data_gen import generate
from src.train import run_training
from src.evaluate import evaluate, noise_test, plot_confusion
from src.faults import FAULT_LABELS

def main():
    cfg = yaml.safe_load(open("config.yaml"))
    os.makedirs("results", exist_ok=True); os.makedirs("models", exist_ok=True)

    if not os.path.exists("data/dataset.npz"):
        print("[1/5] Generating dataset ...")
        generate(cfg)
    d = np.load("data/dataset.npz")
    X, y = d["X"], d["y"]
    print(f"Dataset: X={X.shape}, y={y.shape}")

    runs = {}
    for name, phys, frac in [
        ("baseline_full",  False, 1.00),
        ("pi_full",        True,  1.00),
        ("baseline_25pct", False, 0.25),
        ("pi_25pct",       True,  0.25),
    ]:
        print(f"[2/5] Training {name} ...")
        model, tr, va, te = run_training(
            cfg, X, y, physics=phys, train_frac=frac,
            save_path=f"models/{name}.pt")
        acc, cm = evaluate(model, te)
        noise = noise_test(model, te)
        plot_confusion(cm, FAULT_LABELS, f"results/{name}_cm.png")
        runs[name] = {"acc": acc, "noise": noise}
        print(f"  {name}: acc={acc:.4f}  noise={noise}")

    print("[3/5] λ ablation on PI-LSTM (full data) ...")
    abl = {}
    for lam in cfg["train"]["lambda_sweep"]:
        cfg["train"]["lambda_phys"] = lam
        model, tr, va, te = run_training(
            cfg, X, y, physics=True, train_frac=1.0,
            save_path=f"models/pi_lam{lam}.pt")
        acc, _ = evaluate(model, te)
        abl[str(lam)] = acc
        print(f"  λ={lam}: acc={acc:.4f}")
    runs["lambda_ablation"] = abl

    with open("results/metrics.json", "w") as f:
        json.dump(runs, f, indent=2)
    print("[5/5] Done. See results/ and models/")

if __name__ == "__main__":
    main()