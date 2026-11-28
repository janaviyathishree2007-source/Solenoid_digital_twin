from dataclasses import replace
from src.simulation import ValveParams

FAULT_LABELS = [
    "healthy",
    "sticking_mild", "sticking_moderate", "sticking_severe",
    "coil_mild", "coil_moderate", "coil_severe",
    "blockage_mild", "blockage_moderate", "blockage_severe",
]

def make_params(base: ValveParams, label: str) -> ValveParams:
    if label == "healthy":
        return replace(base)
    fam, sev = label.rsplit("_", 1)
    idx = {"mild": 0, "moderate": 1, "severe": 2}[sev]
    if fam == "sticking":
        mult = [2.0, 5.0, 10.0][idx]
        return replace(base, c_multiplier=mult)
    if fam == "coil":
        inc = [0.10, 0.25, 0.50][idx]
        return replace(base, R_fractional_increase=inc)
    if fam == "blockage":
        dec = [0.15, 0.35, 0.60][idx]
        return replace(base, Cd_fractional_decrease=dec)
    raise ValueError(label)