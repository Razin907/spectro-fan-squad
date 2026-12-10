"""Ekspor model Isolation Forest (MFCC+Delta) ke joblib untuk purwarupa.

Dilatih hanya dari data normal (ulangan-1 & ulangan-3).

    python purwarupa/ekspor.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))

from src.common import manifest, split  # noqa: E402
from src.protokol import data  # noqa: E402
from tools.pembanding_iforest import _ekstrak_fitur  # noqa: E402

KELUARAN = Path(__file__).resolve().parent / "model.joblib"


def main() -> None:
    Wtr, ytr, _, _, _, _ = data.muat_segmen()
    normal = np.asarray(ytr) == 0
    Ftr = _ekstrak_fitur(Wtr[normal], n_mfcc=13, mode_fitur="mfcc_delta")

    scaler = StandardScaler()
    Ftr_s = scaler.fit_transform(Ftr)

    detektor = IsolationForest(
        n_estimators=200,
        contamination=0.05,
        random_state=3,
    )
    detektor.fit(Ftr_s)

    # Skor negatif dari decision_function menandakan anomali (persentil ke-95 data latih).
    skor_latih = -detektor.decision_function(Ftr_s)
    bundel = {
        "model": "IsolationForest(MFCC+Delta)",
        "jalur": "baseline (non-dl)",
        "seed": 3,
        "n_mfcc": 13,
        "mode_fitur": "mfcc_delta",
        "sr": data.SR,
        "n_frame": data.N_FRAME,
        "scaler": scaler,
        "detektor": detektor,
        "ambang": 0.0,
        "ambang_p95_latih": float(np.percentile(skor_latih, 95.0)),
        "data_hash": manifest.data_hash(f"split:{split.SEED_SPLIT}".encode()),
    }
    KELUARAN.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundel, KELUARAN, compress=3)
    ukuran_kb = KELUARAN.stat().st_size / 1024.0
    print(f"Artefak diekspor -> {KELUARAN.relative_to(AKAR)} ({ukuran_kb:.1f} KB)")


if __name__ == "__main__":
    main()
