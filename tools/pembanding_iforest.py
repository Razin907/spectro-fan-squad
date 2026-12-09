"""Pembanding non-DL tim 14: Isolation Forest pada fitur MFCC.

Contoh:

    python tools/pembanding_iforest.py --seed 1
    python tools/pembanding_iforest.py --seed 1 --ablation-semua
    python tools/pembanding_iforest.py --seed 1 --final

Menggunakan jendela audio 1 detik 16 kHz dan pemisahan ulangan yang persis sama
dengan protokol DL tim (``src.protokol.data.muat_segmen``), lalu mengekstrak
MFCC (DCT-II atas log-mel 64 pita) beserta delta orde pertama dan ringkasan
rata-rata/simpangan baku per jendela. Evaluasi dilakukan lewat ``src.common.evaluate``
dan ``tools/nilai_auroc.py`` ke ``results/baseline/``.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))
from src.protokol import data  # noqa: E402
from tools.nilai_auroc import auroc  # noqa: E402

JENIS_KERTAS = "kertas menyentuh baling kipas"
JENIS_SENDOK = "benda logam jatuh di meja"
JENIS_SELANG = "ujung selang pompa terangkat dari air"
RINGKAS_JENIS = {
    JENIS_KERTAS: "kertas",
    JENIS_SENDOK: "sendok",
    JENIS_SELANG: "selang",
}


def _matriks_dct(n_mels: int, n_mfcc: int) -> np.ndarray:
    """Matriks DCT-II ortonormal untuk mengubah log-mel menjadi MFCC."""
    n = np.arange(n_mels, dtype=np.float32)
    k = np.arange(n_mfcc, dtype=np.float32)[:, None]
    basis = np.cos(np.pi / n_mels * (n[None, :] + 0.5) * k)
    basis[0] *= np.sqrt(1.0 / n_mels)
    basis[1:] *= np.sqrt(2.0 / n_mels)
    return basis.astype(np.float32)


def _ekstrak_fitur(
    segmen: np.ndarray,
    n_mfcc: int = 13,
    mode_fitur: str = "mfcc_delta",
) -> np.ndarray:
    """Ekstrak fitur akustik ringkasan per jendela (mfcc_delta, mfcc_saja, atau logmel_stat)."""
    dct = _matriks_dct(data.N_MELS, n_mfcc)
    fitur: list[np.ndarray] = []
    for w in segmen:
        lm = data._logmel(w)  # [100, 64]
        if mode_fitur == "logmel_stat":
            vektor = np.concatenate([lm.mean(axis=0), lm.std(axis=0)], axis=0)
        elif mode_fitur == "mfcc_saja":
            mfcc = lm @ dct.T
            vektor = np.concatenate([mfcc.mean(axis=0), mfcc.std(axis=0)], axis=0)
        elif mode_fitur == "mfcc_delta":
            mfcc = lm @ dct.T
            delta = np.diff(mfcc, axis=0, prepend=mfcc[:1])
            vektor = np.concatenate(
                [
                    mfcc.mean(axis=0),
                    mfcc.std(axis=0),
                    delta.mean(axis=0),
                    delta.std(axis=0),
                ],
                axis=0,
            )
        else:
            raise ValueError(f"Mode fitur tidak dikenal: {mode_fitur}")
        fitur.append(vektor)
    return np.stack(fitur).astype(np.float32)


def _agregasi_kondisi(
    skor_win: np.ndarray,
    y_win: np.ndarray,
    meta: list[dict],
    mode: str = "mean",
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    kelompok: dict[int, list[float]] = {}
    label_kond: dict[int, int] = {}
    jenis_kond: dict[int, str] = {}
    for s, y, m in zip(skor_win, y_win, meta):
        no = int(m["no"])
        kelompok.setdefault(no, []).append(float(s))
        label_kond[no] = int(y)
        jenis_kond[no] = str(m["gangguan"])
    nos = sorted(kelompok.keys())
    if mode == "mean":
        skor_c = np.array([np.mean(kelompok[n]) for n in nos], dtype=np.float64)
    elif mode == "max":
        skor_c = np.array([np.max(kelompok[n]) for n in nos], dtype=np.float64)
    else:
        raise ValueError(f"Mode agregasi tidak dikenal: {mode}")
    y_c = np.array([label_kond[n] for n in nos], dtype=np.int64)
    jenis_c = [jenis_kond[n] for n in nos]
    return skor_c, y_c, jenis_c


def _auroc_per_jenis(skor_c: np.ndarray, y_c: np.ndarray, jenis_c: list[str]) -> dict[str, float]:
    hasil: dict[str, float] = {}
    norm_mask = y_c == 0
    for jenis_lengkap, nama in RINGKAS_JENIS.items():
        mask = norm_mask | np.array([j == jenis_lengkap for j in jenis_c])
        if np.any(y_c[mask] == 1) and np.any(y_c[mask] == 0):
            hasil[nama] = float(auroc(y_c[mask], skor_c[mask]))
        else:
            hasil[nama] = float("nan")
    return hasil


def _muat_segmen_detail(koreksi: bool | None = None):
    aktif = data.mode_koreksi_aktif(koreksi)
    labels, potongan = data._baca_sesi_mentah(koreksi=aktif)
    u_latih, u_val, u_uji = data._bagi_ulangan(labels)
    Wtr, ytr, meta_tr = data._kumpulkan_segmen(labels, potongan, u_latih, hanya_normal=True)
    Wva, yva, meta_va = data._kumpulkan_segmen(labels, potongan, u_val, hanya_normal=False)
    Wte, yte, meta_te = data._kumpulkan_segmen(labels, potongan, u_uji, hanya_normal=False)
    return Wtr, ytr, Wva, yva, Wte, yte, meta_tr, meta_va, meta_te


def jalankan_satu_run(
    seed: int,
    n_mfcc: int = 13,
    n_estimators: int = 200,
    contamination: float = 0.05,
    mode_fitur: str = "mfcc_delta",
    koreksi: bool | None = None,
    final: bool = False,
) -> dict[str, object]:
    Wtr, ytr, Wva, yva, Wte, _, _, meta_va, _ = _muat_segmen_detail(koreksi=koreksi)
    normal = np.asarray(ytr) == 0
    Ftr = _ekstrak_fitur(Wtr[normal], n_mfcc=n_mfcc, mode_fitur=mode_fitur)
    Fva = _ekstrak_fitur(Wva, n_mfcc=n_mfcc, mode_fitur=mode_fitur)

    scaler = StandardScaler()
    Ftr_s = scaler.fit_transform(Ftr)
    Fva_s = scaler.transform(Fva)

    detektor = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=seed,
    )
    detektor.fit(Ftr_s)

    pred_val = np.where(detektor.predict(Fva_s) == 1, 0, 1).astype(np.int64)
    skor_val = (-detektor.decision_function(Fva_s)).astype(np.float32)

    pred_test = None
    skor_test = None
    if final and Wte is not None:
        Fte_s = scaler.transform(_ekstrak_fitur(Wte, n_mfcc=n_mfcc, mode_fitur=mode_fitur))
        pred_test = np.where(detektor.predict(Fte_s) == 1, 0, 1).astype(np.int64)
        skor_test = (-detektor.decision_function(Fte_s)).astype(np.float32)

    win_auroc = float(auroc(yva, skor_val))
    val_acc = float(accuracy_score(yva, pred_val))
    val_f1 = float(f1_score(yva, pred_val, average="macro", zero_division=0))

    skor_mean, y_c, jenis_c = _agregasi_kondisi(skor_val, yva, meta_va, mode="mean")
    skor_max, _, _ = _agregasi_kondisi(skor_val, yva, meta_va, mode="max")

    return {
        "n_fitur": Ftr.shape[1],
        "n_val": len(yva),
        "win_auroc": win_auroc,
        "val_acc": val_acc,
        "val_macro_f1": val_f1,
        "cond_mean": float(auroc(y_c, skor_mean)),
        "cond_max": float(auroc(y_c, skor_max)),
        "jenis_mean": _auroc_per_jenis(skor_mean, y_c, jenis_c),
        "jenis_max": _auroc_per_jenis(skor_max, y_c, jenis_c),
        "pred_val": pred_val,
        "skor_val": skor_val,
        "pred_test": pred_test,
        "skor_test": skor_test,
    }


def jalankan_ablation_semua(seed: int, n_mfcc: int, n_estimators: int, contamination: float) -> None:
    print("=== ABLATION NON-DL 1: Sebelum (A0) vs Sesudah Koreksi Label +2 (A1) ===")
    for nama, kor in [("A0 (sebelum koreksi)", False), ("A1 (sesudah koreksi)", True)]:
        r = jalankan_satu_run(
            seed=seed, n_mfcc=n_mfcc, n_estimators=n_estimators,
            contamination=contamination, koreksi=kor,
        )
        jm = r["jenis_mean"]
        print(
            f"  {nama:24s} | n_val={r['n_val']:3d} | win_auroc={r['win_auroc']:.4f} | "
            f"cond_mean={r['cond_mean']:.4f} (k:{jm['kertas']:.4f}/s:{jm['sendok']:.4f}/l:{jm['selang']:.4f}) | "
            f"cond_max={r['cond_max']:.4f} | acc={r['val_acc']:.4f} | f1={r['val_macro_f1']:.4f}"
        )

    print("\n=== ABLATION NON-DL 2: Fitur Akustik (MFCC+Delta vs MFCC tanpa Delta vs Log-Mel Stat) ===")
    for nama_f, mode_f in [
        ("MFCC + Delta (52 fitur, akhir)", "mfcc_delta"),
        ("MFCC tanpa Delta (26 fitur)", "mfcc_saja"),
        ("Log-Mel mean+std (128 fitur)", "logmel_stat"),
    ]:
        r = jalankan_satu_run(
            seed=seed, n_mfcc=n_mfcc, n_estimators=n_estimators,
            contamination=contamination, mode_fitur=mode_f, koreksi=True,
        )
        jm = r["jenis_mean"]
        jx = r["jenis_max"]
        print(
            f"  {nama_f:32s} | win={r['win_auroc']:.4f} | "
            f"S1(mean)={r['cond_mean']:.4f} (k:{jm['kertas']:.4f}/s:{jm['sendok']:.4f}/l:{jm['selang']:.4f}) | "
            f"S0(max)={r['cond_max']:.4f} (k:{jx['kertas']:.4f}/s:{jx['sendok']:.4f}/l:{jx['selang']:.4f}) | "
            f"acc={r['val_acc']:.4f} | f1={r['val_macro_f1']:.4f}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--nim", default="baseline")
    ap.add_argument("--model", default="baseline")
    ap.add_argument("--n-mfcc", type=int, default=13)
    ap.add_argument("--n-estimators", type=int, default=200)
    ap.add_argument("--contamination", type=float, default=0.05)
    ap.add_argument("--fitur", choices=["mfcc_delta", "mfcc_saja", "logmel_stat"], default="mfcc_delta")
    ap.add_argument("--sebelum-koreksi", action="store_true")
    ap.add_argument("--ablation-semua", action="store_true")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--perangkat", default="cpu laptop")
    a = ap.parse_args()

    if a.ablation_semua:
        jalankan_ablation_semua(a.seed, a.n_mfcc, a.n_estimators, a.contamination)
        return

    t0 = time.time()
    koreksi = False if a.sebelum_koreksi else None
    r = jalankan_satu_run(
        seed=a.seed,
        n_mfcc=a.n_mfcc,
        n_estimators=a.n_estimators,
        contamination=a.contamination,
        mode_fitur=a.fitur,
        koreksi=koreksi,
        final=a.final,
    )
    durasi = time.time() - t0
    out = AKAR / "results" / a.nim
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "pred_val.npy", r["pred_val"])
    np.save(out / "pred_val_skor.npy", r["skor_val"])

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"

    cmd_eval = [
        sys.executable, "-m", "src.common.evaluate",
        "--nim", a.nim,
        "--model", a.model,
        "--seed", str(a.seed),
        "--pred-val", str(out / "pred_val.npy"),
        "--durasi", f"{durasi:.1f}",
        "--perangkat", a.perangkat,
    ]
    cmd_auroc = [
        sys.executable, str(AKAR / "tools" / "nilai_auroc.py"),
        "--nim", a.nim,
        "--model", a.model,
        "--seed", str(a.seed),
    ]
    if r["pred_test"] is not None and r["skor_test"] is not None:
        np.save(out / "pred_test.npy", r["pred_test"])
        np.save(out / "pred_test_skor.npy", r["skor_test"])
        cmd_eval += ["--pred-test", str(out / "pred_test.npy")]
        cmd_auroc.append("--final")

    subprocess.run(cmd_eval, check=True, cwd=AKAR, env=env)
    subprocess.run(cmd_auroc, check=True, cwd=AKAR, env=env)
    jm = r["jenis_mean"]
    print(
        f"[baseline seed={a.seed}] win_auroc={r['win_auroc']:.6f} | "
        f"cond_mean={r['cond_mean']:.4f} (k:{jm['kertas']:.4f}/s:{jm['sendok']:.4f}/l:{jm['selang']:.4f}) | "
        f"cond_max={r['cond_max']:.4f} | val_acc={r['val_acc']:.6f} | "
        f"val_macro_f1={r['val_macro_f1']:.6f} | durasi={durasi:.2f}s"
    )


if __name__ == "__main__":
    main()
