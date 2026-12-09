"""Jalur TL (Transfer Learning): ResNet18 pretrained (frozen) + Feature Autoencoder.

Penyempurnaan Sprint 2 dari temuan Sprint 1:
- Masukan 3 kanal [log-mel, delta-waktu, delta-frekuensi] pada resolusi asli (64, 100)
  tanpa upsampling bilinear ke (224, 224), sehingga transien sesaat tetap tajam dan
  ekstraksi fitur ~20x lebih cepat di CPU laptop.
- Detektor Feature Autoencoder (512 -> 64 -> 8 -> 64 -> 512) dengan AdamW, Dropout(0.1),
  dan weight_decay=1e-4 yang dilatih hanya pada data normal, menggantikan One-Class SVM
  pada ruang 512-dimensi yang terlalu rentan terhadap rasio fitur/sampel kecil (63 sampel).
- Ambang keputusan biner ditetapkan murni dari persentil ke-95 skor galat rekonstruksi
  data latih normal (nol kebocoran validasi/uji).

Contoh pemakaian:
    python models/123450112/run.py --seed 1
    python models/123450112/run.py --seed 1 --contoh-inferensi
    python models/123450112/run.py --seed 1 --ablation-semua
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))

from src.protokol import data  # noqa: E402
from tools.nilai_auroc import auroc  # noqa: E402

NIM = Path(__file__).resolve().parent.name
JALUR = "tl"

JENIS_KERTAS = "kertas menyentuh baling kipas"
JENIS_SENDOK = "benda logam jatuh di meja"
JENIS_SELANG = "ujung selang pompa terangkat dari air"
RINGKAS_JENIS = {
    JENIS_KERTAS: "kertas",
    JENIS_SENDOK: "sendok",
    JENIS_SELANG: "selang",
}


def set_seed(seed: int) -> None:
    """Tetapkan seed deterministik untuk NumPy, Python, dan PyTorch."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def siapkan_tensor_3ch(
    X: np.ndarray,
    mode_kanal: str = "delta",
    ukuran_masukan: str = "asli",
):
    """Ubah log-mel [N, 100, 64] menjadi tensor 3 kanal ternormalisasi ImageNet."""
    import torch
    import torch.nn.functional as F

    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[-1] != 64:
        raise ValueError(f"Input harus berbentuk (N, waktu, 64), ditemukan {arr.shape}")
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    # Transpos ke (N, 64, 100) agar sumbu frekuensi = tinggi, waktu = lebar.
    arr = np.transpose(arr, (0, 2, 1))

    if mode_kanal == "delta":
        dt = np.gradient(arr, axis=2)
        df = np.gradient(arr, axis=1)
        ch0 = np.clip((arr + 3.0) / 6.0, 0.0, 1.0)
        ch1 = np.clip((dt + 1.5) / 3.0, 0.0, 1.0)
        ch2 = np.clip((df + 1.5) / 3.0, 0.0, 1.0)
        tensor = torch.tensor(np.stack([ch0, ch1, ch2], axis=1), dtype=torch.float32)
    elif mode_kanal == "repeat":
        x01 = np.clip((arr + 3.0) / 6.0, 0.0, 1.0)
        tensor = torch.tensor(x01, dtype=torch.float32).unsqueeze(1).repeat(1, 3, 1, 1)
    else:
        raise ValueError(f"Mode kanal tidak dikenal: {mode_kanal}")

    if ukuran_masukan == "224":
        tensor = F.interpolate(tensor, size=(224, 224), mode="bilinear", align_corners=False)
    elif ukuran_masukan != "asli":
        raise ValueError(f"Ukuran masukan tidak dikenal: {ukuran_masukan}")

    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (tensor - mean) / std


def buat_ekstraktor_resnet18():
    """Muat ResNet18 pretrained dengan bobot dibekukan sebagai ekstraktor fitur 512-d."""
    import torch
    from torchvision.models import ResNet18_Weights, resnet18

    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = torch.nn.Identity()
    for param in model.parameters():
        param.requires_grad = False
    model.eval()
    return model


def ekstrak_fitur(
    backbone,
    X: np.ndarray,
    mode_kanal: str = "delta",
    ukuran_masukan: str = "asli",
    batch_size: int = 32,
) -> np.ndarray:
    """Ekstrak representasi fitur 512-dimensi dari ResNet18 beku."""
    import torch

    tensor = siapkan_tensor_3ch(X, mode_kanal=mode_kanal, ukuran_masukan=ukuran_masukan)
    hasil = []
    with torch.no_grad():
        for i in range(0, len(tensor), batch_size):
            hasil.append(backbone(tensor[i : i + batch_size]).cpu().numpy())
    return np.concatenate(hasil, axis=0)


def latih_feature_ae(
    fitur_train: np.ndarray,
    hidden_dim: int = 64,
    bottleneck: int = 8,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    dropout: float = 0.1,
    epochs: int = 80,
):
    """Latih Feature Autoencoder pada fitur normal dengan AdamW."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    dim = fitur_train.shape[1]
    ae = nn.Sequential(
        nn.Linear(dim, hidden_dim),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, bottleneck),
        nn.ReLU(),
        nn.Linear(bottleneck, hidden_dim),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, dim),
    )
    opt = torch.optim.AdamW(ae.parameters(), lr=lr, weight_decay=weight_decay)
    x_t = torch.tensor(fitur_train, dtype=torch.float32)

    ae.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = F.mse_loss(ae(x_t), x_t)
        loss.backward()
        opt.step()

    ae.eval()
    return ae


def hitung_skor_ae(ae, fitur: np.ndarray) -> np.ndarray:
    """Hitung galat rekonstruksi MSE per sampel sebagai skor anomali kontinu."""
    import torch

    x_t = torch.tensor(fitur, dtype=torch.float32)
    with torch.no_grad():
        recon = ae(x_t)
        skor = ((recon - x_t) ** 2).mean(dim=1).cpu().numpy()
    return skor.astype(np.float32)


def _agregasi_kondisi(
    skor_win: np.ndarray,
    y_win: np.ndarray,
    meta: list[dict],
    mode: str = "mean",
) -> tuple[np.ndarray, np.ndarray, list[str], list[int]]:
    """Agregasi skor jendela menjadi skor per kondisi (mean atau max)."""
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
    return skor_c, y_c, jenis_c, nos


def _auroc_per_jenis(
    skor_c: np.ndarray,
    y_c: np.ndarray,
    jenis_c: list[str],
) -> dict[str, float]:
    """Hitung AUROC per jenis gangguan terhadap seluruh kondisi normal."""
    hasil: dict[str, float] = {}
    norm_mask = y_c == 0
    for jenis_lengkap, nama in RINGKAS_JENIS.items():
        mask = norm_mask | np.array([j == jenis_lengkap for j in jenis_c])
        if np.any(y_c[mask] == 1) and np.any(y_c[mask] == 0):
            hasil[nama] = float(auroc(y_c[mask], skor_c[mask]))
        else:
            hasil[nama] = float("nan")
    return hasil


def _evaluasi_rinci(
    skor_tr: np.ndarray,
    skor_val: np.ndarray,
    y_val: np.ndarray,
    meta_val: list[dict],
    persentil: float = 95.0,
) -> dict[str, object]:
    """Hitung metrik lengkap tingkat jendela dan tingkat kondisi pada validasi."""
    from sklearn.metrics import accuracy_score, f1_score

    ambang = float(np.percentile(skor_tr, persentil))
    pred_val = (skor_val > ambang).astype(np.int64)
    win_auroc = float(auroc(y_val, skor_val))
    val_acc = float(accuracy_score(y_val, pred_val))
    val_f1 = float(f1_score(y_val, pred_val, average="macro", zero_division=0))

    skor_mean, y_c, jenis_c, _ = _agregasi_kondisi(skor_val, y_val, meta_val, mode="mean")
    skor_max, _, _, _ = _agregasi_kondisi(skor_val, y_val, meta_val, mode="max")

    return {
        "ambang_latih": ambang,
        "win_auroc": win_auroc,
        "val_acc": val_acc,
        "val_macro_f1": val_f1,
        "cond_auroc_mean": float(auroc(y_c, skor_mean)),
        "cond_auroc_max": float(auroc(y_c, skor_max)),
        "jenis_mean": _auroc_per_jenis(skor_mean, y_c, jenis_c),
        "jenis_max": _auroc_per_jenis(skor_max, y_c, jenis_c),
        "pred_val": pred_val,
    }


def jalankan_satu_run(
    seed: int,
    koreksi: bool | None = None,
    mode_kanal: str = "delta",
    ukuran_masukan: str = "asli",
    detektor: str = "ae",
    hidden_dim: int = 64,
    bottleneck: int = 8,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    dropout: float = 0.1,
    epochs: int = 80,
    persentil: float = 95.0,
    final: bool = False,
) -> dict[str, object]:
    """Jalankan satu eksperimen TL (ekstraksi ResNet18 + detektor anomali)."""
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import OneClassSVM

    set_seed(seed)
    Xtr, ytr, Xva, yva, Xte, yte, info = data._muat_detail(koreksi=koreksi)

    if not np.all(np.unique(ytr) == 0):
        raise ValueError("Data latih harus hanya berisi kelas normal (0).")
    if len(np.unique(yva)) != 2:
        raise ValueError("Data validasi harus memiliki kelas normal dan anomali.")

    backbone = buat_ekstraktor_resnet18()
    fitur_tr = ekstrak_fitur(backbone, Xtr, mode_kanal=mode_kanal, ukuran_masukan=ukuran_masukan)
    fitur_va = ekstrak_fitur(backbone, Xva, mode_kanal=mode_kanal, ukuran_masukan=ukuran_masukan)

    scaler = StandardScaler()
    fitur_tr_s = scaler.fit_transform(fitur_tr)
    fitur_va_s = scaler.transform(fitur_va)

    if detektor == "ae":
        model_ae = latih_feature_ae(
            fitur_tr_s,
            hidden_dim=hidden_dim,
            bottleneck=bottleneck,
            lr=lr,
            weight_decay=weight_decay,
            dropout=dropout,
            epochs=epochs,
        )
        skor_tr = hitung_skor_ae(model_ae, fitur_tr_s)
        skor_va = hitung_skor_ae(model_ae, fitur_va_s)
    elif detektor == "ocsvm":
        oc = OneClassSVM(kernel="rbf", gamma="scale", nu=0.05).fit(fitur_tr_s)
        skor_tr = (-oc.decision_function(fitur_tr_s)).astype(np.float32)
        skor_va = (-oc.decision_function(fitur_va_s)).astype(np.float32)
    else:
        raise ValueError(f"Detektor tidak dikenal: {detektor}")

    rinci = _evaluasi_rinci(skor_tr, skor_va, yva, info["meta_val"], persentil=persentil)

    skor_te = None
    pred_te = None
    if final:
        fitur_te = ekstrak_fitur(backbone, Xte, mode_kanal=mode_kanal, ukuran_masukan=ukuran_masukan)
        fitur_te_s = scaler.transform(fitur_te)
        if detektor == "ae":
            skor_te = hitung_skor_ae(model_ae, fitur_te_s)
        else:
            skor_te = (-oc.decision_function(fitur_te_s)).astype(np.float32)
        pred_te = (skor_te > float(rinci["ambang_latih"])).astype(np.int64)

    rinci["skor_tr"] = skor_tr
    rinci["skor_val"] = skor_va
    rinci["y_val"] = yva
    rinci["meta_val"] = info["meta_val"]
    rinci["skor_test"] = skor_te
    rinci["pred_test"] = pred_te
    rinci["n_train"] = len(Xtr)
    rinci["n_val"] = len(Xva)
    return rinci


def jalankan_ablation_semua(seed: int) -> None:
    """Jalankan 4 studi ablation Sprint 2 pada seed 1 (tanpa menyentuh data uji)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.preprocessing import StandardScaler

    print("=== ABLATION 1: Sebelum (A0) vs Sesudah Koreksi Label +2 (A1) ===")
    for nama, kor in [("A0 (sebelum koreksi)", False), ("A1 (sesudah koreksi)", True)]:
        res = jalankan_satu_run(seed=seed, koreksi=kor)
        print(
            f"  {nama:24s} | n_val={res['n_val']:3d} | "
            f"win_auroc={res['win_auroc']:.4f} | cond_mean={res['cond_auroc_mean']:.4f} | "
            f"cond_max={res['cond_auroc_max']:.4f} | acc={res['val_acc']:.4f} | f1={res['val_macro_f1']:.4f}"
        )

    print("\n=== ABLATION 2: Leave-One-Jenis-Gangguan (L0 vs L1, kepala terawasi pada fitur ResNet18) ===")
    labels_all, potongan_all = data._baca_sesi_mentah(koreksi=True)
    u_latih, u_val, _ = data._bagi_ulangan(labels_all)
    Wtr_all, ytr_all, meta_tr_all = data._kumpulkan_segmen(labels_all, potongan_all, u_latih, hanya_normal=False)
    Wva, yva, meta_va = data._kumpulkan_segmen(labels_all, potongan_all, u_val, hanya_normal=False)

    Xtr_all = np.stack([data._logmel(w) for w in Wtr_all])
    Xva = np.stack([data._logmel(w) for w in Wva])
    mu = Xtr_all.mean(axis=(0, 1), keepdims=True)
    sd = Xtr_all.std(axis=(0, 1), keepdims=True) + 1e-6
    Xtr_all = ((Xtr_all - mu) / sd).astype(np.float32)
    Xva = ((Xva - mu) / sd).astype(np.float32)

    backbone = buat_ekstraktor_resnet18()
    ftr_all = ekstrak_fitur(backbone, Xtr_all, mode_kanal="delta", ukuran_masukan="asli")
    fva_all = ekstrak_fitur(backbone, Xva, mode_kanal="delta", ukuran_masukan="asli")

    jenis_tr = np.array([m["gangguan"] for m in meta_tr_all])
    daftar_l = [
        ("L0 (semua jenis)", None),
        ("L1 (tanpa kertas)", JENIS_KERTAS),
        ("L1 (tanpa sendok)", JENIS_SENDOK),
        ("L1 (tanpa selang)", JENIS_SELANG),
    ]
    for nama_l, tahan in daftar_l:
        set_seed(seed)
        mask_tr = np.ones(len(ytr_all), dtype=bool) if tahan is None else (jenis_tr != tahan)
        sc = StandardScaler()
        f_tr_s = sc.fit_transform(ftr_all[mask_tr])
        f_va_s = sc.transform(fva_all)
        y_tr_sub = ytr_all[mask_tr]

        clf = nn.Sequential(
            nn.Linear(f_tr_s.shape[1], 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )
        opt = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=1e-3)
        xt = torch.tensor(f_tr_s, dtype=torch.float32)
        yt = torch.tensor(y_tr_sub, dtype=torch.float32).unsqueeze(1)
        clf.train()
        for _ in range(80):
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(clf(xt), yt)
            loss.backward()
            opt.step()
        clf.eval()
        with torch.no_grad():
            skor_sup = torch.sigmoid(clf(torch.tensor(f_va_s, dtype=torch.float32))).squeeze(1).numpy()

        skor_c, y_c, jenis_c, _ = _agregasi_kondisi(skor_sup, yva, meta_va, mode="mean")
        pj = _auroc_per_jenis(skor_c, y_c, jenis_c)
        print(
            f"  {nama_l:20s} | n_tr={int(mask_tr.sum()):3d} | win_auroc={auroc(yva, skor_sup):.4f} | "
            f"cond_auroc={auroc(y_c, skor_c):.4f} | kertas={pj['kertas']:.4f} | "
            f"sendok={pj['sendok']:.4f} | selang={pj['selang']:.4f}"
        )

    print("\n=== ABLATION 3: Skor Kondisi (S0 maks vs S1 rata-rata jendela) & Komponen TL ===")
    for nama_v, kanal, uk, det in [
        ("Konfigurasi akhir (delta, 64x100, FeatAE)", "delta", "asli", "ae"),
        ("Tanpa delta (repeat, 64x100, FeatAE)", "repeat", "asli", "ae"),
        ("Upsampling 224x224 (delta, 224, FeatAE)", "delta", "224", "ae"),
        ("Detektor OCSVM (delta, 64x100, OCSVM)", "delta", "asli", "ocsvm"),
    ]:
        res = jalankan_satu_run(seed=seed, koreksi=True, mode_kanal=kanal, ukuran_masukan=uk, detektor=det)
        jm = res["jenis_mean"]
        jx = res["jenis_max"]
        print(
            f"  {nama_v:42s} | win={res['win_auroc']:.4f} | "
            f"S0(max)={res['cond_auroc_max']:.4f} (k:{jx['kertas']:.4f}/s:{jx['sendok']:.4f}/l:{jx['selang']:.4f}) | "
            f"S1(mean)={res['cond_auroc_mean']:.4f} (k:{jm['kertas']:.4f}/s:{jm['sendok']:.4f}/l:{jm['selang']:.4f})"
        )

    print("\n=== ABLATION 4: Ambang (T0 persentil-95 latih vs T1 dipilih di val - kontrol kebocoran) ===")
    res = jalankan_satu_run(seed=seed, koreksi=True)
    skor_va = res["skor_val"]
    y_va = res["y_val"]
    kandidat = np.unique(skor_va)
    best_f1, best_acc, best_thr = -1.0, 0.0, 0.0
    for thr in kandidat:
        p = (skor_va > thr).astype(np.int64)
        f1 = float(f1_score(y_va, p, average="macro", zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_acc = float(accuracy_score(y_va, p))
            best_thr = float(thr)
    print(
        f"  T0 (p95 latih, sah)       | thr={res['ambang_latih']:.4f} | win_auroc={res['win_auroc']:.4f} | "
        f"acc={res['val_acc']:.4f} | macro_f1={res['val_macro_f1']:.4f}"
    )
    print(
        f"  T1 (optimal val, bocor!)  | thr={best_thr:.4f} | win_auroc={res['win_auroc']:.4f} | "
        f"acc={best_acc:.4f} | macro_f1={best_f1:.4f}"
    )


def cetak_contoh_inferensi(res: dict[str, object]) -> None:
    """Tampilkan contoh inferensi pada 4 kasus perwakilan di validasi (ulangan-5)."""
    skor_val = res["skor_val"]
    y_val = res["y_val"]
    meta_val = res["meta_val"]
    ambang = float(res["ambang_latih"])

    kelompok: dict[int, list[float]] = {}
    info_no: dict[int, dict] = {}
    label_no: dict[int, int] = {}
    for s, y, m in zip(skor_val, y_val, meta_val):
        no = int(m["no"])
        kelompok.setdefault(no, []).append(float(s))
        info_no[no] = m
        label_no[no] = int(y)

    target_jenis = ["normal", JENIS_SENDOK, JENIS_SELANG, JENIS_KERTAS]
    print("\n=== CONTOH INFERENSI VALIDASI (ulangan-5) ===")
    print(f"Ambang keputusan (p95 latih): {ambang:.6f}")
    for tj in target_jenis:
        kandidat = [no for no, m in info_no.items() if m["gangguan"] == tj]
        if not kandidat:
            continue
        no = kandidat[0]
        arr = np.array(kelompok[no])
        n_lebih = int((arr > ambang).sum())
        rata2 = float(arr.mean())
        pred = 1 if rata2 > ambang else 0
        m = info_no[no]
        print(
            f"  no={no:2d} ({tj:38s}, kipas={m['kipas']}, pompa={m['pompa']}) | "
            f"y={label_no[no]} | mean={rata2:.4f} | max={float(arr.max()):.4f} | "
            f"jendela>ambang={n_lebih}/{len(arr)} | pred={pred}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--perangkat", default="cpu laptop")
    ap.add_argument("--sebelum-koreksi", action="store_true")
    ap.add_argument("--detektor", choices=["ae", "ocsvm"], default="ae")
    ap.add_argument("--kanal", choices=["delta", "repeat"], default="delta")
    ap.add_argument("--ukuran-masukan", choices=["asli", "224"], default="asli")
    ap.add_argument("--ablation-semua", action="store_true")
    ap.add_argument("--contoh-inferensi", action="store_true")
    a = ap.parse_args()

    if a.ablation_semua:
        jalankan_ablation_semua(a.seed)
        return

    t0 = time.time()
    koreksi = False if a.sebelum_koreksi else None
    res = jalankan_satu_run(
        seed=a.seed,
        koreksi=koreksi,
        mode_kanal=a.kanal,
        ukuran_masukan=a.ukuran_masukan,
        detektor=a.detektor,
        final=a.final,
    )
    durasi = time.time() - t0

    if a.contoh_inferensi:
        cetak_contoh_inferensi(res)

    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "pred_val.npy", res["pred_val"])
    np.save(out / "pred_val_skor.npy", res["skor_val"])

    perintah = [
        sys.executable,
        "-m",
        "src.common.evaluate",
        "--nim", NIM,
        "--model", JALUR,
        "--seed", str(a.seed),
        "--pred-val", str(out / "pred_val.npy"),
        "--durasi", f"{durasi:.1f}",
        "--perangkat", a.perangkat,
    ]
    if res["pred_test"] is not None:
        np.save(out / "pred_test.npy", res["pred_test"])
        np.save(out / "pred_test_skor.npy", res["skor_test"])
        perintah += ["--pred-test", str(out / "pred_test.npy")]

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    subprocess.run(perintah, check=True, cwd=AKAR, env=env)

    cmd_auroc = [
        sys.executable,
        str(AKAR / "tools" / "nilai_auroc.py"),
        "--nim", NIM,
        "--model", JALUR,
        "--seed", str(a.seed),
    ]
    if a.final:
        cmd_auroc.append("--final")
    subprocess.run(cmd_auroc, check=True, cwd=AKAR, env=env)

    print(
        f"[seed={a.seed}] win_auroc={res['win_auroc']:.6f} | "
        f"cond_mean={res['cond_auroc_mean']:.4f} | cond_max={res['cond_auroc_max']:.4f} | "
        f"val_acc={res['val_acc']:.6f} | val_macro_f1={res['val_macro_f1']:.6f} | "
        f"ambang_p95={res['ambang_latih']:.4f} | durasi={durasi:.2f}s"
    )


if __name__ == "__main__":
    main()
