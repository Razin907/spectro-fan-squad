"""Jalur CNN 2D (`cnn`): Conv2D Autoencoder normal-only pada log-mel (64 pita, 1 detik).

Konfigurasi akhir Sprint 2 dilatih murni pada data normal (`y == 0`) dari protokol
tim (`src.protokol.data.muat()`), menggunakan 3 blok encoder konvolusi 2D
(`1 -> 8 -> 16 -> 32`) dengan `BatchNorm2d`, `ReLU`, dan `Dropout2d(0.25)`, serta
3 blok decoder (`Upsample + Conv2d`) untuk merekonstruksi spektrogram log-mel
`[N, 1, 64, 100]`.

Skor anomali per jendela dihitung sebagai rata-rata MSE atas `top-k` (`k=10`)
bingkai waktu bererror tertinggi agar gangguan impulsif sesaat tidak tenggelam.
Ambang klasifikasi biner ditetapkan secara ketat dari persentil ke-95 skor
data latih normal saja (tanpa melihat data validasi maupun uji).

    python models/123450027/run.py --seed 1
    python models/123450027/run.py --seed 1 --sebelum-koreksi --ablation-only
    python models/123450027/run.py --seed 1 --mode supervised --tahan-gangguan sendok --ablation-only

Rincian alasan optimizer, regularisasi, hyperparameter, dan ablation: catatan.md.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.protokol import data  # noqa: E402  (protokol tim yang dibekukan)

NIM = Path(__file__).resolve().parent.name
JALUR = "cnn"
N_MELS = 64

PETA_GANGGUAN = {
    "kertas": "kertas menyentuh baling kipas",
    "sendok": "benda logam jatuh di meja",
    "selang": "ujung selang pompa terangkat dari air",
}


def _rapikan(X: np.ndarray, n_mels: int = N_MELS) -> np.ndarray:
    """Kembalikan array [N, 1, pita, waktu] untuk CNN 2D."""
    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 4:
        if X.shape[1] == 1:
            X = X[:, 0]
        elif X.shape[-1] == 1:
            X = X[..., 0]
        else:
            raise ValueError(f"bentuk X 4D tidak dikenali: {X.shape}")
    if X.ndim == 2:
        if X.shape[1] % n_mels != 0:
            raise ValueError(f"{X.shape[1]} fitur tidak bisa dipecah menjadi {n_mels} pita")
        X = X.reshape(len(X), n_mels, -1)
    if X.ndim != 3:
        raise ValueError(f"bentuk X harus 2D/3D/4D, diterima: {X.shape}")
    if X.shape[1] != n_mels and X.shape[2] == n_mels:
        X = X.transpose(0, 2, 1)
    return np.ascontiguousarray(X[:, None, :, :])


def _buat_conv_ae(base_ch: int, dropout: float, use_bn: bool):
    import torch.nn as nn
    import torch.nn.functional as F

    c1, c2, c3 = base_ch, base_ch * 2, base_ch * 4

    def enc_blk(ci: int, co: int) -> nn.Sequential:
        layers: list[nn.Module] = [nn.Conv2d(ci, co, 3, stride=2, padding=1)]
        if use_bn:
            layers.append(nn.BatchNorm2d(co))
        layers.append(nn.ReLU(inplace=True))
        if dropout > 0.0:
            layers.append(nn.Dropout2d(dropout))
        return nn.Sequential(*layers)

    def dec_blk(ci: int, co: int, last: bool = False) -> nn.Sequential:
        layers: list[nn.Module] = [
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(ci, co, 3, padding=1),
        ]
        if not last:
            if use_bn:
                layers.append(nn.BatchNorm2d(co))
            layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    class Conv2dAE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc = nn.Sequential(enc_blk(1, c1), enc_blk(c1, c2), enc_blk(c2, c3))
            self.dec = nn.Sequential(dec_blk(c3, c2), dec_blk(c2, c1), dec_blk(c1, 1, last=True))

        def forward(self, x):
            z = self.enc(x)
            out = self.dec(z)
            return F.interpolate(out, size=x.shape[-2:], mode="bilinear", align_corners=False)

    return Conv2dAE()


def _buat_conv_terawasi(base_ch: int, dropout: float, use_bn: bool):
    import torch.nn as nn

    c1, c2, c3 = base_ch, base_ch * 2, base_ch * 4

    def blk(ci: int, co: int) -> nn.Sequential:
        layers: list[nn.Module] = [nn.Conv2d(ci, co, 3, padding=1)]
        if use_bn:
            layers.append(nn.BatchNorm2d(co))
        layers.extend([nn.ReLU(inplace=True), nn.MaxPool2d(2)])
        return nn.Sequential(*layers)

    return nn.Sequential(
        blk(1, c1),
        blk(c1, c2),
        blk(c2, c3),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Dropout(dropout),
        nn.Linear(c3, 2),
    )


def _skor_ae(model, X_t, top_k_frame: int) -> np.ndarray:
    import torch

    model.eval()
    skor: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(X_t), 256):
            xb = X_t[i : i + 256]
            err = (model(xb) - xb) ** 2          # [B, 1, 64, 100]
            pf = err.mean(dim=(1, 2))             # MSE per bingkai waktu [B, 100]
            if top_k_frame <= 0 or top_k_frame >= pf.shape[1]:
                s = pf.mean(dim=1)
            else:
                s = torch.topk(pf, k=top_k_frame, dim=1).values.mean(dim=1)
            skor.append(s.numpy())
    return np.concatenate(skor).astype(np.float32)


def _muat_data_terawasi(koreksi: bool, tahan_gangguan: str):
    """Muat ulangan latih termasuk kelas anomali khusus untuk ablation L0 vs L1."""
    labels, potongan = data._baca_sesi_mentah(koreksi=koreksi)
    u_latih, u_val, _ = data._bagi_ulangan(labels)
    Wtr, ytr, meta_tr = data._kumpulkan_segmen(labels, potongan, u_latih, hanya_normal=False)
    Wva, yva, meta_va = data._kumpulkan_segmen(labels, potongan, u_val, hanya_normal=False)

    if tahan_gangguan != "none":
        nama_tahan = PETA_GANGGUAN[tahan_gangguan]
        keep = np.array([m["gangguan"] != nama_tahan for m in meta_tr], dtype=bool)
        Wtr = Wtr[keep]
        ytr = ytr[keep]
        meta_tr = [m for m, k in zip(meta_tr, keep) if k]

    Xtr = np.stack([data._logmel(w) for w in Wtr])
    Xva = np.stack([data._logmel(w) for w in Wva])
    mu = Xtr.mean(axis=(0, 1), keepdims=True)
    sd = Xtr.std(axis=(0, 1), keepdims=True) + 1e-6
    Xtr = ((Xtr - mu) / sd).astype(np.float32)
    Xva = ((Xva - mu) / sd).astype(np.float32)
    return Xtr, ytr, Xva, yva, meta_tr, meta_va


def _ringkas_per_kondisi(
    y_win: np.ndarray,
    skor_win: np.ndarray,
    meta_va: list[dict[str, str]],
    agregasi: str = "mean",
) -> dict[str, float]:
    """Hitung AUROC per jendela dan per kondisi (keseluruhan + tiap jenis gangguan)."""
    urutan: list[tuple[str, str, int]] = []
    idx_map: dict[str, list[int]] = {}
    for i, m in enumerate(meta_va):
        no = m["no"]
        if no not in idx_map:
            idx_map[no] = []
            urutan.append((no, m["gangguan"], int(m["label"])))
        idx_map[no].append(i)

    y_c = np.array([c[2] for c in urutan], dtype=np.int64)
    g_c = np.array([c[1] for c in urutan])
    if agregasi == "max":
        s_c = np.array([skor_win[idx_map[c[0]]].max() for c in urutan], dtype=np.float64)
    else:
        s_c = np.array([skor_win[idx_map[c[0]]].mean() for c in urutan], dtype=np.float64)

    hasil: dict[str, float] = {
        "win_auroc": float(roc_auc_score(y_win, skor_win)),
        "cond_auroc": float(roc_auc_score(y_c, s_c)),
    }
    for kunci, nama_g in PETA_GANGGUAN.items():
        sel = (y_c == 0) | (g_c == nama_g)
        if len(np.unique(y_c[sel])) == 2:
            hasil[f"cond_auroc_{kunci}"] = float(roc_auc_score(y_c[sel], s_c[sel]))
    return hasil


def _cetak_contoh_inferensi(
    meta_va: list[dict[str, str]],
    skor_va: np.ndarray,
    pred_va: np.ndarray,
    ambang: float,
) -> None:
    """Tampilkan contoh inferensi untuk 4 kasus representatif (normal, sendok, selang, kertas)."""
    idx_map: dict[str, list[int]] = {}
    info_cond: dict[str, dict[str, str]] = {}
    for i, m in enumerate(meta_va):
        no = m["no"]
        idx_map.setdefault(no, []).append(i)
        info_cond[no] = m

    target = [
        ("normal", "normal"),
        ("sendok", PETA_GANGGUAN["sendok"]),
        ("selang", PETA_GANGGUAN["selang"]),
        ("kertas", PETA_GANGGUAN["kertas"]),
    ]
    print("\n[contoh inferensi validasi (ulangan-5)] ambang_latih =", f"{ambang:.4f}")
    for alias, nama_g in target:
        kandidat = [no for no, m in info_cond.items() if m["gangguan"] == nama_g]
        if not kandidat:
            continue
        no = kandidat[0]
        idxs = idx_map[no]
        s_mean = float(skor_va[idxs].mean())
        s_max = float(skor_va[idxs].max())
        p_win = int((pred_va[idxs] == 1).sum())
        pred_c = 1 if s_mean > ambang else 0
        m = info_cond[no]
        print(
            f"  - {alias:6s} | no={no:>2} kipas={m['kipas']:>3} pompa={m['pompa']:>3} | "
            f"y={m['label']} | skor_rata={s_mean:.4f} maks={s_max:.4f} | "
            f"jendela_anom={p_win}/{len(idxs)} | pred_kondisi={pred_c}"
        )


def latih_dan_prediksi(a: argparse.Namespace):
    """Kembalikan (pred_val, pred_test|None, skor_val, skor_test|None, ringkasan)."""
    import torch
    import torch.nn.functional as F

    koreksi = not a.sebelum_koreksi
    data.set_mode_koreksi(koreksi)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    if a.mode == "supervised":
        Xtr, ytr, Xva, yva, _, meta_va = _muat_data_terawasi(koreksi, a.tahan_gangguan)
        Xte = yte = None
    else:
        Xtr, ytr, Xva, yva, Xte, yte, detail = data._muat_detail(koreksi=koreksi)
        meta_va = detail["meta_val"]

    Xtr = _rapikan(Xtr)
    Xva = _rapikan(Xva)
    Xte = _rapikan(Xte) if Xte is not None else None

    Xtr_t = torch.from_numpy(Xtr).float()
    Xva_t = torch.from_numpy(Xva).float()

    if a.mode == "ae":
        normal_mask = np.asarray(ytr) == 0
        Xn_t = Xtr_t[torch.from_numpy(normal_mask)]
        model = _buat_conv_ae(base_ch=a.base_ch, dropout=a.dropout, use_bn=not a.no_bn)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
        n_param = sum(p.numel() for p in model.parameters())
        print(
            f"[info] mode=conv2d_ae koreksi={koreksi} X_latih={tuple(Xn_t.shape)} "
            f"X_val={tuple(Xva.shape)} params={n_param}",
            flush=True,
        )
        for ep in range(1, a.epoch + 1):
            model.train()
            urutan = torch.randperm(len(Xn_t))
            total = 0.0
            for i in range(0, len(urutan), a.batch):
                idx = urutan[i : i + a.batch]
                xb = Xn_t[idx]
                opt.zero_grad()
                loss = F.mse_loss(model(xb), xb)
                loss.backward()
                opt.step()
                total += float(loss.item()) * len(idx)
            if ep == 1 or ep == a.epoch or ep % 10 == 0:
                print(f"  epoch {ep:3d}/{a.epoch}  loss_latih={total / len(Xn_t):.4f}", flush=True)

        s_tr = _skor_ae(model, Xn_t, a.top_k)
        skor_val = _skor_ae(model, Xva_t, a.top_k)
        ambang = float(np.percentile(s_tr, a.perc_ambang))
        sumber_ambang = f"persentil-{a.perc_ambang:g} latih"
        if a.ambang_val_bocor:
            kandidat = np.quantile(skor_val, np.linspace(0.05, 0.95, 91))
            ambang = float(max(kandidat, key=lambda t: f1_score(yva, (skor_val > t).astype(int), average="macro")))
            sumber_ambang = "val (kontrol kebocoran T1)"

        pred_val = (skor_val > ambang).astype(np.int64)
        pred_test = skor_test = None
        if a.final and Xte is not None:
            skor_test = _skor_ae(model, torch.from_numpy(Xte).float(), a.top_k)
            pred_test = (skor_test > ambang).astype(np.int64)
    else:
        ytr_np = np.asarray(ytr, dtype=np.int64).reshape(-1)
        ytr_t = torch.from_numpy(ytr_np)
        jumlah = np.bincount(ytr_np, minlength=2).astype(np.float32)
        bobot = torch.tensor(np.clip(jumlah.sum() / (2.0 * np.maximum(jumlah, 1.0)), 0.0, 20.0))
        model = _buat_conv_terawasi(base_ch=a.base_ch, dropout=a.dropout, use_bn=not a.no_bn)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
        n_param = sum(p.numel() for p in model.parameters())
        print(
            f"[info] mode=supervised tahan={a.tahan_gangguan} koreksi={koreksi} "
            f"X_latih={tuple(Xtr.shape)} kelas={np.bincount(ytr_np).tolist()} params={n_param}",
            flush=True,
        )
        for ep in range(1, a.epoch + 1):
            model.train()
            urutan = torch.randperm(len(Xtr_t))
            total = 0.0
            for i in range(0, len(urutan), a.batch):
                idx = urutan[i : i + a.batch]
                opt.zero_grad()
                loss = F.cross_entropy(model(Xtr_t[idx]), ytr_t[idx], weight=bobot)
                loss.backward()
                opt.step()
                total += float(loss.item()) * len(idx)
            if ep == 1 or ep == a.epoch or ep % 10 == 0:
                print(f"  epoch {ep:3d}/{a.epoch}  loss_latih={total / len(Xtr_t):.4f}", flush=True)

        model.eval()
        with torch.no_grad():
            prob_val = torch.softmax(model(Xva_t), dim=1)
            skor_val = (1.0 - prob_val[:, 0]).numpy().astype(np.float32)
            pred_val = prob_val.argmax(dim=1).numpy().astype(np.int64)
        ambang = 0.5
        sumber_ambang = "softmax argmax (supervised)"
        pred_test = skor_test = None

    ringkasan = _ringkas_per_kondisi(yva, skor_val, meta_va, agregasi=a.agregasi_kondisi)
    ringkasan["val_acc"] = float(accuracy_score(yva, pred_val))
    ringkasan["val_macro_f1"] = float(f1_score(yva, pred_val, average="macro"))
    ringkasan["ambang"] = ambang
    ringkasan["n_param"] = float(n_param)
    print(
        f"[ringkas] ambang={ambang:.4f} ({sumber_ambang}) | "
        f"win_auroc={ringkasan['win_auroc']:.4f} | "
        f"cond_auroc({a.agregasi_kondisi})={ringkasan['cond_auroc']:.4f} | "
        f"kertas={ringkasan.get('cond_auroc_kertas', float('nan')):.4f} "
        f"sendok={ringkasan.get('cond_auroc_sendok', float('nan')):.4f} "
        f"selang={ringkasan.get('cond_auroc_selang', float('nan')):.4f} | "
        f"acc={ringkasan['val_acc']:.4f} f1={ringkasan['val_macro_f1']:.4f}",
        flush=True,
    )
    if a.contoh_inferensi:
        _cetak_contoh_inferensi(meta_va, skor_val, pred_val, ambang)
    return pred_val, pred_test, skor_val, skor_test, ringkasan


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true", help="sprint terakhir: evaluasi data uji sekali")
    ap.add_argument("--perangkat", default="cpu laptop")
    ap.add_argument("--mode", choices=["ae", "supervised"], default="ae")
    ap.add_argument("--tahan-gangguan", choices=["none", "kertas", "sendok", "selang"], default="none")
    ap.add_argument("--sebelum-koreksi", action="store_true", help="sakelar ablation protokol sebelum koreksi")
    ap.add_argument("--agregasi-kondisi", choices=["mean", "max"], default="mean")
    ap.add_argument("--base-ch", type=int, default=8)
    ap.add_argument("--dropout", type=float, default=0.25)
    ap.add_argument("--no-bn", action="store_true")
    ap.add_argument("--epoch", type=int, default=35)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--top-k", type=int, default=10, help="jumlah bingkai error tertinggi per jendela (0=semua)")
    ap.add_argument("--perc-ambang", type=float, default=95.0)
    ap.add_argument("--ambang-val-bocor", action="store_true", help="hanya untuk ablation kontrol kebocoran T1")
    ap.add_argument("--ablation-only", action="store_true", help="jangan timpa results/<nim>/")
    ap.add_argument("--contoh-inferensi", action="store_true")
    a = ap.parse_args()

    if a.ambang_val_bocor and not a.ablation_only:
        raise SystemExit("--ambang-val-bocor hanya boleh dijalankan dengan --ablation-only.")

    t0 = time.time()
    pred_val, pred_test, skor_val, skor_test, _ = latih_dan_prediksi(a)
    durasi = time.time() - t0
    if a.ablation_only:
        return

    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "pred_val.npy", np.asarray(pred_val))
    np.save(out / "pred_val_skor.npy", np.asarray(skor_val))

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    perintah = [
        sys.executable, "-m", "src.common.evaluate",
        "--nim", NIM, "--model", JALUR, "--seed", str(a.seed),
        "--pred-val", str(out / "pred_val.npy"),
        "--durasi", f"{durasi:.1f}", "--perangkat", a.perangkat,
    ]
    if pred_test is not None and skor_test is not None:
        np.save(out / "pred_test.npy", np.asarray(pred_test))
        np.save(out / "pred_test_skor.npy", np.asarray(skor_test))
        perintah += ["--pred-test", str(out / "pred_test.npy")]
    subprocess.run(perintah, check=True, cwd=AKAR, env=env)


if __name__ == "__main__":
    main()
