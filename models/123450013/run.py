"""Jalur AE (Autoencoder): dilatih hanya pada data normal; skor anomali = reconstruction error.

Masukan: log-mel 64 pita, 1 s ([N, 100, 64]) dari src.protokol.data.muat().
Varian arsitektur:
- conv (bawaan Sprint 2): Autoencoder konvolusional 2D atas tensor [N, 1, 64, 100]
  dengan bottleneck=16, dropout=0.1, Adam (lr=1e-3, wd=1e-4).
- mlp  : MLP simetris 6400 -> 256 -> bottleneck -> 256 -> 6400 (ReLU + Dropout).
Ambang keputusan: persentil skor reconstruction error data latih normal (bawaan ke-95).
Metrik utama AUROC dihitung dari skor kontinu (pred_val_skor.npy) oleh tools/nilai_auroc.py.

    python models/123450013/run.py --seed 1 [--final]
    python models/123450013/run.py --seed 1 --contoh-inferensi
    python models/123450013/run.py --seed 1 --sebelum-koreksi   # ablation sebelum vs sesudah koreksi
    python models/123450013/run.py --seed 1 --arsitektur mlp --bottleneck 16 --wd 1e-4 --dropout 0.0
"""
from __future__ import annotations

import argparse
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.protokol import data  # noqa: E402  (protokol tim yang dibekukan)

NIM = Path(__file__).resolve().parent.name     # nama folder = NIM
JALUR = "ae"


def _buat_mlp_ae(dim_fitur: int, bottleneck: int, dropout: float):
    from torch import nn

    return nn.Sequential(
        nn.Linear(dim_fitur, 256),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(256, bottleneck),
        nn.ReLU(),
        nn.Linear(bottleneck, 256),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(256, dim_fitur),
    )


def _buat_conv_ae(bottleneck: int, dropout: float):
    import torch
    from torch import nn

    class ConvAE(nn.Module):
        """Autoencoder konvolusional 2D ringkas untuk log-mel [N, 1, 64, 100]."""

        def __init__(self, latent_dim: int, p_drop: float) -> None:
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
                nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
            )
            self.to_latent = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(p_drop),
                nn.Linear(64 * 8 * 13, latent_dim),
                nn.ReLU(),
            )
            self.from_latent = nn.Sequential(
                nn.Linear(latent_dim, 64 * 8 * 13),
                nn.ReLU(),
            )
            self.decoder = nn.Sequential(
                nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=(1, 0)),
                nn.ReLU(),
                nn.ConvTranspose2d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=(1, 1)),
                nn.ReLU(),
                nn.ConvTranspose2d(16, 1, kernel_size=3, stride=2, padding=1, output_padding=(1, 1)),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.encoder(x)
            z = self.to_latent(h)
            d = self.from_latent(z).view(-1, 64, 8, 13)
            return self.decoder(d)

    return ConvAE(bottleneck, dropout)


def _siapkan_tensor(X: np.ndarray, arsitektur: str):
    import torch

    arr = np.asarray(X, dtype=np.float32)
    if arsitektur == "conv":
        # [N, 100, 64] -> [N, 1, 64, 100]
        if arr.ndim == 3:
            arr = arr.transpose(0, 2, 1)[:, None, :, :]
        return torch.from_numpy(np.ascontiguousarray(arr))
    return torch.from_numpy(np.ascontiguousarray(arr.reshape(len(arr), -1)))


def _skor(model, X):
    import torch

    model.eval()
    with torch.no_grad():
        rekon = model(X)
        dim_reduksi = tuple(range(1, X.ndim))
        return ((rekon - X) ** 2).mean(dim=dim_reduksi).numpy().astype(np.float32)


def latih_dan_prediksi(
    seed: int,
    final: bool,
    arsitektur: str,
    bottleneck: int,
    epoch: int,
    batch: int,
    lr: float,
    wd: float,
    dropout: float,
    persentil_ambang: float,
):
    """Kembalikan (pred_val, pred_test|None, skor_val, skor_test|None, ambang, n_param)."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    Xtr, ytr, Xva, _, Xte, _ = data.muat()
    Xtr_t = _siapkan_tensor(Xtr, arsitektur)
    Xva_t = _siapkan_tensor(Xva, arsitektur)

    # Latih hanya pada data normal (data latih protokol sudah normal; difilter lagi demi aman)
    normal = torch.from_numpy(np.asarray(ytr).reshape(-1) == 0)
    Xn = Xtr_t[normal]

    if arsitektur == "conv":
        model = _buat_conv_ae(bottleneck, dropout)
    else:
        model = _buat_mlp_ae(int(Xn.shape[1]), bottleneck, dropout)

    n_param = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    dim_reduksi = tuple(range(1, Xn.ndim))

    for _ in range(epoch):
        model.train()
        for idx in torch.randperm(len(Xn)).split(batch):
            opt.zero_grad()
            loss = ((model(Xn[idx]) - Xn[idx]) ** 2).mean(dim=dim_reduksi).mean()
            loss.backward()
            opt.step()

    s_tr = _skor(model, Xn)
    s_va = _skor(model, Xva_t)
    ambang = float(np.percentile(s_tr, persentil_ambang))  # ambang murni dari data latih normal
    pred_val = (s_va > ambang).astype(np.int64)             # 0 normal, 1 anomali
    pred_test = s_te = None
    if final and Xte is not None:
        s_te = _skor(model, _siapkan_tensor(Xte, arsitektur))
        pred_test = (s_te > ambang).astype(np.int64)
    return pred_val, pred_test, s_va, s_te, ambang, n_param


def _cetak_contoh_inferensi(s_va: np.ndarray, pred_val: np.ndarray, ambang: float) -> None:
    """Cetak contoh inferensi pada 4 kasus validasi (normal, sendok, selang, kertas) tanpa menyentuh uji."""
    _, _, _, yva, _, _, info = data._muat_detail()
    meta_va = info["meta_val"]
    kelompok: dict[str, list[tuple[int, dict[str, str]]]] = {}
    for idx, m in enumerate(meta_va):
        kelompok.setdefault(m["no"], []).append((idx, m))

    target_jenis = [
        ("normal", "normal"),
        ("sendok", "benda logam jatuh di meja"),
        ("selang", data.LABEL_SELANG),
        ("kertas", "kertas menyentuh baling kipas"),
    ]
    print("\n[contoh inferensi validasi (ulangan-5)] ambang_latih =", f"{ambang:.5f}")
    for alias, nama_g in target_jenis:
        kandidat = [
            (no, items)
            for no, items in kelompok.items()
            if items[0][1]["gangguan"] == nama_g
        ]
        if not kandidat:
            print(f"  - {alias:<6}: tidak ditemukan pada split validasi")
            continue
        # Pilih satu kondisi representatif (skor tertinggi untuk anomali, terendah untuk normal)
        if nama_g == "normal":
            no_pilih, items_pilih = min(
                kandidat, key=lambda kv: float(np.mean(s_va[[i for i, _ in kv[1]]]))
            )
        else:
            no_pilih, items_pilih = max(
                kandidat, key=lambda kv: float(np.mean(s_va[[i for i, _ in kv[1]]]))
            )
        idxs = [i for i, _ in items_pilih]
        m0 = items_pilih[0][1]
        skor_k = s_va[idxs]
        pred_k = pred_val[idxs]
        n_anom = int((pred_k == 1).sum())
        pred_kond = 1 if float(skor_k.mean()) > ambang else 0
        print(
            f"  - {alias:<6} | no={no_pilih:>2} (kipas={m0['kipas']}, pompa={m0['pompa']}) "
            f"| label={m0['label']} | skor_mean={skor_k.mean():.4f} (maks={skor_k.max():.4f}) "
            f"| jendela_anom={n_anom}/{len(idxs)} | pred_kondisi={pred_kond}"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true", help="sprint terakhir: evaluasi data uji sekali")
    ap.add_argument("--perangkat", default="cpu laptop")
    ap.add_argument("--arsitektur", choices=["mlp", "conv"], default="conv")
    ap.add_argument("--bottleneck", type=int, default=16)
    ap.add_argument("--epoch", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4, help="weight decay Adam")
    ap.add_argument("--dropout", type=float, default=0.1, help="dropout regularisasi")
    ap.add_argument("--persentil-ambang", type=float, default=95.0, help="persentil skor latih normal")
    ap.add_argument(
        "--sebelum-koreksi",
        action="store_true",
        help="ablation: jalankan pada protokol sebelum koreksi (PROTOKOL_KOREKSI=0)",
    )
    ap.add_argument(
        "--contoh-inferensi",
        action="store_true",
        help="cetak contoh inferensi validasi (normal, sendok, selang, kertas)",
    )
    a = ap.parse_args()

    if a.sebelum_koreksi:
        data.set_mode_koreksi(False)

    t0 = time.time()
    pred_val, pred_test, s_va, s_te, ambang, n_param = latih_dan_prediksi(
        a.seed,
        a.final,
        a.arsitektur,
        a.bottleneck,
        a.epoch,
        a.batch,
        a.lr,
        a.wd,
        a.dropout,
        a.persentil_ambang,
    )
    durasi = time.time() - t0
    koreksi_aktif = data.mode_koreksi_aktif()
    print(
        f"[ae] koreksi={int(koreksi_aktif)} ars={a.arsitektur} bottleneck={a.bottleneck} "
        f"wd={a.wd} dropout={a.dropout} epoch={a.epoch} lr={a.lr} "
        f"param={n_param:,} ambang_p{a.persentil_ambang:g}={ambang:.5f}",
        flush=True,
    )
    if a.contoh_inferensi:
        _cetak_contoh_inferensi(s_va, pred_val, ambang)

    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "pred_val.npy", np.asarray(pred_val))
    np.save(out / "pred_val_skor.npy", np.asarray(s_va))     # dibaca tools/nilai_auroc.py

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"

    perintah = [
        sys.executable, "-m", "src.common.evaluate",
        "--nim", NIM, "--model", JALUR, "--seed", str(a.seed),
        "--pred-val", str(out / "pred_val.npy"),
        "--durasi", f"{durasi:.1f}", "--perangkat", a.perangkat,
    ]
    cmd_auroc = [
        sys.executable, str(AKAR / "tools" / "nilai_auroc.py"),
        "--nim", NIM, "--model", JALUR, "--seed", str(a.seed),
    ]
    if pred_test is not None and s_te is not None:
        np.save(out / "pred_test.npy", np.asarray(pred_test))
        np.save(out / "pred_test_skor.npy", np.asarray(s_te))
        perintah += ["--pred-test", str(out / "pred_test.npy")]
        cmd_auroc.append("--final")

    subprocess.run(perintah, check=True, cwd=AKAR, env=env)
    subprocess.run(cmd_auroc, check=True, cwd=AKAR, env=env)


if __name__ == "__main__":
    main()