"""Skrip inferensi Isolation Forest (MFCC+Delta) untuk purwarupa.

    python purwarupa/inferensi.py --contoh-val
    python purwarupa/inferensi.py --wav path/ke/audio.wav
"""
from __future__ import annotations

import argparse
import sys
import time
import wave
from pathlib import Path

import joblib
import numpy as np

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))

from src.protokol import data  # noqa: E402
from tools.pembanding_iforest import _ekstrak_fitur, _muat_segmen_detail  # noqa: E402

ARTEFAK_BAWAAN = Path(__file__).resolve().parent / "model.joblib"


def skor_satu_jendela(bundel: dict, jendela_16k: np.ndarray) -> tuple[float, int]:
    """Hitung skor anomali (> 0 berarti anomali) dan prediksi 0/1 untuk klip 1 detik."""
    fitur = _ekstrak_fitur(
        jendela_16k[None, :],
        n_mfcc=int(bundel["n_mfcc"]),
        mode_fitur=str(bundel["mode_fitur"]),
    )
    fitur_s = bundel["scaler"].transform(fitur)
    skor = float(-bundel["detektor"].decision_function(fitur_s)[0])
    pred = 1 if skor > float(bundel["ambang"]) else 0
    return skor, pred


def jalankan_contoh_val(bundel: dict) -> None:
    """Ukur ukuran berkas, latensi CPU per jendela, dan tampilkan 5 contoh validasi."""
    _, _, Wva, yva, _, _, _, meta_va, _ = _muat_segmen_detail()

    # Pemanasan 1 klip sebelum mengukur latensi rata-rata di 126 jendela validasi.
    _ = skor_satu_jendela(bundel, Wva[0])
    t0 = time.perf_counter()
    for w in Wva:
        _ = skor_satu_jendela(bundel, w)
    latensi_ms = (time.perf_counter() - t0) * 1000.0 / len(Wva)

    ukuran_kb = ARTEFAK_BAWAAN.stat().st_size / 1024.0
    print(f"Artefak  : {ARTEFAK_BAWAAN.relative_to(AKAR)} ({ukuran_kb:.1f} KB)")
    print(f"Ambang   : {bundel['ambang']:.4f} (setara persentil ke-95 skor latih normal)")
    print(f"Latensi  : {latensi_ms:.2f} ms / jendela 1 detik (CPU, rata-rata {len(Wva)} jendela)")
    print()

    # 2 klip normal + 3 jenis gangguan dari ulangan-5 (tengah untuk normal, skor puncak untuk gangguan).
    target_nos = [8, 11, 40, 31, 71]
    indeks_terpilih: list[int] = []
    for no_t in target_nos:
        kandidat = [i for i, m in enumerate(meta_va) if int(m["no"]) == no_t]
        if not kandidat:
            continue
        if int(yva[kandidat[0]]) == 0:
            indeks_terpilih.append(kandidat[len(kandidat) // 2])
        else:
            indeks_terpilih.append(max(kandidat, key=lambda idx: skor_satu_jendela(bundel, Wva[idx])[0]))

    print("| Klip (Validasi `ulangan-5`) | Label Asli | Skor Anomali | Ambang | Prediksi |")
    print("| --- | --- | ---: | ---: | --- |")
    for idx in indeks_terpilih:
        m = meta_va[idx]
        skor, pred = skor_satu_jendela(bundel, Wva[idx])
        lbl_str = "Normal (0)" if int(yva[idx]) == 0 else f"Anomali (1: {m['gangguan']})"
        pred_str = "Normal (0)" if pred == 0 else "Anomali (1)"
        t_awal = 1.0 + 0.5 * int(m["jendela"])
        waktu = f"no={m['no']}, j={m['jendela']} (t={t_awal:.1f}-{t_awal+1.0:.1f}s)"
        print(f"| {waktu} | {lbl_str} | {skor:+.4f} | {bundel['ambang']:.4f} | {pred_str} |")


def jalankan_wav(bundel: dict, jalur_wav: Path, hop_detik: float = 0.5) -> None:
    """Jalankan inferensi jendela geser pada berkas WAV."""
    with wave.open(str(jalur_wav), "rb") as wf:
        x, sr = data._baca_wav_obj(wf, str(jalur_wav))
    x16 = data._turunkan_laju(x, sr)
    hop = max(1, int(round(hop_detik * data.SR)))
    print(f"Berkas: {jalur_wav} ({len(x16)/data.SR:.2f}s @ 16 kHz) | ambang={bundel['ambang']:.4f}")
    for awal in range(0, max(1, len(x16) - data.SR + 1), hop):
        seg = x16[awal : awal + data.SR]
        if len(seg) < data.SR:
            seg = np.pad(seg, (0, data.SR - len(seg)))
        skor, pred = skor_satu_jendela(bundel, seg)
        t_s = awal / data.SR
        status = "ANOMALI" if pred == 1 else "normal "
        print(f"  t={t_s:5.2f}..{t_s+1.0:5.2f}s  skor={skor:+.4f}  -> {status}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, default=ARTEFAK_BAWAAN)
    ap.add_argument("--contoh-val", action="store_true", help="uji 5 contoh klip validasi & ukur latensi")
    ap.add_argument("--wav", type=Path, default=None, help="jalur berkas WAV untuk inferensi jendela geser")
    ap.add_argument("--hop", type=float, default=0.5, help="geseran jendela (detik)")
    a = ap.parse_args()

    bundel = joblib.load(a.model)
    if a.wav is not None:
        jalankan_wav(bundel, a.wav, hop_detik=a.hop)
    else:
        jalankan_contoh_val(bundel)


if __name__ == "__main__":
    main()
