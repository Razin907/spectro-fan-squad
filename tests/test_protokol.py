"""Uji otomatis untuk protokol pemotong jendela, pemisah ulangan, dan koreksi Sprint 2."""
from __future__ import annotations

import numpy as np
import pytest

from src.common import manifest, split
from src.protokol import data


def _baris_sintetis() -> list[dict[str, str]]:
    """Buat daftar kondisi minimal berurutan no=5..16 untuk menguji aturan koreksi."""
    spesifikasi = [
        (5, "2", "normal", "120", "0"),
        (6, "4", "kertas menyentuh baling kipas", "220", "200"),
        (7, "1", "ujung selang pompa terangkat dari air", "120", "0"),
        (8, "5", "benda logam jatuh di meja", "220", "200"),
        (9, "5", "normal", "120", "0"),            # menerima gangguan no=7 (selang) pada pompa=0 -> normal
        (10, "4", "normal", "220", "200"),         # menerima gangguan no=8 (logam) -> anomali
        (11, "5", "kertas menyentuh baling kipas", "220", "0"),
        (12, "2", "normal", "220", "200"),         # dikeluarkan (ESP32 putus)
        (13, "2", "normal", "220", "0"),           # dikeluarkan (ESP32 putus)
        (14, "1", "normal", "220", "0"),           # sumber no=12 dikeluarkan -> ikut gugur saat koreksi
        (15, "2", "normal", "120", "0"),           # sumber no=13 dikeluarkan -> ikut gugur saat koreksi
        (16, "3", "ujung selang pompa terangkat dari air", "220", "200"),  # menerima no=14 (normal)
    ]
    rows: list[dict[str, str]] = []
    for no, ul, g, k, p in spesifikasi:
        rows.append({
            "no": str(no),
            "ulangan": ul,
            "gangguan": g,
            "kipas": k,
            "pompa": p,
            "t_mulai_host": "0.0",
            "t_selesai_host": "6.0",
        })
    return rows


def test_aturan_koreksi_label_unit():
    rows = _baris_sintetis()

    # Mode sesudah koreksi: 12,13 dibuang; 5,6 (tanpa no-2) dan 14,15 (sumber dibuang) gugur.
    sesudah = data.terapkan_koreksi_label(rows, koreksi=True)
    nos_sesudah = [int(r["no"]) for r in sesudah]
    assert nos_sesudah == [7, 8, 9, 10, 11, 16]

    by_no = {int(r["no"]): r for r in sesudah}
    # no=7 menerima gangguan dari no=5 (normal)
    assert by_no[7]["gangguan"] == "normal"
    # no=8 menerima gangguan dari no=6 (kertas)
    assert by_no[8]["gangguan"] == "kertas menyentuh baling kipas"
    # no=9 menerima no=7 (ujung selang), namun pompa(no=9)=0 -> normal
    assert by_no[9]["gangguan"] == "normal"
    # no=10 menerima no=8 (benda logam jatuh)
    assert by_no[10]["gangguan"] == "benda logam jatuh di meja"

    # Mode sebelum koreksi: hanya 12,13 dibuang; label gangguan tidak digeser
    sebelum = data.terapkan_koreksi_label(rows, koreksi=False)
    nos_sebelum = [int(r["no"]) for r in sebelum]
    assert nos_sebelum == [5, 6, 7, 8, 9, 10, 11, 14, 15, 16]
    by_no_sbl = {int(r["no"]): r for r in sebelum}
    assert by_no_sbl[7]["gangguan"] == data.LABEL_SELANG
    assert by_no_sbl[9]["gangguan"] == "normal"


def test_aturan_selang_pompa_hidup_tetap_anomali():
    rows = [
        {"no": "1", "ulangan": "1", "gangguan": data.LABEL_SELANG, "kipas": "120", "pompa": "0"},
        {"no": "2", "ulangan": "1", "gangguan": data.LABEL_SELANG, "kipas": "120", "pompa": "200"},
        {"no": "3", "ulangan": "5", "gangguan": "normal", "kipas": "120", "pompa": "200"},
        {"no": "4", "ulangan": "5", "gangguan": "normal", "kipas": "120", "pompa": "0"},
    ]
    hasil = {int(r["no"]): r for r in data.terapkan_koreksi_label(rows, koreksi=True)}
    # no=3 menerima selang dari no=1 dengan pompa(no=3)=200 -> tetap anomali selang
    assert hasil[3]["gangguan"] == data.LABEL_SELANG
    # no=4 menerima selang dari no=2 dengan pompa(no=4)=0 -> menjadi normal
    assert hasil[4]["gangguan"] == "normal"


def test_sakelar_variabel_lingkungan(monkeypatch):
    monkeypatch.delenv(data.ENV_KOREKSI, raising=False)
    assert data.mode_koreksi_aktif() is True

    data.set_mode_koreksi(False)
    assert data.mode_koreksi_aktif() is False

    data.set_mode_koreksi(True)
    assert data.mode_koreksi_aktif() is True

    monkeypatch.setenv(data.ENV_KOREKSI, "tidak_valid")
    with pytest.raises(ValueError):
        data.mode_koreksi_aktif()


@pytest.mark.parametrize("koreksi", [True, False])
def test_tidak_ada_kebocoran_split_pada_data_primer(koreksi: bool):
    info = data.periksa_split(koreksi=koreksi)

    assert info["irisan_latih_val"] == []
    assert info["irisan_latih_uji"] == []
    assert info["irisan_val_uji"] == []

    set_latih = set(info["latih"])
    set_val = set(info["val"])
    set_uji = set(info["uji"])
    assert set_latih.isdisjoint(set_val)
    assert set_latih.isdisjoint(set_uji)
    assert set_val.isdisjoint(set_uji)

    # Uji wajib berada pada ulangan 2 dan 4 (tidak masuk latih atau val)
    assert info["uji"] == ["ulangan-2", "ulangan-4"]
    assert info["latih"] == ["ulangan-1", "ulangan-3"]
    assert info["val"] == ["ulangan-5"]


def test_jumlah_kondisi_dan_jendela_sesudah_koreksi():
    info = data.periksa_split(koreksi=True)
    assert info["kondisi_dipakai"] == 66
    assert info["kondisi_latih"] == {"total": 7, "normal": 7, "anomali": 0}
    assert info["kondisi_val"] == {"total": 14, "normal": 8, "anomali": 6}
    assert info["kondisi_uji"] == {"total": 24, "normal": 10, "anomali": 14}

    Xtr, ytr, Xva, yva, Xte, yte, detail = data._muat_detail(koreksi=True)
    assert Xtr.shape == (63, data.N_FRAME, data.N_MELS)
    assert Xva.shape == (126, data.N_FRAME, data.N_MELS)
    assert Xte.shape == (216, data.N_FRAME, data.N_MELS)

    assert np.unique(ytr).tolist() == [0]
    assert set(np.unique(yva).tolist()) == {0, 1}
    assert set(np.unique(yte).tolist()) == {0, 1}

    # Pastikan tidak ada satuan kondisi ('no') yang muncul di lebih dari satu split
    no_tr = {m["no"] for m in detail["meta_latih"]}
    no_va = {m["no"] for m in detail["meta_val"]}
    no_te = {m["no"] for m in detail["meta_uji"]}
    assert no_tr.isdisjoint(no_va)
    assert no_tr.isdisjoint(no_te)
    assert no_va.isdisjoint(no_te)

    # Normalisasi hanya memakai statistik data latih (mean~0, std~1 pada Xtr)
    assert np.all(np.isfinite(Xtr))
    assert np.all(np.isfinite(Xva))
    assert np.all(np.isfinite(Xte))
    assert np.allclose(Xtr.mean(axis=(0, 1)), 0.0, atol=1e-4)
    assert np.allclose(Xtr.std(axis=(0, 1)), 1.0, atol=1e-4)


def test_muat_segmen_dan_sakelar_ablation(monkeypatch):
    monkeypatch.setenv(data.ENV_KOREKSI, "1")
    Xtr1, ytr1, Xva1, yva1, _, _ = data.muat()
    Wtr1, wy1, Wva1, wyv1, _, _ = data.muat_segmen()

    assert len(Wtr1) == len(Xtr1) == 63
    assert len(Wva1) == len(Xva1) == 126
    assert Wtr1.shape[1] == data.SR
    assert np.array_equal(ytr1, wy1)
    assert np.array_equal(yva1, wyv1)

    # Sakelar sebelum koreksi via satu variabel lingkungan
    monkeypatch.setenv(data.ENV_KOREKSI, "0")
    Xtr0, ytr0, Xva0, yva0, _, _ = data.muat()
    assert Xtr0.shape == (72, data.N_FRAME, data.N_MELS)
    assert Xva0.shape == (135, data.N_FRAME, data.N_MELS)
    assert np.unique(ytr0).tolist() == [0]
    assert int((yva0 == 0).sum()) == 27
    assert int((yva0 == 1).sum()) == 108


def test_data_hash_terjaga():
    sidik = manifest.data_hash(f"split:{split.SEED_SPLIT}".encode())
    assert sidik == "c4949d6dc75b47c6c569dcdfc5812f3f"
