# Protokol evaluasi tim 14 - Deteksi anomali suara mesin (Sprint 2)

Protokol ini memakai data primer rekaman meja uji nyata tim 14 (`sesi-20261117-181631`, folder `data/sesi_primer/`, tanpa pengambilan data ulang).

| Butir | Isi |
| --- | --- |
| Kasus | Deteksi anomali suara mesin (kipas dan pompa) |
| Sumber dataset | `data/sesi_primer/` (rekaman meja nyata `sesi-20261117-181631`, `simulasi=false`, 2026-11-17 18:16:31; lihat `data/MANIFEST.json` & `data/CATATAN-SESI.md`) |
| Jenis tugas | klasifikasi biner: `0` normal, `1` anomali |
| Target / label | `0` = bunyi `normal` (termasuk `ujung selang pompa terangkat dari air` saat `pompa=0`), `1` = gangguan aktif (`kertas menyentuh baling kipas`, `benda logam jatuh di meja`, atau `ujung selang pompa terangkat dari air` saat `pompa=200`) |
| Koreksi label Sprint 2 | (1) Geser label `gangguan` sebesar `+2` (`gangguan` kondisi `no` diambil dari kondisi valid `no - 2`, sedangkan `no` 5, 6, 14, 15, 23, 24 tanpa pasangan `no - 2` yang valid dikeluarkan); (2) aturan `selang-pompa-mati = normal` (`pompa == 0` -> `0`) |
| Sakelar ablation protokol | `PROTOKOL_KOREKSI=1` (bawaan, sesudah koreksi) vs `PROTOKOL_KOREKSI=0` (sebelum koreksi) di `src/protokol/data.py` |
| Ukuran data latih / validasi / uji | **Sesudah koreksi:** 63 / 126 / 216 jendela (7 kondisi normal / 14 kondisi [8 normal, 6 anomali] / 24 kondisi [10 normal, 14 anomali]); total 66 kondisi valid dari 76 terekam (`no` 12, 13, 21, 22 dikeluarkan karena putus Wi-Fi ESP32; `no` 5, 6, 14, 15, 23, 24 dikeluarkan karena tidak memiliki pasangan `no - 2` yang valid) |
| Cara split | per `ulangan`, bukan per jendela: latih `ulangan-1` dan `ulangan-3` (hanya normal); validasi `ulangan-5` (14 kondisi); uji `ulangan-2` dan `ulangan-4` (24 kondisi, tidak disentuh hingga evaluasi akhir) |
| Pemeriksaan kebocoran | `python -m src.protokol.data` dan `python -m pytest` memverifikasi tidak ada ulangan maupun nomor kondisi `no` yang muncul di dua split sekaligus |
| Metrik utama untuk komparasi | AUROC biner pada validasi (per jendela via `tools/nilai_auroc.py`, serta evaluasi per kondisi pada analisis tim); ambang keputusan biner hanya diturunkan dari data latih |
| Pembanding non-DL tim | Isolation Forest pada MFCC (`tools/pembanding_iforest.py`, `results/baseline/`) |
| Praproses yang sama untuk semua model | WAV 48 kHz mono diturunkan ke 16 kHz dengan filter FIR anti-aliasing (rasio 3:1); buang 1 detik pertama setiap kondisi (tersisa 5 detik); jendela 1 detik dengan hop 0,5 detik (9 jendela/kondisi); log-mel 64 pita, 100 bingkai; normalisasi memakai rata-rata dan simpangan baku data latih saja |
| Anggaran komputasi per run | <= 20 menit CPU laptop |
| Evaluasi data uji | sekali, oleh Penjaga Data, pada sprint terakhir (`--final`) pada `ulangan-2` dan `ulangan-4` |
| `data_hash` data primer | `c4949d6dc75b47c6c569dcdfc5812f3f` (dipertahankan dari `data/MANIFEST.json` + `split:2026`, tidak diubah) |

## Perubahan dari Sprint 1 ke Sprint 2

1. **Koreksi geser label gangguan (`+2`):** Pada data meja Sprint 1, label kolom `gangguan` bergeser dua kondisi terhadap rekaman audio sehingga kondisi `no` sebenarnya mengalami gangguan dari kondisi valid `no - 2` (sementara kolom `kipas`, `pompa`, `ulangan`, dan stempel waktu tetap milik kondisi `no`). Kondisi yang tidak memiliki sumber `no - 2` yang valid (`no` 5, 6 karena 1–4 terlewat; serta `no` 14, 15, 23, 24 karena 12, 13, 21, 22 rusak akibat putus Wi-Fi ESP32) dikeluarkan, menyisakan **66 kondisi** valid.
2. **Aturan `selang-pompa-mati = normal`:** Kondisi dengan gangguan `ujung selang pompa terangkat dari air` saat `pompa = 0` tidak menghasilkan anomali suara pompa sehingga dilabeli ulang menjadi `normal` (`0`).
3. **Pembaruan split per ulangan:** Data uji ditempatkan pada **`ulangan-2` dan `ulangan-4`** (24 kondisi, belum disentuh hingga evaluasi `--final`), validasi pada **`ulangan-5`** (14 kondisi: 8 normal, 6 anomali, mencakup seluruh 3 jenis gangguan), dan pelatihan (normal-only) pada **`ulangan-1` dan `ulangan-3`** (7 kondisi normal = 63 jendela).
4. **Sakelar *sebelum vs sesudah koreksi*:** `src/protokol/data.py` mendukung sakelar tunggal `PROTOKOL_KOREKSI=0` (atau argumen `koreksi=False`) untuk menonaktifkan geser `+2` dan aturan `selang-pompa-mati = normal` dengan pembagian ulangan yang sama (`1, 3` / `5` / `2, 4`) agar *ablation* sebelum vs sesudah koreksi dapat dijalankan oleh semua jalur tanpa menyentuh data uji.
5. **Uji otomatis `pytest`:** Ditambahkan `tests/test_protokol.py` untuk menguji aturan koreksi, sakelar *ablation*, bentuk jendela/normalisasi, `data_hash`, dan jaminan nol kebocoran kondisi antar-split.

## Catatan split

`split.indeks` dari starter tidak dipakai karena pemisahan dilakukan per `ulangan`. Split acak per jendela dapat membuat potongan dari kondisi yang sama muncul di latih dan uji. Pemeriksaan irisan kondisi dijalankan oleh `python -m src.protokol.data` dan diuji otomatis oleh `python -m pytest`.

## Keterbatasan pemisahan dan mutu data

- Seluruh `ulangan` 1–5 berada pada `blok` 1 di `label.csv` dan berasal dari satu sesi pengambilan data (`sesi-20261117-181631`); tidak ada pengambilan data ulang pada Sprint 2.
- Data validasi (`ulangan-5`) hanya terdiri atas **14 kondisi** (8 normal, 6 anomali), sehingga peringkat antar-model bisa kurang stabil dan kelas `kertas menyentuh baling kipas` menjadi jenis gangguan tersulit.
- Data latih normal-only (`ulangan-1` dan `ulangan-3`) berjumlah **7 kondisi** (63 jendela), karena `no=14` gugur akibat sumber `no=12` dikeluarkan dan `ulangan-3` hanya menyisakan 1 kondisi normal dari aturan `selang-pompa-mati = normal`.
- Keterbatasan fisik potongan awal (pembuangan 1 detik pertama sesuai protokol pada `no` 14, 62, 64) dan *clipping* pada sebagian kondisi tetap dicatat di laporan sesuai temuan `data/CATATAN-SESI.md`.

## Catatan metrik & ambang

`src/common/evaluate.py` adalah milik starter dan tidak diubah. Penilai itu menulis akurasi dan macro-F1 ke `results/<nim>/metrics.json` beserta `data_hash`. AUROC biner dihitung terpisah oleh `tools/nilai_auroc.py` dari `results/<nim>/pred_val_skor.npy` dan ditulis ke `results/<nim>/auroc.json`. Setiap model wajib menentukan ambang keputusan biner **hanya dari data latih** tanpa melihat data validasi maupun uji.

## Catatan data primer meja

- Sesi `sesi-20261117-181631` merupakan lanjutan dari sesi 186 mulai kondisi `no=5` sampai `no=80` (kondisi 1–4 dilewati, total 76 kondisi terekam).
- Empat kondisi (`no=12, 13, 21, 22`) dikeluarkan karena sambungan Wi-Fi ESP32 terputus dan mematikan/mengacaukan aktuator (terverifikasi pada `log.txt`, `aktuator.csv`, dan `daya.csv`; rincian lengkap ada di `data/CATATAN-SESI.md`).
- Audio direkam pada laju asli mikrofon USB 48 kHz (`audio-0001.wav`..`audio-0009.wav`; delapan berkas pertama masing-masing ~60 detik dan berkas terakhir 15,29 detik) lalu diselaraskan menggunakan stempel waktu `t_mulai_host` dan `t_selesai_host` di `label.csv` dan `audio_index.csv` sebelum diturunkan ke 16 kHz.
- Setiap anggota mengekstrak zip yang berisi hasil download dan memasukkannya ke folder `data/sesi_primer/` (diabaikan oleh `.gitignore`) agar memperoleh `data_hash = c4949d6dc75b47c6c569dcdfc5812f3f` yang identik.