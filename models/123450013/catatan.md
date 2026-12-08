# Catatan model 123450013 — Autoencoder (`ae`)

Penulis: Azzahra Putri Kamilah (123450013)
Status: **Sprint 2 selesai pada data primer meja (`sesi-20261117-181631`)**, 3 seed (`1, 2, 3`), pencarian hyperparameter, dan ablation (termasuk *sebelum vs sesudah koreksi protokol*) tanpa menyentuh data uji (`--final`).

## Peran dan arsitektur

Mendeteksi anomali suara mesin (kipas dan pompa) dengan Autoencoder (AE) yang **dilatih hanya pada data normal**. Masukan: spektrogram log-mel 64 pita, 1 detik (`[N, 100, 64]`) dari `src.protokol.data.muat()` (48 kHz diturunkan ke 16 kHz, 1 detik pertama dibuang, jendela 1 detik hop 0,5 detik, dinormalisasi memakai statistik data latih saja).

- **Konfigurasi akhir Sprint 2 (`conv`, 266.193 parameter):** Autoencoder Konvolusional 2D atas tensor `[N, 1, 64, 100]` (`Conv2d` 1→16→32→64 `k=3, stride=2, padding=1` + ReLU → `Flatten` → `Dropout(0.1)` → `Linear(6656, 16)` → `Linear(16, 6656)` → 3 lapis `ConvTranspose2d` simetris kembali ke `[N, 1, 64, 100]`). Dipilih menggantikan MLP AE karena mempertahankan struktur waktu-frekuensi 2D dengan jumlah parameter **12,4× lebih ringkas** (266.193 vs 3.291.920) dan `val_auroc` lebih tinggi.
- **Varian pembanding (`mlp`, 3.291.920 parameter):** MLP simetris `6400 -> 256 -> bottleneck -> 256 -> 6400` (ReLU + Dropout).
- **Skor anomali & ambang:** Reconstruction error (MSE per jendela). Ambang klasifikasi biner (`pred_val.npy`) ditetapkan dari **persentil ke-95 skor reconstruction error data latih normal saja** (tanpa menyentuh data validasi maupun uji). Metrik utama `val_auroc` dihitung dari skor kontinu (`pred_val_skor.npy`) oleh `tools/nilai_auroc.py`.

## Data dan protokol Sprint 2

Mengikuti pembaruan protokol Sprint 2 (`src/protokol/data.py` & `src/protokol/PROTOKOL.md`):
- **Koreksi protokol aktif bawaan (`PROTOKOL_KOREKSI=1`):** (1) geser label `gangguan` `+2` (gangguan kondisi `no` diambil dari kondisi valid `no - 2`, mengeluarkan `no` 5, 6, 14, 15, 23, 24 yang tidak punya pasangan valid); (2) aturan `selang-pompa-mati = normal` (`ujung selang pompa terangkat dari air` saat `pompa=0` dilabeli `0`); (3) kondisi rusak Wi-Fi ESP32 (`no` 12, 13, 21, 22) dikeluarkan. Tersisa 66 kondisi valid.
- **Split per ulangan:**
  - **Latih (normal saja):** `ulangan-1` dan `ulangan-3` (7 kondisi normal = 63 jendela).
  - **Validasi:** `ulangan-5` (14 kondisi = 126 jendela: 8 normal / 72 jendela, 6 anomali / 54 jendela).
  - **Uji:** `ulangan-2` dan `ulangan-4` (24 kondisi = 216 jendela, **belum disentuh / tanpa `--final`**).
- **`data_hash` resmi:** `c4949d6dc75b47c6c569dcdfc5812f3f` (sama dengan `data/MANIFEST.json` dan `results/baseline/metrics.json`).

## Alasan optimizer

**Adam** (`lr=1e-3`, 30 epoch, batch 32) dipilih karena rekonstruksi spektrogram log-mel memiliki rentang gradien yang berbeda antar pita frekuensi rendah-tinggi serta antara lapisan konvolusi dan lapisan bottleneck linear. Laju belajar adaptif per parameter membuat MSE rekonstruksi data normal konvergen cepat (~3 detik pelatihan di CPU laptop) dalam anggaran komputasi tim.

## Regularisasi

1. **Bottleneck sempit (`16` dimensi laten)** membatasi kapasitas representasi sehingga AE hanya menghafal struktur bunyi normal.
2. **Weight decay (`1e-4`)** pada Adam untuk menahan pertumbuhan bobot lapisan proyeksi dan konvolusi pada data latih yang kecil (63 jendela normal).
3. **Dropout (`0.1`)** tepat sebelum proyeksi ke ruang laten (dan pada lapisan tersembunyi di varian MLP) agar model tidak menghafal jendela latih secara persis.
4. **Pelatihan murni kelas normal** tanpa data validasi/uji dalam pemilihan bobot maupun ambang keputusan.

## Pencarian hyperparameter (3 seed: `1, 2, 3`, protokol sesudah koreksi)

Semua percobaan dijalankan dengan `epoch=30`, `batch=32`, ambang persentil ke-95 data latih normal. Metrik dilaporkan sebagai **rerata ± simpangan baku** 3 seed (`val_auroc` per jendela, `cond_auroc` rata-rata skor per kondisi pada 14 kondisi validasi):

| Percobaan | Arsitektur | Bottleneck | LR | WD | Dropout | Param | `val_auroc` (jendela) | `cond_auroc` (14 kond.) | `val_acc` | `val_macro_f1` |
| --- | --- | --- | --- | --- | --- | ---: | --- | --- | --- | --- |
| MLP baseline | MLP 256-16-256 | 16 | 1e-3 | 0 | 0.0 | 3.291.920 | 0.7233 ± 0.0213 | 0.7500 ± 0.0000 | 0.6614 ± 0.0367 | 0.6481 ± 0.0264 |
| MLP bottleneck sempit | MLP 256-8-256 | 8 | 1e-3 | 0 | 0.0 | 3.287.816 | 0.7052 ± 0.0262 | 0.7500 ± 0.0000 | 0.7037 ± 0.0092 | 0.6611 ± 0.0080 |
| MLP bottleneck lebar | MLP 256-32-256 | 32 | 1e-3 | 0 | 0.0 | 3.300.128 | 0.7054 ± 0.0065 | 0.7500 ± 0.0000 | 0.4630 ± 0.0407 | 0.3956 ± 0.0931 |
| MLP + weight decay | MLP 256-16-256 | 16 | 1e-3 | 1e-4 | 0.0 | 3.291.920 | 0.7323 ± 0.0339 | 0.7500 ± 0.0000 | **0.7063 ± 0.0210** | **0.6941 ± 0.0234** |
| MLP + WD + Dropout | MLP 256-16-256 | 16 | 1e-3 | 1e-4 | 0.1 | 3.291.920 | 0.7090 ± 0.0037 | 0.7500 ± 0.0000 | 0.6984 ± 0.0238 | 0.6803 ± 0.0353 |
| MLP LR lebih kecil | MLP 256-16-256 | 16 | 5e-4 | 1e-4 | 0.0 | 3.291.920 | 0.7158 ± 0.0022 | 0.7500 ± 0.0000 | 0.6905 ± 0.0159 | 0.6720 ± 0.0257 |
| Conv2D AE bottleneck 8 | Conv2D AE | 8 | 1e-3 | 1e-4 | 0.1 | 159.689 | 0.7205 ± 0.0700 | 0.7500 ± 0.0000 | 0.7037 ± 0.0121 | 0.6596 ± 0.0104 |
| Conv2D AE LR 5e-4 | Conv2D AE | 16 | 5e-4 | 1e-4 | 0.1 | 266.193 | 0.7517 ± 0.0551 | 0.7500 ± 0.0000 | 0.7011 ± 0.0046 | 0.6573 ± 0.0014 |
| Conv2D AE tanpa reg. | Conv2D AE | 16 | 1e-3 | 0 | 0.0 | 266.193 | **0.7599 ± 0.0598** | 0.7500 ± 0.0000 | 0.7011 ± 0.0046 | 0.6573 ± 0.0014 |
| **Conv2D AE (akhir)** | **Conv2D AE** | **16** | **1e-3** | **1e-4** | **0.1** | **266.193** | **0.7576 ± 0.0652** | **0.7500 ± 0.0000** | **0.6984 ± 0.0079** | **0.6550 ± 0.0048** |

*Catatan pemilihan konfigurasi akhir:* `Conv2D AE (bottleneck=16, wd=1e-4, dropout=0.1)` dipilih sebagai bawaan `models/123450013/run.py` karena memberi `val_auroc` tertinggi dengan regularisasi eksplisit (`wd` + `dropout`) sekaligus memangkas parameter dari 3,29 juta menjadi 266 ribu.

## Ablation (3 seed per varian)

### 1. Ablation wajib: Sebelum vs Sesudah Koreksi Protokol (`--sebelum-koreksi` vs default)

| Model | Mode Protokol | `val_auroc` (jendela) | `cond_auroc` | `val_acc` | `val_macro_f1` |
| --- | --- | --- | --- | --- | --- |
| MLP AE (`bn=16, wd=0, drop=0`) | Sebelum koreksi (`PROTOKOL_KOREKSI=0`) | 0.5441 ± 0.0320 | 0.5741 ± 0.0321 | 0.2370 ± 0.0074 | 0.2232 ± 0.0091 |
| MLP AE (`bn=16, wd=0, drop=0`) | Sesudah koreksi (`PROTOKOL_KOREKSI=1`) | **0.7233 ± 0.0213** | **0.7500 ± 0.0000** | **0.6614 ± 0.0367** | **0.6481 ± 0.0264** |
| Conv2D AE (`bn=16, wd=1e-4, drop=0.1`) | Sebelum koreksi (`PROTOKOL_KOREKSI=0`) | 0.5450 ± 0.0021 | 0.5833 ± 0.0278 | 0.2296 ± 0.0000 | 0.2116 ± 0.0043 |
| Conv2D AE (`bn=16, wd=1e-4, drop=0.1`) | Sesudah koreksi (`PROTOKOL_KOREKSI=1`) | **0.7576 ± 0.0652** | **0.7500 ± 0.0000** | **0.6984 ± 0.0079** | **0.6550 ± 0.0048** |

**Temuan:** Tanpa koreksi label `+2` dan aturan `selang-pompa-mati = normal`, baik MLP AE maupun Conv2D AE hanya berada di sekitar tebakan acak (`val_auroc ~0,545`). Setelah koreksi protokol diterapkan lewat satu sakelar, kedua arsitektur melonjak ke `val_auroc` **0,723–0,758** dan `cond_auroc` **0,7500** (+0,18 s.d. +0,21 AUROC), membuktikan bahwa kegagalan awal disebabkan oleh ketidaksinkronan label terhadap audio.

### 2. Ablation Arsitektur & Bottleneck (pada protokol sesudah koreksi)
- **MLP AE vs Conv2D AE (pada `bn=16, wd=1e-4, drop=0.1`):** Conv2D AE menaikkan `val_auroc` dari `0.7090 ± 0.0037` (MLP) menjadi **`0.7576 ± 0.0652`** dengan jumlah parameter **12,4× lebih kecil** (266.193 vs 3.291.920).
- **Ukuran bottleneck pada Conv2D AE (`8` vs `16`):** `bottleneck=16` (`0.7576 ± 0.0652`) lebih baik daripada `bottleneck=8` (`0.7205 ± 0.0700`) karena 8 dimensi terlalu sempit untuk merekonstruksi variasi bunyi normal kipas/pompa (`kipas=120/220`, `pompa=0/200`). Pada MLP, `bottleneck=32` justru menjatuhkan `val_acc` (`0.4630`) akibat *overfitting* rekonstruksi normal pada ambang persentil ke-95.
- **Regularisasi pada MLP AE (`bn=16`):** Menambah `wd=1e-4` meningkatkan `val_auroc` (`0.7233 → 0.7323`), `val_acc` (`0.6614 → 0.7063`), dan `val_macro_f1` (`0.6481 → 0.6941`).

## Hasil konfigurasi akhir (3 seed) & perbandingan dengan pembanding tim

Perintah reproduksi:
```bash
python models/123450013/run.py --seed 1 --contoh-inferensi
python models/123450013/run.py --seed 2
python models/123450013/run.py --seed 3
```

| Seed | `val_auroc` (jendela) | `cond_auroc` (14 kond.) | `val_acc` | `val_macro_f1` | Ambang p95 latih | Durasi total (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.793981 | 0.750000 | 0.698413 | 0.656528 | 1.20739 | ~18 |
| 2 | 0.796553 | 0.750000 | 0.690476 | 0.649676 | 1.15338 | ~18 |
| 3 | 0.682356 | 0.750000 | 0.706349 | 0.658886 | 1.34521 | 10.0 |
| **Rerata ± sb (AE)** | **0.7576 ± 0.0652** | **0.7500 ± 0.0000** | **0.6984 ± 0.0079** | **0.6550 ± 0.0048** | — | — |
| Pembanding `baseline` (IForest MFCC, seed 1) | 0.688014 | — | 0.682540 | 0.633721 | — | 1.0 |

*(Berkas `results/123450013/metrics.json` dan `auroc.json` menyimpan keluaran seed terakhir yaitu seed 3 dengan `n_val = 126`, `n_test = 0`, `data_hash = c4949d6dc75b47c6c569dcdfc5812f3f`.)*

### Rincian AUROC per jenis gangguan (3 seed pada `ulangan-5`)

| Jenis gangguan (vs 8 kondisi `normal`) | `val_auroc` (per jendela) | `cond_auroc` (per kondisi) |
| --- | --- | --- |
| `ujung selang pompa terangkat dari air` (`pompa=200`) | 0.8853 ± 0.0147 | 0.7500 ± 0.0000 |
| `benda logam jatuh di meja` | 0.7250 ± 0.0545 | 0.7500 ± 0.0000 |
| `kertas menyentuh baling kipas` | **0.6003 ± 0.2568** | 0.7500 ± 0.0000 |

### Analisis kesalahan & keterbatasan data
- **Mengapa `cond_auroc` konsisten `0.7500`:** Dari 14 kondisi validasi (`ulangan-5`), 6 kondisi `normal` (`no=11, 19, 47, 8, 65, 41`) memiliki skor rendah (`0,68–1,01`), seluruh 6 kondisi anomali berada di atasnya (`1,39–3,95`), namun **2 kondisi berlabel `normal` (`no=69` dan `no=56`)** mendapat skor tinggi (`6,50` dan `11,73`). Pengecekan sinyal menunjukkan `no=56` dan `no=69` memang memiliki energi frekuensi tinggi (`>2 kHz`) yang besar pada rekaman aslinya sehingga berperilaku seperti anomali gesekan kertas.
- **Mengapa `kertas` paling sulit di tingkat jendela:** Pada `ulangan-5` hanya terdapat 1 kondisi `kertas` (`no=40`), dengan gesekan kertas dominan muncul di sebagian kecil jendela (`1/9` jendela melonjak ke `28,53`, sisanya mirip normal), sehingga `val_auroc` per jendela untuk `kertas` sangat peka terhadap bobot inisialisasi seed (seed 1: `0.7392`, seed 2: `0.7577`, seed 3: `0.3040`) — sementara secara rata-rata per kondisi, `no=40` selalu menduduki peringkat tertinggi di antara semua anomali.
- **Batas data:** Jumlah validasi hanya 14 kondisi (`ulangan-5`) dan latih normal hanya 7 kondisi (63 jendela); tidak ada pengambilan data ulang pada Sprint 2.

## Contoh inferensi (validasi `ulangan-5`, seed 1, tanpa menyentuh uji)

Dijalankan lewat `python models/123450013/run.py --seed 1 --contoh-inferensi` dengan ambang persentil ke-95 dari data latih normal (`ambang_latih = 1.20739`):

| Kasus | `no` kondisi (setelan) | Label protokol | Skor MSE rata-rata | Skor MSE maks (9 jendela) | Jendela > ambang | Prediksi kondisi |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `normal` | `no=11` (`kipas=220, pompa=0`) | `0` (normal) | 0.6775 | 0.7684 | 0/9 | `0` (normal) |
| `sendok` (`benda logam jatuh di meja`) | `no=31` (`kipas=120, pompa=200`) | `1` (anomali) | 3.3412 | 11.0375 | 3/9 | `1` (anomali) |
| `selang` (`ujung selang pompa terangkat dari air`) | `no=71` (`kipas=220, pompa=200`) | `1` (anomali) | 1.5995 | 3.0455 | 7/9 | `1` (anomali) |
| `kertas` (`kertas menyentuh baling kipas`) | `no=40` (`kipas=120, pompa=0`) | `1` (anomali) | 3.9495 | 28.5290 | 1/9 | `1` (anomali) |

- Pola mekanistik terlihat jelas: `normal` stabil rendah di semua `0/9` jendela; `sendok` memuncak tajam sesaat pada `3/9` jendela benturan; `selang` bertahan tinggi hampir sepanjang durasi (`7/9` jendela); `kertas` memuncak ekstrem (`28,53`) hanya pada `1/9` jendela saat karton menyentuh baling kipas.
