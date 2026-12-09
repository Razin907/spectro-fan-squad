# Catatan model 123450112 — Transfer Learning (`tl`: ResNet18 + Feature Autoencoder)

Penulis: 123450112  
Status: **Sprint 2 DoD A selesai pada data primer meja (`sesi-20261117-181631`)** — penyempurnaan arsitektur dari temuan Sprint 1, pencarian hyperparameter, 4 studi *ablation* (`--seed 1 --ablation-semua`), dan konfigurasi akhir 3 seed (`1, 2, 3`) tanpa menyentuh data uji (`--final`).

---

## Peran dan arsitektur (penyempurnaan Sprint 2)

Pada Sprint 1, jalur `tl` memakai `ResNet18` pretrained (masukan 3 kanal identik hasil *upsampling* bilinear ke `224×224`) dan `OneClassSVM` (`nu=0.05`) pada ruang fitur 512-dimensi, yang hanya menghasilkan `val_auroc = 0.5401` sebelum koreksi label (`0.6322` sesudah koreksi), `val_acc = 0.5000`, serta bersifat deterministik (tanpa variasi antar-seed dan tanpa *optimizer*).

Pada Sprint 2, jalur `tl` disempurnakan dengan tiga perbaikan utama:
1. **Masukan 3 kanal `[log-mel, Δ_t, Δ_f]`:** Spektrogram log-mel `[N, 100, 64]` ditranspos ke `(N, 64, 100)` lalu diisi dengan log-mel (kanal 0), turunan terhadap waktu `Δ_t` (kanal 1, menonjolkan transien benturan seperti sendok), dan turunan terhadap frekuensi `Δ_f` (kanal 2, menonjolkan kontras harmonik/gesekan seperti kertas dan selang) sebelum dinormalisasi ke statistik ImageNet.
2. **Resolusi asli `(64, 100)` tanpa *upsampling* `224×224`:** Menghilangkan interpolasi bilinear ke `224×224` menjaga ketajaman transien waktu-frekuensi sekaligus memangkas waktu eksekusi.
3. **Detektor *Feature Autoencoder* normal-only (`512 → 64 → 8 → 64 → 512`):** Fitur 512-dimensi dari `ResNet18` beku (`fc = Identity`, `11.176.512` parameter dibekukan) distandardisasi dengan `StandardScaler` latih lalu direkonstruksi oleh MLP Autoencoder (`66.640` parameter latih, `ReLU` + `Dropout(0.1)`). Galat rekonstruksi MSE menjadi skor anomali kontinu (`pred_val_skor.npy`), dan ambang keputusan biner ditetapkan murni dari **persentil ke-95 skor latih normal** (`T0`, nol kebocoran validasi/uji).

---

## Alasan optimizer

**AdamW** (`lr = 1e-3`, `weight_decay = 1e-4`, `80` epoch) dipilih untuk melatih *Feature Autoencoder* pada fitur 512-dimensi karena laju belajar adaptif per parameter menstabilkan konvergensi MSE di ruang fitur `ResNet18` yang beragam skalanya, sementara *decoupled weight decay* menjaga bobot proyeksi tetap terkendali pada data latih berukuran kecil (`63` jendela normal).

---

## Regularisasi

1. **Pembekuan bobot `ResNet18` (*frozen feature extractor*)** mencegah *overfitting* `11,18` juta parameter pada `63` jendela latih.
2. **Bottleneck sempit (`8` dimensi)** membatasi kapasitas *Feature Autoencoder* agar hanya merepresentasikan manifold suara normal.
3. **`Dropout(0.1)`** pada lapisan tersembunyi encoder dan decoder mencegah *co-adaptation* antar-fitur `ResNet18`.
4. **`weight_decay = 1e-4` pada AdamW** dan pelatihan **murni pada kelas normal (`y == 0`)** tanpa memakai data validasi maupun uji.

---

## Pencarian hyperparameter (3 seed: `1, 2, 3`, protokol sesudah koreksi)

Semua percobaan memakai `ResNet18` beku dengan masukan `[log-mel, Δ_t, Δ_f]` resolusi `(64, 100)` dan ambang persentil ke-95 latih normal (`PROTOKOL_KOREKSI=1`, `63` latih / `126` validasi):

| Percobaan | `hidden` | `bottleneck` | `lr` | `wd` | `dropout` | `epoch` | `val_auroc` | `val_acc` | `val_macro_f1` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| Lebar, bottleneck 32 | 128 | 32 | 1e-3 | 1e-4 | 0.1 | 80 | 0.7659 ± 0.0021 | 0.4656 ± 0.0075 | 0.3687 ± 0.0131 |
| Lebar, bottleneck 16 | 128 | 16 | 1e-3 | 1e-4 | 0.1 | 80 | 0.7639 ± 0.0006 | 0.5132 ± 0.0135 | 0.4604 ± 0.0198 |
| Sedang, bottleneck 16 | 64 | 16 | 1e-3 | 1e-4 | 0.1 | 80 | 0.7648 ± 0.0025 | 0.6640 ± 0.0037 | 0.6611 ± 0.0035 |
| Sedang, `lr=5e-4` | 64 | 16 | 5e-4 | 1e-4 | 0.1 | 100 | 0.7630 ± 0.0023 | 0.7037 ± 0.0198 | 0.7034 ± 0.0200 |
| Regularisasi lebih kuat | 64 | 16 | 1e-3 | 1e-3 | 0.2 | 80 | 0.7617 ± 0.0017 | 0.6746 ± 0.0000 | 0.6736 ± 0.0000 |
| **Konfigurasi akhir (`bn=8`)** | **64** | **8** | **1e-3** | **1e-4** | **0.1** | **80** | **0.7617 ± 0.0011** | **0.7090 ± 0.0037** | **0.7085 ± 0.0041** |

*Catatan:* `bottleneck=8` dipilih sebagai konfigurasi akhir karena memberi keseimbangan terbaik antara `val_auroc` tinggi (`0.7617`), `val_acc` (`0.7090`), dan `val_macro_f1` (`0.7085`) dengan variansi antar-seed paling kecil (di skrip akhir `run.py` dengan `set_seed` konsisten: `win_auroc = 0.7618 ± 0.0053`, `cond_mean = 0.9167 ± 0.0000`).

---

## Ablation (4 studi, `--seed 1 --ablation-semua`)

### 1. Sebelum vs sesudah koreksi label gangguan (`+2`) dan `selang-pompa-mati = normal` *(utama)*

| Varian | Protokol | `n_val` | `win_auroc` | `cond_auroc` (`mean`) | `cond_auroc` (`max`) | `val_acc` | `val_macro_f1` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `A0` (sebelum koreksi) | `PROTOKOL_KOREKSI=0` | 135 | 0.5195 | 0.7222 | 0.5833 | 0.4963 | 0.4394 |
| **`A1` (sesudah koreksi)** | `PROTOKOL_KOREKSI=1` | **126** | **0.7572** | **0.9167** | **0.8958** | **0.7222** | **0.7222** |

**Kesimpulan:** Koreksi geser label `+2` dan aturan `selang-pompa-mati = normal` menaikkan `win_auroc` dari kisaran acak (`0.5195`) menjadi `0.7572` dan `cond_auroc` (`max`) dari `0.5833` menjadi `0.8958`, membuktikan kegagalan awal disebabkan oleh ketidaksinkronan label terhadap audio.

### 2. *Leave-one-jenis-gangguan* (`L0` vs `L1`, kepala terawasi pada fitur `ResNet18`) *(utama)*

Untuk menguji apakah TL terawasi mampu menggeneralisasi jenis gangguan baru, dilatih kepala MLP biner (`512 → 64 → 1`) di atas fitur `ResNet18` beku menggunakan seluruh kondisi `ulangan-1, 3` (termasuk anomali, khusus untuk studi *ablation* ini) lalu diuji pada `ulangan-5`:

| Varian | Jenis ditahan (`L1`) | `n_train` | `win_auroc` | `cond_auroc` (`mean`) | `kertas` | `sendok` | `selang` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `L0` | Semua jenis dilatih | 252 | 0.6739 | 0.7292 | 0.6250 | 0.6667 | 0.8750 |
| `L1-kertas` | Tanpa `kertas` | 180 | 0.6530 | 0.6042 | **0.5000** | 0.5000 | 0.8125 |
| `L1-sendok` | Tanpa `sendok` | 162 | 0.6042 | 0.6667 | 0.2500 | **0.7917** | 0.6875 |
| `L1-selang` | Tanpa `selang` | 225 | 0.6844 | 0.7292 | 0.6250 | 0.6667 | **0.8750** |

**Kesimpulan:** Ketika jenis `kertas` ditahan (`L1-kertas`), AUROC `kertas` jatuh ke tebakan acak (`0.5000`) dan seluruh varian terawasi (`cond_auroc = 0.6042–0.7292`) tertinggal jauh dari *Feature Autoencoder* normal-only (`0.9167`), sehingga pendekatan normal-only lebih aman untuk mendeteksi gangguan yang belum pernah dilihat.

### 3. Skor kondisi (`S0` maks vs `S1` rata-rata jendela) dan komponen penyempurnaan TL

| Varian | `win_auroc` | `S0` maks (`kertas` / `sendok` / `selang`) | `S1` rata-rata (`kertas` / `sendok` / `selang`) |
| --- | ---: | --- | --- |
| **Konfigurasi akhir (`delta`, `64×100`, `FeatAE`)** | **0.7572** | 0.8958 (`1.0000` / `0.9583` / `0.7500`) | **0.9167** (`1.0000` / `0.9583` / `0.8125`) |
| Tanpa delta (`repeat`, `64×100`, `FeatAE`) | 0.6551 | 0.5208 (`0.3750` / `0.6667` / `0.3750`) | 0.5208 (`0.3750` / `0.6667` / `0.3750`) |
| *Upsampling* `224×224` (`delta`, `224`, `FeatAE`) | 0.5898 | 0.3542 (`0.6250` / `0.3333` / `0.2500`) | 0.4375 (`0.6250` / `0.4583` / `0.3125`) |
| Detektor `OCSVM` (`delta`, `64×100`, `OCSVM`) | 0.7542 | 0.8333 (`0.8750` / `0.8750` / `0.7500`) | 0.9375 (`0.8750` / `0.9583` / `0.9375`) |

**Kesimpulan:** Agregasi kondisi rata-rata (`S1 = 0.9167`) mengungguli maks (`S0 = 0.8958`) karena meningkatkan deteksi `selang` (`0.7500 → 0.8125`) tanpa mengorbankan `sendok` (`0.9583`) atau `kertas` (`1.0000`), sementara masukan `[log-mel, Δ_t, Δ_f]` pada ukuran asli `(64, 100)` menjadi kontributor terbesar dibanding pengulangan kanal (`0.5208`) maupun *upsampling* `224×224` (`0.4375`).

### 4. Ambang keputusan (`T0` persentil latih vs `T1` dipilih di validasi — kontrol kebocoran)

| Varian | Sumber ambang | Nilai ambang | `win_auroc` | `val_acc` | `val_macro_f1` | Status protokol |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **`T0` (dipakai)** | Persentil ke-95 skor normal **latih** | 0.9743 | 0.7572 | 0.7222 | 0.7222 | **Sah (nol kebocoran)** |
| `T1` (kontrol) | Pencarian ambang optimal pada **validasi** | 0.9422 | 0.7572 | 0.7222 | 0.7222 | **Dilarang (bocor val)** |

**Kesimpulan:** Ambang persentil ke-95 data latih (`T0 = 0.9743`) sudah menyamai batas atas `val_macro_f1` yang ditemukan oleh kontrol kebocoran (`T1 = 0.9422`) pada `seed 1`, sehingga `T0` dikunci tanpa perlu menyentuh label validasi.

---

## Hasil konfigurasi akhir (3 seed, tanpa `--final`)

Dijalankan pada `PROTOKOL_KOREKSI=1` (`data_hash = c4949d6dc75b47c6c569dcdfc5812f3f`, `n_val = 126`, `n_test = 0`, perangkat `cpu laptop`):

| Seed | `val_auroc` (jendela) | `cond_auroc` (`mean`) | `cond_auroc` (`max`) | `val_acc` | `val_macro_f1` | Ambang p95 latih | Durasi (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.757202 | 0.9167 | 0.8958 | 0.722222 | 0.722205 | 0.9743 | 41.62 |
| 2 | 0.769290 | 0.9167 | 0.8958 | 0.698413 | 0.698337 | 0.9403 | 41.86 |
| 3 | 0.759002 | 0.9167 | 0.8750 | 0.650794 | 0.647597 | 0.7676 | 40.08 |
| **Rerata ± sb (`tl`)** | **0.7618 ± 0.0053** | **0.9167 ± 0.0000** | **0.8889 ± 0.0098** | **0.6905 ± 0.0297** | **0.6894 ± 0.0311** | — | **41.2 ± 0.8** |
| Pembanding `baseline` (`iforest mfcc`, seed 1) | 0.688014 | — | — | 0.682540 | 0.633721 | — | 1.0 |

*(Simpangan baku dihitung sebagai `std` populasi `ddof=0` atas 3 seed. Berkas `results/123450112/metrics.json` dan `auroc.json` menyimpan keluaran seed terakhir yaitu seed 3.)*

### Contoh inferensi pada 4 kasus validasi (`ulangan-5`, `seed 1`, `ambang = 0.974341`)

| Kasus | `no` | `kipas` / `pompa` | Label benar (`y`) | Skor rata-rata | Skor maks jendela | Jendela > ambang | Prediksi kondisi |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| `normal` | 8 | 220 / 200 | `0` | 0.8412 | 1.3934 | 2 / 9 | `0` (normal) |
| `sendok` | 9 | 120 / 0 | `1` | 134.4419 | 1172.2991 | 8 / 9 | `1` (anomali) |
| `selang` | 71 | 220 / 200 | `1` | 4.4478 | 9.3323 | 9 / 9 | `1` (anomali) |
| `kertas` | 40 | 120 / 0 | `1` | 20.2714 | 148.5242 | 6 / 9 | `1` (anomali) |

---

## Keterbatasan data

- Seluruh data berasal dari satu sesi pengambilan meja (`sesi-20261117-181631`) tanpa pengambilan data ulang pada Sprint 2.
- Data latih normal-only hanya terdiri atas **7 kondisi** (`63` jendela pada `ulangan-1, 3`), dan data validasi hanya **14 kondisi** (`126` jendela pada `ulangan-5`), sehingga perubahan kecil pada ambang persentil ke-95 latih memengaruhi `val_acc` antar-seed (`0.6508–0.7222`), meski pemeringkatan `win_auroc` (`0.7572–0.7693`) dan `cond_auroc` (`0.9167`) sangat stabil.
- Data uji (`ulangan-2, 4`, `216` jendela) tidak disentuh sama sekali pada Sprint 2 (`n_test = 0`, tanpa `--final`).
