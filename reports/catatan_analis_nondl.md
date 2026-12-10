# Catatan Analis — Pembanding Non-DL (`baseline`: Isolation Forest pada MFCC)

Status: **Sprint 2 DoD A selesai pada protokol terkoreksi** (`PROTOKOL_KOREKSI=1`, `data_hash = c4949d6dc75b47c6c569dcdfc5812f3f`, 2 *ablation* pada `seed 1` + 3 seed `1, 2, 3` pada konfigurasi akhir, tanpa `--final`).

---

## Peran pembanding non-DL

Skrip [`tools/pembanding_iforest.py`](../tools/pembanding_iforest.py) menjalankan **Isolation Forest** (`n_estimators=200`, `contamination=0.05`) di atas ringkasan statistik per jendela 1 detik (`mean` dan `std` dari 13 MFCC + delta orde pertama = **52 fitur**, distandardisasi dengan `StandardScaler` latih normal saja). Pembanding ini memakai potongan audio dan pemisahan `ulangan` yang persis sama dengan jalur DL (`src.protokol.data.muat_segmen()`) dan menjadi **batas bawah resmi** tim pada validasi `ulangan-5` (`126` jendela / `14` kondisi).

---

## Ablation Non-DL (`--seed 1 --ablation-semua`)

### 1. Sebelum vs sesudah koreksi label gangguan (`+2`) dan `selang-pompa-mati = normal` (`A0` vs `A1`)

| Varian | Protokol | `n_val` | `win_auroc` | `cond_mean` (`kertas` / `sendok` / `selang`) | `cond_max` | `val_acc` | `val_macro_f1` |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| `A0` (sebelum koreksi) | `PROTOKOL_KOREKSI=0` | 135 | 0.4630 | 0.3889 (`0.2500` / `0.4167` / `0.5000`) | 0.5000 | 0.2296 | 0.2066 |
| **`A1` (sesudah koreksi)** | `PROTOKOL_KOREKSI=1` | **126** | **0.6880** | **0.8958** (`0.6250` / `0.9167` / `1.0000`) | **0.7917** | **0.6825** | **0.6337** |

**Kesimpulan:** Koreksi label `+2` dan aturan `selang-pompa-mati = normal` mengangkat pembanding non-DL dari di bawah tebakan acak (`win_auroc = 0.4630`, `cond_mean = 0.3889`) ke `win_auroc = 0.6880` dan `cond_mean = 0.8958` (+0,225 jendela / +0,507 kondisi), menegaskan bahwa kendala utama Sprint 1 adalah pergeseran label.

### 2. Ablation fitur akustik (`MFCC + Delta` vs `MFCC tanpa Delta` vs `Log-Mel mean+std`)

| Varian fitur | Jumlah fitur | `win_auroc` | `S1` rata-rata (`kertas` / `sendok` / `selang`) | `S0` maks (`kertas` / `sendok` / `selang`) | `val_acc` | `val_macro_f1` |
| --- | ---: | ---: | --- | --- | ---: | ---: |
| **`MFCC + Delta` (konfigurasi resmi)** | **52** | 0.6880 | 0.8958 (`0.6250` / `0.9167` / `1.0000`) | **0.7917** (`0.8750` / `0.7500` / `0.8125`) | 0.6825 | 0.6337 |
| `MFCC tanpa Delta` | 26 | 0.7158 | 0.8750 (`0.6250` / `0.8750` / `1.0000`) | 0.7500 (`0.7500` / `0.7500` / `0.7500`) | 0.6825 | 0.6385 |
| `Log-Mel mean+std` | 128 | **0.7320** | **0.9583** (`0.7500` / `1.0000` / `1.0000`) | 0.7500 (`0.7500` / `0.7500` / `0.7500`) | **0.6905** | **0.6452** |

**Kesimpulan:** Menambah `Delta` pada MFCC meningkatkan pemisahan kondisi (`0.8750 → 0.8958`) terutama pada `sendok` (`0.8750 → 0.9167`) dan skor maks `kertas` (`0.7500 → 0.8750`), sedangkan `Log-Mel mean+std` (64 pita tanpa kompresi DCT) memberi sinyal purwarupa non-DL yang lebih kuat (`cond_mean = 0.9583`, `kertas = 0.7500`) karena tidak membuang detail pita frekuensi tinggi.

### Pemantauan `kertas` vs `sendok` / `selang`

- Pada tingkat kondisi (`S1` rata-rata jendela), Isolation Forest MFCC+Delta mendeteksi **`selang` (`1.0000`)** dan **`sendok` (`0.9167` s.d. `0.9583`)** dengan sangat baik, tetapi **`kertas` (`0.6250` s.d. `0.7500`)** paling sulit karena gesekan karton di `no=40` hanya memuncak di sebagian jendela dan didominasi energi frekuensi tinggi (`>2 kHz`) yang terkompresi oleh proyeksi 13 koefisien MFCC.

---

## Hasil konfigurasi akhir (3 seed: `1, 2, 3`, tanpa `--final`)

Dijalankan pada `PROTOKOL_KOREKSI=1` (`data_hash = c4949d6dc75b47c6c569dcdfc5812f3f`, `n_val = 126`, `n_test = 0`):

| Seed | `val_auroc` (jendela) | `cond_mean` (`kertas` / `sendok` / `selang`) | `cond_max` | `val_acc` | `val_macro_f1` | Durasi (s) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| 1 | 0.688014 | 0.8958 (`0.6250` / `0.9167` / `1.0000`) | 0.7917 | 0.682540 | 0.633721 | 1.69 |
| 2 | 0.694187 | 0.8958 (`0.7500` / `0.8750` / `1.0000`) | 0.8125 | 0.666667 | 0.615407 | 2.01 |
| 3 | 0.699846 | 0.9167 (`0.6250` / `0.9583` / `1.0000`) | 0.8542 | 0.682540 | 0.638451 | 2.04 |
| **Rerata ± sb (batas bawah)** | **0.6940 ± 0.0048** | **0.9028 ± 0.0099** | **0.8195 ± 0.0260** | **0.6772 ± 0.0075** | **0.6292 ± 0.0099** | **1.91 ± 0.16** |

*(Berkas `results/baseline/metrics.json` dan `results/baseline/auroc.json` menyimpan keluaran valid untuk seed terakhir yaitu seed 3; nilai batas bawah ini dicantumkan pada `reports/hasil_komparasi.md`.)*
