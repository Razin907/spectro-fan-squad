# Catatan model 123450027 — CNN 2D (`cnn`)

Penulis: 123450027  
Status: Sprint 2 DoD A selesai — arsitektur disesuaikan ke *Conv2D Autoencoder* normal-only di atas protokol Sprint 2 (`data_hash = c4949d6dc75b47c6c569dcdfc5812f3f`), 4 *ablation* + pencarian hyperparameter dijalankan (`--seed 1 --ablation-only`), dan konfigurasi akhir dijalankan 3 seed (`1, 2, 3`, tanpa `--final`).

---

## Peran dan arsitektur (Sprint 2)

Pada Sprint 1, CNN terawasi (`CrossEntropyLoss`) runtuh ke prediksi kelas `0` konstan (`val_auroc = 0.4715`) karena data latih protokol hanya memuat bunyi `normal`. Pada Sprint 2, jalur `cnn` disempurnakan menjadi **2D Convolutional Autoencoder (*Conv2D AE*)** normal-only (`11.905` parameter) yang menerima spektrogram log-mel `[N, 1, 64, 100]`:

- **Encoder:** 3 blok konvolusi *downsampling* `1 -> 8 -> 16 -> 32` kanal, masing-masing `Conv2d(k=3, stride=2, padding=1) + BatchNorm2d + ReLU + Dropout2d(0.25)`.
- **Decoder:** 3 blok konvolusi *upsampling* `32 -> 16 -> 8 -> 1` (`Upsample(scale_factor=2, bilinear) + Conv2d(k=3, padding=1)` dengan `BatchNorm2d + ReLU` pada dua blok awal), lalu interpolasi bilinear ke ukuran masukan `[64, 100]`.
- **Skor anomali per jendela:** rata-rata galat rekonstruksi MSE pada **`top-10` bingkai waktu dengan error tertinggi** (`k=10` dari `100` bingkai = `100 ms`), sehingga gangguan impulsif sesaat tidak tenggelam oleh latar kipas yang stabil.
- **Ambang keputusan biner:** **persentil ke-95 skor normal data latih saja** (`ambang` tidak pernah melihat data validasi maupun uji).

---

## Alasan optimizer

Menggunakan **AdamW** (`lr=1e-3`, `weight_decay=1e-4`, `batch=16`, `epoch=35`) karena pelatihan hanya memiliki `63` jendela normal (`7` kondisi); `AdamW` memisahkan *weight decay* dari adaptasi momen gradien sehingga regularisasi L2 bekerja efektif menjaga rekonstruksi tetap ketat tanpa menghafal derau latih, dan tetap selesai dalam `36–55` detik di CPU laptop.

---

## Regularisasi

1. **`Dropout2d(0.25)`** pada setiap blok encoder untuk mencegah *co-adaptation* antar-peta fitur spasial-waktu.
2. **`BatchNorm2d`** pada encoder dan decoder untuk menstabilkan skala aktivasi antar-layer pada batch kecil (`batch=16`).
3. **`weight_decay=1e-4` (AdamW)** untuk membatasi norma bobot pada data latih berukuran kecil (`63` jendela).
4. **Kapasitas ramping (`base_ch=8`, `8-16-32`, `11.905` parameter)** dibandingkan `16-32-64` (`46.849` parameter) agar model tidak menyalin detail latar berlebih (*overfitting* rekonstruksi).

---

## Pencarian hyperparameter (protokol Sprint 2, `seed 1`)

Semua percobaan di bawah dijalankan pada protokol Sprint 2 sesudah koreksi (`63` jendela latih normal, `126` jendela validasi / `14` kondisi pada `ulangan-5`), tanpa menyentuh data uji (`ulangan-2, 4`):

| Percobaan | Kanal (`base_ch`) | Dropout2d | LR | `top_k` bingkai | `win_auroc` | `cond_auroc` (mean) | `val_acc` | `val_macro_f1` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Konfigurasi akhir** | `8-16-32` | `0.25` | `1e-3` | `10` | **0.6986** | **0.7500** | 0.6508 | 0.5915 |
| Penurunan LR | `8-16-32` | `0.25` | `5e-4` | `10` | 0.6978 | 0.7500 | 0.6587 | 0.5979 |
| Tanpa `Dropout2d` | `8-16-32` | `0.00` | `1e-3` | `10` | 0.6839 | 0.7500 | 0.6429 | 0.5851 |
| Kanal lebih lebar | `16-32-64` | `0.25` | `1e-3` | `10` | 0.6690 | 0.7500 | 0.6587 | 0.5979 |
| MSE penuh (`top_k=0`) | `8-16-32` | `0.25` | `1e-3` | `100` (semua) | 0.6605 | 0.7500 | 0.6825 | 0.6385 |

Pilihan konfigurasi akhir (`base_ch=8`, `dropout=0.25`, `lr=1e-3`, `top_k=10`) memberi `win_auroc` tertinggi sekaligus paling stabil across 3 seed.

---

## Ablation (4 studi, `seed 1`)

### 1. Sebelum vs sesudah koreksi label gangguan (`+2`) dan aturan `selang-pompa-mati = normal` (utama)

Dijalankan lewat sakelar tunggal `--sebelum-koreksi` (`PROTOKOL_KOREKSI=0` vs `1`):

| Varian | Protokol | `n_val` (kondisi) | `win_auroc` | `cond_auroc` (mean) | `kertas` | `sendok` | `selang` | `val_acc` | `val_macro_f1` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `A0` (Conv2D AE) | Sebelum koreksi | 135 (15) | 0.5439 | 0.5278 | 0.5000 | 0.5833 | 0.5000 | 0.2222 | 0.2048 |
| **`A1` (Conv2D AE)** | **Sesudah koreksi (`+2`)** | **126 (14)** | **0.6986** | **0.7500** | **0.7500** | **0.7500** | **0.7500** | **0.6508** | **0.5915** |
| `A0-sup` (CNN terawasi) | Sebelum koreksi | 135 (15) | 0.3793 | 0.3611 | 0.4167 | 0.3333 | 0.3333 | 0.5185 | 0.3415 |
| `L0` (CNN terawasi) | Sesudah koreksi (`+2`) | 126 (14) | 0.6438 | 0.6458 | 0.8750 | 0.7083 | 0.4375 | 0.5000 | 0.4720 |

**Kesimpulan:** Tanpa koreksi label `+2` dan aturan `selang-pompa-mati = normal`, performa model hanya di sekitar tebakan (`cond_auroc = 0.5278` pada AE dan `0.3611` pada terawasi), sedangkan sesudah koreksi melonjak ke `0.7500` pada *Conv2D AE* normal-only (melampaui CNN terawasi `0.6458`).

### 2. *Leave-one-jenis-gangguan* (`L0` vs `L1`, khusus jalur terawasi — saran pembimbing)

Menguji apakah CNN terawasi (dilatih pada `ulangan-1, 3` dengan label anomali diizinkan khusus untuk eksperimen ini) mampu menggeneralisasi jenis gangguan baru yang tidak pernah dilihat saat latih:

| Varian | Jenis ditahan (`L1`) | `n_train` | `win_auroc` | `cond_auroc` | `AUROC kertas` | `AUROC sendok` | `AUROC selang` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `L0` | Tidak ada (semua dilatih) | 252 | 0.6438 | 0.6458 | 0.8750 | 0.7083 | 0.4375 |
| `L1-kertas` | Tanpa `kertas` | 180 | 0.5967 | 0.7083 | **0.6250** | 0.6667 | 0.8125 |
| `L1-sendok` | Tanpa `sendok` | 162 | 0.4462 | 0.4375 | 0.6250 | **0.5833** | 0.1250 |
| `L1-selang` | Tanpa `selang` | 225 | 0.6268 | 0.6458 | 0.1250 | 0.6667 | **0.8750** |

**Kesimpulan:** Ketika jenis gangguan seperti `kertas` (`0.8750 -> 0.6250`) atau `sendok` (`0.7083 -> 0.5833`) ditahan dari data latih, performa CNN terawasi pada jenis baru itu merosot tajam (bahkan `cond_auroc` keseluruhan jatuh ke `0.4375` saat `sendok` ditahan), membuktikan CNN terawasi cenderung menghafal pola gangguan yang dilihat dan kalah konsisten dibanding *Conv2D AE* normal-only (`0.7500` di semua jenis).

### 3. Agregasi skor kondisi (`S0` maks vs `S1` rata-rata jendela) dan regularisasi komponen

| Varian | Deskripsi | `win_auroc` | `cond_auroc` | `kertas` | `sendok` | `selang` | `val_acc` | `val_macro_f1` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `S0` | Agregasi kondisi = **maks** 9 jendela | 0.6986 | 0.6875 | 0.7500 | 0.7500 | 0.5625 | 0.6508 | 0.5915 |
| **`S1`** | Agregasi kondisi = **rata-rata** 9 jendela (dengan `top_k=10` di level jendela) | **0.6986** | **0.7500** | **0.7500** | **0.7500** | **0.7500** | 0.6508 | 0.5915 |
| `No-BN` | Tanpa `BatchNorm2d` | 0.6924 | 0.7500 | 0.7500 | 0.7500 | 0.7500 | 0.6746 | 0.6108 |
| `No-DO` | Tanpa `Dropout2d` | 0.6839 | 0.7500 | 0.7500 | 0.7500 | 0.7500 | 0.6429 | 0.5851 |

**Kesimpulan:** Karena puncak sesaat (`sendok`) sudah ditangkap di level jendela lewat `top-10` bingkai MSE, agregasi **rata-rata** 9 jendela (`S1`) lebih tahan terhadap satu lonjakan acak pada kondisi `normal` sehingga menaikkan AUROC `selang` (`0.5625 -> 0.7500`) dan `cond_auroc` (`0.6875 -> 0.7500`), sedangkan `BatchNorm2d` dan `Dropout2d` berkontribusi langsung menaikkan `win_auroc` (`0.6839/0.6924 -> 0.6986`).

### 4. Ambang keputusan (`T0` persentil latih vs `T1` dipilih di validasi — kontrol kebocoran)

| Varian | Sumber ambang | Nilai ambang | `win_auroc` | `val_acc` | `val_macro_f1` | Status protokol |
| --- | --- | --- | --- | --- | --- | --- |
| **`T0` (dipakai)** | Persentil ke-95 skor normal **latih** | 3.0889 | 0.6986 | 0.6508 | 0.5915 | **Sah (nol kebocoran)** |
| `T1` (kontrol) | Pencarian ambang optimal pada **validasi** | 1.7457 | 0.6986 | 0.6746 | 0.6613 | **Dilarang (bocor val)** |

**Kesimpulan:** Memilih ambang langsung pada validasi (`T1`) menaikkan `val_macro_f1` secara semu (`0.5915 -> 0.6613`) akibat kebocoran informasi label validasi tanpa mengubah kualitas pemeringkatan (`win_auroc` tetap `0.6986`), sehingga konfigurasi akhir tetap mengunci ambang `T0` murni dari data latih.

---

## Hasil konfigurasi akhir (3 seed, tanpa `--final`)

Dijalankan pada protokol Sprint 2 (`data_hash = c4949d6dc75b47c6c569dcdfc5812f3f`, `n_val = 126`, `n_test = 0`, perangkat `cpu laptop`):

| Model / Seed | `val_auroc` (jendela) | `cond_auroc` (rata-rata) | `val_acc` | `val_macro_f1` | Durasi (s) |
| --- | --- | --- | --- | --- | --- |
| CNN (`Conv2D AE`, seed 1) | 0.698560 | 0.7500 | 0.650794 | 0.591512 | 55.3 |
| CNN (`Conv2D AE`, seed 2) | 0.700617 | 0.7500 | 0.650794 | 0.591512 | 40.6 |
| CNN (`Conv2D AE`, seed 3) | 0.697016 | 0.7500 | 0.658730 | 0.597922 | 36.0 |
| **CNN (`Conv2D AE`, rerata ± sb)** | **0.6987 ± 0.0015** | **0.7500 ± 0.0000** | **0.6534 ± 0.0037** | **0.5936 ± 0.0030** | **44.0 ± 8.2** |
| Pembanding non-DL: Isolation Forest MFCC (seed 1) | 0.688014 | — | 0.682540 | 0.633721 | 1.0 |

*(Simpangan baku dihitung sebagai `std` populasi `ddof=0` atas 3 seed.)*

### Contoh inferensi pada 4 kasus validasi (`ulangan-5`, `seed 1`, `ambang_latih = 3.0889`)

| Kasus | `no` | `kipas` / `pompa` | Label benar (`y`) | Skor rata-rata | Skor maks jendela | Jendela > ambang | Prediksi kondisi |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `normal` | 8 | 220 / 200 | `0` | 1.6993 | 2.8327 | 0 / 9 | `0` (normal) |
| `sendok` | 9 | 120 / 0 | `1` | 4.9190 | 19.0028 | 2 / 9 | `1` (anomali) |
| `selang` | 71 | 220 / 200 | `1` | 2.8077 | 3.5428 | 4 / 9 | `0` (gagal lewati ambang rata-rata, 4 jendela terdeteksi) |
| `kertas` | 40 | 120 / 0 | `1` | 6.3707 | 45.3970 | 1 / 9 | `1` (anomali) |

---

## Catatan batas data

- Validasi (`ulangan-5`) hanya berisi **14 kondisi** (`8` normal, `6` anomali) dan data latih normal-only (`ulangan-1, 3`) hanya berisi **7 kondisi** (`63` jendela), sehingga selisih satu kondisi pada validasi langsung menggeser `cond_auroc` sebesar ~`0.02–0.06` dan ambang persentil ke-95 latih (`~2.84–3.09`) masih agak konservatif terhadap gangguan beramplitudo halus seperti `selang` (`no=71`, `4/9` jendela melewati ambang).
- Data uji (`ulangan-2, 4`) **belum disentuh** (`--final` tidak dijalankan di Sprint 2).
