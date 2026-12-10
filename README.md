# Capstone Deep Learning — starter tim

Template repositori tim untuk **Capstone Deep Learning: Satu Kasus, Lima Keluarga Model**
(Program Studi Sains Data ITERA, Data Science Workbench). Satu tim = satu repositori yang
dibuat dari template ini; setiap anggota memiliki satu keluarga model dan satu folder.

**Kasus dan dataset tiap tim berbeda.** Keduanya ditetapkan tim pengajar (dosen pengampu bersama
pembimbing) dan tercatat di kartu *Kasus tim* pada Papan Tim Workbench beserta tautan
datasetnya. Starter ini tidak memuat dataset apa pun; yang dibakukan adalah **cara
mengevaluasi dan melaporkan**, sehingga lima model tim dibandingkan secara adil dan hasilnya
dapat direproduksi.

## Tim 14 (Spectro Fan Squad): Deteksi Anomali Suara Mesin

**Pertanyaan yang dijawab:** Apakah model *deep learning* dan pembanding non-DL dapat mendeteksi gangguan mekanik kipas dan pompa dari klip audio 1 detik dengan pelatihan *normal-only*, serta seberapa besar dampak koreksi sinkronisasi label (`+2` dan aturan `selang-pompa-mati = normal`) terhadap hasil evaluasi?

### Anggota tim & jalur model

| NIM | Nama | Jalur | Skrip |
| --- | --- | --- | --- |
| `123450013` | Azzahra Putri Kamilah | Autoencoder (`ae`) | `models/123450013/run.py` |
| `123450027` | - | CNN 2D (`cnn`) | `models/123450027/run.py` |
| `123450096` | Razin Hafid Hamdi | Masked Patch Transformer (`trf`) | `models/123450096/run.py` |
| `123450112` | - | Transfer Learning ResNet18 (`tl`) | `models/123450112/run.py` |
| Tim (Analis) | - | Pembanding non-DL (`baseline`: Isolation Forest MFCC) | `tools/pembanding_iforest.py` |

### Data meja dan protokol

- **Data primer:** rekaman meja uji nyata `sesi-20261117-181631` (lanjutan `sesi-20261117-181527`, `data/sesi_primer/`, 16 berkas di `data/MANIFEST.json`, `data_hash = c4949d6dc75b47c6c569dcdfc5812f3f`).
- **Pembersihan & label:** 76 kondisi terekam (`no=5..80`) disaring menjadi 66 kondisi valid setelah mengeluarkan 4 kondisi putus Wi-Fi ESP32 (`no=12, 13, 21, 22`) dan 6 kondisi tanpa pasangan geser `+2` (`no=5, 6, 14, 15, 23, 24`). Label `0` = `normal` (termasuk `ujung selang pompa terangkat dari air` saat `pompa=0`); `1` = gangguan aktif (`kertas menyentuh baling kipas`, `benda logam jatuh di meja`, atau `ujung selang pompa` saat `pompa=200`).
- **Pemisahan & praproses:** split per `ulangan` (`1, 3` latih normal 63 jendela / `5` validasi 126 jendela / `2, 4` uji 216 jendela). Audio 48 kHz diturunkan ke 16 kHz (FIR), 1 detik pertama dibuang, dipotong per 1 detik (geser 0,5 s) menjadi log-mel `(100, 64)`, dinormalisasi dari statistik latih saja, dengan metrik utama **`val_auroc`** (rincian lengkap di [src/protokol/PROTOKOL.md](src/protokol/PROTOKOL.md)).

### Tabel komparasi 3 seed (validasi `ulangan-5`, tanpa `--final`)

| Jalur | Model | `val_auroc` *(3 seed / ringkas)* | `val_acc` *(seed 3)* | `val_macro_f1` *(seed 3)* |
| --- | --- | --- | ---: | ---: |
| `baseline` | Isolation Forest (MFCC+Delta) | `0.6940 ± 0.0048` *(kondisi: `0.9028 ± 0.0099`)* | `0.6825` | `0.6385` |
| `ae` (`123450013`) | Conv2D Autoencoder | `0.7576 ± 0.0652` *(seed 3: `0.6824`)* | `0.7063` | `0.6589` |
| `cnn` (`123450027`) | Conv2D AE | `0.6988 ± 0.0018` *(seed 3: `0.6970`)* | `0.6508` | `0.5915` |
| `trf` (`123450096`) | Masked Patch Transformer | `0.7224 ± 0.0030` *(seed 3: `0.7186`)* | `0.6746` | `0.6166` |
| `tl` (`123450112`) | ResNet18 + FeatAE | `0.7618 ± 0.0053` *(seed 3: `0.7590`)* | `0.6508` | `0.6476` |

### Batas berlaku data

- Seluruh data berasal dari satu sesi rekaman (`sesi-20261117-181631`, `ulangan` 1-5 pada satu hari), sehingga belum diuji pada sesi atau hari yang berbeda.
- Validasi `ulangan-5` hanya terdiri dari 14 kondisi (`8` normal, `6` anomali), sehingga peringkat antarmodel bisa berubah pada variasi data kecil.
- Pembuangan 1 detik awal memotong puncak benturan sesaat pada `no=14, 62, 64`, dan separuh kondisi selang pompa berada pada `pompa=0` (lihat [data/CATATAN-SESI.md](data/CATATAN-SESI.md)).

**Dokumen terkait:** [reports/tim.md](reports/tim.md) | [reports/hasil_komparasi.md](reports/hasil_komparasi.md) | [src/protokol/PROTOKOL.md](src/protokol/PROTOKOL.md) | [AI_LOG.md](AI_LOG.md)

## Cara menjalankan ulang

```bash
git clone https://github.com/Razin907/spectro-fan-squad.git
cd spectro-fan-squad
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Siapkan data primer meja (16 berkas sesi-20261117-181631) ke data/sesi_primer/ sesuai data/MANIFEST.json
python -m src.protokol.data
python -m pytest -q

# Reproduksi seluruh jalur & tabel komparasi (3 seed, tanpa data uji)
python run_all.py --seeds 1 2 3

# Uji purwarupa B-min pada data validasi
python purwarupa/inferensi.py --contoh-val
```

*(Di PowerShell Windows bila konsol bukan UTF-8, jalankan `$env:PYTHONIOENCODING="utf-8"` terlebih dahulu.)*

## Purwarupa B-min

- **Jalur terpilih:** `baseline` (Isolation Forest pada 13 MFCC + Delta, 52 fitur), diekspor ke `purwarupa/model.joblib` bersama skrip `purwarupa/inferensi.py`.
- **Alasan pemilihan:** pada protokol Sprint 2 (3 seed `1, 2, 3`), jalur ini mencapai AUROC per kondisi `0.9028 ± 0.0099` (AUROC per jendela `0.6940 ± 0.0048`), hanya memakai data normal saat pelatihan (tanpa contoh anomali), dan berjalan ringan di CPU dibanding `ae` (`cond_auroc` `0.7500`), `trf` (`0.7500`, perlu 10 kali inferensi patch per jendela), serta `tl` (ResNet18 terlalu berat).
- **Ukuran berkas dan latensi CPU:** `216.5 KB` (`purwarupa/model.joblib`), dengan latensi rata-rata `55.42 ms` per jendela 1 detik di CPU (diukur pada 126 jendela validasi).
- **Ambang keputusan:** `0.0000` pada skor `-decision_function` (setara persentil ke-95 skor data latih normal `ulangan-1` dan `ulangan-3`, `contamination = 0.05`).

```bash
python purwarupa/ekspor.py
python purwarupa/inferensi.py --contoh-val
```

### Contoh hasil prediksi pada data validasi (`ulangan-5`, 5 klip)

| Klip (Validasi `ulangan-5`) | Label Sebenarnya | Skor Anomali | Ambang | Prediksi |
| --- | --- | ---: | ---: | --- |
| `no=8, j=4 (t=3.0-4.0s)` | Normal (`0`) | `-0.0807` | `0.0000` | Normal (`0`) |
| `no=11, j=4 (t=3.0-4.0s)` | Normal (`0`) | `-0.0625` | `0.0000` | Normal (`0`) |
| `no=40, j=8 (t=5.0-6.0s)` | Anomali (`1`: `kertas menyentuh baling kipas`) | `+0.0891` | `0.0000` | Anomali (`1`) |
| `no=31, j=1 (t=1.5-2.5s)` | Anomali (`1`: `benda logam jatuh di meja`) | `+0.0540` | `0.0000` | Anomali (`1`) |
| `no=71, j=2 (t=2.0-3.0s)` | Anomali (`1`: `ujung selang pompa terangkat dari air`) | `+0.0936` | `0.0000` | Anomali (`1`) |

## Struktur

```text
src/common/        milik starter — jangan diubah: evaluate (penilai), split (split beku), manifest (data_hash), baseline
src/protokol/      milik tim, DIBEKUKAN setelah Sprint 0 dengan persetujuan pembimbing: data.py (pemuat kasus tim), PROTOKOL.md
data/              dataset kasus tim (tidak di-commit; lihat data/MANIFEST.json)
models/<nim>/      milik satu anggota — kode model, run.py
results/<nim>/     berkas hasil anggota: pred_val.npy, pred_test.npy, metrics.json
purwarupa/         artefak model terpilih (model.joblib), ekspor.py, dan inferensi.py
reports/individu/<nim>.md   laporan perorangan (≤ 1200 kata)
reports/tim.md     laporan tim (6 bagian)
AI_LOG.md          catatan pemakaian AI tim
run_all.py         satu perintah: jalankan semua model dan rakit tabel komparasi
```

## Sprint 0: membekukan protokol tim

Penjaga Data \& Evaluasi mengerjakan ini bersama tim, lalu meminta persetujuan pembimbing
lewat *pull request* ke `main`:

1. Unduh dataset dari tautan di kartu *Kasus tim* ke `data/` (folder ini tidak di-commit).
   Isi `data/MANIFEST.json` dengan tautan sumber dan daftar berkas; `src.common.manifest`
   menghitung `data_hash` dari isi berkas itu, sehingga semua anggota memakai data yang sama.
2. Isi `src/protokol/data.py`: fungsi `muat()` mengembalikan `X_train, y_train, X_val, y_val,
   X_test, y_test` memakai split beku dari `src.common.split` (seed 2026). Contoh lengkap
   untuk Fashion-MNIST ada di `src/protokol/contoh_fashion_mnist.py`.
3. Tulis `src/protokol/PROTOKOL.md`: jenis tugas (`klasifikasi` atau `regresi`), metrik utama,
   ukuran split, anggaran komputasi, dan aturan evaluasi data uji (sekali, di sprint terakhir).
4. Jalankan baseline untuk memastikan jalur evaluasi hidup:

   ```bash
   pip install -r requirements.txt
   python -m src.common.baseline --seed 2026
   ```

   Hasilnya di `results/baseline/metrics.json`: batas bawah yang harus dilampaui setiap model.

Setelah *pull request* protokol digabung, `src/protokol/` tidak diubah lagi sampai akhir;
perubahan hanya lewat *pull request* yang disetujui pembimbing.

## Sprint 1 dan seterusnya: model tiap anggota

1. Salin `models/TEMPLATE/` menjadi `models/<nim>/`, isi `run.py` sesuai `models/README.md`.
2. Jalankan tiga seed pada konfigurasi akhir:

   ```bash
   python models/<nim>/run.py --seed 1 && python models/<nim>/run.py --seed 2 && python models/<nim>/run.py --seed 3
   ```

   Setiap run menulis `results/<nim>/metrics.json` lewat `src.common.evaluate`; Local Runner
   memeriksanya (skema `metrik/seed/data_hash`, isi sama dengan HEAD) saat *Periksa artefak*
   ditekan di aplikasi DSWorkbench.
3. Perintah reproduksi tim (dinilai pada sprint terakhir): `python run_all.py`.

## Yang dibakukan untuk semua tim

- Split latih/validasi beku dari data latih dengan seed 2026 (`src/common/split.py`); data uji
  hanya dievaluasi **sekali** oleh Penjaga Data pada sprint terakhir (`--final`).
- Metrik: klasifikasi → akurasi dan macro-F1; regresi → RMSE, MAE, R². Metrik utama ditulis di
  `PROTOKOL.md`. Hasil konfigurasi akhir dilaporkan sebagai rerata ± simpangan baku dari 3 seed.
- Anggaran komputasi ≤ 20 menit pelatihan per run di CPU laptop (atau sesuai yang disetujui
  pembimbing untuk kasus tim); catat `--durasi` dan `--perangkat`.
- `data_hash` dihitung dari berkas di `data/MANIFEST.json` dan split; jangan diisi manual.

## Jalur model

| Jalur | Keluarga | Modul |
|---|---|---|
| `cnn` | CNN (1D/2D sesuai data) | 05 |
| `tl` | Transfer learning / fine-tuning model pralatih | 06 |
| `rnn` | RNN → LSTM/GRU | 07–08 |
| `trf` | Transformer encoder | 09 |
| `ae` | Autoencoder → representasi untuk klasifikasi/regresi/anomali | — |

Pembimbing boleh menyesuaikan pilihan jalur dengan sifat data kasus tim. Syarat semua model:
optimizer dengan alasan tertulis, ≥ 1 regularisasi, tuning hyperparameter dengan catatan
pencarian, ≥ 2 ablation, 3 seed pada konfigurasi akhir.

Lisensi: MIT. Repo ini masuk Galeri Capstone sebagai portofolio setelah semester berakhir.
