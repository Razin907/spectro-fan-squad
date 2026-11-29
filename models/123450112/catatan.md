**# Catatan model 123450112 — Transfer Learning ResNet18 + One-Class SVM**

Penulis: 123450112

Status: Implementasi Transfer Learning menggunakan ResNet18 sebagai feature extractor dan One-Class SVM sebagai detektor anomali telah berhasil dijalankan menggunakan data primer Tim 14. Evaluasi awal pada data validasi telah dilakukan.

**## Peran dan arsitektur**

Model menggunakan pendekatan Transfer Learning dengan ResNet18 pretrained pada ImageNet sebagai ekstraktor fitur untuk mendeteksi anomali suara mesin. Data audio direpresentasikan dalam bentuk spektrogram log-mel sebelum diproses menggunakan jaringan ResNet18.

Arsitektur ResNet18 digunakan tanpa lapisan klasifikasi terakhir (`fc`), yang diganti dengan `Identity` sehingga jaringan menghasilkan representasi fitur dari masukan spektrogram. Bobot pretrained ResNet18 dibekukan (*frozen*) selama proses ekstraksi fitur sehingga tidak dilakukan pelatihan ulang terhadap parameter jaringan.

Masukan spektrogram log-mel yang memiliki 64 pita frekuensi disesuaikan menjadi tiga kanal dan diubah ukurannya menjadi 224 × 224 piksel agar sesuai dengan masukan ResNet18. Selanjutnya, fitur hasil ekstraksi ResNet18 distandardisasi menggunakan `StandardScaler` sebelum digunakan sebagai masukan algoritma One-Class SVM. Standardisasi dilakukan dengan mempelajari parameter skala dari data latih.

One-Class SVM mempelajari karakteristik data normal dari subset latih untuk membedakan sampel normal dan anomali.

Skor anomali kontinu diperoleh dari fungsi keputusan One-Class SVM dengan arah skor disesuaikan sehingga nilai yang lebih tinggi menunjukkan tingkat anomali yang lebih besar. Skor tersebut digunakan untuk menghitung AUROC.

**## Strategi pelatihan**

Model tidak menggunakan optimizer berbasis gradien seperti Adam atau SGD karena bobot ResNet18 dibekukan dan hanya digunakan untuk ekstraksi fitur. Proses deteksi anomali dilakukan menggunakan One-Class SVM yang mempelajari distribusi fitur dari data latih normal.

Pendekatan ini dipilih agar representasi fitur dari model pretrained dapat dimanfaatkan tanpa melakukan pelatihan ulang seluruh jaringan. Selain itu, penggunaan One-Class SVM sesuai dengan karakteristik protokol tim yang menyediakan data latih hanya dari kelas normal.

**## Regularisasi**

- **Pembekuan bobot ResNet18 (*frozen feature extractor*)** untuk mempertahankan representasi fitur hasil pretraining dan menghindari perubahan bobot jaringan selama eksperimen.
- **StandardScaler** untuk menyamakan skala fitur hasil ekstraksi sebelum digunakan oleh One-Class SVM.
- **One-Class SVM** untuk membentuk batas keputusan berdasarkan karakteristik data normal sehingga sampel yang menyimpang dapat diidentifikasi sebagai anomali.
- **Kernel RBF** untuk memungkinkan pemodelan batas keputusan nonlinier pada ruang fitur.

**## Pencarian hyperparameter (tabel)**

| Percobaan | Feature Extractor | Detektor | Konfigurasi | val_macro_f1 |
| --- | --- | --- | --- | --- |
| baseline (simulasi) | ResNet18 pretrained | One-Class SVM | Kernel RBF | 0.646775 |
| baseline (data primer) | ResNet18 pretrained | One-Class SVM | Kernel RBF, gamma=scale, nu=0.05 | 0.510419 |
| perubahan parameter nu | ResNet18 pretrained | One-Class SVM | Belum diuji | — |
| perubahan parameter gamma | ResNet18 pretrained | One-Class SVM | Belum diuji | — |
| perubahan konfigurasi kernel | ResNet18 pretrained | One-Class SVM | Belum diuji | — |

**## Ablation (>= 2)**

1. **Dengan vs tanpa StandardScaler**: menguji pengaruh standardisasi fitur terhadap performa deteksi anomali menggunakan One-Class SVM.
2. **ResNet18 pretrained vs ekstraksi fitur alternatif**: menguji kontribusi penggunaan representasi fitur hasil pretraining ResNet18 terhadap kemampuan membedakan suara normal dan anomali.
3. **Perbandingan konfigurasi One-Class SVM**: menguji pengaruh perubahan parameter `nu`, `gamma`, dan kernel terhadap hasil deteksi anomali.

*Catatan: Pengujian ablation belum dilakukan dan masih menjadi rencana eksperimen lanjutan.*

**## Hasil konfigurasi model**

Hasil pengujian implementasi Transfer Learning pada data primer Tim 14 dengan seed 1:

- **Feature extractor**: ResNet18 pretrained ImageNet.
- **Detektor anomali**: One-Class SVM.
- **Kernel**: RBF.
- **Gamma**: `scale`.
- **Nu**: `0.05`.
- **Seed**: `1`.
- **Perangkat**: CPU laptop.
- **Durasi eksekusi**: sekitar 60,33 detik.

Hasil evaluasi pada data validasi:

- **val_acc**: `0.569444`
- **val_macro_f1**: `0.510419`
- **val_auroc**: `0.540123`

Confusion matrix hasil prediksi validasi:

| Aktual / Prediksi | Normal | Anomali |
| --- | ---: | ---: |
| Normal | 16 | 20 |
| Anomali | 42 | 66 |

Berdasarkan hasil tersebut, model berhasil mendeteksi sebagian sampel anomali, tetapi masih terdapat kesalahan dalam membedakan sampel normal dan anomali. Model memprediksi 86 sampel sebagai anomali dan 58 sampel sebagai normal. Nilai AUROC sebesar 0.540123 menunjukkan bahwa kemampuan pemeringkatan skor anomali pada pengujian awal ini masih terbatas.

Hasil tersebut merupakan evaluasi awal dan belum menjadi hasil akhir model. Pengujian lanjutan dapat dilakukan untuk melihat pengaruh perubahan konfigurasi detektor terhadap performa model.

**## Penyesuaian pada Data Primer**

Data primer yang digunakan berasal dari sesi `sesi-20261117-181631` dan ditempatkan pada folder `data/sesi_primer/`.

Pembagian data mengikuti protokol resmi Tim 14 melalui `src/protokol/data.py`:

- **Latih**: 90 segmen audio, seluruhnya kelas normal (`0`).
- **Validasi**: 144 segmen audio, terdiri atas 36 normal dan 108 anomali.
- **Uji**: 135 segmen audio, terdiri atas 27 normal dan 108 anomali.

Implementasi menggunakan `data.muat()` untuk memperoleh representasi spektrogram log-mel dan label sesuai pembagian data resmi. Data tersebut kemudian diproses melalui penyesuaian masukan ResNet18, ekstraksi fitur, standardisasi fitur, dan deteksi anomali menggunakan One-Class SVM.

Data latih hanya digunakan untuk mempelajari karakteristik normal. Data validasi digunakan untuk evaluasi selama pengembangan model, sedangkan data uji disiapkan untuk evaluasi akhir.

Data hash resmi Tim 14:

`c4949d6dc75b47c6c569dcdfc5812f3f`

Hasil evaluasi awal pada data validasi telah tersimpan pada folder `results/123450112/`, yaitu:

- `metrics.json`: metrik akurasi dan macro F1.
- `auroc.json`: nilai AUROC validasi.
- `pred_val.npy`: hasil prediksi kelas validasi.
- `pred_val_skor.npy`: skor anomali validasi.

Salinan hasil baseline seed 1 juga disimpan dengan nama berakhiran `_baseline_seed1` agar tidak tertimpa oleh eksperimen berikutnya.

*Catatan: Evaluasi pada data uji belum dilakukan. Hasil pengujian data simulasi tidak dicampurkan dengan hasil data primer.*