# Laporan tim — Tim 14

Satu dokumen bersama untuk komparasi model deteksi anomali suara mesin kipas dan pompa pada Sprint 2.

Angka komparasi mengacu pada `results/*/metrics.json` dan rekap `reports/hasil_komparasi.md` yang dibangkitkan melalui `python run_all.py`.

## Ringkasan

Tim 14 membandingkan lima jalur model untuk mendeteksi anomali suara mesin kipas dan pompa, yaitu Autoencoder (AE), Convolutional Neural Network (CNN), Transformer, Transfer Learning (TL), serta Isolation Forest sebagai baseline non-deep learning.

Eksperimen menggunakan data suara mesin dengan representasi fitur log-mel untuk jalur deep learning dan MFCC untuk baseline Isolation Forest. Evaluasi dilakukan menggunakan data validasi dengan tiga seed untuk model deep learning dan satu seed yang tersedia untuk baseline.

Berdasarkan hasil komparasi, Transfer Learning memperoleh rata-rata validation AUROC tertinggi sebesar **0,7620 ± 0,0068**, sedangkan Isolation Forest dipilih sebagai jalur Purwarupa B-min berdasarkan pertimbangan AUROC per kondisi dan efisiensi komputasi CPU sebagaimana tercantum dalam spesifikasi purwarupa tim.

## Protokol

Perbandingan antar-model dilakukan menggunakan protokol evaluasi yang sama agar hasil eksperimen dapat dibandingkan secara adil.

- **Dataset:** data rekaman suara mesin kipas dan pompa sesuai protokol Tim 14.
- **Data hash:** `c4949d6dc75b47c6c569dcdfc5812f3f`.
- **Split:** pembagian data dibekukan menggunakan seed 2026 dan dilakukan berdasarkan ulangan, bukan pembagian acak per jendela.
- **Training:** ulangan 1 dan 3.
- **Validation:** ulangan 5.
- **Test:** ulangan 2 dan 4.
- **Metrik:** validation AUROC sebagai metrik utama, serta validation accuracy dan macro-F1 sebagai metrik pendukung.
- **Jumlah seed:** tiga seed (1, 2, 3) untuk AE, CNN, Transformer, dan Transfer Learning. Baseline Isolation Forest yang tersedia pada rekap saat ini menggunakan satu seed.
- **Anggaran komputasi:** eksperimen dilakukan menggunakan CPU laptop dengan batas anggaran komputasi Sprint 2 maksimal 20 menit per eksperimen.
- **Pelatihan model normal-only:** AE dan Isolation Forest dilatih hanya menggunakan data normal.
- **Ambang deteksi:** ditentukan berdasarkan data latih normal, bukan berdasarkan data validasi atau data uji.
- **Evaluasi data uji:** dilakukan satu kali pada Sprint terakhir oleh Penjaga Data setelah konfigurasi model ditetapkan dan tidak digunakan untuk pemilihan model maupun penyetelan parameter.

Koreksi protokol label Sprint 2 mencakup pergeseran label gangguan sebesar +2 serta penyesuaian label kondisi ujung selang terangkat ketika pompa tidak aktif menjadi normal. Perbandingan sebelum dan sesudah koreksi dilakukan melalui mekanisme ablation yang tersedia pada protokol.

## Hasil

Tabel berikut merangkum hasil eksperimen berdasarkan `reports/hasil_komparasi.md`. Nilai rerata dan simpangan baku dihitung dari tiga seed untuk masing-masing model deep learning.

| Model | Val AUROC (rerata ± sb) | Val Accuracy (rerata ± sb) | Val Macro-F1 (rerata ± sb) | Durasi (rerata ± sb) |
|---|---:|---:|---:|---:|
| AE | 0,7577 ± 0,0652 | 0,6984 ± 0,0079 | 0,6550 ± 0,0048 | 42,00 ± 26,96 s |
| CNN | 0,6988 ± 0,0018 | 0,6534 ± 0,0046 | 0,5936 ± 0,0037 | 34,00 ± 9,54 s |
| Transformer | 0,7224 ± 0,0038 | 0,6746 ± 0,0079 | 0,6166 ± 0,0066 | 9,67 ± 5,51 s |
| Transfer Learning | 0,7620 ± 0,0068 | 0,6905 ± 0,0364 | 0,6894 ± 0,0381 | 9,00 ± 1,73 s |
| Isolation Forest | 0,6880 (1 seed) | 0,6825 (1 seed) | 0,6337 (1 seed) | 4,00 s (1 seed) |

**Jumlah parameter:** belum direkap dalam tabel komparasi yang tersedia dan perlu dilengkapi dari artefak masing-masing model.

**Test accuracy:** belum tersedia karena data uji belum dievaluasi. Nilai `nan` pada rekap bukan nilai akurasi nol dan tidak digunakan sebagai hasil pengujian.

### Analisis kesalahan setiap model

1. **AE:** hasil AUROC antar-seed menunjukkan variasi cukup besar. Seed 1 dan 2 menghasilkan AUROC lebih tinggi dibandingkan seed 3. Analisis kelas yang sering tertukar masih perlu dilengkapi berdasarkan prediksi validasi dan label kondisi.
2. **CNN:** menghasilkan AUROC yang relatif stabil pada tiga seed, tetapi nilai macro-F1 merupakan yang terendah di antara empat model deep learning. Kelas yang sering tertukar perlu diidentifikasi melalui confusion matrix validasi.
3. **Transformer:** memiliki hasil AUROC yang relatif stabil. Analisis kesalahan per kelas perlu dilengkapi berdasarkan hasil prediksi validasi.
4. **Transfer Learning:** memperoleh rata-rata AUROC dan macro-F1 tertinggi di antara model deep learning, tetapi variasi accuracy dan macro-F1 antar-seed masih terlihat. Analisis kesalahan per kelas perlu dilengkapi menggunakan confusion matrix.
5. **Isolation Forest:** memperoleh AUROC 0,6880 pada satu seed. Analisis kesalahan perlu dilengkapi dari hasil prediksi validasi dan pengelompokan kondisi anomali.

## Analisis

### Fakta eksperimen

- Transfer Learning memperoleh rata-rata validation AUROC tertinggi sebesar 0,7620 ± 0,0068.
- AE memperoleh rata-rata validation AUROC sebesar 0,7577 ± 0,0652 dengan variasi antar-seed yang lebih besar.
- Transformer memperoleh rata-rata validation AUROC sebesar 0,7224 ± 0,0038.
- CNN memperoleh rata-rata validation AUROC sebesar 0,6988 ± 0,0018.
- Isolation Forest memperoleh validation AUROC sebesar 0,6880 pada satu seed.
- Durasi rata-rata pelatihan Transfer Learning sebesar 9 detik, Transformer 9,67 detik, CNN 34 detik, dan AE 42 detik.

### Interpretasi

Transfer Learning menunjukkan kemampuan pemeringkatan anomali terbaik berdasarkan rata-rata AUROC validasi. Hasil tersebut mengindikasikan bahwa representasi fitur yang dipelajari melalui pendekatan transfer learning berpotensi membantu membedakan suara normal dan anomali pada dataset yang digunakan.

AE menunjukkan hasil kompetitif, tetapi variasi antar-seed yang lebih besar mengindikasikan bahwa performanya belum stabil. CNN menghasilkan performa yang relatif konsisten, tetapi kemampuan pemeringkatan anomalinya masih lebih rendah dibandingkan model lain berdasarkan hasil validasi.

Isolation Forest memiliki waktu pelatihan yang singkat sehingga menarik dari sisi efisiensi komputasi. Namun, perbandingan performanya masih terbatas karena baru tersedia satu seed.

### Dugaan yang perlu diuji

Perbedaan performa antar-model dapat dipengaruhi oleh kemampuan masing-masing metode dalam mempelajari pola karakteristik suara mesin, jumlah data latih normal, variasi kondisi gangguan, dan kestabilan representasi fitur.

Variasi hasil AE diduga berkaitan dengan sensitivitas pelatihan terhadap inisialisasi bobot dan karakteristik data latih yang terbatas. Dugaan ini masih perlu diuji melalui analisis skor rekonstruksi dan hasil prediksi per kondisi.

Pengaruh koreksi protokol label terhadap performa model juga perlu dianalisis melalui eksperimen ablation sebelum dan sesudah koreksi.

## Rekomendasi

Berdasarkan hasil validasi, Transfer Learning merupakan model dengan rata-rata AUROC tertinggi di antara empat model deep learning. Model ini layak dipertimbangkan untuk tugas pemeringkatan anomali berdasarkan hasil validasi.

Namun, pemilihan model untuk implementasi tetap mempertimbangkan anggaran komputasi, ukuran model, latensi inferensi, dan kemampuan model berjalan pada perangkat CPU.

Isolation Forest tetap direkomendasikan sebagai jalur Purwarupa B-min karena pertimbangan efisiensi komputasi dan hasil evaluasi per kondisi yang tercantum pada spesifikasi purwarupa tim.

Rekomendasi ini berlaku pada dataset dan protokol eksperimen yang digunakan. Generalisasi terhadap kondisi rekaman atau lingkungan mesin yang berbeda belum dapat disimpulkan tanpa evaluasi tambahan.

### Purwarupa B-min

- **Jalur terpilih:** Isolation Forest pada MFCC + Delta (`purwarupa/model.joblib` + `purwarupa/inferensi.py`).
- **Alasan pemilihan:** mencapai AUROC per kondisi 3-seed `0.9028 ± 0.0099` (AUROC jendela `0.6940 ± 0.0048`), dilatih hanya pada data normal tanpa contoh anomali, dan lebih ringan di CPU dibanding jalur DL (`ae` `0.7500`, `trf` `0.7500`, serta `tl` ResNet18 yang terlalu berat).
- **Ukuran & latensi CPU:** `216.5 KB`, latensi rata-rata `55.42 ms` per jendela 1 detik (126 jendela validasi `ulangan-5`), ambang `0.0000` (persentil ke-95 data latih normal).

## Pembagian kerja

| Anggota | NIM | Jalur | Tugas sampingan | Bagian laporan yang ditulis |
|---|---|---|---|---|
| Azzahra Putri Kamilah | 123450013 | AE | Koordinasi laporan tim | Ringkasan, Protokol, Hasil, dan Analisis |
| Razin Hafid Hamdi | 123450027 | CNN | Perbaikan dan evaluasi CNN | Hasil CNN dan analisis kesalahan CNN |
| Anggota 3 | 123450096 | Transformer | Pengembangan dan evaluasi Transformer | Hasil Transformer dan analisis kesalahan |
| Anggota 4 | 123450112 | Transfer Learning | Pengembangan dan evaluasi Transfer Learning | Hasil TL dan analisis kesalahan |
| Anggota baseline | Perlu dilengkapi | Isolation Forest | Baseline non-deep learning dan purwarupa B-min | Hasil baseline dan rekomendasi purwarupa |

### Komponen yang tidak tersedia

1. **Ablation sebelum dan sesudah koreksi:** hasil eksperimen berpasangan belum tersedia dalam rekap yang diperiksa. Dampaknya, pengaruh koreksi protokol terhadap performa model belum dapat disimpulkan.
2. **Baseline tiga seed:** rekap saat ini hanya memuat satu seed Isolation Forest. Dampaknya, simpangan baku dan kestabilan baseline belum dapat dihitung.
3. **Jumlah parameter:** belum tercantum dalam `reports/hasil_komparasi.md`. Dampaknya, perbandingan kompleksitas model belum lengkap.
4. **Confusion matrix dan analisis kesalahan:** bukti kesalahan per kelas setiap model belum dilampirkan. Dampaknya, kelas yang sering tertukar belum dapat diidentifikasi secara objektif.
5. **Test accuracy:** belum tersedia karena evaluasi data uji belum dilakukan oleh Penjaga Data. Dampaknya, performa generalisasi pada data uji belum dapat dilaporkan.
6. **Pembagian kerja anggota:** nama dan NIM anggota baseline serta anggota lainnya perlu dikonfirmasi agar pembagian tanggung jawab terdokumentasi secara lengkap.