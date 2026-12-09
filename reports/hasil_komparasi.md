# Hasil komparasi (Sprint 2, validasi `ulangan-5`, tanpa `--final`)

`data_hash`: `c4949d6dc75b47c6c569dcdfc5812f3f` (`n_val = 126`, `n_test = 0`)

## Batas bawah non-DL & ringkasan 3 seed (`1, 2, 3`)

| NIM | Model | Seed | `val_auroc` | `val_acc` | `val_macro_f1` | `test_acc` | Durasi (s) | Perangkat |
|---|---|---|---|---|---|---|---|---|
| **baseline (batas bawah)** | **iforest mfcc (rerata ± sb, 3 seed)** | **1..3** | **0.6940 ± 0.0048** | **0.6772 ± 0.0075** | **0.6292 ± 0.0099** | — | **2** | cpu laptop |
| baseline | iforest mfcc (seed terakhir) | 3 | 0.6998 | 0.6825 | 0.6385 | — | 2 | cpu laptop |
| 123450013 | ae | 3 | 0.6824 | 0.7063 | 0.6589 | — | 10 | cpu laptop |
| 123450027 | cnn | 3 | 0.6970 | 0.6508 | 0.5915 | — | 49 | cpu laptop |
| 123450096 | trf | 3 | 0.7186 | 0.6746 | 0.6166 | — | 52 | cpu laptop |
| 123450112 | tl (rerata ± sb, 3 seed) | 1..3 | 0.7618 ± 0.0053 | 0.6905 ± 0.0297 | 0.6894 ± 0.0311 | — | 41 | cpu laptop |
| 123450112 | tl (seed terakhir) | 3 | 0.7590 | 0.6508 | 0.6476 | — | 40 | cpu laptop |

*(Angka seed 3 per jalur ditarik dari `results/*/metrics.json` dan `results/*/auroc.json` masing-masing anggota; rincian 3 seed dan ablation non-DL dicatat di `reports/catatan_analis_nondl.md`.)*
