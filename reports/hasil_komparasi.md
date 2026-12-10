# Hasil komparasi (dibangkitkan run_all.py)

`data_hash`: `c4949d6dc75b47c6c569dcdfc5812f3f`

| NIM | Model | seed | val_auroc | val_acc | val_macro_f1 | test_acc | durasi (s) | perangkat |
|---|---|---|---|---|---|---|---|---|
| baseline | iforest mfcc | 1 | 0.6880 | 0.6825 | 0.6337 | — | 4 | cpu laptop |
| 123450013 | ae | 1 | 0.7940 | 0.6984 | 0.6565 | nan | 29 | cpu laptop |
| 123450013 | ae | 2 | 0.7966 | 0.6905 | 0.6497 | nan | 24 | cpu laptop |
| 123450013 | ae | 3 | 0.6824 | 0.7063 | 0.6589 | nan | 73 | cpu laptop |
| 123450027 | cnn | 1 | 0.6988 | 0.6508 | 0.5915 | nan | 40 | cpu laptop |
| 123450027 | cnn | 2 | 0.7006 | 0.6508 | 0.5915 | nan | 39 | cpu laptop |
| 123450027 | cnn | 3 | 0.6970 | 0.6587 | 0.5979 | nan | 23 | cpu laptop |
| 123450096 | trf | 1 | 0.7261 | 0.6667 | 0.6101 | nan | 7 | cpu laptop |
| 123450096 | trf | 2 | 0.7225 | 0.6825 | 0.6232 | nan | 6 | cpu laptop |
| 123450096 | trf | 3 | 0.7186 | 0.6746 | 0.6166 | nan | 16 | cpu laptop |
| 123450112 | tl | 1 | 0.7572 | 0.7222 | 0.7222 | nan | 11 | cpu laptop |
| 123450112 | tl | 2 | 0.7698 | 0.6984 | 0.6983 | nan | 8 | cpu laptop |
| 123450112 | tl | 3 | 0.7590 | 0.6508 | 0.6476 | nan | 8 | cpu laptop |
