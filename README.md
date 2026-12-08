# PCA dan ICA pada data μSR λ-(BETS)₂GaCl₄

PR Topik Khusus Sains Data (materi Bapak Zulkaida Akbar). Aldi Wahyu Permana, 10223039.

1. *Principal component analysis* (PCA) pada kurva asimetri muon tiap suhu.
2. *Independent component analysis* (FastICA, dua komponen) untuk mengurai campuran pada PC1.

Suhu, hasil fitting, dan model fisika tidak dipakai oleh kedua metode. Ketiganya hanya dipakai untuk menafsirkan hasil.

## Menjalankan

Data tidak disertakan di repositori ini. Ekstrak `lambda-Ga_forBRIN.zip` yang dibagikan di kelas, lalu:

```
pip install -r requirements.txt
python analisis.py path/ke/lambda-Ga_forBRIN
```

Plot disimpan di folder `plot/` dan angka hasil dicetak di terminal. FastICA dapat memunculkan peringatan konvergensi pada sebagian ulangan uji kekokohan.

## Ringkasan hasil

- PC1 (24,5% varians) mengikuti medan lokal hasil fitting (|r| = 0,96) sekaligus laju redaman σ (0,88).
- ICA menghasilkan satu komponen yang lebih mengikuti redaman (0,91 dengan σ, 0,49 dengan medan) dan satu yang lebih mengikuti frekuensi (0,87 dengan medan, 0,34 dengan σ).
- Pemisahan hanya sebagian, dan hasil ini tidak dipakai untuk menentukan σ atau Tc.
