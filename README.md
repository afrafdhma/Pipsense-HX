# PipeSense

Eksperimen deteksi dan lokalisasi kebocoran memakai dua domain terpisah. Dataset nyata adalah rekaman pipa air Dongguan. Dataset simulasi berisi tiga hidrofon sepanjang pipa lurus 100 m.

## Menjalankan

Gunakan Python 3.13 x64. Di Windows PowerShell, dari folder proyek:

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install --no-deps -r requirements.txt
.venv/Scripts/python.exe run.py
```

requirements.txt mengunci paket runtime beserta dependensinya untuk lingkungan Windows CPU yang dipakai. Opsi `--no-deps` memakai versi yang tercantum. PipeSense mengimpor hanya modul PyTorch MiniRocket dari tsai. Modul tersebut menggunakan NumPy dan PyTorch secara langsung. Fitur tsai lain yang memerlukan fastai dan paket opsional berada di luar cakupan instalasi ini.

Rekaman asli dan data simulasi tersedia di folder data. Untuk mengambil kembali kedua arsip berlisensi dari Zenodo, pasang 7-Zip di PATH lalu jalankan `python run.py --download`. Pengunduh memeriksa lisensi, checksum arsip dan mengekstrak WAV. Generator menulis ulang sinyal dan tabel deterministik menggunakan seed tetap. Optuna, fold dan model memakai seed tetap. Perbedaan platform atau versi pustaka dapat mengubah hasil numerik.

## Membaca hasil

- [Laporan](REPORT.md) memuat skor model terpilih, pemeriksaan leakage dan keterbatasan evaluasi.
- [Dataset akhir](results/dataset.csv) berisi label, sumber, split dan fitur. [Kamus data](DATA_DICTIONARY.md) menjelaskan setiap keluarga kolom. [Katalog dan atribusi](SOURCES.md) menyertai distribusi data.
- results/waves_real.npy dan waves_simulasi.npy menyimpan gelombang bersih. results/clean_manifest.csv menghubungkan indeks per sumber dengan berkas asli. results/cleaning.csv mencatat keputusan per input.
- results/scores_*.csv menyimpan hasil validasi dan test semua model. results/training_*.json menyimpan model terpilih, scaler dan hiperparameter.
- results/models_*.joblib memuat model per domain, daftar fitur berurutan dan meta-model stacking. results/position.joblib adalah kalibrasi posisi simulator. results/predictions_*.csv memuat probabilitas tiap model dan koordinat bila tersedia.
- [Folder gambar](results/figures/) berisi PNG kedua domain. Diagram pipa dan plot lokalisasi memakai posisi simulasi yang diketahui.

Setiap tahap dapat dijalankan terpisah melalui collect.py, clean.py, audit.py, features.py, train.py, figures.py dan report.py dalam urutan tersebut. Jalankan dari folder kode agar Python dapat memuat kembali kelas model saat membuka artefak joblib.

## Radar HX dan data bersih

Buka [Radar HX](PipeSense_HX/radar_hx.html) di browser. Pilih salah satu klip uji, lalu tekan Putar atau geser waktu. Garis pipa memakai koordinat longitudinal 0–100 m. Simbol retakan menunjukkan posisi referensi simulator. Contoh awal dipilih berdasarkan median error posisi. Sapuannya merupakan animasi waktu putar. Nilai prediksi memakai seluruh klip.

Folder PipeSense_HX/dataset_bersih memuat dataset, gelombang bersih dan indeks rekaman per sumber. Folder PipeSense_HX/gambar_final memuat PNG. Jalankan `python publish_hx.py` untuk memperbarui folder ini dari hasil eksperimen tersimpan.

## GUI simulator manual

Klik dua kali **Buka_PipeSense_Studio.cmd** pada Windows. Launcher membuka GUI di browser lokal dan mencetak alamatnya pada terminal. Tutup server dengan Ctrl+C. Di lingkungan Python proyek, perintah yang sama adalah `python studio.py`.

GUI dibuka dengan satu klip dataset dalam keadaan jeda. Pilih **Skenario manual**, tentukan rekaman dasar, kondisi pipa, posisi, diameter, tekanan dan SNR, lalu klik **Terapkan skenario**. Suara latar dan gain sensor mengikuti sesi dasar, sehingga dua pengaturan bisa dibandingkan pada kondisi noise yang sama. Gunakan Putar, Jeda, Ke awal, penggeser waktu dan kecepatan untuk membaca satu klip. Model menghitung skor dari seluruh klip. Mode rekaman nyata memakai gelombang mono dan prediksi uji tersimpan. Perubahan di GUI berlangsung di memori.
