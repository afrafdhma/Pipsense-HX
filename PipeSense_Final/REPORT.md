# PipeSense · Laporan eksperimen

Deteksi memakai satu threshold probabilitas 0,5. Model dipilih berdasarkan F1-macro validasi. Angka berikut dihitung sesudah pemilihan tersebut.

| Sumber | Model | N uji | F1-macro | ROC-AUC | AP | Akurasi | Target kedua metrik |
|---|---|---:|---:|---:|---:|---:|---|
| real | MiniRocket | 286 | 0.888 | 0.955 | 0.955 | 0.899 | Belum tercapai |
| simulasi | CatBoost | 66 | 1.000 | 1.000 | 1.000 | 1.000 | Tercapai |

## Akuisisi dan cleaning

Data nyata berasal dari jaringan uji air Dongguan, direkam dengan noise logger dan hidrofon. Sumber, lisensi, atribusi, kandidat lain dan perubahan materi tersedia di [katalog sumber](SOURCES.md).

| Sumber | Masuk | Duplikat biasa | Duplikat lintas grup/label | Interpolasi (sampel) | Ekstrem berulang | Lolos |
|---|---:|---:|---:|---:|---:|---:|
| real | 886 | 33 | 2 | 0 | 161 | 851 |
| simulasi | 324 | 0 | 0 | 0 | 0 | 324 |

Tipe data, durasi satu detik dan kanal datar diperiksa. Tidak ada penolakan pada ketiga pemeriksaan itu. Offset DC dihilangkan, klip nyata di-resample dari 8 ke 4 kHz, lalu seluruh kanal difilter Butterworth 30–1.750 Hz dan dinormalisasi terhadap satu puncak per rekaman. Pada tahap resampling, filter, normalisasi dan IQR, 0 baris dibuang. ADC clipping dapat menghasilkan ekstrem berulang, tetapi kuantisasi juga dapat menghasilkan pola yang sama. Flag ini dipertahankan untuk inspeksi. Jam absolut dan nomor urut akuisisi perangkat tidak tersedia. Kelengkapan grid waktu relatif diperiksa dari header WAV atau ukuran matriks simulasi.

## Pemisahan dan risiko leakage

| Sumber | Split | Grup | Normal | Bocor |
|---|---|---:|---:|---:|
| real | test | 1 | 94 | 192 |
| real | train | 8 | 182 | 156 |
| real | val | 1 | 80 | 147 |
| simulasi | test | 11 | 33 | 33 |
| simulasi | train | 32 | 96 | 96 |
| simulasi | val | 11 | 33 | 33 |

Duplikat eksak dibersihkan sebelum pemisahan. Audit juga menguji jendela PCM nonkonstan sepanjang 250 ms setiap 125 ms pada rekaman nyata. Tidak ada hash jendela yang sama melintasi split. Audit ini tidak dapat mendeteksi semua salinan bergeser, ditranskode atau direkam ulang.

Seluruh rekaman dari satu sesi simulasi masuk partisi yang sama. Untuk Dongguan, pengelompokan konservatif memakai material dan wilayah lintas perangkat, tekanan, debit, serta nomor klip. Wilayah NA berarti tidak diketahui. Satu grup uji nyata dan satu grup validasi membatasi estimasi variasi antarlokasi. ID sesi asli, nomor seri sensor dan identitas pipa belum terverifikasi. Rekaman nyata yang berdekatan mungkin masih berkorelasi.

Imputasi median dan pemilihan scaler pada model tabular dijalankan ulang dalam setiap fold latih. Pipeline memilih RobustScaler untuk proporsi pencilan di atas 3,5%, PowerTransformer untuk median skew absolut di atas 1, dan StandardScaler pada kondisi lain. Fitur simulator, label, nama berkas, grup, source dan penanda QA tidak masuk model. Kalibrasi bias MiniRocket, normalisasi spektrogram CNN dan bobot kelas hanya memakai train fold.

## Pemodelan dan lokalisasi

LightGBM, XGBoost, CatBoost, MiniRocket tsai, dan CNN 1D pada sumbu waktu spektrogram dibandingkan terpisah per sumber. Optuna menjalankan tiga percobaan per keluarga, dengan tiga fold StratifiedGroupKFold dan F1-macro rerata. Regresi logistik stacking dilatih dari prediksi out-of-fold dua keluarga dengan CV terbaik. Pemilihan hiperparameter dan pembuatan prediksi meta memakai fold train yang sama, sehingga CV merupakan skor seleksi. Validasi dan test tetap di luar proses fit. Tabel scores dan predictions menyimpan hasil semua model. Learning curve memakai model tabular dengan CV terbaik.

Lokalisasi dievaluasi pada seluruh 33 kejadian bocor simulasi, termasuk kejadian yang lolos dari detektor. Pencarian grid 0,1 m meminimalkan selisih waktu tiba terhadap tiga pasangan sensor, dibobot dengan kuadrat korelasi. HuberRegressor mengalibrasi posisi memakai kejadian bocor train. MAE 13.38 m, median 3.86 m, RMSE 24.52 m dan persentil ke-90 53.06 m. Detektor mengenali 33 dari 33 kejadian tersebut. Data nyata mono dan tidak memiliki koordinat target, sehingga error posisi lapangan belum dapat dihitung.

## Interpretasi dan batasan

Generator menggunakan kecepatan rambat tetap 1.500 m/s, redaman geometris dan eksponensial, delay fraksional, noise arus, gelombang, harmonik kapal, chirp biota serta noise sensor. Hubungan pusat pita dengan tekanan dan diameter merupakan asumsi sintetis. Skor simulasi mencerminkan generalisasi ke sesi baru dengan generator yang sama. Pantulan dasar laut, gelombang terpandu pada dinding pipa, dispersi, sinkronisasi jam nyata dan perubahan pemasangan akan mengubah sinyal.

Kurva SNR memakai semua klip uji yang sama di tiap tingkat. Sumbu menunjukkan daya total rekaman terhadap noise tambahan berpita, sehingga dapat dihitung juga untuk kontrol normal. SNR fisik kebocoran hanya tersedia di simulator. Berkas CSV menyimpan hasil per tingkat.

Kandidat penyebab kesalahan mencakup perpindahan domain material–wilayah, noise yang menyerupai kebocoran, dan hilangnya informasi amplitudo absolut saat normalisasi. Pengaruh masing-masing memerlukan eksperimen terkontrol. Untuk menguji transfer ke pipa bawah laut, langkah berikutnya adalah mengumpulkan rekaman multisensor tersinkron dengan ID sesi, posisi dan tekanan terukur, lalu membekukan satu segmen pipa sebagai uji eksternal. Penambahan data atau tuning lanjutan membutuhkan set uji baru.

Pada data nyata, penanda IQR muncul pada 427 klip bocor dan 178 klip normal. Di antaranya, 151 klip bocor dan 3 klip normal juga memiliki ekstrem berulang. Ketimpangan ini menunjukkan potensi pengaruh kuantisasi atau pengaturan perekam terhadap klasifikasi. Memeriksa jenis perangkat, gain dan tingkat saturasi pada sesi independen akan membantu membedakannya dari sinyal bocor.

| SNR bocor simulasi (dB) | Kejadian uji | MAE posisi (m) |
|---:|---:|---:|
| -15 | 3 | 50.01 |
| -9 | 4 | 47.76 |
| -3 | 6 | 6.13 |
| 3 | 10 | 3.28 |
| 9 | 10 | 3.09 |

## Berkas

[Dataset akhir](results/dataset.csv) · [Kamus data](DATA_DICTIONARY.md) · [Gambar PNG](results/figures/) · [Cara menjalankan](README.md)
