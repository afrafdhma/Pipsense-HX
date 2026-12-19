# Kamus data

Dataset akhir berada di results/dataset.csv. Satu baris mewakili satu rekaman satu detik, dengan seluruh kanal serempak. Nilai kosong menunjukkan besaran yang tidak berlaku atau tidak tersedia. Urutan dalam masing-masing sumber sama dengan sumbu pertama results/waves_<source>.npy. Sumbu berikutnya adalah kanal lalu sampel relatif pada 4.000 Hz.

| Kolom | Makna dan satuan |
|---|---|
| id, path | ID unik dan jalur relatif sinyal masukan. Nama berkas lapangan dapat menyandikan kondisi eksperimen. Keduanya dilarang sebagai fitur. |
| source | real untuk Dongguan, simulasi untuk generator PipeSense. |
| group, split | Grup pemisahan dan partisi train, val, test. Grup simulasi adalah sesi. Grup nyata adalah material–wilayah, termasuk na ketika wilayah atau material hilang. |
| label | 1 untuk bocor, 0 untuk normal. |
| position_m | Koordinat sepanjang pipa 100 m dari hidrofon pertama. Hanya simulasi bocor. |
| snr_db | Rasio daya komponen bocor terhadap latar, dihitung gabungan kanal sebelum gain sensor pada simulasi bocor. |
| noise_stratum_db | Nilai strata SNR yang diundi generator, termasuk undian tanpa komponen bocor pada kontrol. |
| hole_mm, pressure_bar | Diameter lubang dan beda tekanan asumsi simulator. |
| iqr_flags | Jumlah fitur di luar pagar Tukey 1,5 IQR dari partisi train per sumber. Untuk audit. |
| chK_rms | RMS sinyal band-pass setelah normalisasi puncak bersama semua kanal. Amplitudo relatif. |
| chK_kurtosis, chK_skew | Excess kurtosis dan skewness tanpa satuan. |
| chK_zcr | Proporsi pasangan sampel berurutan yang berganti tanda. |
| chK_centroid, chK_bandwidth, chK_rolloff | Rerata frekuensi, simpangan baku frekuensi dan persentil energi 85%, Hz. |
| chK_band_L_H | Fraksi daya spektral pada interval [L,H) Hz. |
| chK_mfcc_N | Koefisien 0–12 dari DCT ortonormal log daya 20 pita mel, dirata-ratakan atas waktu. |
| chK_haar_N | Rerata kuadrat detail wavelet Haar pada tingkat 1–4. |
| lag_I_J | Estimasi waktu tiba kanal J dikurangi I dalam detik, dari puncak korelasi pada rentang fisik pasangan. |
| corr_I_J | Korelasi silang di puncak dibagi hasil kali norma kedua sinyal, tanpa satuan. |

K, I, J dimulai dari nol. Kanal simulasi berada di 0, 48, 100 m. Data nyata hanya memiliki kanal 0. Input classifier hanya kolom ch*, lag*, corr*, atau gelombang menurut arsitektur. Prediksi per model pada predictions_*.csv adalah probabilitas kelas 1. pred_m berisi keluaran lokalisasi bagi seluruh kejadian bocor pada uji simulasi, termasuk bila detektor melewatkannya. File cleaning.csv mencatat hasil per rekaman asli, hash isi, jumlah interpolasi dan indikasi nilai ekstrem berulang.
