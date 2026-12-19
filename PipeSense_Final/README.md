# PipeSense Final

Klik dua kali **[Buka_PipeSense_Studio.cmd](Buka_PipeSense_Studio.cmd)** untuk membuka GUI di Windows x64. Biarkan terminal terbuka selama pemakaian. Runtime Python dan dependensinya tersedia di folder ini. Untuk tampilan radar tanpa server, buka [radar_hx.html](radar_hx.html).

| Isi | Lokasi |
|---|---|
| Dataset fitur bersih, 851 rekaman nyata dan 324 simulasi | [dataset.csv](results/dataset.csv) |
| Sinyal bersih 4 kHz dan indeks baris | [gelombang nyata](results/waves_real.npy), [indeks nyata](results/indeks_real.csv), [gelombang simulasi](results/waves_simulasi.npy), [indeks simulasi](results/indeks_simulasi.csv) |
| Hasil cleaning dan pemisahan sesi/grup | [audit](results/cleaning.csv), [manifest](results/clean_manifest.csv) |
| Perbandingan semua model pada data uji | [perbandingan_uji.csv](results/perbandingan_uji.csv) |
| Model terlatih, prediksi, learning curve, importance, hasil uji noise dan lokalisasi | [results](results/) |
| 21 visualisasi PNG | [results/figures](results/figures/) |
| Interpretasi hasil dan batasan | [laporan](REPORT.md) |
| Arti kolom, sumber, dan lisensi | [kamus data](DATA_DICTIONARY.md), [atribusi](SOURCES.md) |

Kolom path pada tabel menyimpan asal rekaman mentah. Untuk mengambil sinyal bersih, pilih waves sesuai source dan gunakan wave_index dari indeks yang sama. Kode GUI dan eksperimen berada di samping README. GUI memakai hasil tersimpan di results. Untuk membangun ulang mulai dari data mentah, jalankan `runtime\python.exe run.py --download` dengan koneksi internet dan 7-Zip di PATH. Proses itu menulis ulang hasil eksperimen.
