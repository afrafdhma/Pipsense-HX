import json
import pandas as pd
from collect import OUT,ROOT


def publish():
    d=pd.read_csv(OUT/"dataset.csv")
    qa=pd.read_csv(OUT/"cleaning.csv")
    loc=json.loads((OUT/"localization.json").read_text())
    lines=["# PipeSense · Laporan eksperimen","",
           "Deteksi memakai satu threshold probabilitas 0,5. Model dipilih berdasarkan F1-macro validasi. Angka berikut dihitung sesudah pemilihan tersebut.","",
           "| Sumber | Model | N uji | F1-macro | ROC-AUC | AP | Akurasi | Target kedua metrik |",
           "|---|---|---:|---:|---:|---:|---:|---|"]
    for source in ["real","simulasi"]:
        s=pd.read_csv(OUT/f"scores_{source}.csv").query("chosen and split=='test'").iloc[0]
        n=len(d.query("source==@source and split=='test'"))
        passed="Tercapai" if min(s.f1_macro,s.auc)>=.9 else "Belum tercapai"
        lines.append(f"| {source} | {s.model} | {n} | {s.f1_macro:.3f} | {s.auc:.3f} | {s.ap:.3f} | {s.accuracy:.3f} | {passed} |")
    lines+=["","## Akuisisi dan cleaning","",
            "Data nyata berasal dari jaringan uji air Dongguan, direkam dengan noise logger dan hidrofon. Sumber, lisensi, atribusi, kandidat lain dan perubahan materi tersedia di [katalog sumber](SOURCES.md).",
            "", "| Sumber | Masuk | Duplikat biasa | Duplikat lintas grup/label | Interpolasi (sampel) | Ekstrem berulang | Lolos |","|---|---:|---:|---:|---:|---:|---:|"]
    for source,q in qa.groupby("source"):
        lines.append(f"| {source} | {len(q)} | {(q.status=='duplicate').sum()} | {(q.status=='duplicate_cross_group_or_label').sum()} | {q.missing_samples.sum()} | {q.repeated_extrema.sum()} | {(q.status=='accepted').sum()} |")
    lines+=["","Tipe data, durasi satu detik dan kanal datar diperiksa. Tidak ada penolakan pada ketiga pemeriksaan itu. Offset DC dihilangkan, klip nyata di-resample dari 8 ke 4 kHz, lalu seluruh kanal difilter Butterworth 30–1.750 Hz dan dinormalisasi terhadap satu puncak per rekaman. Pada tahap resampling, filter, normalisasi dan IQR, 0 baris dibuang. ADC clipping dapat menghasilkan ekstrem berulang, tetapi kuantisasi juga dapat menghasilkan pola yang sama. Flag ini dipertahankan untuk inspeksi. Jam absolut dan nomor urut akuisisi perangkat tidak tersedia. Kelengkapan grid waktu relatif diperiksa dari header WAV atau ukuran matriks simulasi.",
            "", "## Pemisahan dan risiko leakage","",
            "| Sumber | Split | Grup | Normal | Bocor |","|---|---|---:|---:|---:|"]
    for (source,split),p in d.groupby(["source","split"]):
        lines.append(f"| {source} | {split} | {p.group.nunique()} | {(p.label==0).sum()} | {(p.label==1).sum()} |")
    lines+=["","Duplikat eksak dibersihkan sebelum pemisahan. Audit juga menguji jendela PCM nonkonstan sepanjang 250 ms setiap 125 ms pada rekaman nyata. Tidak ada hash jendela yang sama melintasi split. Audit ini tidak dapat mendeteksi semua salinan bergeser, ditranskode atau direkam ulang.",
            "", "Seluruh rekaman dari satu sesi simulasi masuk partisi yang sama. Untuk Dongguan, pengelompokan konservatif memakai material dan wilayah lintas perangkat, tekanan, debit, serta nomor klip. Wilayah NA berarti tidak diketahui. Satu grup uji nyata dan satu grup validasi membatasi estimasi variasi antarlokasi. ID sesi asli, nomor seri sensor dan identitas pipa belum terverifikasi. Rekaman nyata yang berdekatan mungkin masih berkorelasi.",
            "", "Imputasi median dan pemilihan scaler pada model tabular dijalankan ulang dalam setiap fold latih. Pipeline memilih RobustScaler untuk proporsi pencilan di atas 3,5%, PowerTransformer untuk median skew absolut di atas 1, dan StandardScaler pada kondisi lain. Fitur simulator, label, nama berkas, grup, source dan penanda QA tidak masuk model. Kalibrasi bias MiniRocket, normalisasi spektrogram CNN dan bobot kelas hanya memakai train fold.",
            "", "## Pemodelan dan lokalisasi","",
            "LightGBM, XGBoost, CatBoost, MiniRocket tsai, dan CNN 1D pada sumbu waktu spektrogram dibandingkan terpisah per sumber. Optuna menjalankan tiga percobaan per keluarga, dengan tiga fold StratifiedGroupKFold dan F1-macro rerata. Regresi logistik stacking dilatih dari prediksi out-of-fold dua keluarga dengan CV terbaik. Pemilihan hiperparameter dan pembuatan prediksi meta memakai fold train yang sama, sehingga CV merupakan skor seleksi. Validasi dan test tetap di luar proses fit. Tabel scores dan predictions menyimpan hasil semua model. Learning curve memakai model tabular dengan CV terbaik.",
            "",f"Lokalisasi dievaluasi pada seluruh {loc['n']} kejadian bocor simulasi, termasuk kejadian yang lolos dari detektor. Pencarian grid 0,1 m meminimalkan selisih waktu tiba terhadap tiga pasangan sensor, dibobot dengan kuadrat korelasi. HuberRegressor mengalibrasi posisi memakai kejadian bocor train. MAE {loc['mae_m']:.2f} m, median {loc['median_m']:.2f} m, RMSE {loc['rmse_m']:.2f} m dan persentil ke-90 {loc['p90_m']:.2f} m. Detektor mengenali {loc['detected']} dari {loc['n']} kejadian tersebut. Data nyata mono dan tidak memiliki koordinat target, sehingga error posisi lapangan belum dapat dihitung.",
            "", "## Interpretasi dan batasan","",
            "Generator menggunakan kecepatan rambat tetap 1.500 m/s, redaman geometris dan eksponensial, delay fraksional, noise arus, gelombang, harmonik kapal, chirp biota serta noise sensor. Hubungan pusat pita dengan tekanan dan diameter merupakan asumsi sintetis. Skor simulasi mencerminkan generalisasi ke sesi baru dengan generator yang sama. Pantulan dasar laut, gelombang terpandu pada dinding pipa, dispersi, sinkronisasi jam nyata dan perubahan pemasangan akan mengubah sinyal.",
            "", "Kurva SNR memakai semua klip uji yang sama di tiap tingkat. Sumbu menunjukkan daya total rekaman terhadap noise tambahan berpita, sehingga dapat dihitung juga untuk kontrol normal. SNR fisik kebocoran hanya tersedia di simulator. Berkas CSV menyimpan hasil per tingkat.",
            "", "Kandidat penyebab kesalahan mencakup perpindahan domain material–wilayah, noise yang menyerupai kebocoran, dan hilangnya informasi amplitudo absolut saat normalisasi. Pengaruh masing-masing memerlukan eksperimen terkontrol. Untuk menguji transfer ke pipa bawah laut, langkah berikutnya adalah mengumpulkan rekaman multisensor tersinkron dengan ID sesi, posisi dan tekanan terukur, lalu membekukan satu segmen pipa sebagai uji eksternal. Penambahan data atau tuning lanjutan membutuhkan set uji baru.",
            "", "## Berkas","", "[Dataset akhir](results/dataset.csv) · [Kamus data](DATA_DICTIONARY.md) · [Gambar PNG](results/figures/) · [Cara menjalankan](README.md)"]
    reviewed=d.merge(qa[["id","repeated_extrema"]],on="id",validate="one_to_one")
    flagged=reviewed.query("source=='real' and iqr_flags>0")
    leak_flag=flagged[flagged.label==1]
    normal_flag=flagged[flagged.label==0]
    diagnostic=[
        "Pada data nyata, penanda IQR muncul pada "
        f"{len(leak_flag)} klip bocor dan {len(normal_flag)} klip normal. "
        f"Di antaranya, {leak_flag.repeated_extrema.sum()} klip bocor dan {normal_flag.repeated_extrema.sum()} klip normal juga memiliki ekstrem berulang. "
        "Ketimpangan ini menunjukkan potensi pengaruh kuantisasi atau pengaturan perekam terhadap klasifikasi. Memeriksa jenis perangkat, gain dan tingkat saturasi pada sesi independen akan membantu membedakannya dari sinyal bocor.",
        "",
        "| SNR bocor simulasi (dB) | Kejadian uji | MAE posisi (m) |",
        "|---:|---:|---:|"]
    pred=pd.read_csv(OUT/"predictions_simulasi.csv").query("label==1").copy()
    for snr,g in pred.groupby("snr_db"):
        diagnostic.append(f"| {snr:.0f} | {len(g)} | {(g.pred_m-g.position_m).abs().mean():.2f} |")
    before=lines.index("## Berkas")
    lines[before:before]=diagnostic+[""]
    (ROOT/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    publish()
