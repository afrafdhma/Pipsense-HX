"""Publish a verified clean dataset, test figures and an offline acoustic replay."""
from pathlib import Path
import json
import shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from collect import ROOT, OUT, FS, SENSORS

DEST = ROOT / "PipeSense_HX"
CLEAN = DEST / "dataset_bersih"
FIG = DEST / "gambar_final"
CYAN, ORANGE, BLUE = "#45e4c4", "#ffaf67", "#85b8ff"


def style(ax):
    ax.set_facecolor("#10252b")
    ax.tick_params(colors="#c9dddc")
    for spine in ax.spines.values():
        spine.set_color("#436069")
    ax.xaxis.label.set_color("#d2e5e3")
    ax.yaxis.label.set_color("#d2e5e3")
    ax.title.set_color("#e9faf6")


def panel(row,wave):
    fig,(rad,trace)=plt.subplots(1,2,figsize=(12,5),width_ratios=[1,1.55],layout="constrained",facecolor="#0b1c21")
    for ax in (rad,trace):
        style(ax)
    for radius in [10,20,30,40,50]:
        rad.add_patch(plt.Circle((50,0),radius,fill=False,color="#35565b",lw=.9))
    for angle in np.arange(0,180,30):
        dx,dy=50*np.cos(np.deg2rad(angle)),50*np.sin(np.deg2rad(angle))
        rad.plot([50-dx,50+dx],[-dy,dy],color="#24434b",lw=.8)
    rad.plot([0,100],[0,0],lw=7,color="#618089")
    rad.scatter(SENSORS,[0]*3,marker="s",color=BLUE,s=30,zorder=3)
    x=row.position_m
    rad.plot(x+np.array([1,-1,.8,-1.3,0]),[4,2,0,-2,-4],color=ORANGE,lw=2.6)
    rad.scatter(row.pred_m,0,facecolor="none",edgecolor=CYAN,s=170,lw=2,zorder=4)
    rad.set(aspect="equal",xlim=(-5,105),ylim=(-54,54),yticks=[],xticks=[0,25,50,75,100],xlabel="Posisi sepanjang pipa (m)",title="Lokasi pada pipa 100 m")
    rad.text(.5,.91,f"Retakan ilustratif  {x:.1f} m",transform=rad.transAxes,color=ORANGE,ha="center")
    rad.text(.5,.05,f"Prediksi  {row.pred_m:.1f} m   |   Error  {abs(x-row.pred_m):.1f} m",transform=rad.transAxes,color=CYAN,ha="center")
    for j,(ch,c) in enumerate(zip(wave,[CYAN,BLUE,ORANGE])):
        trace.plot(np.arange(len(ch))/FS,ch+(2-j)*2.1,lw=.54,color=c)
    trace.set(yticks=[0,2.1,4.2],yticklabels=["H3 · 100 m","H2 · 48 m","H1 · 0 m"],xlabel="Waktu (s)",xlim=(0,1),title="Amplitudo relatif per hidrofon")
    fig.suptitle(f"PipeSense HX   /   Simulasi {row.id}   ·   SNR {row.snr_db:.0f} dB",color="white",size=17)
    fig.savefig(FIG/"radar_hx.png",dpi=170)
    plt.close(fig)


def publish():
    CLEAN.mkdir(parents=True,exist_ok=True)
    FIG.mkdir(parents=True,exist_ok=True)
    manifest=pd.read_csv(OUT/"clean_manifest.csv")
    qa=pd.read_csv(OUT/"cleaning.csv").query("status=='accepted'")
    data=pd.read_csv(OUT/"dataset.csv")
    assert data.id.is_unique and set(data.id)==set(qa.id)==set(manifest.id)
    assert data.groupby(["source","group"]).split.nunique().max()==1
    for filename in ["DATA_DICTIONARY.md","SOURCES.md"]:
        shutil.copy2(ROOT/filename,CLEAN/filename)
    shutil.copy2(OUT/"dataset.csv",CLEAN/"dataset.csv")
    for png in (OUT/"figures").glob("*.png"):
        with Image.open(png) as im:
            im.verify()
        shutil.copy2(png,FIG/png.name)
    records=[]
    comparisons=[]
    for source,part in data.groupby("source"):
        wave=np.load(OUT/f"waves_{source}.npy",allow_pickle=False)
        ordered=manifest[manifest.source==source].copy()
        assert ordered.id.tolist()==part.id.tolist() and len(wave)==len(part)
        assert wave.shape[1:]==(1 if source=="real" else 3,FS) and np.isfinite(wave).all()
        ordered.insert(0,"wave_index",np.arange(len(wave)))
        ordered.to_csv(CLEAN/f"indeks_{source}.csv",index=False)
        shutil.copy2(OUT/f"waves_{source}.npy",CLEAN/f"waves_{source}.npy")
        pred=pd.read_csv(OUT/f"predictions_{source}.csv")
        mask=part.split.eq("test").to_numpy()
        assert pred.id.tolist()==part.loc[mask,"id"].tolist()
        np.testing.assert_array_equal(pred.label,part.loc[mask,"label"])
        scores=pd.read_csv(OUT/f"scores_{source}.csv").query("split=='test'")
        for s in scores.itertuples():
            p=pred[s.model]
            actual=[accuracy_score(pred.label,p>=.5),f1_score(pred.label,p>=.5,average="macro"),roc_auc_score(pred.label,p)]
            np.testing.assert_allclose(actual,[s.accuracy,s.f1_macro,s.auc])
            comparisons.append(dict(source=source,model=s.model,terpilih=s.chosen,n=len(p),benar=int(((p>=.5)==pred.label).sum()),akurasi=actual[0],f1_macro=actual[1],roc_auc=actual[2]))
        chosen=scores.loc[scores.chosen,"model"].item()
        testwaves=wave[mask]
        if source=="simulasi":
            leaks=pred.query("label==1")
            errors=(leaks.position_m-leaks.pred_m).abs()
            median=errors.sort_values().index[len(errors)//2]
            panel(pred.iloc[median],testwaves[median])
        for i,r in pred.iterrows():
            chunks=testwaves[i].reshape(len(testwaves[i]),200,-1)
            envelope=np.stack((chunks.min(axis=-1),chunks.max(axis=-1)),axis=-1).round(4)
            records.append(dict(id=r.id,source=source,label=int(r.label),score=float(r[chosen]),model=chosen,
                                truth=None if pd.isna(r.position_m) else r.position_m,
                                pos=None if pd.isna(r.get("pred_m")) else r.pred_m,
                                wave=envelope.tolist()))
        if source=="real":
            fig,axes=plt.subplots(2,1,sharex=True,layout="constrained",figsize=(9,5))
            for ax,label in zip(axes,[0,1]):
                i=np.flatnonzero(pred.label==label)[0]
                ax.plot(np.arange(FS)/FS,testwaves[i,0],color="#107a75",lw=.6)
                ax.set(title=f"Label {['normal','bocor'][label]}  ·  skor {chosen} {pred.iloc[i][chosen]:.3f}",ylabel="Amplitudo relatif",ylim=(-1.05,1.05))
            axes[-1].set_xlabel("Waktu (s)")
            fig.suptitle("Rekaman nyata · dua contoh dari data uji")
            fig.savefig(FIG/"gelombang_rekaman_nyata.png",dpi=160)
            plt.close(fig)
    table=pd.DataFrame(comparisons)
    table.to_csv(DEST/"perbandingan_uji.csv",index=False)
    fig,ax=plt.subplots(figsize=(8,4.8),layout="constrained")
    for offset,(source,part) in zip([-.2,.2],table.groupby("source")):
        bars=ax.barh(np.arange(len(part))+offset,100*part.akurasi,height=.34,label=source,color="#177e78" if source=="real" else "#dc8244")
        ax.bar_label(bars,fmt="%.1f%%",padding=3,fontsize=8)
    ax.set(yticks=np.arange(len(part)),yticklabels=part.model,xlim=(0,111),xlabel="Akurasi pada data uji (%)",title="Deteksi kebocoran · perbandingan enam model")
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.14),ncol=2,frameon=False)
    fig.savefig(FIG/"perbandingan_akurasi.png",dpi=160)
    plt.close(fig)
    template=(ROOT/"hx_template.html").read_text(encoding="utf-8-sig")
    payload=json.dumps(records,separators=(",",":"),allow_nan=False).replace("<",r"\u003c")
    (DEST/"radar_hx.html").write_text(template.replace("__RECORDS__",payload),encoding="utf8")
    (CLEAN/"README.txt").write_text("dataset.csv memuat fitur dan label. indeks_real.csv dan indeks_simulasi.csv menghubungkan ID dengan wave_index dalam waves_*.npy (rekaman, kanal, sampel). FS 4000 Hz. Kolom path merujuk pada arsip asli proyek. Nilai kosong untuk kanal atau posisi yang tidak tersedia dijelaskan di DATA_DICTIONARY.md. Flag IQR dipertahankan. Atribusi data nyata ada di SOURCES.md.",encoding="utf8")


if __name__=="__main__":
    publish()
