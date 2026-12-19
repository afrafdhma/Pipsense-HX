"""Create figures solely from frozen predictions and fixed test recordings."""
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay,
                             accuracy_score, average_precision_score, confusion_matrix)
from scipy import signal
from collect import OUT, FS, SENSORS
from features import extract
from models import inputs

FIG = OUT/"figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"figure.figsize":(7,4.2),"figure.dpi":130,"axes.spines.top":False,
                     "axes.spines.right":False,"font.size":10,"savefig.facecolor":"white"})


def save(name):
    plt.tight_layout()
    plt.savefig(FIG/(name+".png"),bbox_inches="tight")
    plt.close()


def make(source,d):
    d=d.reset_index(drop=True)
    te=d.split.eq("test").to_numpy()
    wave=np.load(OUT/f"waves_{source}.npy")[te]
    pred=pd.read_csv(OUT/f"predictions_{source}.csv")
    assert list(pred.id)==list(d.loc[te,"id"])
    bundle=joblib.load(OUT/f"models_{source}.joblib")
    chosen=bundle["chosen"]
    title=f"{source} · {chosen}"
    y,p=pred.label,pred[chosen]
    ConfusionMatrixDisplay(confusion_matrix(y,p>=.5),display_labels=["Normal","Bocor"]).plot(cmap="Blues",colorbar=False)
    plt.title("Confusion matrix | "+title)
    save(source+"_confusion")
    RocCurveDisplay.from_predictions(y,p)
    plt.plot([0,1],[0,1],"--",color="gray")
    plt.title("ROC | "+title)
    save(source+"_roc")
    PrecisionRecallDisplay.from_predictions(y,p)
    plt.axhline(y.mean(),linestyle="--",color="gray",label="Prevalensi bocor")
    plt.legend()
    plt.title("Precision–recall | "+title)
    save(source+"_pr")
    scores=pd.read_csv(OUT/f"scores_{source}.csv").query("split=='test'").set_index("model")
    scores[["f1_macro","auc"]].plot.barh(color=["#087e83","#f9aa51"])
    plt.xlim(0,1.04)
    plt.title("Perbandingan pada data uji | "+source)
    save(source+"_models")
    learn=pd.read_csv(OUT/f"learning_{source}.csv")
    plt.plot(learn.n,learn.f1_val,"o-",color="#087e83")
    plt.xlabel("Klip latih dari grup utuh")
    plt.ylabel("F1-macro validasi")
    plt.ylim(0,1.04)
    plt.title("Learning curve | "+source+" · "+learn.model[0])
    save(source+"_learning")
    imp=pd.read_csv(OUT/f"importance_{source}.csv").nlargest(10,"importance").sort_values("importance")
    plt.barh(imp.feature,imp.importance,color="#087e83")
    plt.xlabel("Importance bawaan model")
    plt.title(source+" · "+imp.model.iloc[0])
    save(source+"_importance")
    fig,axes=plt.subplots(1,2,sharey=True,figsize=(8,3.5),layout="constrained")
    for ax,label in zip(axes,[0,1]):
        x=wave[np.flatnonzero(y==label)[0],0]
        f,t,z=signal.stft(x,fs=FS,nperseg=128,noverlap=96)
        im=ax.pcolormesh(t,f,20*np.log10(abs(z)+1e-9),shading="auto",vmin=-80,vmax=-10,cmap="magma")
        ax.set(title=["Normal","Bocor"][label],xlabel="Waktu (s)")
    axes[0].set_ylabel("Frekuensi (Hz)")
    fig.suptitle("Spektrogram kanal pertama | "+source)
    fig.colorbar(im,ax=axes,label="dB relatif")
    fig.savefig(FIG/f"{source}_spectrogram.png")
    plt.close(fig)
    # Paired perturbation: same noise direction for every level, same clips, fixed model.
    rng=np.random.default_rng(731)
    noise=rng.normal(size=wave.shape)
    noise=signal.sosfiltfilt(signal.butter(4,[30,1750],fs=FS,btype="bandpass",output="sos"),noise)
    noise*=np.sqrt(np.mean(wave**2,axis=-1,keepdims=True)/np.mean(noise**2,axis=-1,keepdims=True))
    stress=[]
    for level in [-12,-6,0,6,12,24]:
        w=wave+noise*10**(-level/20)
        w=(w/np.max(abs(w),axis=(1,2),keepdims=True)).astype("float32")
        names=bundle["top"] if chosen=="Stacking" else [chosen]
        features=None
        if any(n not in ("MiniRocket","CNN1D") for n in names):
            features=pd.DataFrame([extract(x) for x in w])[bundle["features"]].to_numpy()
        probs=[bundle["models"][n].predict(inputs(n,w,features)) for n in names]
        prob=bundle["stack"].predict_proba(np.column_stack(probs))[:,1] if chosen=="Stacking" else probs[0]
        stress.append(dict(source=source,snr_added_db=level,accuracy=accuracy_score(y,prob>=.5),n=len(y)))
    st=pd.DataFrame(stress)
    st.to_csv(OUT/f"snr_{source}.csv",index=False)
    plt.plot(st.snr_added_db,st.accuracy,"o-",color="#087e83")
    plt.axhline(accuracy_score(y,p>=.5),ls="--",color="gray",label="Tanpa noise tambahan")
    plt.legend()
    plt.ylim(0,1.04)
    plt.xlabel("Rasio daya rekaman terhadap noise tambahan (dB)")
    plt.ylabel("Akurasi uji")
    plt.title("Ketahanan terhadap noise | "+title)
    save(source+"_snr")
    if source=="simulasi":
        leaks=pred[pred.label==1].copy()
        e=abs(leaks.position_m-leaks.pred_m)
        loc=dict(n=len(e),mae_m=e.mean(),median_m=e.median(),rmse_m=np.sqrt(np.mean(e**2)),p90_m=e.quantile(.9),detected=int((leaks[chosen]>=.5).sum()))
        (OUT/"localization.json").write_text(json.dumps(loc,indent=2))
        plt.scatter(leaks.position_m,leaks.pred_m,c=leaks.snr_db,cmap="viridis",edgecolor="#333333")
        plt.plot([0,100],[0,100],"--",color="gray")
        plt.colorbar(label="SNR bocor simulasi (dB)")
        plt.xlabel("Posisi sebenarnya (m)")
        plt.ylabel("Prediksi (m)")
        plt.title(f"Lokalisasi simulasi | MAE {e.mean():.2f} m")
        save("simulasi_localization")
        row=leaks.iloc[0]
        fig,ax=plt.subplots(figsize=(8,2.8))
        ax.axhline(0,lw=9,color="#578497")
        ax.scatter(SENSORS,[0]*3,marker="s",s=100,color="#023c45",label="Hidrofon",zorder=3)
        for value,level,label,c in [(row.position_m,.55,"Bocor","#cb6421"),(row.pred_m,-.55,"Prediksi","#087e83")]:
            ax.annotate(f"{label} {value:.1f} m",xy=(value,0),xytext=(value,level),ha="center",arrowprops=dict(arrowstyle="->",color=c),color=c)
        ax.set(xlim=(-6,106),ylim=(-.85,.85),yticks=[],xticks=SENSORS,xlabel="Jarak sepanjang pipa (m)",title=f"Simulasi | rekaman {row.id}")
        ax.legend(loc="upper right")
        save("simulasi_diagram")


if __name__=="__main__":
    for source,d in pd.read_csv(OUT/"dataset.csv").groupby("source"):
        make(source,d)
