from itertools import combinations
import numpy as np
import pandas as pd
from scipy import fft, signal, stats
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler, RobustScaler, PowerTransformer
from collect import FS, OUT, SENSORS, C


class AutoScaler(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        q1, q3 = np.percentile(X, [25, 75], axis=0)
        spread = q3-q1
        flagged = (X < q1-1.5*spread) | (X > q3+1.5*spread)
        varying = X[:,np.std(X,axis=0)>1e-9]
        skew = np.median(abs(stats.skew(varying,axis=0))) if varying.size else 0
        self.scaler_ = RobustScaler() if flagged.mean()>.035 else PowerTransformer() if skew>1 else StandardScaler()
        try:
            self.scaler_.fit(X)
        except (ValueError, FloatingPointError):
            self.scaler_ = RobustScaler().fit(X)
        return self

    def transform(self, X):
        return self.scaler_.transform(X)


def spectrum(x):
    return abs(signal.stft(x,fs=FS,nperseg=128,noverlap=96,boundary=None,padded=False)[2])**2


def extract(wave):
    f = np.fft.rfftfreq(128,1/FS)
    mel_edges = 700*(10**(np.linspace(0,2595*np.log10(1+FS/1400),22)/2595)-1)
    filters = np.array([np.maximum(0,np.minimum((f-l)/(m-l),(r-f)/(r-m))) for l,m,r in zip(mel_edges,mel_edges[1:],mel_edges[2:])])
    features = {}
    for j,x in enumerate(wave):
        spec = spectrum(x)
        p = spec.mean(axis=1)
        p /= max(p.sum(),1e-15)
        centroid = np.dot(f,p)
        local = dict(rms=np.sqrt(np.mean(x*x)), kurtosis=stats.kurtosis(x), skew=stats.skew(x), zcr=np.mean(np.diff(np.signbit(x))), centroid=centroid, bandwidth=np.sqrt(np.dot((f-centroid)**2,p)), rolloff=f[np.searchsorted(p.cumsum(),.85)])
        for lo,hi in [(30,125),(125,300),(300,700),(700,1200),(1200,1751)]:
            local[f"band_{lo}_{hi}"]=p[(f>=lo)&(f<hi)].sum()
        cepstra = fft.dct(np.log(filters@spec+1e-12),axis=0,norm="ortho")
        local.update({f"mfcc_{i}":v for i,v in enumerate(cepstra[:13].mean(axis=1))})
        a=x
        for i in range(1,5):
            even,odd=a[::2],a[1::2]
            local[f"haar_{i}"]=np.mean((even-odd)**2)/2
            a=(even+odd)/np.sqrt(2)
        features.update({f"ch{j}_{k}":v for k,v in local.items()})
    for i,j in combinations(range(len(wave)),2):
        lag=int(np.ceil(abs(SENSORS[j]-SENSORS[i])*FS/C))
        corr=signal.correlate(wave[j],wave[i],mode="full",method="fft")
        mid=len(wave[i])-1
        limited=corr[mid-lag:mid+lag+1]
        peak=np.argmax(limited)
        features[f"lag_{i}_{j}"]=(peak-lag)/FS
        features[f"corr_{i}_{j}"]=limited[peak]/(np.linalg.norm(wave[i])*np.linalg.norm(wave[j]))
    return features


def build():
    frames=[]
    for source,part in pd.read_csv(OUT/"clean_manifest.csv").groupby("source"):
        wave=np.load(OUT/f"waves_{source}.npy")
        feat=pd.DataFrame([extract(x) for x in wave])
        train=feat[part.split.eq("train").to_numpy()]
        q1,q3=train.quantile(.25),train.quantile(.75)
        outside=(feat<q1-1.5*(q3-q1)) | (feat>q3+1.5*(q3-q1))
        part=part.reset_index(drop=True)
        part["iqr_flags"]=outside.sum(axis=1)
        frames.append(pd.concat([part,feat],axis=1))
        print(source,len(feat),feat.shape[1],int((outside.any(axis=1)).sum()),"flagged; 0 removed",int(feat.isna().sum().sum()),"missing")
    pd.concat(frames,ignore_index=True).to_csv(OUT/"dataset.csv",index=False)


if __name__=="__main__":
    build()
