"""All model inputs are waveforms or whitelisted acoustic features."""
import numpy as np
import torch
from torch import nn
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from scipy import signal
from tsai.models.MINIROCKET_Pytorch import MiniRocketFeatures
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from features import AutoScaler, spectrum

FAMILIES = ["LightGBM","XGBoost","CatBoost","MiniRocket","CNN1D"]


def propose(name, trial):
    if name=="MiniRocket":
        return {"features":trial.suggest_categorical("features",[168,336]),"C":trial.suggest_float("C",.02,2,log=True)}
    if name=="CNN1D":
        return {"width":trial.suggest_categorical("width",[12,24]),"lr":trial.suggest_float("lr",.001,.008,log=True)}
    return {"depth":trial.suggest_int("depth",2,5),"rate":trial.suggest_float("rate",.04,.18,log=True)}


def inputs(name, wave, features):
    if name=="MiniRocket":
        return signal.resample_poly(wave,1,4,axis=-1).astype("float32")
    if name=="CNN1D":
        s=np.log(spectrum(wave)+1e-10)
        return s.reshape(len(wave),-1,s.shape[-1]).astype("float32")
    return features


class AcousticModel:
    def __init__(self, name, params):
        self.name, self.params = name, params

    def rocket_features(self, x):
        with torch.no_grad():
            return torch.cat([self.network(batch) for batch in torch.from_numpy(x).split(8)]).numpy()

    def fit(self, X, y):
        torch.manual_seed(73)
        torch.set_num_threads(2)
        p=self.params
        weights=compute_sample_weight("balanced",y)
        if self.name=="MiniRocket":
            self.network=MiniRocketFeatures(X.shape[1],X.shape[2],num_features=p["features"],random_state=73)
            self.network.fit(X,chunksize=16)
            self.estimator=make_pipeline(StandardScaler(),LogisticRegression(C=p["C"],class_weight="balanced",max_iter=400))
            self.estimator.fit(self.rocket_features(X),y)
        elif self.name=="CNN1D":
            self.mean=X.mean(axis=(0,2),keepdims=True)
            self.std=X.std(axis=(0,2),keepdims=True).clip(.001)
            x=torch.from_numpy((X-self.mean)/self.std)
            target=torch.tensor(y,dtype=torch.float32)
            sample_weight=torch.tensor(weights,dtype=torch.float32)
            w=p["width"]
            self.network=nn.Sequential(nn.Conv1d(X.shape[1],w,5,padding=2),nn.ReLU(),nn.Conv1d(w,w,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool1d(1),nn.Flatten(),nn.Linear(w,1))
            optimizer=torch.optim.AdamW(self.network.parameters(),lr=p["lr"])
            for _ in range(12):
                for idx in torch.randperm(len(x)).split(32):
                    optimizer.zero_grad()
                    z=self.network(x[idx]).flatten()
                    loss=nn.functional.binary_cross_entropy_with_logits(z,target[idx],weight=sample_weight[idx])
                    loss.backward()
                    optimizer.step()
            self.network.eval()
        else:
            if self.name=="LightGBM":
                estimator=LGBMClassifier(n_estimators=65,max_depth=p["depth"],learning_rate=p["rate"],min_child_samples=6,verbosity=-1,n_jobs=2,random_state=73)
            elif self.name=="XGBoost":
                estimator=XGBClassifier(n_estimators=65,max_depth=p["depth"],learning_rate=p["rate"],n_jobs=2,random_state=73)
            else:
                estimator=CatBoostClassifier(iterations=65,depth=p["depth"],learning_rate=p["rate"],thread_count=2,verbose=False,allow_writing_files=False,random_seed=73)
            self.estimator=make_pipeline(SimpleImputer(strategy="median"),AutoScaler(),estimator)
            self.estimator.fit(X,y,**{self.estimator.steps[-1][0]+"__sample_weight":weights})
        return self

    def predict(self,X):
        if self.name=="CNN1D":
            with torch.no_grad():
                return self.network(torch.from_numpy((X-self.mean)/self.std)).flatten().sigmoid().numpy()
        if self.name=="MiniRocket":
            X=self.rocket_features(X)
        return self.estimator.predict_proba(X)[:,1]
