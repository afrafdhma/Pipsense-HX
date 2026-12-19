import json
import joblib
import numpy as np
import pandas as pd
import optuna
from sklearn.linear_model import LogisticRegression, HuberRegressor
from sklearn.metrics import f1_score,roc_auc_score,average_precision_score,accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from models import AcousticModel,FAMILIES,propose,inputs
from collect import OUT, SENSORS,C

def scores(y,p):
    return dict(f1_macro=f1_score(y,p>=.5,average="macro"),auc=roc_auc_score(y,p),ap=average_precision_score(y,p),accuracy=accuracy_score(y,p>=.5))


def locate(d):
    grid=np.linspace(0,100,1001)
    pairs=[(0,1),(0,2),(1,2)]
    expected=np.array([(abs(grid-SENSORS[j])-abs(grid-SENSORS[i]))/C for i,j in pairs])
    delays=d[[f"lag_{i}_{j}" for i,j in pairs]].to_numpy()
    weights=d[[f"corr_{i}_{j}" for i,j in pairs]].to_numpy().clip(.01,1)**2
    costs=(np.abs(delays[:,:,None]-expected)*weights[:,:,None]).sum(axis=1)
    return grid[costs.argmin(axis=1)].reshape(-1,1)


def run(source,d):
    d=d.reset_index(drop=True)
    cols=[c for c in d if c.startswith(("ch","lag_","corr_")) and d[c].notna().any()]
    wave=np.load(OUT/f"waves_{source}.npy")
    y=d.label.to_numpy()
    groups=d.group.to_numpy()
    tr,va,te=[np.flatnonzero(d.split==s) for s in ("train","val","test")]
    splits=list(StratifiedGroupKFold(3,shuffle=True,random_state=121).split(tr,y[tr],groups[tr]))
    for a,b in splits:
        assert set(groups[tr[a]]).isdisjoint(groups[tr[b]])
        assert len(np.unique(y[tr[b]]))==2
    fitted,params,oofs,cv,allinputs={},{},{},{},{}
    predval={}
    for name in FAMILIES:
        X=inputs(name,wave,d[cols].to_numpy())
        allinputs[name]=X
        def evaluate(trial):
            param=propose(name,trial)
            oof=np.empty(len(tr))
            values=[]
            for a,b in splits:
                model=AcousticModel(name,param).fit(X[tr[a]],y[tr[a]])
                oof[b]=model.predict(X[tr[b]])
                values.append(f1_score(y[tr[b]],oof[b]>=.5,average="macro"))
            trial.set_user_attr("oof",oof.tolist())
            return np.mean(values)
        study=optuna.create_study(direction="maximize",sampler=optuna.samplers.TPESampler(seed=73))
        study.optimize(evaluate,n_trials=3)
        best=study.best_trial
        params[name]=best.params
        oofs[name]=best.user_attrs["oof"]
        cv[name]=best.value
        fitted[name]=AcousticModel(name,best.params).fit(X[tr],y[tr])
        predval[name]=fitted[name].predict(X[va])
        print(source,name,"CV",round(best.value,3),flush=True)
    top=sorted(cv,key=cv.get,reverse=True)[:2]
    stack=LogisticRegression(class_weight="balanced").fit(np.column_stack([oofs[n] for n in top]),y[tr])
    predval["Stacking"]=stack.predict_proba(np.column_stack([predval[n] for n in top]))[:,1]
    chosen=max(predval,key=lambda n:scores(y[va],predval[n])["f1_macro"])
    bundle=dict(chosen=chosen,models=fitted,stack=stack,top=top,features=cols)
    joblib.dump(bundle,OUT/f"models_{source}.joblib",compress=2)
    predictions={n:m.predict(allinputs[n][te]) for n,m in fitted.items()}
    predictions["Stacking"]=stack.predict_proba(np.column_stack([predictions[n] for n in top]))[:,1]
    table=[]
    for name,p in predictions.items():
        for split,truth,prob in [("val",y[va],predval[name]),("test",y[te],p)]:
            table.append(dict(source=source,model=name,split=split,chosen=name==chosen,cv_f1=cv.get(name),**scores(truth,prob)))
    pd.DataFrame(table).to_csv(OUT/f"scores_{source}.csv",index=False)
    pred=d.iloc[te].copy()
    for name,p in predictions.items():
        pred[name]=p
    if source=="simulasi":
        leaks=d.iloc[tr].query("label==1")
        reg=HuberRegressor().fit(locate(leaks),leaks.position_m)
        joblib.dump(reg,OUT/"position.joblib")
        mask=pred.label==1
        pred.loc[mask,"pred_m"]=reg.predict(locate(pred[mask])).clip(0,100)
    pred.to_csv(OUT/f"predictions_{source}.csv",index=False)
    base=max(FAMILIES[:3],key=cv.get)
    imp=fitted[base].estimator[-1].feature_importances_
    pd.DataFrame(dict(source=source,feature=cols,importance=imp,model=base)).to_csv(OUT/f"importance_{source}.csv",index=False)
    learning=[]
    train_groups=np.random.default_rng(812).permutation(np.unique(groups[tr]))
    for k in sorted(set([max(2,len(train_groups)//3),max(3,2*len(train_groups)//3),len(train_groups)])):
        idx=tr[np.isin(groups[tr],train_groups[:k])]
        m=AcousticModel(base,params[base]).fit(allinputs[base][idx],y[idx])
        learning.append(dict(source=source,groups=k,n=len(idx),model=base,f1_val=scores(y[va],m.predict(allinputs[base][va]))["f1_macro"]))
    pd.DataFrame(learning).to_csv(OUT/f"learning_{source}.csv",index=False)
    (OUT/f"training_{source}.json").write_text(json.dumps(dict(params=params,scalers={n:type(fitted[n].estimator[1].scaler_).__name__ for n in FAMILIES[:3]},top=top,chosen=chosen),indent=2))


if __name__=="__main__":
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    for source,part in pd.read_csv(OUT/"dataset.csv").groupby("source"):
        run(source,part)
