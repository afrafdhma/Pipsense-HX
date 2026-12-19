from collections import Counter
from hashlib import sha256
import json
import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy import signal
from sklearn.model_selection import StratifiedGroupKFold
from collect import ROOT, DATA, OUT, FS, N


def filter_wave(x, rate):
    x -= x.mean(axis=1, keepdims=True)
    if rate != FS:
        x = signal.resample_poly(x, FS, rate, axis=-1)
    x = signal.sosfiltfilt(signal.butter(4,[30,1750],btype="bandpass",fs=FS,output="sos"),x)
    x /= max(np.max(abs(x)),1e-12)
    return x.astype("float32")


def clean():
    OUT.mkdir(exist_ok=True)
    manifest = pd.read_csv(DATA/"manifest.csv")
    audit, kept, waves = [], [], {}
    for row in manifest.itertuples(index=False):
        path = ROOT / row.path
        detail = dict(id=row.id, source=row.source, missing_samples=0, repeated_extrema=False)
        status = "accepted"
        if row.source == "real":
            rate, raw = wavfile.read(path)
            raw = raw.reshape(-1, 1).T
        else:
            raw, rate = np.load(path), FS
        detail["input_hz"] = rate
        if raw.dtype.kind not in "iuf" or raw.ndim != 2:
            status = "invalid_type"
        elif raw.shape[1] != rate:
            status = "truncated_or_wrong_duration"
        else:
            detail["hash"] = sha256(np.ascontiguousarray(raw).tobytes()).hexdigest()
            x = raw.astype(float)
            for ch in x:
                bad = ~np.isfinite(ch)
                detail["missing_samples"] += int(bad.sum())
                if bad.sum() > len(ch)*.01:
                    status = "too_many_missing"
                    break
                if bad.any():
                    ch[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), ch[~bad])
                if np.ptp(ch) == 0:
                    status = "flat_channel"
                    break
                detail["repeated_extrema"] |= bool(np.mean((ch==ch.min()) | (ch==ch.max())) > .02)
        detail["status"] = status
        audit.append(detail)
        if status != "accepted":
            continue
        waves[row.id] = filter_wave(x, rate)
        kept.append(row._asdict())
    qa = pd.DataFrame(audit)
    good = qa.status.eq("accepted")
    # Drop every member when identical content crosses a group or label boundary.
    merged = qa[good].merge(manifest[["id","label","group"]],on="id")
    groups = merged.groupby(["source","hash"])
    ambiguous = (groups.label.transform("nunique")>1) | (groups.group.transform("nunique")>1)
    for mask, reason in [(ambiguous,"duplicate_cross_group_or_label"),(~ambiguous & merged.duplicated(["source","hash"]), "duplicate")]:
        qa.loc[qa.id.isin(merged.loc[mask,"id"]), "status"] = reason
    qa.to_csv(OUT/"cleaning.csv", index=False)
    df = pd.DataFrame(kept)
    df = df[df.id.isin(qa.loc[qa.status=="accepted","id"])].copy()
    for source, part in df.groupby("source"):
        folds = list(StratifiedGroupKFold(5,shuffle=True,random_state=239).split(part,part.label,part.group))
        choices = [b for _,b in folds if part.iloc[b].label.nunique()==2]
        for split, indices in zip(["test","val"],choices[:2],strict=True):
            df.loc[part.iloc[indices].index,"split"] = split
        df.loc[part.index,"split"] = df.loc[part.index,"split"].fillna("train")
        subset=df.loc[part.index]
        assert subset.groupby("group").split.nunique().max()==1
        assert subset.groupby("split").label.nunique().min()==2
        chosen=subset.id.tolist()
        np.save(OUT/f"waves_{source}.npy",np.stack([waves[k] for k in chosen]))
    df.to_csv(OUT/"clean_manifest.csv", index=False)
    print(qa.groupby(["source","status"]).size())
    print(df.groupby(["source","split","label"]).size())


if __name__ == "__main__":
    clean()
