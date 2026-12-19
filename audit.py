"""Check overlap of nonconstant PCM windows across splits without using labels."""
from collections import defaultdict
from hashlib import sha256
import numpy as np
import pandas as pd
from scipy.io import wavfile
from collect import ROOT,OUT


def check():
    df=pd.read_csv(OUT/"clean_manifest.csv")
    windows=defaultdict(set)
    for row in df[df.source=="real"].itertuples():
        rate,x=wavfile.read(ROOT/row.path)
        for i in range(0,len(x)-rate//4+1,rate//8):
            segment=x[i:i+rate//4]
            if np.ptp(segment.astype(float))>0:
                windows[sha256(segment.tobytes()).digest()].add(row.split)
    n=sum(len(splits)>1 for splits in windows.values())
    print("Shared nonconstant quarter-second windows across real splits:",n)
    assert n==0,"Overlapping source windows need regrouping."
    for source,part in df.groupby("source"):
        assert part.groupby("group").split.nunique().max()==1
        print(source,part.groupby("split").group.nunique().to_dict())


if __name__=="__main__":
    check()
