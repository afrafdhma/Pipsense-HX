"""Generate one three-hydrophone recording per event; each session gets its own RNG."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import signal

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "results"
FS, N = 4000, 4000
SENSORS = np.array([0., 48., 100.])
C = 1500.


def acoustic_event(rng, gain, boat, label, settings=None):
    t = np.arange(N + 400) / FS
    pos = rng.uniform(1, 99)
    diameter, pressure = rng.uniform(1, 8), rng.uniform(1.5, 9)
    if settings is not None:
        pos, diameter, pressure, target_snr = settings
    center = np.clip(390 * np.sqrt(pressure) / np.sqrt(diameter), 150, 950)
    leak = signal.sosfilt(signal.butter(4, [center*.5, min(1800,center*2)], fs=FS, btype="bandpass", output="sos"), rng.normal(size=len(t)))
    leak /= leak.std()
    snr = rng.choice([-15, -9, -3, 3, 9])
    if settings is not None:
        snr = target_snr
    noise = []
    wave = np.sin(2*np.pi*rng.uniform(.5, 3)*t)
    ship = np.sin(2*np.pi*boat*t) + .4*np.sin(4*np.pi*boat*t)
    bio = signal.chirp(t, rng.uniform(350,600), 1, rng.uniform(800,1500)) * np.exp(-((t-rng.uniform(.2,.8))/.035)**2)
    for channel in range(3):
        white = rng.normal(size=len(t))
        current = signal.sosfilt(signal.butter(2, 90, fs=FS, output="sos"), white)
        noise.append((white*.5 + 2*current + wave*.4 + np.roll(ship + bio,channel*9)*rng.uniform(.2,1))[300:300+N])
    noise = np.array(noise)
    distance = abs(SENSORS-pos)
    component = np.array([np.interp(np.arange(N)+300-d*FS/C,np.arange(len(t)), leak) * np.exp(-d/220)/(1+d/25)**.5 for d in distance])
    component *= 10**(snr/20)*np.sqrt(np.mean(noise**2)/np.mean(component**2))
    x = gain*(noise + label*component) + rng.uniform(-.2,.2,(3,1))
    return x.astype("float32"), pos, diameter, pressure, snr


def simulate():
    folder = DATA / "simulasi"
    folder.mkdir(exist_ok=True, parents=True)
    rows = []
    for session in range(54):
        rng = np.random.default_rng([731, session])
        gain = rng.uniform(.65, 1.35, (3, 1))
        boat = rng.uniform(45, 140)
        for event, label in enumerate(rng.permutation([0, 0, 0, 1, 1, 1])):
            x, pos, diameter, pressure, snr = acoustic_event(rng, gain, boat, label)
            name = f"s{session:03d}_{event}"
            path = folder / (name + ".npy")
            np.save(path, x.astype("float32"))
            rows.append(dict(id=name, source="simulasi", group=f"s{session:03d}", label=label, path=path.relative_to(ROOT).as_posix(), position_m=pos if label else np.nan, snr_db=snr if label else np.nan, noise_stratum_db=snr, hole_mm=diameter if label else np.nan, pressure_bar=pressure if label else np.nan))
    return rows


def collect():
    folders = {"leak acoustic data":500,"no leak acoustic data":386}
    for folder, expected in folders.items():
        count=sum(1 for _ in (DATA/"zenodo"/folder).rglob("*.wav"))
        if count != expected:
            raise ValueError(f"{folder}: expected {expected} WAV files, found {count}. Run acquire.py.")
    rows = simulate()
    for path in sorted((DATA/"zenodo").rglob("*.wav")):
        parts = path.stem.lower().split("_")[0].split("-")
        group = "-".join(parts[:2])   # same material and region, across devices and pressures
        rows.append(dict(id=path.relative_to(DATA/"zenodo").as_posix(), source="real", group=group, label=int(path.relative_to(DATA/"zenodo").parts[0]=="leak acoustic data"), path=path.relative_to(ROOT).as_posix()))
    df = pd.DataFrame(rows)
    df.to_csv(DATA/"manifest.csv",index=False)
    print(df.groupby(["source","label"]).size())


if __name__ == "__main__":
    collect()
