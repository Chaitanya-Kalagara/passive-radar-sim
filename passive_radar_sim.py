"""
FM passive bistatic radar: end-to-end simulation of the processing chain.

Chain: FM reference -> surveillance channel (direct path + static clutter
+ aircraft + bird + noise) -> ECA direct-path/clutter cancellation ->
batched cross-ambiguity function (range-Doppler map) -> 2-D CA-CFAR.

Run:  python passive_radar_sim.py   (needs numpy, scipy, matplotlib)
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, lfilter
from scipy.ndimage import uniform_filter

rng = np.random.default_rng(7)

# ---------------- parameters ----------------
fs = 200e3            # complex baseband sample rate (Hz)
T = 1.0               # coherent processing interval (s)
N = int(fs * T)
c = 3e8
fc = 98e6             # FM carrier (Hz), lambda ~ 3.06 m
lam = c / fc
dR = c / fs           # bistatic range per lag (m) = 1.5 km

# ---------------- FM broadcast reference ----------------
b, a = butter(6, 15e3 / (fs / 2))                 # 15 kHz audio band
audio = lfilter(b, a, rng.standard_normal(N))
audio /= np.max(np.abs(audio))
dev = 75e3                                        # FM peak deviation
phase = 2 * np.pi * dev * np.cumsum(audio) / fs
ref = np.exp(1j * phase)

def echo(sig, lag, fd, amp_db):
    """Delayed (integer lags), Doppler-shifted, scaled copy."""
    out = np.zeros_like(sig)
    out[lag:] = sig[:N - lag]
    t = np.arange(N) / fs
    return 10 ** (amp_db / 20) * out * np.exp(2j * np.pi * fd * t)

# ---------------- surveillance channel ----------------
# powers relative to receiver noise (0 dB)
surv = echo(ref, 0, 0, 60)                        # direct-path leakage
for lag, p in [(1, 42), (2, 38), (4, 35), (7, 33), (12, 30)]:
    surv += echo(ref, lag, 0, p)                  # static ground clutter
targets = {
    "Aircraft": dict(lag=21, fd=118.0, p=-10),    # 31.5 km, ~360 m/s range rate
    "Bird":     dict(lag=4,  fd=-6.0,  p=-27),    # 6 km, ~18 m/s range rate
}
for t in targets.values():
    surv += echo(ref, t["lag"], t["fd"], t["p"])
surv += (rng.standard_normal(N) + 1j * rng.standard_normal(N)) / np.sqrt(2)

# ---------------- ECA cancellation ----------------
def eca(ref, surv, K=40):
    """Least-squares projection of surv onto K delayed copies of ref."""
    X = np.zeros((N, K), complex)
    for k in range(K):
        X[k:, k] = ref[:N - k]
    w, *_ = np.linalg.lstsq(X, surv, rcond=None)
    return surv - X @ w

# ---------------- batched cross-ambiguity function ----------------
def caf(ref, surv, max_lag=40, L=500):
    """Range-Doppler map via batch correlation + FFT across batches."""
    nb = N // L
    nfft = 2 * L
    rows = np.empty((nb, max_lag), complex)
    for i in range(nb):
        r = ref[i * L:(i + 1) * L]
        s = surv[i * L:(i + 1) * L]
        x = np.fft.ifft(np.fft.fft(s, nfft) * np.conj(np.fft.fft(r, nfft)))
        rows[i] = x[:max_lag]
    rd = np.fft.fftshift(np.fft.fft(rows, axis=0), axes=0)
    dop = np.fft.fftshift(np.fft.fftfreq(nb, d=L / fs))
    return np.abs(rd) ** 2, dop

# ---------------- 2-D cell-averaging CFAR ----------------
def ca_cfar(P, guard=(2, 1), train=(8, 4), pfa=1e-6):
    gd, gr = guard
    td, tr = train
    big = (2 * (gd + td) + 1, 2 * (gr + tr) + 1)
    small = (2 * gd + 1, 2 * gr + 1)
    n_big, n_small = big[0] * big[1], small[0] * small[1]
    s_big = uniform_filter(P, big, mode="wrap") * n_big
    s_small = uniform_filter(P, small, mode="wrap") * n_small
    n_train = n_big - n_small
    noise = (s_big - s_small) / n_train
    alpha = n_train * (pfa ** (-1 / n_train) - 1)
    return P > alpha * noise

rd_raw, dop = caf(ref, surv)
surv_c = eca(ref, surv)
rd_eca, _ = caf(ref, surv_c)
det = ca_cfar(rd_eca)

rng_km = np.arange(rd_eca.shape[1]) * dR / 1e3

# ---------------- report ----------------
print(f"Range resolution {dR/1e3:.1f} km, Doppler resolution {1/T:.1f} Hz")
nf = np.median(rd_eca)
for name, t in targets.items():
    di = np.argmin(np.abs(dop - t["fd"]))
    snr = 10 * np.log10(rd_eca[di, t["lag"]] / nf)
    v = t["fd"] * lam                       # bistatic range rate
    print(f"{name:9s}: {t['lag']*dR/1e3:5.1f} km, {t['fd']:+6.1f} Hz "
          f"(range rate {v:+.0f} m/s), SNR after ECA {snr:5.1f} dB, "
          f"CFAR hit: {bool(det[di-1:di+2, t['lag']].any())}")
print(f"Total CFAR detections: {det.sum()}")

# ---------------- plots ----------------
# Both maps use the same reference (noise floor after ECA), so the
# "before" panel shows how direct-path sidelobes bury the targets.
ref_floor = np.median(rd_eca)
pool = 4                                   # max-pool 4 Doppler bins for display
nd = (len(dop) // pool) * pool

def show(P):
    P = P[:nd].reshape(-1, pool, P.shape[1]).max(axis=1)
    return 10 * np.log10(P / ref_floor)

dop_d = dop[:nd].reshape(-1, pool).mean(axis=1)
ext = [rng_km[0] - dR / 2e3, rng_km[-1] + dR / 2e3, dop_d[0], dop_d[-1]]

raise_db = 10 * np.log10(np.median(rd_raw) / ref_floor)

fig, ax = plt.subplots(1, 3, figsize=(17, 5.2), constrained_layout=True)
for a_, P, title, lo in [
        (ax[0], rd_raw, "1. Before cancellation", raise_db),
        (ax[1], rd_eca, "2. After ECA cancellation", 0)]:
    im = a_.imshow(show(P), aspect="auto", origin="lower", extent=ext,
                   vmin=lo, vmax=lo + 45, cmap="magma",
                   interpolation="nearest")
    a_.set_title(title)
    a_.set_xlabel("Bistatic range (km)")
    a_.set_ylabel("Doppler (Hz)")
    fig.colorbar(im, ax=a_, label="dB above post-ECA noise floor")
ax[0].text(0.03, 0.97,
           f"Direct path + clutter raise the floor by {raise_db:.0f} dB.\n"
           "Aircraft and bird are buried under it.",
           transform=ax[0].transAxes, va="top", color="white", fontsize=9.5,
           bbox=dict(facecolor="black", alpha=0.5, lw=0))

di, ri = np.nonzero(det)
ax[2].scatter(rng_km[ri], dop[di], s=22, color="black", marker="s")
for name, t in targets.items():
    ax[2].annotate(f"{name}\n{t['lag']*dR/1e3:.1f} km, {t['fd']:+.0f} Hz",
                   (t["lag"] * dR / 1e3, t["fd"]), xytext=(25, 25),
                   textcoords="offset points", color="tab:red", fontsize=10,
                   arrowprops=dict(arrowstyle="->", color="tab:red"))
ax[2].set_xlim(ext[0], ext[1])
ax[2].set_ylim(ext[2], ext[3])
ax[2].grid(alpha=0.3)
ax[2].set_title("3. CA-CFAR detections (Pfa = 1e-6)")
ax[2].set_xlabel("Bistatic range (km)")
ax[2].set_ylabel("Doppler (Hz)")
fig.suptitle("FM passive bistatic radar, simulated: aircraft and bird "
             f"(fc {fc/1e6:.0f} MHz, CPI {T:.0f} s, "
             f"range cell {dR/1e3:.1f} km, Doppler cell {1/T:.0f} Hz)")
fig.savefig("range_doppler.png", dpi=130)
print("Saved range_doppler.png")
