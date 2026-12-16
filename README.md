# FM passive bistatic radar: processing-chain simulation

End-to-end simulation of a passive (illuminator-of-opportunity) radar using an FM broadcast signal, with an aircraft and a bird as targets.

![Range-Doppler maps](range_doppler.png)

## Chain

1. **Reference signal:** FM broadcast (98 MHz, 75 kHz deviation, 15 kHz audio), sampled at 200 kHz.
2. **Surveillance channel:** direct-path leakage (+60 dB), static ground clutter (+30 to +42 dB), aircraft echo (-10 dB) and bird echo (-27 dB), all relative to receiver noise.
3. **ECA cancellation:** least-squares projection onto 40 delayed copies of the reference removes the direct path and zero-Doppler clutter.
4. **Cross-ambiguity function:** batched correlation (500-sample batches) plus FFT across batches gives the range-Doppler map. CPI 1 s, so Doppler cells are 1 Hz and range cells 1.5 km.
5. **2-D CA-CFAR:** cell-averaging CFAR at Pfa = 1e-6.

## Result

| Target | Bistatic range | Doppler | SNR after ECA | Detected |
|---|---|---|---|---|
| Aircraft | 31.5 km | +118 Hz | 41.9 dB | Yes |
| Bird | 6.0 km | -6 Hz | 26.7 dB | Yes |

Before cancellation the direct path and clutter raise the map floor by about 65 dB, burying both targets. After ECA both are detected by CFAR.

The targets spread across about 5 range cells. This is the coarse range resolution of FM (~100 kHz bandwidth). Separating close birds needs a wider-band illuminator such as LTE downlink or DVB-T.

## Run

```
pip install numpy scipy matplotlib
python passive_radar_sim.py
```
