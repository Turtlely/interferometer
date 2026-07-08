fpga input: 2 channel 125Ms/s, 14 bit resolution
os: [Red Pitaya OS 2.07-43 / STEMlab 125-14 Pro v2.0](http://rp-f0efe0.local/updater/)
each channel is connected to a photodiode

highest frequency we expect to measure: 1kHz?
- only really care about sub 100hz signals
set sampling rate to approx 2KHz or higher.
anti aliasing filter -3db cutoff at 2kHz

average and decimate at

effective sampling rate is given by:
$$
\text{Effective rate} = \frac{125\text{MS/s}}{\text{Decimation Factor}}
$$
