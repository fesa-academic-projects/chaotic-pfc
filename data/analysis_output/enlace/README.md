# Link BER experiment

`articles/pfc/tools/medir_enlace.py` measures the BER and the synchronisation
error of the filtered chaotic link over a noiseless band-limited channel.

- Message: 50,000 pseudorandom bits, seed 42, antipodal NRZ, 20 samples per
  bit, padded to 1,000,300 samples.
- Link filter: 9-tap Hamming low-pass, cutoff 0.52π, same filter in the
  transmitter and the receiver.
- Channel: 201-tap Hamming FIR, group delay 100 samples, no noise.
- Channel cutoffs: 0.99, 0.90, 0.80, 0.70, 0.60, 0.55, 0.50 and 0.45 (in
  units of π).
- Filter resolution: float64, 16, 12 and 8 bits, fixed point with the scale
  set by the largest coefficient.
- BER: fraction of bits whose 20-sample mean has the wrong sign, after
  discarding the 200-sample transient and the 100-sample channel delay.
  The resolution is 2×10⁻⁵.
- Synchronisation: maximum of |x3(n−100) − x3_hat(n)| from n0 = 200; the link
  is synchronised when it stays below 10⁻³.

`ber.json` and `ber.csv` contain one row per cutoff and resolution, with the
BER, the error count, the synchronisation flag and the maximum error.
`no_filter.csv` contains the eight no-filter scenarios at the same cutoffs,
with the same message and the same BER criterion. The channel has no noise, so
the BER measures only the bandwidth limitation and the coefficient
quantisation.
