# Methodology

This document describes the analytical and simulation methodology
behind the UCIe Reliability Lab. It is the long-form companion to
Section VII-E of the paper.

## Why event-level Monte Carlo

UCIe operates at raw bit-error rates from 10⁻¹² (UCIe 3.0 @ 64 GT/s)
down to the sub-FIT aspirational target of 10⁻²⁷ (UCIe 1.0). A
bit-by-bit Monte Carlo at these BERs would require 10¹⁵ to 10³⁰
simulated bits to observe a single error — intractable.

The framework therefore samples events at the **flit granularity**
(default L = 2048 bits per flit):

- Per-flit error probability is drawn from a Bernoulli with parameter
  `1 − (1 − BER)^L` (uniform channel) or from a two-state
  Gilbert–Elliott Markov chain (bursty channel).
- CRC and retry are modelled as flit-level events: a flagged flit
  triggers one round-trip replay.
- Optional FEC is modelled at the flit level: per-flit residual error
  after an RS(n, n−3) over GF(2⁸) three-way interleave is computed
  from the symbol-level binomial and threaded into the retry path so
  FEC-then-CRC ordering is preserved.
- For undetected-error probabilities (`< 2^−w_CRC`), Monte Carlo is
  hopeless; the framework switches to the closed-form bound
  `P_ue ≲ L · BER · 2^−w` and reports it as an analytical curve
  overlaid on MC results where applicable.

## The five new analyses (rebuild revision)

### 1. Multi-hop residual composition (`src/multi_hop.py`)

For an N-hop UCIe path each with per-hop undetected-error probability
`p_i`, the end-to-end residual without an end-to-end (E2E) CRC is

    P_e2e = 1 − ∏_i (1 − p_i)  ≈  Σ_i p_i        (union bound)

With an E2E CRC of width `w_e2e`, each per-hop residual is attenuated
by `2^−w_e2e`. For small `p_i` the float64 representation underflows
(`1 − p_i` rounds to `1.0` when `p_i < ε`), so the implementation
falls back to the union-bound expression in that regime.

The headline result: a 2-hop CXL.mem path at BER = 10⁻¹² has residual
9.5 × 10⁻¹⁹ without E2E CRC, 2.2 × 10⁻²⁸ with a 32-bit E2E CRC — a
4.3 × 10⁹ attenuation factor.

### 2. Replay-buffer Markov dynamics (`src/replay_buffer.py`)

Models the transmitter's circular replay buffer as a discrete-time
process where each cycle:

1. Completed flits (in-flight for ≥ t_rt cycles) are drained; any NAK
   flushes the entire in-flight window (head-of-line blocking).
2. If buffer has capacity, the next flit is issued; otherwise the
   transmitter stalls.
3. Channel error process samples whether the issued flit is corrupted.

Three channel models supported: uniform Bernoulli, Gilbert–Elliott
two-state Markov, and deterministic burst (debugging only).

Output: occupancy distribution, P99 occupancy, stall fraction,
effective throughput. The empirical observation is that buffer depth
is primarily dictated by t_rt rather than by the channel statistics
— a finding that simplifies UCIe adapter sizing.

### 3. Correlated lane defects (`src/correlated_defects.py`)

Compares three defect distributions on a 2D lane grid:

- **Independent Bernoulli** — the binomial baseline of paper Eq. (5).
- **Edge-biased** — defects concentrate near the module edge
  (probability scales with inverse distance to edge), modelling
  substrate-warpage sensitivity.
- **Cluster (Matérn-like)** — a small number of cluster centres are
  drawn uniformly; each centre seeds a Poisson(μ_cluster) number of
  additional defects with a Gaussian spatial kernel.

Two repair policies are compared:

- **Global pool** — any spare can replace any defective lane (paper
  Eq. 5 baseline).
- **Adjacent-only** — a defective lane can only be remapped to a
  4-connected adjacent spare. Solved as a maximum bipartite matching
  via augmenting paths.

At p_def = 1% on an 8×8 + 2-spare-row grid, cluster + adjacent-only
gives ~14% link survival vs >99.99% for independent + global-pool —
quantifying how optimistic the binomial bound is under realistic
defect topologies.

### 4. FEC-then-CRC pipeline (`src/fec_pipeline.py`)

Implements PCIe 6.0's exact FEC + CRC composition at the symbol level:

1. Channel produces symbol errors with probability
   `p_sym = 1 − (1 − p_bit)^m` for m-bit symbols.
2. Reed-Solomon decoder over GF(2⁸) with 3× symbol interleave attempts
   to correct up to t symbols per codeword.
3. Decoder outcomes:
   - **Success** — correct codeword found, payload passed on.
   - **Failure** — uncorrectable, retry invoked.
   - **Miscorrection** — wrong codeword chosen. Probability bounded
     above by `(1/t!) · P_fail` (Wicker, 1995, *Error Control Systems
     for Digital Communications and Storage*).
4. CRC verifies the post-FEC payload; FEC miscorrections that survive
   CRC become silent data corruption.

Output: layer-by-layer probability decomposition. At PCIe 6.0's
BER = 10⁻⁶ operating point, P(silent) = 3.4 × 10⁻²⁵ — well below the
10⁻¹⁵ residual target. UCIe at BER = 10⁻¹² with CRC-only gives
P(silent) = 1.1 × 10⁻²⁸, cleaner end-to-end despite no FEC.

### 5. Compliance margin ↔ BER mapping (`src/ber_to_compliance.py`)

Maps VTF compliance margin (dB) to BER via the Q-function:

    BER_NRZ = Q(SNR_thr · 10^(margin_dB/20) / 2)

where `SNR_thr` is the SNR at which BER hits the compliance target.
Forward map and analytic inverse via `scipy.special.erfcinv` are both
provided.

Thermal-drift traces operate in the margin domain (where the spec
actually measures), then emit a BER trace via the forward map. The
result is the spec-grounded replacement for the earlier hand-tuned
exponential BER drift model.

## Scope and limitations

The artefact is a set of analytical and Monte Carlo Python scripts. It
is **not** an RTL implementation of a UCIe CRC engine, **not** a
cycle-accurate D2D adapter model, **not** an empirically calibrated
channel simulator, and **not** a full LTSSM state machine. The
Gilbert–Elliott channel is a two-state Markov toy; calibrating its
parameters to a published channel measurement is left to future work.

What the artefact *does* provide:

- Reproducible, parameter-sweep-friendly implementations of every
  analytical expression in the paper.
- Monte Carlo cross-checks at flit granularity wherever closed-form
  bounds exist.
- Quantitative analyses for five questions the paper otherwise
  hand-waves: multi-hop SDC composition, replay-buffer dynamics under
  bursty channels, correlated-defect lane repair, FEC-then-CRC
  composition, and margin-to-BER mapping.

## Reproducibility

Every script uses a fixed `numpy.random.SeedSequence`. Re-running
`python run_all.py` on the same machine reproduces every CSV and PDF
byte-for-byte. The 54 unit tests in `tests/` execute in under one
second and exercise every closed-form bound and every Monte Carlo
sampler.

The interactive dashboard (`streamlit run app.py`) draws on the same
underlying modules; every plot it produces can be regenerated as a
publication-quality PDF by running the corresponding script under
`experiments/`.
