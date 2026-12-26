# Hybrid post-quantum key agreement for secure aggregation: verification protocol

Recorded 26 Dec 2026, **before any run of this protocol**. The researcher asked for it to be
built ("build fine", 26 Dec 2026). Like the earlier secure-aggregation protocol
(`../protocol_secure_aggregation/PROTOCOL.md`), this verifies a security property and its cost; it
tests no fraud-detection hypothesis and reads no test data.

## Why

The secure aggregation added on 23 Dec hides each bank's update behind pairwise masks. Each pair
of banks agrees on its mask secret by X25519 key agreement. A large quantum computer running
Shor's algorithm would break X25519. An adversary who records the public keys and masked
uploads now could later recover the pair secrets, rebuild the masks and read each bank's
individual update ("harvest now, decrypt later").

## What is added

An option `secure_agg='hybrid'`. The default (`True`, X25519 only) is unchanged.

1. **Key setup, three query rounds instead of one.**
   - Round 1: each bank makes an X25519 key pair and an ML-KEM-768 key pair (FIPS 203, the
     module-lattice key-encapsulation mechanism standardised by NIST on 13 Aug 2024), keeps both
     private keys in its own node state, and returns both public keys and its training-row count.
   - Round 2: the server relays every public key to every bank. For each pair (i, j) with i < j,
     bank i encapsulates to bank j's ML-KEM key, keeps the 32-byte KEM secret, and returns the
     1,088-byte ciphertext.
   - Round 3: the server forwards each ciphertext to its receiver, which decapsulates it.
2. **Combining the two secrets.** Each pair's secret is HKDF-SHA256 over the concatenation of the
   ML-KEM secret and the X25519 secret, with the label `fyp-secagg-v2-hybrid` and a hash of both
   banks' X25519 public keys, the receiver's ML-KEM key and the ciphertext. This follows the TLS
   hybrid design (RFC 10024 §4.3: the ML-KEM secret concatenated with the X25519 secret, then the
   HKDF key schedule) and binds the transcript as X-Wing does; it is **not** X-Wing. The pair
   secret stays secret if either X25519 or ML-KEM-768 is unbroken.
3. **Key confirmation.** ML-KEM rejects a corrupted or substituted ciphertext implicitly: it
   returns a different key without an error, so the masks would not cancel and the decoded model
   would be wrong without warning. Each side therefore returns an HMAC-SHA256 tag of a fixed label
   under the pair secret; the server checks that the two tags of every pair match and stops the run
   if not. The tags reveal nothing about the secrets.
4. **Masking, encoding and the server's sum are unchanged** (HKDF round keys, ChaCha20 masks,
   modulo 2³²). Symmetric 256-bit primitives are considered quantum-resistant (Grover's search
   halves the effective key length); that is an inference from NIST's guidance on AES-256.

Implementation: `kyber-py` 1.2.0 (pure Python, MIT/Apache-2.0). It is **not constant-time** and
must not be used in production; it draws its randomness from `os.urandom`, and nothing in this
project seeds it.

## Claims to verify

| # | Claim | How it is checked |
|---|---|---|
| 1 | Both banks of every pair derive the same hybrid secret | Unit test; in every run, key confirmation passes for all 10 pairs |
| 2 | A corrupted ciphertext stops the run instead of corrupting the model | Unit test: one ciphertext altered in round 3, key setup raises |
| 3 | The server's decoded aggregate equals size-weighted FedAvg within the quantisation bound | Audit mode in every round of every run: max \|server − Σ bank files\| ≤ 5 × 2 × 4 / (2²⁴ − 1) ≈ 2.4 × 10⁻⁶ |
| 4 | Uploads are unchanged | One `uint32` vector, 4 bytes per parameter, in both arms; no value clipped |
| 5 | Differential privacy is unchanged | Per seed and bank, σ, sampling rate, steps and ε identical between the X25519 and the hybrid run; ε recomputed at most 3 |
| 6 | Matched starting point | Identical initial weights between the arms of a seed |
| 7 | No test data is touched | No `holdout.json` or `local_eval.json`; `holdout_scored: false`; the data folder holds no test or calibration rows |
| 8 | Cost | Key-setup time and key-setup traffic (public keys, ciphertexts, tags) per run, both arms; seconds per round |
| 9 | The X25519 path is unchanged | Unit test: the refactored masking gives the same uploads as before for the same keys |

## Runs

- Model and data: the binned private federation selected in `../protocol_baf_binned` (logistic
  regression on 32 fixed bins, batch 1024, learning rate 0.003, 20 rounds), DP-FedAvg with
  ε ≤ 3 at δ = 10⁻⁷ per bank, on `data/baf/fed_bin32` (training and validation months only;
  the folder has no test rows, and the sealed BAF window is not opened).
- Arms: `x25519` and `hybrid`, both with audit on. Seeds 0, 1, 2. One federation at a time
  (concurrent runs overloaded Ray start-up earlier on 26 Dec).
- Script: `experiments/pq_secure_aggregation_check.py` (`run`, `queue`, `verify`, `report`).

## Layer analysis (to be reported with the results)

| Layer | Quantum adversary | Effect of a break |
|---|---|---|
| Record-level DP (each bank's local DP-SGD) | Unaffected: the guarantee is statistical and holds against adversaries of any computational power (Dwork and Roth 2014) | — |
| Pairwise key agreement, X25519 only | Broken by Shor's algorithm | Masks recoverable from a recording; each bank's update exposed. It is already DP-protected at record level, because the ledger never relied on secure aggregation; what is lost is bank-level confidentiality (for example a bank's size and fraud mix, F-0003) |
| Pairwise key agreement, hybrid | Holds if ML-KEM-768 holds | — |
| Masks and round keys (ChaCha20, HKDF-SHA256) | Considered resistant at 256-bit keys | — |
| Transport | Not present in the Flower simulation; in a deployment, gRPC TLS is classical unless configured with a hybrid group | Outside this protocol |

In designs that split the DP noise between parties (distributed DP), a break of the key agreement
would remove the DP guarantee itself (Kairouz, Liu and Steinke 2021). This design keeps record-level
DP local, so a break degrades it to "no secure aggregation", not to "no privacy".

## Limits stated in advance

- Post-quantum secure aggregation for federated learning is published (Rahmati and Rahmati 2026,
  arXiv 2601.01053; Zhang et al., IEEE TDSC 2025, with DP). This protocol verifies an
  implementation in this system; it claims no new protocol and no new proof.
- Public keys are relayed by the server without authentication. Key confirmation detects
  corruption, not an active server that substitutes keys and runs both sides; that needs
  authenticated keys (for example ML-DSA signatures), which are not added.
- No dropout recovery, as before.
- `kyber-py` is a research implementation.
