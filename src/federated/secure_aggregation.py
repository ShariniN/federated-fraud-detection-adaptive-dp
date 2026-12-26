"""Secure aggregation for the federation: the server learns only the size-weighted sum of the banks' updates.

A simplified form of pairwise-masking secure aggregation (Bonawitz et al., arXiv:1611.04482), without
the dropout-recovery part:

1. Key setup, once per run. Each bank generates an X25519 key pair and sends its public key; the
   server relays every public key to every bank. Each pair of banks (i, j) derives the same shared
   secret by Diffie-Hellman key agreement.
2. Each round, bank k scales its model weights by w_k = n_k / N (training-row counts, which are
   already public accounting metadata), clips each value to a public range [-c, c], and encodes it
   as an integer in [0, 2^L - 1] with unbiased stochastic rounding.
3. For every other bank j it derives a fresh round key, HKDF-SHA256(secret_kj, run nonce, round,
   pair), and expands it with the ChaCha20 stream cipher into one 32-bit mask per value: a
   cryptographically secure generator. Bank k adds the mask if k < j and subtracts it if k > j,
   modulo 2^32, so the masks of each pair cancel in the sum.
4. The server adds the masked uploads modulo 2^32. Only the sum of the encoded, scaled weights
   survives, and decoding it gives the size-weighted average.

What it protects, and under which assumptions (also stated in the experiment protocol):
- An honest-but-curious server sees each bank's upload only as uniformly random 32-bit values;
  it can decode the sum of all banks, not any single bank's update. With K banks, one bank's
  update stays hidden even if the server colludes with up to K - 2 of the others.
- Every bank must reply in every round. There is no recovery from a dropped bank: the round
  fails loudly (the strategy already requires all banks).
- Public keys are relayed by the server without authentication. A malicious server could
  substitute keys and read updates; a deployment would need authenticated keys.
- Accounting metadata (n, sigma, sampling rate, steps, epsilon, wall time) and the count of clipped
  values still travel in clear.
- Differential privacy is unchanged: each bank adds its DP-SGD noise locally before masking, so
  the per-bank (epsilon, delta) for training rows is the same as without secure aggregation.
- Only size-weighted averaging is supported. Median, trimmed mean and uncertainty weighting need
  each bank's update or statistic and cannot run under this protocol.

Hybrid post-quantum key agreement (optional, kem='hybrid'; results/final/protocol_pq_secure_aggregation):
- X25519 alone would fall to a large quantum computer (Shor), so a recording of today's public keys and
  masked uploads could later be unmasked ("harvest now, decrypt later").
- In hybrid mode each pair also runs ML-KEM-768 (FIPS 203): bank i encapsulates to bank j, bank j
  decapsulates. The pair secret is HKDF-SHA256 over (ML-KEM secret || X25519 secret) with the label
  'fyp-secagg-v2-hybrid' and a hash of the transcript (both X25519 public keys, the receiver's ML-KEM
  key, the ciphertext), following the TLS hybrid design (RFC 10024 section 4.3). It stays secret if
  either primitive holds. It is not X-Wing.
- ML-KEM rejects a bad ciphertext implicitly (a different key, no error), so both sides return a key
  confirmation tag and the server stops if the tags of a pair differ.
- ML-KEM comes from kyber-py, a pure-Python research implementation that is NOT constant-time. It uses
  os.urandom; nothing here seeds it.
"""
import hashlib
import hmac

import numpy as np
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

MOD_BITS = 32
MOD_MASK = (1 << MOD_BITS) - 1
LEVEL_BITS = 24                 # integer levels per encoded value: 2^24
CLIP = 4.0                      # public range of each scaled value; scaled weights here are below 1.3 in size
MAX_BANKS = (1 << (MOD_BITS - LEVEL_BITS)) - 1   # the sum of K encoded values must stay below 2^32
_STEP = lambda clip, bits: 2.0 * clip / ((1 << bits) - 1)


# --------------------------------------------------------------------------- keys

def new_keypair():
    """(private key bytes, public key bytes), raw 32-byte X25519 encodings."""
    sk = X25519PrivateKey.generate()
    raw = serialization.Encoding.Raw
    return (sk.private_bytes(raw, serialization.PrivateFormat.Raw, serialization.NoEncryption()),
            sk.public_key().public_bytes(raw, serialization.PublicFormat.Raw))


def shared_secret(private_bytes, peer_public_bytes):
    """The Diffie-Hellman secret that banks i and j both derive."""
    sk = X25519PrivateKey.from_private_bytes(private_bytes)
    return sk.exchange(X25519PublicKey.from_public_bytes(peer_public_bytes))


KEMS = ('x25519', 'hybrid')
HYBRID_LABEL = b'fyp-secagg-v2-hybrid'
CONFIRM_LABEL = b'fyp-secagg-confirm-v1'


def _ml_kem():
    from kyber_py.ml_kem import ML_KEM_768        # FIPS 203 ML-KEM-768; imported only when hybrid mode is used
    return ML_KEM_768


def new_kem_keypair():
    """(decapsulation key, encapsulation key) for ML-KEM-768: 2,400 and 1,184 bytes."""
    ek, dk = _ml_kem().keygen()
    return dk, ek


def encapsulate(encapsulation_key):
    """(32-byte KEM secret, 1,088-byte ciphertext) for the holder of `encapsulation_key`."""
    secret, ciphertext = _ml_kem().encaps(encapsulation_key)
    return secret, ciphertext


def decapsulate(decapsulation_key, ciphertext):
    """The KEM secret. A corrupted ciphertext gives a different secret, not an error (implicit rejection)."""
    return _ml_kem().decaps(decapsulation_key, ciphertext)


def hybrid_secret(kem_secret, x_private_bytes, x_peer_public_bytes, a, b, x_public_a, x_public_b,
                  receiver_encapsulation_key, ciphertext):
    """The pair secret in hybrid mode. (a, b) are the two banks; x_public_a/b their X25519 public keys.
    Both banks compute the same value; it stays secret if either ML-KEM-768 or X25519 is unbroken."""
    lo, hi = (a, x_public_a), (b, x_public_b)
    if a > b:
        lo, hi = hi, lo
    transcript = hashlib.sha256(b'|'.join([str(lo[0]).encode(), str(hi[0]).encode(), bytes(lo[1]), bytes(hi[1]),
                                           bytes(receiver_encapsulation_key), bytes(ciphertext)])).digest()
    ikm = bytes(kem_secret) + shared_secret(x_private_bytes, x_peer_public_bytes)
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=HYBRID_LABEL + b'|' + transcript).derive(ikm)


def confirmation_tag(secret, a, b):
    """A 16-byte tag both banks of a pair can compute; equal tags show they hold the same secret."""
    lo, hi = min(a, b), max(a, b)
    return hmac.new(bytes(secret), CONFIRM_LABEL + f'|{lo}|{hi}'.encode(), hashlib.sha256).digest()[:16]


def round_key(secret, run_nonce, server_round, a, b):
    """A fresh 32-byte key for the pair (a, b) in one round of one run."""
    lo, hi = min(a, b), max(a, b)
    info = b'fyp-secagg-v1|' + f'{int(server_round)}|{lo}|{hi}'.encode()
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=bytes(run_nonce), info=info).derive(secret)


def mask_stream(key, n_values):
    """n_values uniform 32-bit integers from ChaCha20 keyed by `key` (each key is used once)."""
    enc = Cipher(algorithms.ChaCha20(key, b'\x00' * 16), mode=None).encryptor()
    return np.frombuffer(enc.update(b'\x00' * (4 * int(n_values))), dtype='<u4').astype(np.uint64)


# --------------------------------------------------------------------------- encoding

def flatten(arrays):
    return np.concatenate([np.asarray(a, dtype=np.float64).ravel() for a in arrays]), [np.shape(a) for a in arrays]


def unflatten(vec, shapes):
    out, pos = [], 0
    for s in shapes:
        n = int(np.prod(s)) if len(s) else 1
        out.append(np.asarray(vec[pos:pos + n], dtype=np.float32).reshape(s))
        pos += n
    return out


def encode(vec, clip=CLIP, level_bits=LEVEL_BITS, rng=None):
    """Clip to [-clip, clip] and encode as integers in [0, 2^level_bits - 1] by unbiased stochastic rounding.
    Returns (codes as uint64, number of values that had to be clipped)."""
    rng = rng or np.random.default_rng()
    clipped = int(np.sum(np.abs(vec) > clip))
    scaled = (np.clip(vec, -clip, clip) + clip) / _STEP(clip, level_bits)
    floor = np.floor(scaled)
    codes = floor + (rng.random(scaled.shape) < (scaled - floor))
    return np.clip(codes, 0, (1 << level_bits) - 1).astype(np.uint64), clipped


def decode_sum(total, k, clip=CLIP, level_bits=LEVEL_BITS):
    """Sum of k encoded values (already unmasked) back to the sum of the original values."""
    return total.astype(np.float64) * _STEP(clip, level_bits) - k * clip


def error_bound(k, clip=CLIP, level_bits=LEVEL_BITS):
    """Largest possible |decoded sum - true sum| when nothing was clipped: one level per bank."""
    return k * _STEP(clip, level_bits)


# --------------------------------------------------------------------------- masking

def mask(codes, me, public_keys, private_bytes, run_nonce, server_round):
    """Add the pairwise masks for bank `me` (X25519 mode). public_keys: {bank id: public key bytes} for ALL banks."""
    secrets = {other: shared_secret(private_bytes, pub) for other, pub in public_keys.items() if other != me}
    return mask_with_secrets(codes, me, secrets, run_nonce, server_round, n_banks=len(public_keys))


def mask_with_secrets(codes, me, pair_secrets, run_nonce, server_round, n_banks=None):
    """Add the pairwise masks for bank `me` from its pair secrets {other bank id: secret} (either mode)."""
    n_banks = n_banks or len(pair_secrets) + 1
    if n_banks > MAX_BANKS:
        raise ValueError(f'at most {MAX_BANKS} banks fit in a {MOD_BITS}-bit sum with {LEVEL_BITS}-bit codes')
    m = codes.astype(np.uint64)
    for other, secret in sorted(pair_secrets.items()):
        if other == me:
            continue
        s = mask_stream(round_key(secret, run_nonce, server_round, me, other), len(m))
        m = m + s if me < other else m - s            # uint64 wraps modulo 2^64, a multiple of 2^32
    return (m & MOD_MASK).astype(np.uint32)


def unmask_sum(masked_uploads):
    """Sum the masked uploads modulo 2^32. The pairwise masks cancel only if every bank's upload is present."""
    total = np.zeros(len(masked_uploads[0]), dtype=np.uint64)
    for u in masked_uploads:
        total = (total + np.asarray(u, dtype=np.uint64)) & MOD_MASK
    return total


def secure_weighted_average(masked_uploads, shapes, clip=CLIP, level_bits=LEVEL_BITS):
    """What the server computes: the size-weighted average, from masked uploads only."""
    return unflatten(decode_sum(unmask_sum(masked_uploads), len(masked_uploads), clip, level_bits), shapes)
