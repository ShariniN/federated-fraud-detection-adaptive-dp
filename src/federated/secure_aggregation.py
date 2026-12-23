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
"""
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
    """Add the pairwise masks for bank `me`. public_keys: {bank id: public key bytes} for ALL banks."""
    if len(public_keys) > MAX_BANKS:
        raise ValueError(f'at most {MAX_BANKS} banks fit in a {MOD_BITS}-bit sum with {LEVEL_BITS}-bit codes')
    m = codes.astype(np.uint64)
    for other, pub in sorted(public_keys.items()):
        if other == me:
            continue
        s = mask_stream(round_key(shared_secret(private_bytes, pub), run_nonce, server_round, me, other), len(m))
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
