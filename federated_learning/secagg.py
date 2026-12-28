"""
OLD EXPERIMENT, kept for comparison. You do not need it to understand the main method.
PURPOSE: Our own secure aggregation from the first privacy trial.
NOW:     In the main method, Flower's built-in SecAgg+ is used in flower_app.py.

Original notes:
Pairwise-Masked Additive Secret Sharing for Federated Histograms (Step 3).

Implements single-server Secure Aggregation using X25519 Elliptic-Curve Diffie-Hellman
pairwise key agreement and SHA-256 CTR/XOF mask derivation over the prime field Z_P
(P = 2^61 - 1, Mersenne prime) with fixed-point quantization (SCALE = 10^6).

Security Guarantee (Honest-but-Curious Server):
- The server observes ONLY masked integer shares Z~_i in Z_P^D.
- Each pairwise mask r_{i,j} is pseudorandomly derived from X25519(sk_i, pk_j) and
  domain-separated by (round_id, step_id, min(i,j), max(i,j), block_idx).
- Any individual masked share (or any proper subset of < K clients) is computationally
  indistinguishable from uniform random on Z_P^D under the X25519 / SHA-256 PRF
  assumption, preventing single-client histogram recovery by the server.
- Pairwise masks cancel identically modulo P upon summation across all K clients,
  recovering the exact aggregate sum within quantization rounding (< 10^-6).
"""

import hashlib
import os
from typing import Dict, List, Sequence, Tuple
import numpy as np
from cryptography.hazmat.primitives.asymmetric import x25519
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    PublicFormat,
)

MERSENNE_PRIME = (1 << 61) - 1  # 2305843009213693951
FIXED_POINT_SCALE = 1_000_000.0
MAX_SAFE_MAGNITUDE = 1e11


def _derive_pairwise_mask_mod_p(
    shared_secret: bytes,
    round_id: int,
    step_id: int,
    low_id: int,
    high_id: int,
    length: int,
) -> np.ndarray:
    """
    Generates `length` uniform integers in [0, MERSENNE_PRIME) deterministically from a
    pairwise ECDH shared secret and (round_id, step_id, pair) domain separator via SHAKE-256.
    """
    context = (
        f"IoMT-SecAgg-v1|r={round_id}|s={step_id}|p={low_id}:{high_id}|n={length}"
    ).encode("utf-8")
    seed_key = hashlib.sha256(shared_secret + context).digest()
    raw = hashlib.shake_256(seed_key).digest(length * 8)
    words = np.frombuffer(raw, dtype="<u8").copy()
    words &= np.uint64(MERSENNE_PRIME)
    words[words == MERSENNE_PRIME] = np.uint64(0)
    return words


class SecAggClientKeyPair:
    """Holds one client's ephemeral X25519 private key and raw 32-byte public key."""

    def __init__(self, client_id: int):
        self.client_id = int(client_id)
        self._sk = x25519.X25519PrivateKey.generate()
        self.public_bytes: bytes = self._sk.public_key().public_bytes(
            encoding=Encoding.Raw,
            format=PublicFormat.Raw,
        )
        self._shared_secrets: Dict[int, bytes] = {}

    def agree_keys(self, peer_public_keys: Dict[int, bytes]) -> None:
        """Performs X25519 key agreement with every other participating client."""
        for peer_id, pub_bytes in peer_public_keys.items():
            pid = int(peer_id)
            if pid == self.client_id:
                continue
            peer_pk = x25519.X25519PublicKey.from_public_bytes(pub_bytes)
            self._shared_secrets[pid] = self._sk.exchange(peer_pk)

    def mask_vector(
        self,
        vector: np.ndarray,
        round_id: int,
        step_id: int,
        scale: float = FIXED_POINT_SCALE,
    ) -> np.ndarray:
        """
        Quantizes `vector` to fixed-point integers mod P and adds all pairwise masks.
        Returns uint64 array in Z_P that reveals zero information about `vector`.
        """
        flat = np.asarray(vector, dtype=np.float64).ravel()
        if np.any(np.abs(flat) > MAX_SAFE_MAGNITUDE) or not np.all(np.isfinite(flat)):
            raise ValueError("Input vector contains non-finite or overflow values for fixed-point SecAgg.")

        # Vectorized fixed-point integer encoding centered modulo MERSENNE_PRIME
        # P = 2^61 - 1; MAX_SAFE_MAGNITUDE * scale = 1e17 < 2^60 < 2^63 - 1
        q_int = np.rint(flat * scale).astype(np.int64)
        encoded = np.where(
            q_int >= 0,
            q_int.astype(np.uint64),
            (np.uint64(MERSENNE_PRIME) - ((-q_int).astype(np.uint64) % np.uint64(MERSENNE_PRIME))) % np.uint64(MERSENNE_PRIME),
        )

        for peer_id, shared in self._shared_secrets.items():
            low_id, high_id = (
                (self.client_id, peer_id)
                if self.client_id < peer_id
                else (peer_id, self.client_id)
            )
            mask = _derive_pairwise_mask_mod_p(
                shared_secret=shared,
                round_id=round_id,
                step_id=step_id,
                low_id=low_id,
                high_id=high_id,
                length=len(flat),
            )
            if self.client_id < peer_id:
                # + mask mod P without uint64 overflow (P < 2^61)
                encoded = (encoded + mask) % MERSENNE_PRIME
            else:
                # - mask mod P without unsigned underflow
                encoded = (encoded + MERSENNE_PRIME - mask) % MERSENNE_PRIME

        return encoded


class SecAggSession:
    """
    Coordinates pairwise X25519 key agreement and server-side modular summation.
    The server receives ONLY masked uint64 shares and never accesses pairwise keys.
    """

    def __init__(self, client_ids: Sequence[int]):
        self.client_ids = [int(cid) for cid in client_ids]
        if len(self.client_ids) < 2:
            raise ValueError("Secure Aggregation requires at least 2 clients.")
        if len(set(self.client_ids)) != len(self.client_ids):
            raise ValueError("Client IDs in SecAggSession must be unique.")

        self.clients: Dict[int, SecAggClientKeyPair] = {
            cid: SecAggClientKeyPair(cid) for cid in self.client_ids
        }
        pub_map = {cid: c.public_bytes for cid, c in self.clients.items()}
        for client in self.clients.values():
            client.agree_keys(pub_map)

    def mask_client_tensor(
        self,
        client_id: int,
        tensor: np.ndarray,
        round_id: int,
        step_id: int,
    ) -> np.ndarray:
        """Masks a client tensor locally on the client before transmission."""
        return self.clients[int(client_id)].mask_vector(tensor, round_id=round_id, step_id=step_id)

    @staticmethod
    def aggregate_masked_shares(
        masked_shares: List[np.ndarray],
        output_shape: Tuple[int, ...],
        scale: float = FIXED_POINT_SCALE,
    ) -> np.ndarray:
        """
        Aggregates masked Z_P shares on the server; all pairwise masks cancel identically,
        returning the decoded float64 sum reshaped to `output_shape`.
        """
        if len(masked_shares) < 2:
            raise ValueError("Cannot aggregate fewer than 2 client shares.")
        expected_len = int(np.prod(output_shape))
        acc = np.zeros(expected_len, dtype=np.uint64)
        for share in masked_shares:
            arr = np.asarray(share, dtype=np.uint64).ravel()
            if len(arr) != expected_len:
                raise ValueError(
                    f"Masked share length {len(arr)} does not match expected {expected_len}."
                )
            acc = (acc + (arr % MERSENNE_PRIME)) % MERSENNE_PRIME

        # Vectorized unsigned residue [0, P) conversion back to signed float64 in [-(P//2), P//2]
        half_p = np.uint64(MERSENNE_PRIME // 2)
        signed_q = np.where(
            acc <= half_p,
            acc.astype(np.int64),
            -(np.uint64(MERSENNE_PRIME) - acc).astype(np.int64),
        )
        out = signed_q.astype(np.float64) / scale
        return out.reshape(output_shape)
