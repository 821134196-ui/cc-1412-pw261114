"""Parameter specs, optimizer shards, shard manifests, data cursor, checkpoints.

Ownership model (ZeRO-1 style):
  * Model weights are replicated on every rank.
  * For every parameter exactly ONE rank owns the authoritative optimizer state
    (first-moment ``momentum`` buffer + monotonically increasing ``step`` counter,
    i.e. the update sequence number). All other ranks hold no copy of it.
  * A ShardManifest records the full ownership table plus per-shard checksums.
    It is written atomically to the checkpoint directory so that a crash during
    handoff leaves either the old manifest or the new one, never a torn file.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

DTYPE = np.float64

# Fixed seed so reference and sharded runs start from identical weights/data.
BASE_SEED = 20261205


# --------------------------------------------------------------------------- #
# Model / parameter specs
# --------------------------------------------------------------------------- #
@dataclasses.dataclass(frozen=True)
class ParamSpec:
    """A single optimizable parameter, identified by a stable global name."""

    name: str
    shape: Tuple[int, ...]

    @property
    def numel(self) -> int:
        return int(np.prod(self.shape))

    def nbytes(self, itemsize: int = DTYPE().itemsize) -> int:
        return self.numel * itemsize

    def as_dict(self) -> dict:
        return {"name": self.name, "shape": list(self.shape)}

    @staticmethod
    def from_dict(d: dict) -> "ParamSpec":
        return ParamSpec(name=d["name"], shape=tuple(d["shape"]))


def build_model_specs(hidden: int, dim: int) -> List[ParamSpec]:
    """A two-layer MLP split into per-row parameter tensors.

    Splitting each weight matrix into independent per-row parameters gives a
    clean, well-defined sharding unit: each parameter has its own gradient,
    momentum buffer and update-sequence number, and ownership is exact.
    Layer 0: ``w0_r`` (dim,) and ``b0`` (1,) for r in range(hidden)
    Layer 1: ``w1_r`` (hidden,) and ``b1`` (1,) for r in range(hidden)
    """
    specs: List[ParamSpec] = []
    for r in range(hidden):
        specs.append(ParamSpec(f"w0.{r}", (dim,)))
    specs.append(ParamSpec("b0", (hidden,)))
    for r in range(hidden):
        specs.append(ParamSpec(f"w1.{r}", (hidden,)))
    specs.append(ParamSpec("b1", (hidden,)))
    return specs


def init_weights(specs: List[ParamSpec], seed: int = BASE_SEED) -> Dict[str, np.ndarray]:
    """Deterministic initial weights, identical on every rank."""
    rng = np.random.default_rng(seed)
    return {s.name: rng.normal(scale=0.1, size=s.shape).astype(DTYPE) for s in specs}


def make_dataset(n_samples: int, dim: int, seed: int = BASE_SEED + 1) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic synthetic (X, y) dataset."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_samples, dim)).astype(DTYPE)
    true_w = rng.normal(size=(dim,)).astype(DTYPE)
    logits = X @ true_w + rng.normal(scale=0.01, size=(n_samples,))
    y = (1.0 / (1.0 + np.exp(-logits)) > 0.5).astype(DTYPE)
    return X, y


# --------------------------------------------------------------------------- #
# Checksums
# --------------------------------------------------------------------------- #
def tensor_checksum(a: np.ndarray) -> str:
    """Content checksum covering dtype, shape and raw bytes."""
    h = hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(str(a.shape).encode())
    h.update(a.tobytes(order="C"))
    return h.hexdigest()[:16]


# --------------------------------------------------------------------------- #
# Optimizer shard payloads and manifest
# --------------------------------------------------------------------------- #
@dataclasses.dataclass
class ShardPayload:
    """The complete optimizer state for one parameter: momentum + update number."""

    param: str
    shape: Tuple[int, ...]
    momentum: np.ndarray
    step: int  # update-sequence number (SGD-with-momentum step count)
    owner: int
    epoch: int

    def checksum(self) -> str:
        h = hashlib.sha256()
        h.update(self.param.encode())
        h.update(tensor_checksum(self.momentum).encode())
        h.update(f"{self.step}:{self.owner}:{self.shape}".encode())
        return h.hexdigest()[:16]

    def nbytes(self) -> int:
        return int(self.momentum.nbytes)

    def as_dict(self) -> dict:
        return {
            "param": self.param,
            "shape": list(self.shape),
            "step": self.step,
            "owner": self.owner,
            "epoch": self.epoch,
            "checksum": self.checksum(),
        }

    @staticmethod
    def of(param: str, shape: Tuple[int, ...], momentum: np.ndarray,
           step: int, owner: int, epoch: int) -> "ShardPayload":
        return ShardPayload(param, tuple(shape), np.asarray(momentum, dtype=DTYPE),
                            int(step), int(owner), int(epoch))


@dataclasses.dataclass
class ShardEntry:
    """Manifest row: where one parameter's optimizer state lives and its checksum."""

    param: str
    shape: Tuple[int, ...]
    owner: int
    epoch: int
    step: int
    checksum: str
    nbytes: int

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "ShardEntry":
        return ShardEntry(
            param=d["param"],
            shape=tuple(d["shape"]),
            owner=int(d["owner"]),
            epoch=int(d["epoch"]),
            step=int(d["step"]),
            checksum=d["checksum"],
            nbytes=int(d["nbytes"]),
        )


@dataclasses.dataclass
class ShardManifest:
    """Full ownership table for one membership epoch."""

    epoch: int
    ranks: List[int]
    entries: List[ShardEntry]
    strategy: str  # "p2p" | "full-copy"

    def owner_of(self, param: str) -> int:
        for e in self.entries:
            if e.param == param:
                return e.owner
        raise KeyError(param)

    def params_for(self, rank: int) -> List[str]:
        return [e.param for e in self.entries if e.owner == rank]

    def entry(self, param: str) -> ShardEntry:
        for e in self.entries:
            if e.param == param:
                return e
        raise KeyError(param)

    def total_state_nbytes(self) -> int:
        return sum(e.nbytes for e in self.entries)

    def check_invariants(self, specs: List[ParamSpec]) -> List[str]:
        """Every parameter must have exactly one owner with one complete state."""
        problems: List[str] = []
        names = [s.name for s in specs]
        if sorted(e.param for e in self.entries) != sorted(names):
            problems.append("manifest parameter set does not match model specs")
        owners = [e.owner for e in self.entries]
        unknown = sorted(set(owners) - set(self.ranks))
        if unknown:
            problems.append(f"entries owned by non-member ranks: {unknown}")
        if len(set(e.param for e in self.entries)) != len(self.entries):
            problems.append("duplicate parameter entries (ownership not exclusive)")
        for e, spec in zip(sorted(self.entries, key=lambda x: x.param),
                           sorted(specs, key=lambda s: s.name)):
            if tuple(e.shape) != tuple(spec.shape):
                problems.append(f"shape mismatch for {e.param}")
            if e.nbytes != spec.nbytes():
                problems.append(f"nbytes mismatch for {e.param}")
        return problems

    def as_dict(self) -> dict:
        return {
            "epoch": self.epoch,
            "ranks": list(self.ranks),
            "strategy": self.strategy,
            "entries": [e.as_dict() for e in self.entries],
        }

    @staticmethod
    def from_dict(d: dict) -> "ShardManifest":
        return ShardManifest(
            epoch=int(d["epoch"]),
            ranks=[int(r) for r in d["ranks"]],
            strategy=d["strategy"],
            entries=[ShardEntry.from_dict(x) for x in d["entries"]],
        )


# --------------------------------------------------------------------------- #
# Data cursor
# --------------------------------------------------------------------------- #
@dataclasses.dataclass
class DataCursor:
    """Data position with per-epoch, per-rank consumed sample indices.

    ``global_step`` is the total number of optimizer updates applied across all
    epochs. Sample indices restart at 0 on every membership epoch (the data
    layout is epoch-local), so consumption is tracked per epoch:
    ``consumed[epoch][rank]`` is the sorted list of sample indices that rank
    processed in that epoch. This lets a post-handoff run prove that within an
    epoch no sample is processed twice and none is skipped.
    """

    global_step: int
    microbatch_size: int
    epoch: int = 0
    # epoch -> rank -> list[int]
    consumed: Dict[int, Dict[int, List[int]]] = dataclasses.field(default_factory=dict)

    def advance(self, rank: int, indices: List[int],
                epoch: Optional[int] = None) -> None:
        ep = self.epoch if epoch is None else epoch
        self.consumed.setdefault(ep, {}).setdefault(rank, []).extend(
            int(i) for i in indices)

    def start_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        self.consumed.setdefault(epoch, {})

    def epoch_consumed(self, epoch: int) -> List[int]:
        out: List[int] = []
        for idxs in self.consumed.get(epoch, {}).values():
            out.extend(idxs)
        return sorted(out)

    def all_consumed(self) -> List[int]:
        """Flattened (epoch, index) pairs encoded as ints for legacy callers."""
        out: List[int] = []
        for ep in sorted(self.consumed):
            base = ep * 1_000_000
            out.extend(base + i for i in self.epoch_consumed(ep))
        return sorted(out)

    def check_no_duplicates(self, epoch: Optional[int] = None) -> List[int]:
        epochs = [epoch] if epoch is not None else sorted(self.consumed)
        dups: List[int] = []
        for ep in epochs:
            seen: Dict[int, int] = {}
            for idx in self.epoch_consumed(ep):
                seen[idx] = seen.get(idx, 0) + 1
                if seen[idx] == 2:
                    dups.append(idx)
        return sorted(dups)

    def check_no_gaps(self, expected_count: int,
                      epoch: Optional[int] = None) -> List[int]:
        ep = self.epoch if epoch is None else epoch
        have = set(self.epoch_consumed(ep))
        return sorted(set(range(expected_count)) - have)

    def as_dict(self) -> dict:
        return {
            "global_step": self.global_step,
            "microbatch_size": self.microbatch_size,
            "epoch": self.epoch,
            "consumed": {
                str(ep): {str(r): sorted(v) for r, v in ranks.items()}
                for ep, ranks in self.consumed.items()
            },
        }

    @staticmethod
    def from_dict(d: dict) -> "DataCursor":
        consumed = {
            int(ep): {int(r): list(v) for r, v in ranks.items()}
            for ep, ranks in d.get("consumed", {}).items()
        }
        return DataCursor(
            global_step=int(d["global_step"]),
            microbatch_size=int(d["microbatch_size"]),
            epoch=int(d.get("epoch", 0)),
            consumed=consumed,
        )


# --------------------------------------------------------------------------- #
# Atomic JSON / checkpoint layout
# --------------------------------------------------------------------------- #
def atomic_write_json(path: Path, obj: dict) -> None:
    """Write JSON via a temp file + fsync + rename: readers never see a torn file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(obj, f, indent=2, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def read_json(path: Path) -> dict:
    with open(path, "r") as f:
        return json.load(f)


def manifest_path(ckpt_dir: Path, epoch: int) -> Path:
    return Path(ckpt_dir) / f"manifest.epoch{epoch}.json"


def cursor_path(ckpt_dir: Path) -> Path:
    return Path(ckpt_dir) / "cursor.json"


def shard_path(ckpt_dir: Path, epoch: int, owner: int) -> Path:
    return Path(ckpt_dir) / f"shard.epoch{epoch}.rank{owner}.npz"


def write_manifest(ckpt_dir: Path, manifest: ShardManifest) -> Path:
    p = manifest_path(ckpt_dir, manifest.epoch)
    atomic_write_json(p, manifest.as_dict())
    return p


def read_manifest(ckpt_dir: Path, epoch: int) -> ShardManifest:
    return ShardManifest.from_dict(read_json(manifest_path(ckpt_dir, epoch)))


def write_cursor(ckpt_dir: Path, cursor: DataCursor) -> Path:
    p = cursor_path(ckpt_dir)
    atomic_write_json(p, cursor.as_dict())
    return p


def read_cursor(ckpt_dir: Path) -> DataCursor:
    return DataCursor.from_dict(read_json(cursor_path(ckpt_dir)))


def write_rank_shards(
    ckpt_dir: Path,
    epoch: int,
    rank: int,
    payloads: List[ShardPayload],
) -> Path:
    """Persist one rank's full shard set for an epoch (npz, atomically replaced)."""
    p = shard_path(ckpt_dir, epoch, rank)
    p.parent.mkdir(parents=True, exist_ok=True)
    # np.savez appends ".npz" itself, so give it a suffix-less temp base name.
    fd, tmp_base = tempfile.mkstemp(dir=str(p.parent), suffix="")
    os.close(fd)
    os.unlink(tmp_base)
    tmp_file = tmp_base + ".npz"
    try:
        np.savez(tmp_base, **{pl.param: pl.momentum for pl in payloads})
        os.replace(tmp_file, p)
        # Step numbers ride in a sidecar meta file (mixed dtypes).
        meta = {
            pl.param: {"step": pl.step, "checksum": pl.checksum(),
                       "shape": list(pl.shape), "owner": pl.owner,
                       "epoch": pl.epoch}
            for pl in payloads
        }
        atomic_write_json(p.with_suffix(".meta.json"), meta)
        return p
    except BaseException:
        for f in (tmp_file, tmp_base):
            try:
                os.unlink(f)
            except OSError:
                pass
        raise


def read_rank_shards(ckpt_dir: Path, epoch: int, rank: int) -> List[ShardPayload]:
    p = shard_path(ckpt_dir, epoch, rank)
    meta = read_json(p.with_suffix(".meta.json"))
    with np.load(p) as z:
        out = []
        for param, m in sorted(meta.items()):
            out.append(ShardPayload.of(
                param=param,
                shape=tuple(m["shape"]),
                momentum=z[param],
                step=m["step"],
                owner=m["owner"],
                epoch=m["epoch"],
            ))
    return out


def load_payload_from_ckpt(ckpt_dir: Path, epoch: int, owner: int,
                           param: str) -> Optional[ShardPayload]:
    """Recovery helper: fetch one parameter's state from an owner's checkpoint."""
    for pl in read_rank_shards(ckpt_dir, epoch, owner):
        if pl.param == param:
            return pl
    return None
