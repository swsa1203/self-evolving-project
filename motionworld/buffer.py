"""The proposal buffer: what has been tried, how hard it turned out to be.

Holds one record per accepted proposal so the proposer can be shown references with
their measured difficulty, and so a proposer that has collapsed onto one corner of
the knob space shows up as a shrinking nearest-neighbour distance.

Records are keyed by ``spec_sha256``, which makes an exact duplicate proposal a
no-op update rather than a second entry.

Two identities live here (2026-09-15):
  * ``spec_sha256`` -- the concrete clip, seed and all. Dedup, r_bar refresh and
    checkpoint round-trips key on it.
  * ``semantic_signature`` -- the eight canonical knobs (knobs.SEMANTIC_SIGNATURE_
    FIELDS), i.e. the *design*. Two seeds of one design share it. The buffer keeps
    a signature index alongside the records so a reference draw can be uniform
    over designs rather than over clips, and so "how many designs are in here" is
    O(1) rather than a pass over the pool. The index is derived, never saved:
    ``load``/``extend`` rebuild it, so any on-disk buffer written before it
    existed loads unchanged.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .config import Config, load_config
from .knobs import FOREGROUNDS, knob_vector, knobs_from_spec, signature_from_knobs
from .spec import Spec, spec_from_dict, spec_sha256


@dataclass
class Record:
    spec_sha: str
    spec: Spec
    r_bar: float | None
    step: int
    knobs: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "spec_sha": self.spec_sha,
            "spec": self.spec.to_dict(),
            "r_bar": self.r_bar,
            "step": self.step,
            "knobs": self.knobs,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Record":
        spec = spec_from_dict(d["spec"])
        return cls(
            spec_sha=d["spec_sha"], spec=spec, r_bar=d.get("r_bar"),
            step=int(d.get("step", 0)),
            knobs=d.get("knobs") or knobs_from_spec(spec),
        )


def aggregate_r_bar(values: Iterable[float | None]) -> float | None:
    """Signature-level difficulty: the mean over records that HAVE a measurement.

    Seed records carry ``r_bar=None`` ("unknown" in the prompt); they must not
    drag the mean toward 0, so they are skipped, and a group made only of them
    stays None -- the prompt then says "unknown", exactly as it does for a single
    seed reference today.
    """
    vals = [float(v) for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


class Buffer:
    #: AZR's Max Programs. The buffer grows monotonically; this only bounds memory,
    #: and a 50-step run reaches a few hundred, so it never binds here.
    MAX_RECORDS = 16384

    def __init__(self, cfg: Config | None = None, *,
                 foregrounds: tuple[str, ...] = FOREGROUNDS,
                 direction_vocab: str = "legacy"):
        self.cfg = cfg or load_config()
        # The buffer owns its vocabularies so every path that turns a spec into a
        # knob dict or a distance vector (add, load, extend, nearest_distance*)
        # uses the same one. Before this the vector was always built against the
        # legacy 4-shape / 4-direction vocab, so shapebias' diamond and pentagon
        # both fell into "none of the above" and Direction9's diagonals were
        # folded onto the nearest axis -- two different designs at distance 0.
        # Defaults reproduce the legacy vectors bit for bit.
        self.foregrounds = tuple(foregrounds)
        self.direction_vocab = direction_vocab
        self._records: dict[str, Record] = {}
        self._vectors: dict[str, np.ndarray] = {}
        # semantic index: signature -> shas (insertion order), sha -> signature
        self._sig_members: dict[tuple, list[str]] = {}
        self._sig_of: dict[str, tuple] = {}

    def __len__(self) -> int:
        return len(self._records)

    def __iter__(self):
        return iter(self._records.values())

    @property
    def records(self) -> list[Record]:
        return list(self._records.values())

    # ------------------------------------------------------------- internals

    def _knobs_of(self, spec: Spec) -> dict[str, Any]:
        # cfg only reaches knobs_from_spec through margin_px (start_ranges), which
        # config.json leaves at the default, so legacy runs get identical knobs.
        return knobs_from_spec(spec, self.cfg, self.direction_vocab)

    def _vector_of(self, spec: Spec) -> np.ndarray:
        return knob_vector(spec, self.cfg, self.foregrounds, self.direction_vocab)

    def _index(self, rec: Record) -> None:
        self._vectors[rec.spec_sha] = self._vector_of(rec.spec)
        sig = signature_from_knobs(self._knobs_of(rec.spec))
        old = self._sig_of.get(rec.spec_sha)
        if old is not None and old != sig:          # cannot happen (sha fixes the
            self._unindex_sig(rec.spec_sha, old)    # spec) but keep the index sane
        if old != sig:
            self._sig_of[rec.spec_sha] = sig
            self._sig_members.setdefault(sig, []).append(rec.spec_sha)

    def _unindex_sig(self, sha: str, sig: tuple) -> None:
        members = self._sig_members.get(sig)
        if members is not None:
            try:
                members.remove(sha)
            except ValueError:
                pass
            if not members:
                del self._sig_members[sig]
        self._sig_of.pop(sha, None)

    def _evict_oldest(self) -> None:
        oldest = next(iter(self._records))
        del self._records[oldest]
        self._vectors.pop(oldest, None)
        sig = self._sig_of.get(oldest)
        if sig is not None:
            self._unindex_sig(oldest, sig)

    # ------------------------------------------------------------------ mutation

    def add(self, spec: Spec, r_bar: float | None, step: int) -> Record:
        sha = spec_sha256(spec)
        rec = Record(spec_sha=sha, spec=spec, r_bar=r_bar, step=step,
                     knobs=self._knobs_of(spec))
        self._records[sha] = rec           # re-proposing the same spec overwrites
        self._index(rec)
        while len(self._records) > self.MAX_RECORDS:
            self._evict_oldest()
        return rec

    # ------------------------------------------------------------------ sampling

    def sample_refs(self, k: int, rng: np.random.Generator) -> list[dict[str, Any]]:
        """``k`` reference entries for a proposer prompt, as knobs plus difficulty.

        Uniform over RECORDS: a design proposed fifty times is fifty times as
        likely to be shown. This is the sampling every run so far used and it
        stays byte-identical; see ``sample_refs_semantic`` for the alternative.
        """
        recs = self.records
        if not recs:
            return []
        idx = rng.choice(len(recs), size=min(k, len(recs)), replace=False)
        return [{"spec_sha": recs[i].spec_sha, "knobs": recs[i].knobs,
                 "r_bar": recs[i].r_bar} for i in idx]

    def sample_refs_semantic(self, k: int, rng: np.random.Generator
                             ) -> list[dict[str, Any]]:
        """``min(k, n_unique)`` references, uniform over DESIGNS (signatures).

        1. group the records by semantic signature (the index, already built),
        2. draw signatures without replacement, uniformly -- a signature held by
           100 records and one held by a single record are equally likely,
        3. return each chosen signature once: never pad with repeats when the
           bucket has fewer designs than ``k``.

        Each entry carries the canonical knobs -- recomputed from the
        representative's spec under THIS buffer's cfg/vocab, never the knobs
        stored on the record (a Direction9 buffer loading a checkpoint whose
        records were written with the legacy vocabulary would otherwise show
        ``direction: right`` next to a signature that says ``up_right``) -- the
        signature-level r_bar (``aggregate_r_bar`` over the members), and for
        callers that key on a clip the SHA of one deterministic representative,
        the lexicographically smallest member sha, which does not move when more
        members arrive. ``signature_from_knobs(entry["knobs"]) == tuple(entry[
        "semantic_signature"])`` holds by construction. The prompt renders only
        ``knobs`` and ``r_bar``; ``variant_count`` and ``semantic_signature`` are
        for metrics.
        """
        sigs = list(self._sig_members)
        if not sigs:
            return []
        idx = rng.choice(len(sigs), size=min(k, len(sigs)), replace=False)
        return [self._reference_for(sigs[i]) for i in idx]

    def _reference_for(self, sig: tuple) -> dict[str, Any]:
        members = self._sig_members[sig]
        rep_sha = min(members)
        rep = self._records[rep_sha]
        return {
            "spec_sha": rep_sha,
            "knobs": self._knobs_of(rep.spec),      # canonical under current cfg/vocab
            "r_bar": aggregate_r_bar(self._records[s].r_bar for s in members),
            "variant_count": len(members),
            "semantic_signature": list(sig),
        }

    # ---------------------------------------------------------- semantic index

    @property
    def n_signatures(self) -> int:
        return len(self._sig_members)

    def signature_of(self, spec: Spec) -> tuple:
        """The design identity of any spec, under this buffer's cfg/vocab."""
        return signature_from_knobs(self._knobs_of(spec))

    def has_signature(self, sig: tuple) -> bool:
        return sig in self._sig_members

    def signature_multiplicities(self) -> dict[tuple, int]:
        return {sig: len(m) for sig, m in self._sig_members.items()}

    # ------------------------------------------------------------------ distance

    def nearest_distance(self, spec: Spec, *, exclude_self: bool = True) -> float | None:
        """Distance from ``spec`` to its closest neighbour already in the buffer.

        ``None`` when there is nothing to compare against. Watching the distribution
        of this over a run is the cheapest duplicate-collapse alarm: a proposer that
        has stopped exploring produces proposals that sit on top of the buffer.
        """
        if not self._vectors:
            return None
        sha = spec_sha256(spec)
        v = self._vector_of(spec)
        best: float | None = None
        for other_sha, other in self._vectors.items():
            if exclude_self and other_sha == sha:
                continue
            d = float(np.linalg.norm(v - other))
            if best is None or d < best:
                best = d
        return best

    def nearest_distances(self) -> list[float]:
        """Each record's distance to its nearest other record."""
        shas = list(self._vectors)
        if len(shas) < 2:
            return []
        mat = np.stack([self._vectors[s] for s in shas])
        d = np.linalg.norm(mat[:, None, :] - mat[None, :, :], axis=-1)
        np.fill_diagonal(d, np.inf)
        return [float(x) for x in d.min(1)]

    # ---------------------------------------------------------------- persistence

    def save(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"buffer_version": 1,
                   "records": [r.to_dict() for r in self.records]}
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path | str, cfg: Config | None = None, *,
             foregrounds: tuple[str, ...] = FOREGROUNDS,
             direction_vocab: str = "legacy") -> "Buffer":
        buf = cls(cfg, foregrounds=foregrounds, direction_vocab=direction_vocab)
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        buf.extend(Record.from_dict(d) for d in raw.get("records", []))
        return buf

    def extend(self, records: Iterable[Record]) -> None:
        """Insert records as they are (step, r_bar and stored knobs preserved);
        vectors and the semantic index are rebuilt under THIS buffer's vocab,
        so a checkpoint written by an older code path indexes correctly."""
        for rec in records:
            self._records[rec.spec_sha] = rec
            self._index(rec)
