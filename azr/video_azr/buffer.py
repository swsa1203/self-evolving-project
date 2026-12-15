"""MotionBufferActor: Ray-hosted wrapper around motionworld's Buffer.

Mirrors AZR's DatasetManager role (azr_ray_trainer.py:246) for the motion task:
holds accepted specs with their measured r_bar, serves uniform reference samples
for proposer prompts and replay specs for batch top-up, and checkpoints with the
trainer. Specs cross the actor boundary as plain dicts (Spec.to_dict), so no
custom serialization is needed.

Seeded records carry r_bar=None (rendered as "unknown" in prompts) and are never
proposer-rewarded (plan.md §1).

With ``per_class=True`` the actor holds one Buffer per motion class instead of
one shared pool, which is what AZR does -- it keeps D_deduction, D_abduction and
D_induction separate and draws a proposer's references from its own task type's
buffer (paper 3.3.2). One shared pool creates a rich-get-richer loop: once the
proposer leans toward 'right', the pool fills with 'right', every prompt shows
'right' references, and it copies them. The class of a record is derived from
its spec (qa.answer_label), never stored, so the on-disk format is unchanged and
a buffer written by either mode loads into the other.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import ray

from motionworld import qa
from motionworld.buffer import Buffer, Record, aggregate_r_bar
from motionworld.config import load_config
from motionworld.knobs import FOREGROUNDS
from motionworld.spec import spec_from_dict, spec_sha256

SOLVE_STRATEGIES = ("max_new", "uniform_total", "half_new")
#: How a proposer prompt's references are drawn from a bucket.
#:   record_uniform   uniform over records -- every run so far; a design proposed
#:                    fifty times is fifty times as likely to be shown
#:   semantic_uniform uniform over distinct designs (motionworld.buffer.Buffer.
#:                    sample_refs_semantic): without replacement over signatures,
#:                    never padded with repeats, r_bar averaged per design
REF_STRATEGIES = ("record_uniform", "semantic_uniform")
ALL_CLASSES = ("right", "left", "up", "down", "does_not_move")
_SHARED = "__all__"          # the single-bucket key when per_class is off


def resolve_reference_sampling(motion_cfg) -> dict[str, Any]:
    """``motion.reference_sampling`` with defaults that reproduce every existing
    run, validated so a typo dies at startup instead of silently sampling the
    old way.

    Keys (yaml block of the same name):
      strategy                    record_uniform | semantic_uniform
      aggregate_r_bar             mean   (the only aggregation implemented)
      sample_without_replacement  true   (the only mode implemented)
      cross_class_fallback        true = an empty class bucket borrows from the
                                  union (legacy, counted in fallback_counts);
                                  false = it is an invariant violation -> error
    """
    raw = motion_cfg.get("reference_sampling") if hasattr(motion_cfg, "get") else None
    raw = dict(raw) if raw is not None else {}
    unknown = sorted(set(raw) - {"strategy", "aggregate_r_bar",
                                 "sample_without_replacement", "cross_class_fallback"})
    if unknown:
        raise ValueError(f"motion.reference_sampling: unknown keys {unknown}")
    out = {
        "strategy": raw.get("strategy", "record_uniform"),
        "aggregate_r_bar": raw.get("aggregate_r_bar", "mean"),
        "sample_without_replacement": raw.get("sample_without_replacement", True),
        "cross_class_fallback": raw.get("cross_class_fallback", True),
    }
    if out["strategy"] not in REF_STRATEGIES:
        raise ValueError(
            f"motion.reference_sampling.strategy must be one of {REF_STRATEGIES}, "
            f"got {out['strategy']!r}")
    if out["aggregate_r_bar"] != "mean":
        raise ValueError(
            "motion.reference_sampling.aggregate_r_bar: only 'mean' is implemented, "
            f"got {out['aggregate_r_bar']!r}")
    if out["sample_without_replacement"] is not True:
        raise ValueError(
            "motion.reference_sampling.sample_without_replacement must be true "
            f"(with-replacement reference draws are not implemented), got "
            f"{out['sample_without_replacement']!r}")
    if not isinstance(out["cross_class_fallback"], bool):
        raise ValueError(
            "motion.reference_sampling.cross_class_fallback must be a boolean, got "
            f"{out['cross_class_fallback']!r}")
    return out


def semantic_batch_metrics(stats: dict[str, Any],
                           prefix: str = "motion/semantic") -> dict[str, float]:
    """The logged form of ``MotionBufferActor.semantic_batch_stats``.

        {prefix}_unique_count       distinct designs in the batch
        {prefix}_unique_ratio       unique_count / n
        {prefix}_repeat_ratio       1 - unique_ratio  (within-batch repetition)
        {prefix}_seen_before_ratio  seen_before_count / n (designs already in the
                                    buffer before this step's add)
    All over the step's scored proposals; n == 0 gives zeros.
    """
    n = max(int(stats.get("n", 0)), 1)
    unique_ratio = stats.get("unique_count", 0) / n
    return {
        f"{prefix}_unique_count": float(stats.get("unique_count", 0)),
        f"{prefix}_unique_ratio": float(unique_ratio),
        f"{prefix}_repeat_ratio": float(1.0 - unique_ratio) if stats.get("n", 0) else 0.0,
        f"{prefix}_seen_before_ratio": float(stats.get("seen_before_count", 0) / n),
    }


def check_buffer_capacity(max_size: int, n_buckets: int, n_seed_total: int,
                          proposals_per_step: int, total_steps: int) -> dict[str, Any]:
    """Will the per-bucket quota hold the whole run without evicting?

    quota    = max_size // n_buckets            (MotionBufferActor's split)
    expected = seeds per bucket + proposals per bucket per step x steps, i.e.
               the upper bound where every proposal is valid and distinct.
    Eviction is FIFO by insertion, so the first thing to go would be the seeds
    -- the one part of the pool the class-balanced solve batch relies on. The
    trainer prints the result and WARNS when ``ok`` is false; it does not stop.
    """
    n_buckets = max(int(n_buckets), 1)
    quota = max(int(max_size) // n_buckets, 1)
    expected = -(-int(n_seed_total) // n_buckets) + \
        -(-int(proposals_per_step) // n_buckets) * int(total_steps)
    return {"quota_per_bucket": quota, "expected_per_bucket": expected,
            "n_buckets": n_buckets, "ok": expected <= quota}


def select_solve_records(records: list[Record], k: int, current_step: int, *,
                         strategy: str = "max_new", window: int = 1,
                         rng: np.random.Generator) -> list[Record]:
    """Pick ``k`` records for the solve batch (AZR pred_data_mix_strategy,
    azr_ray_trainer.py:732-767).

    ``max_new``: fill with window-recent records first (step within ``window``
    of ``current_step``; at step t with window=1 that is step t-1's additions),
    top up uniformly over the WHOLE buffer -- cross-pool duplicates are allowed,
    as in AZR. ``half_new`` caps the recent share at k//2; ``uniform_total``
    ignores recency. Always returns exactly ``k``; sampling is with replacement
    only when a pool is smaller than what is asked of it.
    """
    if not records:
        raise ValueError("cannot sample a solve batch from an empty buffer")
    if strategy not in SOLVE_STRATEGIES:
        raise ValueError(f"unknown solve strategy {strategy!r}; "
                         f"expected one of {SOLVE_STRATEGIES}")
    recent = [i for i, r in enumerate(records)
              if current_step - r.step <= window]
    if strategy == "uniform_total":
        n_recent = 0
    elif strategy == "max_new":
        n_recent = min(len(recent), k)
    else:  # half_new
        n_recent = min(len(recent), k // 2)
    picked: list[int] = []
    if n_recent:
        picked.extend(rng.choice(recent, size=n_recent, replace=False).tolist())
    remaining = k - n_recent
    if remaining:
        picked.extend(rng.choice(len(records), size=remaining,
                                 replace=remaining > len(records)).tolist())
    return [records[i] for i in picked]


def apply_r_bar_updates(buffer: Buffer, updates: list[tuple[str, float]]) -> int:
    """Overwrite r_bar on matching records, PRESERVING their step tags.

    Routing refreshes through ``Buffer.add`` would re-tag old records with the
    current step and make ``max_new`` treat them as new forever; this is the
    step-preserving path solve-phase results must use.
    """
    by_sha = {r.spec_sha: r for r in buffer.records}
    n = 0
    for sha, r_bar in updates:
        rec = by_sha.get(sha)
        if rec is not None:
            rec.r_bar = float(r_bar)
            n += 1
    return n


@ray.remote
class MotionBufferActor:
    def __init__(self, config_path: str, max_size: int = 2048, *,
                 per_class: bool = False, classes: tuple[str, ...] = ALL_CLASSES,
                 direction_vocab: str = "legacy",
                 foregrounds: tuple[str, ...] | None = None,
                 ref_strategy: str = "record_uniform",
                 cross_class_fallback: bool = True,
                 excluded_shas: list[str] | None = None):
        self._cfg = load_config(config_path)
        # 어떤 제안자가 내더라도 받지 않는 spec_sha — held-out 세트. 제안자가 평가 클립을 재발명하면
        # solver 가 측정 문항으로 학습하게 되므로 파일이 아니라 입구에서 막는다. 거부는 세어 둔다
        # (출처: uroboros Buffer.excluded / n_excluded_hits @ e229fa7).
        self._excluded: set[str] = set(excluded_shas or ())
        self._excluded_hits = 0
        self._per_class = per_class
        self._direction_vocab = direction_vocab
        # ``foregrounds`` None keeps the legacy 4-shape vector every existing run
        # logged its nearest-distance metrics with; the trainer passes the
        # environment's resolved vocab only under motion.diversity_metrics.
        # vocab_aware. direction_vocab always reaches the Buffer: for "legacy"
        # that is a no-op and for direction9 it is what makes a diagonal a
        # diagonal in the stored knobs and the vector.
        self._foregrounds = tuple(foregrounds) if foregrounds is not None else FOREGROUNDS
        if ref_strategy not in REF_STRATEGIES:
            raise ValueError(f"ref_strategy must be one of {REF_STRATEGIES}, got {ref_strategy!r}")
        self._ref_strategy = ref_strategy
        self._cross_class_fallback = bool(cross_class_fallback)
        keys = classes if per_class else (_SHARED,)
        # motionworld's Buffer caps at MAX_RECORDS=16384 FIFO; tighten to ours.
        # max_size stays the TOTAL, so per-class buckets get an equal quota.
        quota = max(max_size // len(keys), 1)
        self._buffers: dict[str, Buffer] = {}
        for key in keys:
            buf = Buffer(self._cfg, foregrounds=self._foregrounds,
                         direction_vocab=self._direction_vocab)
            buf.MAX_RECORDS = quota
            self._buffers[key] = buf
        self._fallback = {"refs": {}, "solve": {}}

    # ------------------------------------------------------------- internals

    def _key(self, spec) -> str:
        """Which bucket a spec belongs to. Derived, never stored -- which is why
        the on-disk format needs no version bump and no migration."""
        return (qa.answer_label(spec, self._cfg, direction_vocab=self._direction_vocab)
                if self._per_class else _SHARED)

    def _all_records(self) -> list[Record]:
        return [r for b in self._buffers.values() for r in b.records]

    def _bump(self, kind: str, cls: str) -> None:
        self._fallback[kind][cls] = self._fallback[kind].get(cls, 0) + 1

    def size(self) -> int:
        return sum(len(b) for b in self._buffers.values())

    def sizes(self) -> dict[str, int]:
        return {k: len(b) for k, b in self._buffers.items()}

    def fallback_counts(self) -> dict[str, dict[str, int]]:
        """How often a class bucket could not serve a request on its own.

        Non-zero means that class is starving: the proposer is not producing it
        (or the class gate is rejecting what it does produce), so the loop is
        recycling seeds. Drained by the caller each step.
        """
        out = {k: dict(v) for k, v in self._fallback.items()}
        self._fallback = {"refs": {}, "solve": {}}
        return out

    # ------------------------------------------------------------- mutation

    def _admit(self, spec) -> bool:
        """held-out 키는 들이지 않고 센다."""
        if self._excluded and spec_sha256(spec) in self._excluded:
            self._excluded_hits += 1
            return False
        return True

    def excluded_hits(self) -> int:
        """Cumulative count of proposals/seeds refused for colliding with a held-out sha."""
        return self._excluded_hits

    def seed(self, spec_dicts: list[dict]) -> int:
        for d in spec_dicts:
            spec = spec_from_dict(d)
            if self._admit(spec):
                self._buffers[self._key(spec)].add(spec, None, 0)
        return self.size()

    def add_batch(self, entries: list[tuple[dict, float, int]]) -> int:
        """entries: (spec_dict, r_bar, step). Sha-keyed, so replays update r_bar.

        The class is never passed in -- it is derived from the spec -- so no
        caller has to learn that buckets exist.
        """
        for spec_dict, r_bar, step in entries:
            spec = spec_from_dict(spec_dict)
            if self._admit(spec):
                self._buffers[self._key(spec)].add(spec, r_bar, step)
        return self.size()

    def update_r_bar(self, updates: list[tuple[str, float]]) -> int:
        """Refresh r_bar by spec_sha WITHOUT re-tagging the record's step."""
        return sum(apply_r_bar_updates(b, updates)
                   for b in self._buffers.values())

    # ------------------------------------------------------------- sampling

    def sample_refs(self, k: int, seed: int, *,
                    cls: str | None = None) -> list[dict[str, Any]]:
        """k reference entries ({'knobs', 'r_bar'}) for one proposer prompt.

        Uniform, never recency-weighted (motionworld's anti-collapse note).
        ``cls`` restricts to that class's bucket -- AZR draws a proposer's
        references from its own task type's buffer.

        Empty bucket: with ``cross_class_fallback`` (the legacy default) it
        borrows from the union so a cold class still gets examples, counted in
        fallback_counts rather than hidden. Without it the empty bucket is an
        invariant violation -- every class is seeded before step 1 and the
        quota is sized not to evict -- and we RAISE rather than quietly show the
        proposer another class's designs: a prompt that says "here are `up`
        videos" over `right` references would corrupt exactly the conditioning
        the class buckets exist for, and nothing downstream could tell.
        """
        rng = np.random.default_rng(seed)
        semantic = self._ref_strategy == "semantic_uniform"
        if cls is not None and self._per_class:
            buf = self._buffers.get(cls)
            if buf is not None and len(buf):
                return buf.sample_refs_semantic(k, rng) if semantic else buf.sample_refs(k, rng)
            if not self._cross_class_fallback:
                raise RuntimeError(
                    f"proposer reference bucket for class {cls!r} is empty "
                    f"(sizes={self.sizes()}); every class is seeded before step 1, "
                    "so this is a seeding/eviction bug, and "
                    "motion.reference_sampling.cross_class_fallback=false forbids "
                    "borrowing another class's references")
            self._bump("refs", cls)
        if not self._per_class:
            buf = self._buffers[_SHARED]
            return buf.sample_refs_semantic(k, rng) if semantic else buf.sample_refs(k, rng)
        if semantic:
            return self._union_semantic_refs(k, rng)
        recs = self._all_records()
        if not recs:
            return []
        idx = rng.choice(len(recs), size=min(k, len(recs)), replace=False)
        return [{"spec_sha": recs[i].spec_sha, "knobs": recs[i].knobs,
                 "r_bar": recs[i].r_bar} for i in idx]

    def _union_semantic_refs(self, k: int, rng: np.random.Generator
                             ) -> list[dict[str, Any]]:
        """Signature-uniform draw over ALL buckets (the counted fallback path
        only; the per-class path never merges). A design is one signature even
        when its members are split across buckets."""
        groups: dict[tuple, list[Record]] = {}
        for buf in self._buffers.values():
            for rec in buf.records:
                groups.setdefault(buf.signature_of(rec.spec), []).append(rec)
        sigs = list(groups)
        if not sigs:
            return []
        canon = self._any_buffer()      # every bucket shares cfg + vocab
        idx = rng.choice(len(sigs), size=min(k, len(sigs)), replace=False)
        out = []
        for i in idx:
            members = groups[sigs[i]]
            rep = min(members, key=lambda r: r.spec_sha)
            # canonical knobs under the CURRENT vocab, not the stored record's
            out.append({"spec_sha": rep.spec_sha, "knobs": canon._knobs_of(rep.spec),
                        "r_bar": aggregate_r_bar(r.r_bar for r in members),
                        "variant_count": len(members),
                        "semantic_signature": list(sigs[i])})
        return out

    def sample_refs_batch(self, k: int, seeds: list[int],
                          classes: list[str | None]) -> list[list[dict[str, Any]]]:
        """One round trip for a whole propose batch.

        The trainer used to call sample_refs once per proposal inside a Python
        loop; at 80 proposals that is 80 sequential ray.get round trips per step.
        """
        return [self.sample_refs(k, s, cls=c) for s, c in zip(seeds, classes)]

    def sample_replay(self, k: int, seed: int) -> list[dict]:
        """k specs (as dicts), uniform. Kept for debug tools; the training solve
        batch goes through sample_solve."""
        recs = self._all_records()
        if k <= 0 or not recs:
            return []
        rng = np.random.default_rng(seed)
        # Training requires an exact-size solver batch. Reuse records only when
        # the requested top-up is larger than the current buffer.
        idx = rng.choice(len(recs), size=k, replace=k > len(recs))
        return [recs[i].spec.to_dict() for i in idx]

    def sample_solve(self, k: int, current_step: int, *, strategy: str = "max_new",
                     window: int = 1, seed: int = 0) -> list[dict]:
        """The solve batch for one step: k records per ``select_solve_records``.

        Returns ``{'spec': spec_dict, 'step': int}`` per pick; ``step`` lets the
        trainer report which fraction of the batch is window-recent.
        """
        rng = np.random.default_rng(seed)
        recs = select_solve_records(self._all_records(), k, current_step,
                                    strategy=strategy, window=window, rng=rng)
        return [{"spec": r.spec.to_dict(), "step": r.step} for r in recs]

    def sample_solve_balanced(self, per_class_k: int, current_step: int, *,
                              strategy: str = "max_new", window: int = 1,
                              seed: int = 0,
                              classes: tuple[str, ...] = ALL_CLASSES) -> list[dict]:
        """``per_class_k`` records from EACH class bucket, class-blocked.

        Without this the solver's training distribution is just the proposer's
        output distribution, and a class the proposer stops making disappears
        from training even though its buffer still holds seeds. An empty bucket
        falls back to the union and is counted.
        """
        out: list[dict] = []
        for i, cls in enumerate(classes):
            buf = self._buffers.get(cls) if self._per_class else self._buffers[_SHARED]
            recs = buf.records if buf is not None else []
            if not recs:
                self._bump("solve", cls)
                recs = self._all_records()
            rng = np.random.default_rng(seed + 7919 * i)
            picked = select_solve_records(recs, per_class_k, current_step,
                                          strategy=strategy, window=window, rng=rng)
            # spec_sha rides along so the caller can see repeats: a bucket that
            # is non-empty but full of seeds serves the same few clips forever,
            # and the fallback counter above stays 0 the whole time.
            out.extend({"spec": r.spec.to_dict(), "step": r.step, "class": cls,
                        "spec_sha": r.spec_sha}
                       for r in picked)
        return out

    # ---------------------------------------------------------- diagnostics

    def _any_buffer(self) -> Buffer:
        return next(iter(self._buffers.values()))

    def semantic_batch_stats(self, spec_dicts: list[dict]) -> dict[str, Any]:
        """Design-level view of a proposal batch, computed BEFORE add_batch.

        The trainer passes the step's SCORED proposals (the ones that will be
        added), so every count below is over accepted proposals only.

        n                  batch size
        unique_count       distinct signatures WITHIN the batch
        repeat_count       n - unique_count: members that duplicate another
                           member of the same batch (within-batch repetition)
        seen_before_count  members whose signature already exists in the bucket
                           they will land in (a design re-proposed from the past;
                           a batch of 32 copies of one brand-new design counts 0)
        Signatures are under the buffer's own cfg/vocab, so they agree with the
        index used for sampling. O(batch), no pass over the pool. Metrics are
        derived by ``semantic_batch_metrics``.
        """
        if not spec_dicts:
            return {"n": 0, "unique_count": 0, "repeat_count": 0, "seen_before_count": 0}
        seen: set = set()
        seen_before = 0
        for d in spec_dicts:
            spec = spec_from_dict(d)
            buf = self._buffers[self._key(spec)]
            sig = buf.signature_of(spec)
            seen.add(sig)
            if buf.has_signature(sig):
                seen_before += 1
        n = len(spec_dicts)
        return {"n": n, "unique_count": len(seen), "repeat_count": n - len(seen),
                "seen_before_count": seen_before}

    def signature_multiplicities(self, spec_dicts: list[dict]) -> dict[str, Any]:
        """How many distinct designs a (solve) batch holds and the largest
        repeat of one design inside it. Sampling is untouched; this only
        describes what was drawn."""
        if not spec_dicts:
            return {"n": 0, "unique_count": 0, "max_multiplicity": 0}
        counts: dict[tuple, int] = {}
        buf = self._any_buffer()
        for d in spec_dicts:
            sig = buf.signature_of(spec_from_dict(d))
            counts[sig] = counts.get(sig, 0) + 1
        return {"n": len(spec_dicts), "unique_count": len(counts),
                "max_multiplicity": max(counts.values())}

    def n_signatures(self) -> dict[str, int]:
        return {k: b.n_signatures for k, b in self._buffers.items()}

    def nearest_distances(self) -> list[float]:
        """Each record's distance to its nearest neighbour.

        Under per_class this becomes a WITHIN-class distance, which is the more
        useful reading anyway: knob_vector's direction component dominated the
        cross-class distance, so collapse inside a class was hard to see.
        """
        return [d for b in self._buffers.values() for d in b.nearest_distances()]

    # ---------------------------------------------------------- persistence

    def state_dict(self) -> dict:
        """Flat record list -- the same shape single-bucket runs have always
        written, because the class is derived on load rather than stored."""
        return {"records": [r.to_dict() for r in self._all_records()]}

    def load_state_dict(self, state: dict) -> int:
        """Records only -- the flat list every checkpoint has always held. The
        vectors and the semantic index are rebuilt by ``Buffer.extend`` under the
        current vocab, so a buffer saved before the index existed (or under the
        legacy vocab) loads without migration."""
        for d in state.get("records", []):
            rec = Record.from_dict(d)
            self._buffers[self._key(rec.spec)].extend([rec])
        return self.size()
