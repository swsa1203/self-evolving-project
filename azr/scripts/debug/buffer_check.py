"""Debug entrypoint: drive the REAL MotionBufferActor logic.

Ray 2.56 removed local_mode, so for in-process debugging we run the actor's
UNDECORATED class (MotionBufferActor.__ray_actor_class__) directly -- identical
method code, so breakpoints in video_azr/buffer.py (and the wrapped motionworld
Buffer) hit, and the real path (Spec<->dict, sha dedup, FIFO cap, persistence)
is exercised, not a reimplementation. Pass --ray to instead go through a live
Ray actor and cover the serialization boundary too.

Cases:
  seed            N specs added with r_bar=None (rendered "unknown" in prompts)
  dedup           re-adding the same spec overwrites (size stable, r_bar updated)
  sample_refs     k entries {spec_sha, knobs, r_bar}, uniform, no duplicates
  sample_replay   k spec dicts, exact size (replacement past buffer size), empty edge
  sample_solve    max_new prefers window-recent records, exact k, {spec,step} payload
  update_r_bar    refreshes r_bar by sha, PRESERVES the record's step tag
  fifo_cap        max_size bounds the buffer, oldest evicted first
  persistence     state_dict -> load_state_dict round-trips records

Run from VS Code via "Video-AZR: buffer check" (direct mode), or:
  python azr/scripts/debug/buffer_check.py [--ray]
"""
from __future__ import annotations

import argparse
from pathlib import Path

VIDEO_AZR = Path(__file__).resolve().parents[2]
import _bootstrap  # noqa: E402,F401  (inserts azr/ AND the repo root)

from motionworld.spec import spec_from_dict, spec_sha256
from video_azr.buffer import MotionBufferActor
from video_azr.environment import MotionEnvironment

_n_ok = 0
_n_tot = 0


def check(name: str, cond: bool) -> None:
    global _n_ok, _n_tot
    _n_tot += 1
    _n_ok += bool(cond)
    print(f"  [{'OK' if cond else 'XX'}] {name}")


def sha_of(spec_dict: dict) -> str:
    return spec_sha256(spec_from_dict(spec_dict))


class _Handle:
    """Uniform sync interface over a direct instance or a Ray actor handle."""

    def __init__(self, mode: str, *ctor_args, **ctor_kw):
        self.mode = mode
        if mode == "ray":
            import ray
            self._a = MotionBufferActor.remote(*ctor_args, **ctor_kw)
        else:
            self._a = MotionBufferActor.__ray_actor_class__(*ctor_args, **ctor_kw)

    def __getattr__(self, name):
        fn = getattr(self._a, name)
        if self.mode == "ray":
            import ray
            return lambda *a, **k: ray.get(fn.remote(*a, **k))
        return fn


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(VIDEO_AZR / "data/motionworld/config.json"))
    ap.add_argument("--assets", default=str(VIDEO_AZR / "data/motionworld/assets"))
    ap.add_argument("--ray", action="store_true",
                    help="drive a live Ray actor (covers serialization) instead of "
                         "the unwrapped class")
    args = ap.parse_args()
    mode = "ray" if args.ray else "direct"

    env = MotionEnvironment(args.config, asset_root=args.assets or None)
    specs = env.load_eval_specs(Path(args.config).parent / "eval_specs.json")[:8]
    dicts = [s.to_dict() for s in specs]
    shas = [spec_sha256(s) for s in specs]
    assert len(set(shas)) == len(shas), "seed specs must be distinct for this test"
    print(f"[{mode}] generated {len(specs)} distinct seed specs\n")

    if mode == "ray":
        import ray
        ray.init(include_dashboard=False, ignore_reinit_error=True, log_to_driver=False)

    try:
        # ---- seed --------------------------------------------------------
        print("seed -- N specs, r_bar=None")
        buf = _Handle(mode, args.config, max_size=2048)
        buf.seed(dicts[:6])
        refs_all = buf.sample_refs(6, 1)
        check("size == 6", buf.size() == 6)
        check("seeded r_bar is None", all(r["r_bar"] is None for r in refs_all))
        check("ref shape {spec_sha,knobs,r_bar}",
              all(set(r) == {"spec_sha", "knobs", "r_bar"} for r in refs_all))

        # ---- dedup + r_bar update ---------------------------------------
        print("dedup -- re-adding same spec overwrites, r_bar updated")
        buf.add_batch([(dicts[0], 0.3, 1)])
        size_after_first = buf.size()
        buf.add_batch([(dicts[0], 0.7, 2)])
        refs = buf.sample_refs(999, 2)
        rbar_now = next(r["r_bar"] for r in refs if r["spec_sha"] == shas[0])
        check("size unchanged on duplicate", size_after_first == buf.size() == 6)
        check("r_bar overwritten to latest (0.7)", abs(rbar_now - 0.7) < 1e-9)

        # ---- sample_refs uniform, no dup --------------------------------
        print("sample_refs -- k entries, no duplicates, deterministic by seed")
        r_k = buf.sample_refs(4, 7)
        r_k2 = buf.sample_refs(4, 7)
        check("returns k=4", len(r_k) == 4)
        check("no duplicate sha within a draw", len({r["spec_sha"] for r in r_k}) == 4)
        check("same seed -> same draw",
              [r["spec_sha"] for r in r_k] == [r["spec_sha"] for r in r_k2])

        # ---- sample_replay ----------------------------------------------
        print("sample_replay -- k spec dicts, exact size, edges")
        rep = buf.sample_replay(3, 5)
        rep_sha = [sha_of(d) for d in rep]
        check("returns 3 dicts", len(rep) == 3)
        check("no replacement (distinct)", len(set(rep_sha)) == 3)
        check("k > size still returns k (replacement)",
              len(buf.sample_replay(100, 5)) == 100)
        check("k <= 0 -> empty", buf.sample_replay(0, 5) == [])

        # ---- sample_solve ------------------------------------------------
        print("sample_solve -- max_new recency, exact k, {spec,step} payload")
        solv = _Handle(mode, args.config, max_size=2048)
        solv.seed(dicts[:6])                                   # step 0 (old)
        solv.add_batch([(dicts[6], 0.4, 4), (dicts[7], 0.6, 4)])  # recent at t=5
        picks = solv.sample_solve(2, 5, strategy="max_new", window=1, seed=3)
        check("returns k of {spec, step}",
              len(picks) == 2 and all(set(p) == {"spec", "step"} for p in picks))
        check("max_new fills from the recent pool first",
              all(p["step"] == 4 for p in picks))
        check("k > size still returns exactly k",
              len(solv.sample_solve(20, 5, strategy="max_new", window=1,
                                    seed=3)) == 20)
        check("uniform_total reaches old records",
              any(p["step"] == 0 for p in solv.sample_solve(
                  30, 5, strategy="uniform_total", window=1, seed=3)))

        # ---- update_r_bar ------------------------------------------------
        print("update_r_bar -- refresh r_bar by sha, PRESERVE step")
        n_upd = solv.update_r_bar([(shas[0], 0.9), ("no-such-sha", 0.1)])
        rec0 = next(r for r in solv.state_dict()["records"]
                    if r["spec_sha"] == shas[0])
        check("one record matched", n_upd == 1)
        check("r_bar refreshed to 0.9", abs(rec0["r_bar"] - 0.9) < 1e-9)
        check("step preserved (not re-tagged)", rec0["step"] == 0)

        # ---- fifo cap ----------------------------------------------------
        print("fifo_cap -- max_size bounds, oldest evicted")
        small = _Handle(mode, args.config, max_size=3)
        small.seed(dicts[:5])                          # 5 into a cap-3 buffer
        kept = {r["spec_sha"] for r in small.sample_refs(9, 0)}
        check("size capped at 3", small.size() == 3)
        check("oldest 2 evicted, newest 3 kept", kept == set(shas[2:5]))

        # ---- persistence -------------------------------------------------
        print("persistence -- state_dict -> load_state_dict round-trip")
        state = buf.state_dict()
        buf2 = _Handle(mode, args.config, max_size=2048)
        n2 = buf2.load_state_dict(state)
        refs1 = {r["spec_sha"]: r["r_bar"] for r in refs}
        refs2 = {r["spec_sha"]: r["r_bar"] for r in buf2.sample_refs(999, 3)}
        check("restored size matches", n2 == 6)
        check("sha set preserved", set(refs2) == set(refs1))
        check("r_bar values preserved", refs2 == refs1)
    finally:
        if mode == "ray":
            import ray
            ray.shutdown()

    print(f"\n{_n_ok}/{_n_tot} checks passed")
    return 0 if _n_ok == _n_tot else 1


if __name__ == "__main__":
    raise SystemExit(main())
