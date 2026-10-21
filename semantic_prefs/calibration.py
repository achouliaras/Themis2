"""Action mix of generated clips against the real pretrain clips, and the one-off calibration of the action model
(SPEC.md, Action model calibration).

The calibration grows families on layouts disjoint from both pools (the "calib" seeds, taken after the default pools
from the same LayoutSelector) and tunes the action-model weights so that the clips' action mix matches the real
pretrain clips: each action within 2 points and the no-op rate within 3. Idle (filler + dawdle) steps must also look
like the other steps that fire no event (each action and the no-op rate within 2 points), and idle steps taken
empty-handed like those taken carrying an object (each action within 2 points). A coordinate search on calib layouts
0-39 is refined by an evolution strategy on 40-139 and checked on 140-239. Run once (about 25 minutes on 16 worker
processes):

    python3 -m semantic_prefs.calibration --out <scratch dir> --start '<JSON model>'

and copy the printed model into config.ACTION_MODEL."""
import argparse
import json
import multiprocessing
import os
import time

import numpy as np

from semantic_prefs.annotator import ACTIONS
from semantic_prefs.behaviours import generate_family
from semantic_prefs.config import ACTION_MODEL, NOISE_ACTIONS, Config
from semantic_prefs.env import LayoutSelector, make_env, select_layouts
from semantic_prefs.planner import IDLE_TAGS

ACTION_LIST = tuple(sorted(ACTIONS, key=ACTIONS.get))  # left, right, forward, pickup, drop, toggle, done
# The real pretrain clips (tries 00-02 of the 400 group C clips, 26,892 steps), replayed: steps per action and how
# many of them changed nothing (no-ops)
REAL_PRETRAIN = dict(
    steps=dict(left=5117, right=5645, forward=10925, pickup=2090, drop=1671, toggle=1038, done=406),
    inert=dict(left=0, right=0, forward=838, pickup=795, drop=522, toggle=934, done=406),
)
# Percentage points. idle_vs_event_free: idle steps against the other steps that fire no event, per action;
# idle_noop: their no-op rates; carry: idle steps carrying an object against empty-handed ones, per action
TOLERANCE = dict(action=2.0, noop=3.0, idle_vs_event_free=2.0, idle_noop=2.0, carry=2.0)
# Steps of the mix: all; idle (filler + dawdle); the other steps; those of them that fire no event (diagnostics
# included); idle steps taken empty-handed and carrying an object
PARTS = ("all", "idle", "other", "event_free", "idle_empty", "idle_carrying")
NOOP_PARTS = ("all", "idle", "other", "event_free")  # parts with a no-op rate


def _shares(counts):
    total = sum(counts.values())
    return {a: 100.0 * counts[a] / total if total else 0.0 for a in ACTION_LIST}


def empty_counts():
    """A family's step counts for mix_from_counts: ({part: {action: steps}}, {part: {action: inert steps}})."""
    return ({part: dict.fromkeys(ACTION_LIST, 0) for part in PARTS},
            {part: dict.fromkeys(ACTION_LIST, 0) for part in NOOP_PARTS})


def action_mix(clips):
    """Action shares (percent) of `clips` per part of PARTS, the no-op rate per part of NOOP_PARTS, each action's
    inert share, and the step counts (mix_from_counts)."""
    families = {}
    for clip in clips:
        counts, inert = families.setdefault(clip.family_id, empty_counts())
        for action, tag, no_op, events, carried in zip(clip.actions, clip.tags, clip.inert, clip.events,
                                                       clip.carried):
            name, idle = ACTION_LIST[action], tag in IDLE_TAGS
            parts = ["all", "idle" if idle else "other"]
            if idle:
                parts.append("idle_empty" if carried is None else "idle_carrying")
            elif not events:
                parts.append("event_free")
            for part in parts:
                counts[part][name] += 1
                if part in inert:
                    inert[part][name] += no_op
    return mix_from_counts(families)


def mix_from_counts(families):
    """action_mix's result from per-family step counts, {family: empty_counts()'s pair filled in} (e.g. summed from
    the clips CSV's action columns). Every part is pooled over the families except event_free, whose shares and
    no-op rate are standardised to the idle steps' families: each family's event-free mix weighs as much as its idle
    steps. So idle vs event-free compares within families (pairs never cross them), and the families with more noise,
    which have more event-free and fewer idle steps, don't bias it. steps counts the pooled steps."""
    counts, inert = empty_counts()
    for family_counts, family_inert in families.values():
        for pooled, own in ((counts, family_counts), (inert, family_inert)):
            for part in pooled:
                for a in ACTION_LIST:
                    pooled[part][a] += own[part][a]
    steps = {part: sum(counts[part].values()) for part in PARTS}
    mix = dict(overall=_shares(counts["all"]), **{part: _shares(counts[part]) for part in PARTS[1:]},
               noop=100.0 * sum(inert["all"].values()) / max(steps["all"], 1),
               noops={part: 100.0 * sum(inert[part].values()) / steps[part] if steps[part] else None
                      for part in NOOP_PARTS},
               inert_share={a: 100.0 * inert["all"][a] / counts["all"][a] if counts["all"][a] else 0.0
                            for a in ACTION_LIST},
               steps=steps)
    weights = {f: sum(c["idle"].values()) for f, (c, _) in families.items() if sum(c["event_free"].values())}
    total = sum(weights.values())
    if total:
        mix["event_free"] = {a: 0.0 for a in ACTION_LIST}
        mix["noops"]["event_free"] = 0.0
        for f, w in weights.items():
            c, k = families[f]
            n = sum(c["event_free"].values())
            for a in ACTION_LIST:
                mix["event_free"][a] += 100.0 * w / total * c["event_free"][a] / n
            mix["noops"]["event_free"] += 100.0 * w / total * sum(k["event_free"].values()) / n
    return mix


def real_mix():
    """The real pretrain clips' mix in action_mix's format (overall only)."""
    steps, inert = REAL_PRETRAIN["steps"], REAL_PRETRAIN["inert"]
    total = sum(steps.values())
    return dict(overall=_shares(steps), noop=100.0 * sum(inert.values()) / total,
                inert_share={a: 100.0 * inert[a] / steps[a] for a in ACTION_LIST}, steps=dict(all=total))


def _difference(mix, a, b):
    """{action: share in part a - share in part b}, or None if either part has no step."""
    if not (mix["steps"][a] and mix["steps"][b]):
        return None
    return {action: mix[a][action] - mix[b][action] for action in ACTION_LIST}


def max_abs(deviation):
    """The largest |deviation| of a target (a number, a dict per action, or None if unmeasured)."""
    if deviation is None:
        return None
    return max(map(abs, deviation.values())) if isinstance(deviation, dict) else abs(deviation)


def compare(mix):
    """Deviations from the targets (points) and pass/warn per target (TOLERANCE); idle_vs_other, idle against every
    other step, is reported without a target (the effective interactions of the behaviours are there)."""
    real = real_mix()
    noops = mix["noops"]
    deviation = dict(
        action={a: mix["overall"][a] - real["overall"][a] for a in ACTION_LIST},
        noop=mix["noop"] - real["noop"],
        idle_vs_event_free=_difference(mix, "idle", "event_free"),
        idle_noop=None if None in (noops["idle"], noops["event_free"]) else noops["idle"] - noops["event_free"],
        carry=_difference(mix, "idle_carrying", "idle_empty"))
    passed = {name: max_abs(dev) is not None and max_abs(dev) <= TOLERANCE[name] for name, dev in deviation.items()}
    inert = {a: mix["inert_share"][a] - real["inert_share"][a] for a in ("forward", "pickup", "drop", "toggle")}
    return dict(**deviation, idle_vs_other=_difference(mix, "idle", "other"), inert_share=inert, passed=passed)


def loss(deviation):
    """Squared deviations in units of the tolerances, plus a heavy penalty beyond them; inert shares weigh little
    (they follow from the action shares, the effective interactions being fixed by the behaviours)."""
    total = 0.0
    for name in TOLERANCE:
        dev = deviation[name]
        for d in (() if dev is None else dev.values() if isinstance(dev, dict) else (dev,)):
            x = abs(d) / TOLERANCE[name]
            total += x * x + 10 * max(0.0, x - 1) ** 2
    total += 0.05 * sum((dev / 10.0) ** 2 for dev in deviation["inert_share"].values())
    return total


def calibration_layouts(n, cfg=None):
    """n "calib" layouts, taken after the default pools (as selected without replacements) from the same selector,
    so they differ from both."""
    cfg = Config() if cfg is None else cfg
    selector = LayoutSelector(cfg.layout_filters)
    select_layouts(Config(layout_filters=cfg.layout_filters), selector)
    return [selector.take("calib", i, cfg.memory_seeds) for i in range(n)]


def run_model(model, layouts, cfg=None, env=None):
    """(clips, mix, seconds) of the families of `layouts` under the action model `model`."""
    cfg = Config() if cfg is None else cfg
    cfg = Config(**{**cfg.to_dict(), "action_model": model})
    env = make_env() if env is None else env
    t0 = time.perf_counter()
    clips = [clip for layout in layouts for clip in generate_family(layout, cfg, env).clips]
    return clips, action_mix(clips), time.perf_counter() - t0


def _normalise(model):
    total = sum(model.values())
    return {k: model[k] / total for k in NOISE_ACTIONS}


def _mix_of(args):
    model, layouts = args
    return run_model(model, layouts)[1]


def _scores(pool, models, layouts):
    mixes = pool.map(_mix_of, [(model, layouts) for model in models])
    return mixes, [loss(compare(mix)) for mix in mixes]


def coordinate_search(pool, model, layouts, rounds=30, step=0.6, min_step=0.04, log=print):
    """Each round scores every kind's weight scaled by exp(+-step) (log-weight space; the same layouts and seeds for
    every candidate) and keeps the best move if it lowers the loss, else halves the step."""
    (mix,), (best_loss,) = _scores(pool, [model], layouts)
    history = [dict(phase="coordinate", round=-1, loss=best_loss)]
    for r in range(rounds):
        moves = [(kind, sign) for kind in NOISE_ACTIONS for sign in (1, -1)]
        trials = [_normalise({**model, kind: max(model[kind], 1e-4) * float(np.exp(sign * step))})
                  for kind, sign in moves]
        mixes, losses = _scores(pool, trials, layouts)
        i = int(np.argmin(losses))
        history.append(dict(phase="coordinate", round=r, step=step, loss=min(losses[i], best_loss)))
        if losses[i] < best_loss:
            model, mix, best_loss = trials[i], mixes[i], losses[i]
            log(f"coordinate round {r}: {moves[i][0]} x{np.exp(moves[i][1] * step):.2f}, loss {best_loss:.3f}")
        else:
            step /= 2
            log(f"coordinate round {r}: no better move, step {step:.3f}")
            if step < min_step:
                break
    return model, mix, history


def evolve(pool, model, layouts, rounds=8, sigma=0.25, children=15, seed=0, log=print):
    """A (1 + children) evolution strategy in log-weight space: each round scores `children` log-normal
    perturbations of the best model (all weights at once, sigma shrinking by 0.8 a round) and keeps the best if it
    lowers the loss."""
    rng = np.random.default_rng(seed)
    (mix,), (best_loss,) = _scores(pool, [model], layouts)
    history = [dict(phase="evolve", round=-1, loss=best_loss)]
    log(f"evolve start: loss {best_loss:.3f}")
    for r in range(rounds):
        trials = [_normalise({k: max(w, 1e-4) * float(np.exp(sigma * rng.standard_normal()))
                              for k, w in model.items()}) for _ in range(children)]
        mixes, losses = _scores(pool, trials, layouts)
        i = int(np.argmin(losses))
        history.append(dict(phase="evolve", round=r, sigma=sigma, loss=min(losses[i], best_loss)))
        if losses[i] < best_loss:
            model, mix, best_loss = trials[i], mixes[i], losses[i]
        log(f"evolve round {r} (sigma {sigma:.3f}): loss {best_loss:.3f}")
        sigma *= 0.8
    return model, mix, history


def calibrate(search_layouts, refine_layouts, start=None, workers=16, log=print):
    """Tune the action-model weights: a coordinate search on `search_layouts`, then the evolution strategy on
    `refine_layouts` (more layouts, so less sampling noise). Returns (model, mix on refine_layouts, history)."""
    model = _normalise(dict(ACTION_MODEL if start is None else start))
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        model, _, history = coordinate_search(pool, model, search_layouts, log=log)
        model, mix, more = evolve(pool, model, refine_layouts, log=log)
    return model, mix, history + more


def _fmt(x):
    return "-" if x is None else f"{x:.1f}"


def report(mix):
    """A printable summary of a mix against the targets."""
    real, dev = real_mix(), compare(mix)
    lines = [f"{'action':8s} {'real':>6s} {'synth':>6s} {'idle':>6s} {'other':>6s} {'ev-free':>7s} {'empty':>6s} "
             f"{'carry':>6s}  inert real/synth"]
    for a in ACTION_LIST:
        inert = (f"{real['inert_share'][a]:5.1f}/{mix['inert_share'][a]:5.1f}"
                 if a in ("forward", "pickup", "drop", "toggle") else "")
        lines.append(f"{a:8s} {real['overall'][a]:6.1f} {mix['overall'][a]:6.1f} {mix['idle'][a]:6.1f} "
                     f"{mix['other'][a]:6.1f} {mix['event_free'][a]:7.1f} {mix['idle_empty'][a]:6.1f} "
                     f"{mix['idle_carrying'][a]:6.1f}  {inert}")
    noops = ", ".join(f"{part} {_fmt(rate)}" for part, rate in mix["noops"].items())
    lines.append(f"no-op rate: real {real['noop']:.1f}; synth {noops}; steps {mix['steps']}")
    lines.append("targets: " + ", ".join(f"{k} {'pass' if v else 'warn'} ({_fmt(max_abs(dev[k]))})"
                                         for k, v in dev['passed'].items())
                 + f"; idle vs every other step {_fmt(max_abs(dev['idle_vs_other']))} (no target)")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", required=True, help="directory for calibration.json (scratch, not the repo)")
    parser.add_argument("--search_layouts", type=int, default=40)
    parser.add_argument("--refine_layouts", type=int, default=100)
    parser.add_argument("--check_layouts", type=int, default=100, help="further calib layouts to check the result on")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--start", type=json.loads, default=None, help="starting model (JSON); default ACTION_MODEL")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    n = (args.search_layouts, args.refine_layouts, args.check_layouts)
    layouts = calibration_layouts(sum(n))
    search, refine, check = layouts[:n[0]], layouts[n[0]:n[0] + n[1]], layouts[n[0] + n[1]:]
    t0 = time.perf_counter()
    model, mix, history = calibrate(search, refine, start=args.start, workers=args.workers)
    print(report(mix))
    _, check_mix, seconds = run_model(model, check)
    print(f"check on {len(check)} other calib layouts ({seconds:.0f}s):\n{report(check_mix)}")
    model = {k: round(v, 4) for k, v in _normalise(model).items()}
    print("ACTION_MODEL =", model)
    with open(os.path.join(args.out, "calibration.json"), "w") as f:
        json.dump(dict(model=model, start=args.start, layouts=dict(search=[l.seed for l in search],
                       refine=[l.seed for l in refine], check=[l.seed for l in check]),
                       refine_mix=mix, check_mix=check_mix, check=compare(check_mix), history=history,
                       real=real_mix(), seconds=time.perf_counter() - t0), f, indent=1)


if __name__ == "__main__":
    main()
