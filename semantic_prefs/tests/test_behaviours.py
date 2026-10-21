"""Behaviours: generated families on 40 layouts (30 train, 10 test) realise every variant's intended score, outcome
and event counts; the guard holds; the clip rules hold; branches share their prefixes; generation is deterministic;
resampling, drops and layout replacement work; the RNG derivation is the spec's.

The single pairs (pair-first, generate_single) on the same 40 layouts: the 14 designs' table and the acceptance rule;
every pair is accepted with its designed event counts; the two clips of a pair have the same length and the same steps
before the branch step b in [s, e], never taken in the doorway; the 'with' clip ends on its cut event, and the
'without' clip runs only its near miss and idle steps from b, firing no scored event; the branch-step policies;
determinism; the family and fast clips are the same with or without them; resampling and drops per pair."""
import dataclasses
import types
import zlib
from collections import Counter

import numpy as np
import pytest

from semantic_prefs import behaviours
from semantic_prefs.annotator import (ACTIONS, MAIN_LINE, MILESTONES, PENALTIES, region_of, replay, score_of,
                                      scored_events)
from semantic_prefs.behaviours import (CONTEXTS, CONTRAST_TYPES, CONTRASTS, INTENDED, LEN_CONTRAST, NEAR_MISSES,
                                       PAIR_CONTEXTS, PAIR_VARIANTS, PLUS_CONTRAST_TYPES, PLUS_CONTRASTS, TREE,
                                       SPLIT_IDS, Clip, Contrast, accepts, branch_step, equal_scored_counts,
                                       family_contrasts, family_entropy, family_plan, generate_family, generate_fast,
                                       generate_single, generate_split, intended_score, is_pair_variant,
                                       minimal_difference, pair_clip_index, pair_path, pairing_entropy, rng_from,
                                       segment_entropy, single_entropy, single_plan, stage_B, stage_D, stage_K,
                                       stage_R, stage_U)
from semantic_prefs.config import ALL_VARIANTS, FAST, PAIR_INDEX_BASE, VARIANTS, Config
from semantic_prefs.env import LayoutSelector, make_env, reset_layout
from semantic_prefs.planner import SegmentFailed

CFG = Config(train_layouts_per_seed=3, test_layouts_per_seed=1)
STAGE_EVENTS = {"ball_removed", "ball_picked", "ball_dropped", "ball_put_back", "key_picked", "key_dropped",
                "dropped_key_locked_unblocked", "at_door_with_key", "door_opened", "door_closed",
                "closed_door_in_room1", "door_reopened", "entered_doorway", "entered_room2", "left_room2",
                "back_to_room1", "reached_goal"}
# The 14 pair designs, in the order of the earlier tree contrasts, and their types (the old 10)
PAIR_NAMES = ("br", "kp_root", "kp", "ad", "do", "e2", "rg", "pb", "dk", "dk_control", "cd", "cd_control", "b1",
              "b1_control")
PAIR_TYPES = ("br", "kp", "kp", "ad", "do", "e2", "rg", "pb", "dk", "dk", "cd", "cd", "b1", "b1")
# Each 'without' clip's near miss is the stop variant's of the same stage, except kp_root's (it faces the key)
PAIR_NEAR_MISSES = dict(br="stop0", kp="stop1_ball", ad="stop2", do="stop3", e2="stop4", rg="stop5", pb="stop1_ball",
                        dk="stop2", dk_control="stop4", cd="stop4", cd_control="stop5", b1="stop5", b1_control="stop5")
FACED = dict(br="ball", kp_root="key", kp="key", pb="key")  # near misses that face an object, then take done


@pytest.fixture(scope="module")
def pools():
    selector, env = LayoutSelector(), make_env()
    return {split: generate_split(CFG, split, selector, env) for split in ("train", "test")}


@pytest.fixture(scope="module")
def families(pools):
    return [family for split in ("train", "test") for family in pools[split][0]]


@pytest.fixture(scope="module")
def clips(families):
    return [clip for family in families for clip in family.clips]


@pytest.fixture(scope="module")
def single(families):
    """The single pairs (generate_single) of the 40 layouts, in the families' order."""
    env = make_env()
    return [generate_single(family.layout, CFG, env) for family in families]


@pytest.fixture(scope="module")
def pairs(single):
    """(context, 'without' clip, 'with' clip, pair family) of every generated pair."""
    return [(ctx, family.by_variant[ctx.without], family.by_variant[ctx.with_], family) for family in single
            for ctx in PAIR_CONTEXTS if ctx.name not in family.dropped]


def trace(env, clip):
    """Replay `clip` from its layout's double reset: (annotator, rewards, states), states[t] being the agent's x and
    the type of the object in front of it before step t (states[T]: after the last step)."""
    def look(e):
        base = e.unwrapped
        obj = base.grid.get(*base.front_pos)
        states.append((int(base.agent_pos[0]), None if obj is None else obj.type))

    states = []
    reset_layout(env, clip.env_seed)
    look(env)
    ann, _, rewards = replay(env, clip.env_seed, clip.actions, CFG.points, look)
    return ann, rewards, states


@pytest.fixture(scope="module")
def traces(pairs):
    """{(family id, variant): trace} of every pair clip."""
    env = make_env()
    return {(clip.family_id, clip.variant): trace(env, clip) for _, a, w, _ in pairs for clip in (a, w)}


def tree_paths(node, path=""):
    """The branch path of every node under `node`."""
    paths = []
    for child in node.children:
        child_path = f"{path}/{child.name}" if path else child.name
        paths += [child_path] + tree_paths(child, child_path)
    return paths


def into_doorway(agent, leaf=None):
    """From the at-door pose, the door open: one step into the doorway."""
    agent.act("forward", ("entered_doorway",), ("entered_doorway",))


def test_tree_has_the_21_variants():
    assert TREE.leaves() == set(VARIANTS) and len(VARIANTS) == 21 and tuple(INTENDED) == VARIANTS + ("fast",)
    assert "fast" not in TREE.leaves() and INTENDED["fast"] == INTENDED["full"]  # outside the tree, full's events
    assert not set(PAIR_VARIANTS) & set(INTENDED)  # so are the single pairs (generate_single)
    scores = {v: intended_score(v, CFG.points) for v in VARIANTS}
    assert scores == dict(full=6, stop0=0, stop1_ball=1, stop1_key=1, stop2=2, stop3=3, stop4=4, stop5=5, key_first=6,
                          juggle=6, pb_stop=0, pb_resume=5, dk_stop=1, dk_resume=5, dk_control=6, cd_stop=3,
                          cd_resume=5, cd_control=6, b1_stop=4, b1_resume=5, b1_control=6)
    # A success never scores below a failure (label rule 1)
    assert min(s for v, s in scores.items() if INTENDED[v][0]) >= max(s for v, s in scores.items()
                                                                      if not INTENDED[v][0])


def test_pair_contexts_table():
    """The 14 pair designs, in the order of the earlier tree contrasts: types, kinds, events and cut events, winners,
    main-line prefixes, near misses and categories; their clip variants at clip indices 22-49; CONTRASTS derived from
    them; the designed counts make each event pair minimal and each control pair equal."""
    assert tuple(c.name for c in PAIR_CONTEXTS) == PAIR_NAMES and tuple(CONTEXTS) == PAIR_NAMES
    assert tuple(c.type for c in PAIR_CONTEXTS) == PAIR_TYPES and CONTRAST_TYPES == tuple(dict.fromkeys(PAIR_TYPES))
    assert {c.name: (c.event, c.cut_event) for c in PAIR_CONTEXTS} == dict(
        br=("ball_removed",) * 2, kp_root=("key_picked",) * 2, kp=("key_picked",) * 2, ad=("at_door_with_key",) * 2,
        do=("door_opened",) * 2, e2=("entered_room2",) * 2, rg=("reached_goal",) * 2, pb=("ball_put_back",) * 2,
        dk=("dropped_key_locked_unblocked",) * 2, dk_control=("", "key_dropped"),
        cd=("closed_door_in_room1",) * 2, cd_control=("", "door_closed"), b1=("back_to_room1",) * 2,
        b1_control=("", "entered_doorway"))
    assert [len(c.prefix) for c in PAIR_CONTEXTS] == [0, 0, 1, 2, 3, 4, 5, 1, 2, 4, 4, 5, 5, 5]
    for c in PAIR_CONTEXTS:
        control = c.name.endswith("_control")
        assert c.kind == ("control" if control else "event") and CONTEXTS[c.name] is c
        assert (c.without, c.with_) == (f"{c.name}_without", f"{c.name}_with")
        assert c.category == ("SF" if c.name == "rg" else "FF")
        assert c.prefix == (stage_B, stage_K, stage_D, stage_U, stage_R)[:len(c.prefix)]  # main-line stages before
        if control:  # the penalty's physical action where it is not penalised: its cut event is a diagnostic
            assert c.winner is None and c.cut_event not in scored_events(CFG.points)
        else:
            assert c.event in MILESTONES + PENALTIES
            assert c.winner == ("with" if c.event in MILESTONES else "without")
        if c.name != "kp_root":
            assert c.near_miss is NEAR_MISSES[PAIR_NEAR_MISSES[c.name]], c.name
    assert CONTEXTS["kp_root"].near_miss is not NEAR_MISSES["stop0"]  # stop0's faces the ball, kp_root's the key
    # Context i's 'without' and 'with' clips have clip indices 22 + 2i and 22 + 2i + 1, after the fast clip's 21
    assert PAIR_INDEX_BASE == len(ALL_VARIANTS) == 22 and len(PAIR_VARIANTS) == 28
    assert PAIR_VARIANTS == tuple(v for c in PAIR_CONTEXTS for v in (c.without, c.with_))
    assert [pair_clip_index(v) for v in PAIR_VARIANTS] == list(range(22, 50))
    assert all(is_pair_variant(v) for v in PAIR_VARIANTS) and not any(is_pair_variant(v) for v in ALL_VARIANTS)
    # One contrast per design with its fields; single_plus_bfs adds len (full vs fast, tree clips)
    assert CONTRASTS == tuple(Contrast(c.type, c.event, c.without, c.with_, c.category, c.kind) for c in PAIR_CONTEXTS)
    assert LEN_CONTRAST == Contrast("len", "", "full", FAST, "SS", "len")
    assert PLUS_CONTRASTS == CONTRASTS + (LEN_CONTRAST,) and PLUS_CONTRAST_TYPES == CONTRAST_TYPES + ("len",)
    # The designed scored-event counts: the prefix's milestones once each, and the 'with' clip's event once
    for c in PAIR_CONTEXTS:
        without = {e: 1 for e in MAIN_LINE[:len(c.prefix)]}
        with_ = {**without, **({c.event: 1} if c.kind == "event" else {})}
        diff = score_of(with_, CFG.points) - score_of(without, CFG.points)
        if c.kind == "event":
            assert minimal_difference(without, with_, c.event, CFG.points) and diff == (1 if c.winner == "with" else -1)
        else:
            assert equal_scored_counts(without, with_, CFG.points) and diff == 0


def test_acceptance_rule():
    """accepts() on stand-in clips: single's pairs need equal lengths, then kind event the minimal difference and kind
    control equal scored counts with both clips failing; len needs equal scored counts and different lengths."""
    def clip(length, success=False, **counts):
        return types.SimpleNamespace(counts=counts, length=length, success=success)

    contrast, points = dict(zip(CONTEXTS, CONTRASTS)), CFG.points
    kp, control, ball = contrast["kp"], contrast["dk_control"], dict(ball_removed=1)
    assert accepts(kp, clip(20, **ball), clip(20, **ball, key_picked=1), points)
    assert accepts(kp, clip(20, **ball, key_picked=1), clip(20, **ball), points)  # either order
    assert accepts(kp, clip(20, **ball, ball_picked=1), clip(20, **ball, key_picked=1), points)  # a diagnostic differs
    assert not accepts(kp, clip(20, **ball), clip(21, **ball, key_picked=1), points)  # unequal lengths
    assert not accepts(kp, clip(20), clip(20, **ball, key_picked=1), points)  # another scored event differs
    assert not accepts(kp, clip(20, **ball), clip(20, **ball, key_picked=2), points)  # the event twice
    assert not accepts(kp, clip(20, **ball), clip(20, **ball), points)  # no difference
    assert not accepts(kp, clip(20, **ball), clip(20, **ball, key_picked=1), {"ball_removed": 1})  # event unscored
    main4 = {e: 1 for e in MAIN_LINE[:4]}
    assert accepts(control, clip(30, **main4), clip(30, **main4, key_dropped=1), points)
    assert not accepts(control, clip(30, **main4), clip(31, **main4, key_dropped=1), points)  # unequal lengths
    assert not accepts(control, clip(30, **main4), clip(30, **main4, key_dropped=1, dropped_key_locked_unblocked=1),
                       points)  # a scored event differs
    assert not accepts(control, clip(30, **main4), clip(30, True, **main4, key_dropped=1), points)  # a success
    main6 = {e: 1 for e in MAIN_LINE}
    assert accepts(LEN_CONTRAST, clip(44, True, **main6), clip(20, True, **main6), points)
    assert not accepts(LEN_CONTRAST, clip(20, True, **main6), clip(20, True, **main6), points)  # equal lengths
    assert not accepts(LEN_CONTRAST, clip(44, True, **{**main6, "key_picked": 2}), clip(20, True, **main6), points)


def test_every_variant_realises_its_intended_score_and_outcome(pools, families, clips):
    drops = Counter(v for family in families for v in family.dropped)
    replaced = sum(len(pools[split][1]) for split in pools)
    resamples = Counter(path for family in families for path in family.failures)
    print(f"\n{len(families)} families, {len(clips)} clips; drops {dict(drops)}; replaced layouts {replaced}; "
          f"resampled segments {dict(resamples)}")
    assert len(families) == 40 and sum(drops.values()) <= 0.01 * 21 * len(families)
    for clip in clips:
        success, counts = INTENDED[clip.variant]
        assert clip.success == success and clip.score == intended_score(clip.variant, CFG.points)
        assert {e: clip.counts.get(e, 0) for e in MILESTONES + PENALTIES} == \
            {e: counts.get(e, 0) for e in MILESTONES + PENALTIES}, clip.variant
    assert Counter(clip.variant for clip in clips) == {v: len(families) - drops[v] for v in VARIANTS}


def test_every_contrast_is_accepted(families, single):
    """Every pair design is accepted on its realised clips: family_contrasts finds each layout's 14 pairs (none in a
    tree family), their realised scored-event counts are the designed ones, and the realised scores favour the
    design's winner (the labels come from them)."""
    drops = Counter(name for family in single for name in family.dropped)
    resamples = Counter(path for family in single for path in family.failures)
    print(f"\n{len(single)} layouts, {sum(len(f.clips) for f in single)} pair clips; drops {dict(drops)}; "
          f"resampled pairs {dict(resamples)}")
    assert len(single) == 40 and sum(drops.values()) <= 0.01 * 14 * len(single)
    reasons = [r for family in single for rs in family.failures.values() for r in rs]
    assert not [r for r in reasons if "guard" in r], reasons  # no planned action hit the guard
    scored = MILESTONES + PENALTIES
    for family in single:
        kept = [ctx for ctx in PAIR_CONTEXTS if ctx.name not in family.dropped]
        accepted = family_contrasts(family, CFG.points)
        assert [p["contrast"] for p in accepted] == [CONTRASTS[PAIR_CONTEXTS.index(ctx)] for ctx in kept]
        for ctx, pair in zip(kept, accepted):
            c, a, b = pair["contrast"], pair["a"], pair["b"]
            assert (a.variant, b.variant) == (ctx.without, ctx.with_) and a.layout_index == b.layout_index
            assert a.length == b.length and pair["category"] == c.category
            designed = {e: 1 for e in MAIN_LINE[:len(ctx.prefix)]}
            assert {e: a.counts[e] for e in scored if a.counts.get(e)} == designed, ctx.name
            assert {e: b.counts[e] for e in scored if b.counts.get(e)} == \
                {**designed, **({c.event: 1} if c.kind == "event" else {})}, ctx.name
            if ctx.winner is None:  # Equal
                assert a.score == b.score and not a.success and not b.success
            else:
                assert b.score - a.score == (1 if ctx.winner == "with" else -1)
    assert family_contrasts(families[0], CFG.points) == []  # no pair clips in the tree
    a = families[0].by_variant
    assert not minimal_difference(a["stop0"].counts, a["stop2"].counts, "key_picked", CFG.points)
    assert not minimal_difference(a["full"].counts, a["dk_resume"].counts, "dropped_key_locked_unblocked",
                                  CFG.points)  # key_picked 1 vs 2
    assert not minimal_difference(a["stop0"].counts, a["stop1_ball"].counts, "ball_removed", {"key_picked": 1})
    for pair in family_contrasts(single[0], CFG.points):  # the same clips, one a step longer: rejected
        longer = dataclasses.replace(pair["b"], length=pair["b"].length + 1)
        assert not accepts(pair["contrast"], pair["a"], longer, CFG.points)


def test_guard_and_replay(families, clips):
    """No planned action ever hit the guard; noise and idle steps fire no event, near misses only the doorway's;
    a replay from the double reset reproduces every clip's events and rewards."""
    reasons = [r for family in families for rs in family.failures.values() for r in rs]
    assert not [r for r in reasons if "guard" in r], reasons
    env = make_env()
    for clip in clips:
        ann, observations, rewards = replay(env, clip.env_seed, clip.actions, CFG.points)
        assert ann.events == list(clip.events) and rewards == list(clip.rewards)
        assert len(observations) == clip.length + 1
        assert ann.first == clip.first and ann.counts == clip.counts and ann.score == clip.score
        for tag, events in zip(clip.tags, clip.events):
            if tag in ("noise", "filler", "dawdle"):
                assert not events, (clip.variant, tag, events)
            elif tag == "near_miss":
                assert set(events) <= {"entered_doorway"}, (clip.variant, events)
            else:
                assert set(events) <= STAGE_EVENTS


def test_clip_rules(families, clips):
    env = make_env()
    for clip in clips:
        assert clip.length == len(clip.actions) == len(clip.tags) == len(clip.inert) == len(clip.rewards) \
            == len(clip.events) == len(clip.carried) <= 100
        # The carried object before each step follows the pickups and drops
        assert clip.carried[0] is None and set(clip.carried) <= {None, "key", "ball"}
        for t, events in enumerate(clip.events[:-1]):
            if "key_picked" in events or "ball_picked" in events:
                assert clip.carried[t] is None and clip.carried[t + 1] == ("key" if "key_picked" in events else "ball")
            elif "key_dropped" in events or "ball_dropped" in events:
                assert clip.carried[t + 1] is None
            else:
                assert clip.carried[t + 1] == clip.carried[t]
        if clip.success:
            assert clip.rewards[-1] > 0 and not any(clip.rewards[:-1]) and clip.first["reached_goal"] == clip.length - 1
            assert clip.near_miss is None and clip.filler_start is None and "filler" not in clip.tags
            if clip.success_mode == "late":
                assert clip.length == 100 == clip.dawdle_target
            elif clip.success_mode == "dawdle":
                assert clip.length == clip.dawdle_target
            else:
                assert clip.success_mode == "natural" and clip.dawdle_target is None and "dawdle" not in clip.tags
            assert clip.carried[-1] == "key"  # every success carries the key onto the goal
            replay(env, clip.env_seed, clip.actions)
            goal = next(f for f in families if f.layout.index == clip.layout_index
                        and f.layout.split == clip.split).layout.scene.goal_pos
            assert tuple(int(v) for v in env.unwrapped.agent_pos) == goal
        else:
            assert clip.length == 100 and not any(clip.rewards) and clip.success_mode is None
            assert clip.filler_start is not None and set(clip.tags[clip.filler_start:]) <= {"filler"}
            # A near miss can need no step (stop2 already on the blocking cell facing up or down)
            assert clip.near_miss or "near_miss" not in clip.tags
    modes = Counter(c.success_mode for c in clips if c.success)
    near = Counter(c.near_miss for c in clips if not c.success)
    print(f"\nsuccess modes {dict(modes)}; near misses {dict(near)}")
    assert modes["late"] and modes["dawdle"] and modes["natural"] and near[True] and near[False]


def test_branches_share_their_prefixes(families):
    for family in families:
        by_path = {}
        for clip in family.clips:
            segments = clip.segments
            assert segments[0].start == 0 and segments[-1].end == clip.length
            assert all(s.start == p.end for p, s in zip(segments, segments[1:]))
            assert clip.branch_path == segments[-1].path and clip.branch_step == segments[-1].start
            assert clip.parent == (segments[-2].node if len(segments) > 1 else "root")
            assert clip.entropy == segments[-1].entropy and clip.attempts == segments[-1].attempt + 1
            for s in segments:
                prefix = (clip.actions[:s.end], clip.tags[:s.end], clip.events[:s.end], s.entropy)
                assert by_path.setdefault(s.path, prefix) == prefix, (clip.variant, s.path)
        assert family.by_variant["full"].branch_path == "B/K/D/U/R/full"


def test_generation_is_deterministic(families):
    env = make_env()
    for family in (families[0], families[-1]):
        again = generate_family(family.layout, CFG, env)
        assert [c.to_dict() for c in again.clips] == [c.to_dict() for c in family.clips]
        subset = generate_family(family.layout, dataclasses.replace(CFG, variants=("stop0", "b1_resume", "juggle")),
                                 env)
        assert [c.variant for c in subset.clips] == ["stop0", "juggle", "b1_resume"]
        assert all(c.to_dict() == family.by_variant[c.variant].to_dict() for c in subset.clips)


def test_rng_derivation():
    path = "B/K/D/U/R/full"
    assert segment_entropy(0, "train", 7, path, 2) == (0, 0, 7, zlib.crc32(path.encode()), 2)
    assert family_entropy(3, "test", 5) == (3, 1, 5, zlib.crc32(b"family"))
    assert pairing_entropy(0, "test", "single") == (0, 1, zlib.crc32(b"single"))
    assert SPLIT_IDS == {"train": 0, "test": 1, "calib": 2}
    a = rng_from(segment_entropy(0, "train", 7, path, 2)).random(3)
    b = np.random.default_rng(np.random.SeedSequence([0, 0, 7, zlib.crc32(path.encode()), 2])).random(3)
    assert np.array_equal(a, b)
    eps, p, plans = family_plan(CFG, "train", 3)
    assert 0.1 <= eps <= 0.4 and 0 <= p <= 0.5 and set(plans) == set(VARIANTS)
    assert family_plan(dataclasses.replace(CFG, variants=("full",)), "train", 3) == (eps, p, plans)
    assert family_plan(dataclasses.replace(CFG, dataset_seed=1), "train", 3)[0] != eps
    # The single pairs: a generator per part, "single/<context>/<part>", and the layout's pair draws; no tree node
    # path starts with "single" (nor is the fast clip's), so no other segment shares their generators
    assert single_entropy(3, "test", 5) == (3, 1, 5, zlib.crc32(b"single_pairs"))
    assert pair_path("kp_root", "prefix") == "single/kp_root/prefix"
    assert "B/K/D/U/R/full" in tree_paths(TREE) and not [p for p in tree_paths(TREE)
                                                         if p.startswith("single") or p == FAST]
    rng = np.random.default_rng(np.random.SeedSequence([0, 0, 3, zlib.crc32(b"single_pairs")]))
    draws = [rng.random(2) for _ in PAIR_CONTEXTS]  # (u, coin) per context, in PAIR_CONTEXTS order
    pairs = single_plan(CFG, "train", 3)
    assert tuple(pairs) == PAIR_NAMES
    assert [(q.u, q.near_miss) for q in pairs.values()] == [(float(u), bool(c < CFG.near_miss_p)) for u, c in draws]
    assert single_plan(dataclasses.replace(CFG, single_branch="event", variants=("full",)), "train", 3) == pairs
    always, never = (single_plan(dataclasses.replace(CFG, near_miss_p=q), "train", 3) for q in (1.0, 0.0))
    assert [q.u for q in always.values()] == [q.u for q in never.values()] == [q.u for q in pairs.values()]
    assert all(q.near_miss for q in always.values()) and not any(q.near_miss for q in never.values())


def test_failing_leaf_is_resampled_then_dropped(families, monkeypatch):
    family = families[1]
    calls = Counter()

    def flaky(agent):  # stop0's near miss fails twice, then works
        calls["stop0"] += 1
        if calls["stop0"] <= 2:
            raise SegmentFailed("test failure")
        return True

    cfg = dataclasses.replace(CFG, near_miss_p=1.0)
    reference = generate_family(family.layout, cfg, make_env())
    monkeypatch.setitem(behaviours.NEAR_MISSES, "stop0", flaky)
    retried = generate_family(family.layout, cfg, make_env())
    stop0 = retried.by_variant["stop0"]
    assert retried.attempts["stop0"] == 3 == stop0.attempts and stop0.entropy[-1] == 2
    assert len(retried.failures["stop0"]) == 2 and not retried.dropped
    assert [c.to_dict() for c in retried.clips if c.variant != "stop0"] == \
        [c.to_dict() for c in reference.clips if c.variant != "stop0"]

    def broken(agent):
        raise SegmentFailed("test failure")

    monkeypatch.setitem(behaviours.NEAR_MISSES, "dk_stop", broken)  # under a branch node
    dropped = generate_family(family.layout, cfg, make_env())
    assert dropped.ok and set(dropped.dropped) == {"dk_stop"} and dropped.attempts["B/K/DK/dk_stop"] == 5
    assert len(dropped.clips) == 20 and "dk_resume" in dropped.by_variant


def test_main_line_failure_replaces_the_layout(families, monkeypatch):
    short = dataclasses.replace(CFG, clip_len=12)  # the main line can't reach the goal
    failed = generate_family(families[0].layout, short, make_env())
    assert not failed.ok and "failed 5 tries" in failed.reason

    original = behaviours.generate_family
    first = families[0].layout.seed

    def fail_first(layout, cfg, env=None):
        family = original(layout, cfg, env)
        if layout.seed == first:
            family.ok, family.reason = False, "test"
        return family

    monkeypatch.setattr(behaviours, "generate_family", fail_first)
    kept, replaced = generate_split(dataclasses.replace(CFG, train_layouts_per_seed=1), "train", LayoutSelector())
    assert [f.layout.seed for f in replaced] == [first]
    assert kept[0].layout.index == 0 and kept[0].layout.seed == families[1].layout.seed
    assert [f.layout.index for f in kept] == list(range(10))


def test_timing(families, single):
    for what, group, limit in (("family", families, 5), ("layout's single pairs", single, 2)):
        seconds = np.array([family.seconds for family in group])
        print(f"\nseconds per {what}: mean {seconds.mean():.2f}, median {np.median(seconds):.2f}, "
              f"max {seconds.max():.2f}")
        assert seconds.mean() < limit


def test_clip_names(clips, single):
    clip = next(c for c in clips if c.split == "test" and c.variant == "b1_control")
    assert clip.stem == f"traj{20 + clip.memory_seed:02d}_{clip.seed_index:02d}_20" and clip.clip_index == 20
    assert isinstance(clip, Clip) and clip.family_id == f"test_{clip.layout_index:03d}"
    assert sum(clip.tag_counts().values()) == clip.length
    # The single pair clips have TT 22-49, after the fast clip's 21
    pair_clips = [c for family in single for c in family.clips]
    first = next(c for c in pair_clips if c.split == "train" and c.variant == "br_without")
    last = next(c for c in pair_clips if c.split == "test" and c.variant == "b1_control_with")
    assert first.stem == f"traj{10 + first.memory_seed:02d}_{first.seed_index:02d}_22" and first.clip_index == 22
    assert last.stem == f"traj{20 + last.memory_seed:02d}_{last.seed_index:02d}_49" and last.clip_index == 49
    assert last.family_id == f"test_{last.layout_index:03d}" and sum(last.tag_counts().values()) == last.length


def test_single_pairs_share_their_steps_before_b(pairs):
    """A pair's two clips have the same length T and the same steps before the branch step b, s <= b <= e = T - 1.
    Their segments: the prefix (0..s) and the shared steps (s..b), then each clip's own (b..T), from the try's own
    generators; clip indices, names, eps and p (the family draws') follow."""
    index = {c.name: i for i, c in enumerate(PAIR_CONTEXTS)}
    for ctx, a, w, family in pairs:
        layout, T, b, s = family.layout, w.length, w.branch_step, w.segments[0].end
        assert a.length == T == len(a.actions) == len(w.actions) <= CFG.clip_len and a.branch_step == b
        assert s <= b <= T - 1, (ctx.name, s, b, T)
        for name in ("actions", "tags", "inert", "carried", "rewards", "events"):
            assert getattr(a, name)[:b] == getattr(w, name)[:b], (ctx.name, name)
        assert a.attempts == w.attempts
        attempt = w.attempts - 1
        entropy = {part: segment_entropy(CFG.dataset_seed, layout.split, layout.index, pair_path(ctx.name, part),
                                         attempt) for part in ("prefix", "with", "without")}
        for clip, role in ((a, "without"), (w, "with")):
            assert [dataclasses.astuple(seg) for seg in clip.segments] == [
                (f"{ctx.name}/prefix", pair_path(ctx.name, "prefix"), 0, s, attempt, entropy["prefix"]),
                (f"{ctx.name}/shared", pair_path(ctx.name, "with"), s, b, attempt, entropy["with"]),
                (f"{ctx.name}/{role}", pair_path(ctx.name, role), b, T, attempt, entropy[role])]
            assert (clip.branch_path, clip.parent, clip.entropy) == (pair_path(ctx.name, role), f"{ctx.name}/shared",
                                                                     entropy[role])
            assert clip.clip_index == PAIR_INDEX_BASE + 2 * index[ctx.name] + (role == "with")
            assert clip.stem == f"traj{clip.run_id:02d}_{layout.seed_index:02d}_{clip.clip_index:02d}"
            assert (clip.split, clip.layout_index, clip.env_seed, clip.memory_seed) == \
                (layout.split, layout.index, layout.seed, layout.memory_seed)
            assert (clip.eps, clip.waypoint_p) == (family.eps, family.waypoint_p)
        assert (family.eps, family.waypoint_p) == family_plan(CFG, layout.split, layout.index)[:2]
        assert family.entropy == single_entropy(CFG.dataset_seed, layout.split, layout.index)


def test_single_pairs_end_on_the_event(single, pairs, traces):
    """Replayed from the double reset, every pair clip reproduces its events and rewards. b is never taken in the
    doorway. The 'with' clip's last step fires its cut event, the first from s, and only rg's is a (natural) success.
    From b the 'without' clip runs its near miss (when drawn) and then idle steps, firing no scored event nor the cut
    event; a face-then-done near miss ends facing its object."""
    scored, done = set(scored_events(CFG.points)), ACTIONS["done"]
    plans = {family.layout.seed: single_plan(CFG, family.layout.split, family.layout.index) for family in single}
    near, faced = Counter(), Counter()
    for ctx, a, w, family in pairs:
        T, b, s = w.length, w.branch_step, w.segments[0].end
        for clip in (a, w):
            ann, rewards, _ = traces[clip.family_id, clip.variant]
            assert ann.events == list(clip.events) and rewards == list(clip.rewards)
            assert (ann.first, ann.counts, ann.score, ann.success) == \
                (clip.first, clip.counts, clip.score, clip.success)
        states = traces[w.family_id, w.variant][2]
        assert region_of(states[b][0], family.layout.scene.door_pos[0]) != "doorway", (ctx.name, b)
        # The 'with' clip: the stage's steps up to its cut event, which ends the clip
        assert ctx.cut_event in w.events[-1] and not any(ctx.cut_event in events for events in w.events[s:-1])
        assert set(w.tags) <= {"planned", "noise"} and w.filler_start is None and w.dawdle_target is None
        if ctx.name == "rg":
            assert w.success and w.success_mode == "natural" and w.near_miss is None
            assert w.rewards[-1] == pytest.approx(1 - 0.9 * T / 576) and not any(w.rewards[:-1])
        else:
            assert not w.success and w.success_mode is None and w.near_miss is False and not any(w.rewards)
        # The 'without' clip from b: the near miss (b..f), then filler (f..T)
        f = a.filler_start
        assert not a.success and a.success_mode is None and a.dawdle_target is None and not any(a.rewards)
        assert b <= f <= T and set(a.tags[b:f]) <= {"near_miss"} and set(a.tags[f:]) <= {"filler"}
        assert (a.near_miss or f == b) and (not a.near_miss or plans[family.layout.seed][ctx.name].near_miss)
        assert not [e for events in a.events[b:] for e in events if e in scored or e == ctx.cut_event], ctx.name
        assert not any(a.events[f:]) and {e for events in a.events[b:f] for e in events} <= {"entered_doorway"}
        near[ctx.name, bool(a.near_miss)] += 1
        if ctx.name in FACED and f > b and a.actions[f - 1] == done:  # a completed face-then-done near miss
            assert traces[a.family_id, a.variant][2][f][1] == FACED[ctx.name], (ctx.name, a.stem)
            faced[ctx.name] += 1
    print(f"\nnear misses run {sum(n for (_, ran), n in near.items() if ran)} of {len(pairs)}; faced {dict(faced)}")
    assert set(faced) == set(FACED)  # each face-then-done near miss was seen, kp_root's facing the key


def test_single_generation_is_deterministic(single):
    """generate_single gives the same pairs again on a fresh env, whatever the tree's variants and the fast flag."""
    for family in (single[0], single[-1]):
        for cfg in (CFG, dataclasses.replace(CFG, variants=("stop0", "full"), include_fast=True)):
            again = generate_single(family.layout, cfg, make_env())
            assert [c.to_dict() for c in again.clips] == [c.to_dict() for c in family.clips]
            assert (again.dropped, again.attempts, again.failures) == (family.dropped, family.attempts,
                                                                       family.failures)


def test_single_branch_policies(single, traces):
    """b is drawn among the steps of [s, e] whose pre-step region is not the doorway: uniform by the pair's draw u
    (the default), at s (start) or at the last such step (event). The 'with' clip does not depend on b."""
    assert branch_step("start", [3, 5, 8], 0.9) == 3 and branch_step("event", [3, 5, 8], 0.1) == 8
    assert [branch_step("uniform", [3, 5, 8], u) for u in (0.0, 0.33, 0.34, 0.67, 1 - 1e-12)] == [3, 3, 5, 8, 8]
    env, checked, later = make_env(), Counter(), 0
    for family in single[:6]:
        layout = family.layout
        plans = single_plan(CFG, layout.split, layout.index)
        policies = {policy: generate_single(layout, dataclasses.replace(CFG, single_branch=policy), env)
                    for policy in ("start", "event")}
        for ctx in PAIR_CONTEXTS:
            w = family.by_variant[ctx.with_]
            T, s, states = w.length, w.segments[0].end, traces[w.family_id, w.variant][2]
            eligible = [t for t in range(s, T) if region_of(states[t][0], layout.scene.door_pos[0]) != "doorway"]
            n = len(eligible)
            assert eligible[0] == s and w.branch_step == eligible[min(int(plans[ctx.name].u * n), n - 1)]
            for policy, other in policies.items():
                ow, oa = other.by_variant[ctx.with_], other.by_variant[ctx.without]
                checked[ow.attempts == w.attempts] += 1
                if ow.attempts == w.attempts:  # the same try: the same 'with' clip, b by the policy
                    assert (ow.actions, ow.events) == (w.actions, w.events)
                    b = ow.branch_step
                    assert b == oa.branch_step == (s if policy == "start" else eligible[-1]), (ctx.name, policy)
                    assert oa.actions[:b] == ow.actions[:b] and oa.length == T
            later += policies["event"].by_variant[ctx.with_].branch_step > s
    print(f"\npairs on the same try {checked[True]} of {sum(checked.values())}; event's b after s in {later}")
    assert checked[True] >= 0.9 * sum(checked.values()) and later > 0


def test_single_pairs_leave_the_family_and_fast_clips_unchanged(families, single):
    """generate_single makes no family draw and uses only its own generators: on an env that ran it first, a layout's
    family and fast clip are the same as without it, and its pairs the same again after them."""
    for family, pairs_family in ((families[0], single[0]), (families[-1], single[-1])):
        env = make_env()
        first = generate_single(family.layout, CFG, env)
        tree = generate_family(family.layout, CFG, env)
        fast = generate_fast(family.layout, CFG, env)
        after = generate_single(family.layout, CFG, env)
        assert [c.to_dict() for c in tree.clips] == [c.to_dict() for c in family.clips]  # generated without pairs
        assert [c.to_dict() for c in fast.clips] == \
            [c.to_dict() for c in generate_fast(family.layout, CFG, make_env()).clips]
        assert [c.to_dict() for c in first.clips] == [c.to_dict() for c in after.clips] == \
            [c.to_dict() for c in pairs_family.clips]
        assert (first.eps, first.waypoint_p) == (family.eps, family.waypoint_p)


def test_failing_pair_is_resampled_then_dropped(single, monkeypatch):
    """A pair whose try fails (SegmentFailed) is resampled with the next try's generators, and dropped for the layout
    after max_attempts tries, recorded under its context; the other pairs are unchanged. A stage that misses its cut
    event, or leaves no branch step outside the doorway, fails every try."""
    reference = single[1]
    layout = reference.layout

    def patch(name, **changes):  # generate_single reads PAIR_CONTEXTS when called
        monkeypatch.setattr(behaviours, "PAIR_CONTEXTS", tuple(dataclasses.replace(c, **changes) if c.name == name
                                                               else c for c in PAIR_CONTEXTS))

    def others(family, name):
        return [c.to_dict() for c in family.clips if c.variant not in (CONTEXTS[name].without, CONTEXTS[name].with_)]

    calls, unlock = Counter(), CONTEXTS["do"].stage

    def flaky(agent, leaf=None):  # do's stage fails twice, then works
        calls["do"] += 1
        if calls["do"] <= 2:
            raise SegmentFailed("test failure")
        unlock(agent, leaf)

    patch("do", stage=flaky)
    retried = generate_single(layout, CFG, make_env())
    assert retried.attempts["single/do"] == 3 and len(retried.failures["single/do"]) == 2 and not retried.dropped
    for clip in (retried.by_variant["do_without"], retried.by_variant["do_with"]):
        assert clip.attempts == 3 and clip.entropy[-1] == 2 and {s.attempt for s in clip.segments} == {2}
    assert others(retried, "do") == others(reference, "do")

    def broken(agent, leaf=None):
        raise SegmentFailed("test failure")

    for name, changes, reason in (
            ("do", dict(stage=broken), "test failure"),
            ("do", dict(stage=lambda agent, leaf=None: agent.act("done")), "the stage did not fire door_opened"),
            # into the doorway in the prefix: the step into the second room, and any noise before it, starts there
            ("e2", dict(prefix=(stage_B, stage_K, stage_D, stage_U, into_doorway)),
             "no branch step outside the doorway")):
        patch(name, **changes)
        dropped = generate_single(layout, CFG, make_env())
        assert list(dropped.dropped) == [name] and dropped.dropped[name].startswith(f"single/{name}: SegmentFailed: ")
        assert reason in dropped.dropped[name] and dropped.attempts[f"single/{name}"] == CFG.max_attempts
        assert len(dropped.failures[f"single/{name}"]) == CFG.max_attempts and len(dropped.clips) == 26
        assert others(dropped, name) == others(reference, name)
