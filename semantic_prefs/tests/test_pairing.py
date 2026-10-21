"""Pairing: the label rules in the spec's order, the pair columns, the clip kinds, the acceptance rule and candidates,
the sampling of each rule (quotas, layouts, categories, A/B order, determinism), the pools the rules pair (single the
pair clips, the others the tree clips), the label CSV, the Bradley-Terry baseline, the shortcut scores and the report.
Pools: 4 train and 2 test families generated in memory with the single pairs of their layouts (generate_single, 14
pairs each), their clips CSV round-tripped through a file."""
import dataclasses
import itertools
import json
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from semantic_prefs.annotator import EVENTS, score_of
from semantic_prefs.behaviours import (CONTEXTS, CONTRAST_TYPES, CONTRASTS, PAIR_CONTEXTS, PAIR_VARIANTS,
                                      generate_pools, generate_single_split, pairing_entropy, rng_from)
from semantic_prefs.calibration import ACTION_LIST, action_mix
from semantic_prefs.config import ALL_VARIANTS, FAST, PAIR_INDEX_BASE, RULES, VARIANTS, Config
from semantic_prefs.env import make_env
from semantic_prefs.make_pairs import expected_label, expected_reason
from semantic_prefs.pairing import (CATEGORIES, CONTROL_PAIRS, LABELS, PAIR_COLUMNS, ClipInfo, QuotaError,
                                    accepted_contrasts, baseline_report, build_rules, by_layout, candidate_counts,
                                    candidates, candidates_line, category, clip_infos, clip_kind, control_pair,
                                    fit_bradley_terry, label, make_pair, orient, pair_report, pair_row, predict_fewer,
                                    predict_more_forwards, predict_shorter, predict_success_then_shorter, quotas,
                                    read_labels,
                                    sample_arbitrary, sample_matched, sample_single, score_predictions, shared_prefix,
                                    single_pool_report, success_below_failure, summary, table_mix, write_labels)
from semantic_prefs.planner import IDLE_TAGS
from semantic_prefs.writer import clip_row, read_clips_csv, write_clips_csv

CFG = Config(memory_seeds=(0, 1), train_layouts_per_seed=2, test_layouts_per_seed=1, train_pairs_per_rule=10)


@pytest.fixture(scope="module")
def pools(tmp_path_factory):
    """{split: (clips CSV, families)}: 4 train and 2 test families with all 21 variants, then the single pair families
    of their layouts (all 14 pairs each), whose rows follow the family rows as generate_clips writes them."""
    root, out, env = tmp_path_factory.mktemp("clips"), {}, make_env()
    for split, (families, _) in generate_pools(CFG, env=env).items():
        families = list(families) + generate_single_split(CFG, [f.layout for f in families], env)
        rows = [clip_row(c, f.layout, "checkpoint.zip", "0" * 32, CFG.points) for f in families for c in f.clips]
        write_clips_csv(root / f"{split}.csv", rows)
        out[split] = read_clips_csv(root / f"{split}.csv"), families
    return out


@pytest.fixture(scope="module")
def clips(pools):
    return {split: clip_infos(df, CFG.points) for split, (df, _) in pools.items()}


@pytest.fixture(scope="module")
def rules(clips):
    return {split: build_rules(clips[split], CFG, split) for split in clips}


def of_kind(clips, kind):
    """The clips of one kind (clip_kind: tree, fast or pair), in their order."""
    return [c for c in clips if clip_kind(c) == kind]


def branch_steps(df):
    """{file: branch step} from a clips CSV (a pair clip's: the step b its pair branches at)."""
    return dict(zip(df.file, df.branch_step))


def info(success=False, score=0, length=100, layout=0, clip_index=0, variant="v", scored=(), counts=None, idle=0,
         near_miss=False, actions=(0,) * 7, inert=(0,) * 7, nodes=()):
    """A hand-made clip."""
    counts = {e: int(e in scored) for e in EVENTS} if counts is None else {e: counts.get(e, 0) for e in EVENTS}
    return ClipInfo(file=f"traj10_{layout:02d}_{clip_index:02d}", split="train", layout=layout,
                    family=f"train_{layout:03d}", clip_index=clip_index, variant=variant, score=score, success=success,
                    length=length, counts=counts, scored=frozenset(e for e in scored), idle=idle, near_miss=near_miss,
                    actions=np.array(actions), inert=np.array(inert), nodes=tuple(nodes))


def test_label_rules_in_order():
    s6, s6_long, s5 = info(True, 6, 40), info(True, 6, 70), info(True, 5, 30)
    f5, f3, f3b = info(False, 5), info(False, 3), info(False, 3)
    assert label(s5, f5) == ("Left", "goal") and label(f5, s5) == ("Right", "goal")    # 1: success beats failure
    assert label(s6, f5) == ("Left", "score")
    s4 = info(True, 4, 50)  # never designed: rule 1 still prefers the success, and it is counted
    assert label(f5, s4) == ("Right", "goal") and success_below_failure(f5, s4) and success_below_failure(s4, f5)
    assert not success_below_failure(s5, f5) and not success_below_failure(f5, s5) and not success_below_failure(s6, s5)
    assert label(f3, f5) == ("Right", "score")                                          # 2: higher score
    assert label(s6_long, s5) == ("Left", "score")                                      # even when longer
    assert label(f3, f3b) == ("Equal", "equal")                                         # 3: both fail
    assert label(s6, s6_long) == ("Left", "length") and label(s6_long, s6) == ("Right", "length")  # 4: shorter
    assert label(s6, info(True, 6, 40)) == ("Equal", "equal")
    # The independent formulation of make_pairs' check agrees everywhere, and A/B swaps mirror the label
    grid = [info(s, score, length) for s in (False, True) for score in (0, 4, 5, 6) for length in (30, 100)]
    for a, b in itertools.product(grid, repeat=2):
        lab, reason = label(a, b)
        assert (lab, reason) == (expected_label(a, b), expected_reason(lab, a, b))
        assert label(b, a) == ({"Left": "Right", "Right": "Left", "Equal": "Equal"}[lab], reason)
    assert category(s6, f5) == category(f5, s6) == "SF" and category(s6, s5) == "SS" and category(f3, f5) == "FF"


def test_clip_infos_match_the_generated_clips(pools, clips):
    for split, (df, families) in pools.items():
        generated = [c for f in families for c in f.clips]
        assert len(clips[split]) == len(df) == len(generated)
        for c, g in zip(clips[split], generated):
            assert (c.file, c.variant, c.layout, c.score, c.success, c.length) == \
                (g.stem, g.variant, g.layout_index, g.score, g.success, g.length)
            assert c.counts == {e: g.counts.get(e, 0) for e in EVENTS}
            assert c.idle == sum(tag in IDLE_TAGS for tag in g.tags) and c.near_miss == bool(g.near_miss)
            assert c.actions.tolist() == [g.actions.count(i) for i in range(len(ACTION_LIST))]
            assert c.inert.tolist() == [sum(n for a, n in zip(g.actions, g.inert) if a == i)
                                        for i in range(len(ACTION_LIST))]
            assert c.nodes == tuple((s.node, s.start, s.end) for s in g.segments)
        assert table_mix(df) == action_mix(generated)  # the CSV's per-tag action columns give the clips' mix


def test_clip_kind(clips):
    """tree: the 21 family variants (clip indices 0-20, VARIANTS order); fast: 21; pair: the single pair clips (22-49,
    each design's 'without' then 'with' clip, in PAIR_CONTEXTS order)."""
    assert (PAIR_INDEX_BASE, ALL_VARIANTS.index(FAST), len(PAIR_VARIANTS)) == (22, 21, 28)
    assert PAIR_VARIANTS == tuple(v for ctx in PAIR_CONTEXTS for v in (f"{ctx.name}_without", f"{ctx.name}_with"))
    for split, pool in clips.items():
        for c in pool:
            kind = clip_kind(c)
            assert kind == ("tree" if c.clip_index < 21 else "pair") and c.file.endswith(f"_{c.clip_index:02d}")
            assert c.variant == (VARIANTS[c.clip_index] if kind == "tree" else PAIR_VARIANTS[c.clip_index - 22])
        n = len(by_layout(pool))
        assert Counter(map(clip_kind, pool)) == dict(tree=21 * n, pair=28 * n)  # no pair dropped here
    hand = [info(clip_index=i, variant=v) for i, v in ((0, "full"), (20, "b1_control"), (21, FAST), (22, "br_without"),
                                                       (49, "b1_control_with"))]
    assert [clip_kind(c) for c in hand] == ["tree", "tree", "fast", "pair", "pair"]


def test_pair_columns(pools, clips):
    v = {c.variant: c for c in clips["train"] if c.layout == 0}
    row = pair_row("all", make_pair(v["full"], v["stop5"]))
    r_end = dict((n, e) for n, _, e in v["full"].nodes)["R"]
    assert row["filename"] == f"{v['full'].file}__{v['stop5'].file}.mp4" and row["label"] == "Left"
    assert (row["category"], row["reason"], row["diff_events"], row["n_diff_events"]) == ("SF", "score",
                                                                                          "reached_goal", 1)
    assert row["shared_prefix"] == r_end and row["count_diff_events"] == "" and row["type"] == ""
    assert row["idle_diff"] == v["full"].idle - v["stop5"].idle
    assert row["action_l1"] == int(np.abs(v["full"].actions - v["stop5"].actions).sum())
    assert (row["iteration"], row["round"], row["family"]) == (0, 0, "train_000")
    row = pair_row("all", make_pair(v["key_first"], v["full"]))  # same scored set, key picked twice
    assert (row["n_diff_events"], row["count_diff_events"], row["shared_prefix"]) == (0, "key_picked", 0)
    # A single pair: equal lengths, steps shared up to its branch step b (the clips CSV's), one differing event
    b = branch_steps(pools["train"][0])
    pair = make_pair(v["br_with"], v["br_without"], "br")
    row = pair_row("single", pair)
    assert (row["label"], row["reason"], row["diff_events"], row["type"]) == ("Left", "score", "ball_removed", "br")
    assert row["shared_prefix"] == b[v["br_with"].file] == b[v["br_without"].file]
    assert row["length_tied"] and row["near_miss_loser"] == v["br_without"].near_miss and not row["control_pair"]
    row = pair_row("single", make_pair(v["dk_without"], v["dk_with"], "dk"))  # a penalty: the 'with' clip loses
    assert (row["label"], row["diff_events"], row["control_pair"]) == ("Left", "dropped_key_locked_unblocked", False)
    assert not row["near_miss_loser"]  # the 'with' clip never runs a near miss
    # The control designs (no scored event differs, Equal) and the tree's count-matched controls: the flag marks
    # them, in any rule, and nothing else (so the files of the other rules keep their earlier flags)
    assert CONTROL_PAIRS == {frozenset((f"{c}_without", f"{c}_with")) for c in ("dk_control", "cd_control",
                                                                                 "b1_control")} | {
        frozenset((f"{t}_control", f"{t}_resume")) for t in ("dk", "cd", "b1")}
    row = pair_row("single", make_pair(v["dk_control_with"], v["dk_control_without"], "dk"))
    assert row["control_pair"] and (row["label"], row["reason"], row["type"]) == ("Equal", "equal", "dk")
    assert (row["n_diff_events"], row["diff_events"], row["count_diff_events"]) == (0, "", "")
    assert row["length_tied"] and row["shared_prefix"] == b[v["dk_control_with"].file] and not row["near_miss_loser"]
    assert pair_row("all", make_pair(v["cd_control_without"], v["cd_control_with"]))["control_pair"]
    assert pair_row("all", make_pair(v["dk_control"], v["dk_resume"]))["control_pair"]  # the tree's matched control
    assert not pair_row("all", make_pair(v["cd_control"], v["dk_resume"]))["control_pair"]
    assert not control_pair(v["dk_control_with"], v["cd_control_without"])  # two designs' clips
    assert pair_row("all", make_pair(v["stop0"], v["pb_stop"]))["near_miss_loser"] is False  # Equal: no loser
    assert list(row) == list(PAIR_COLUMNS)


def test_acceptance_and_candidates(clips):
    pairs = by_layout(of_kind(clips["train"], "pair"))
    accepted = accepted_contrasts(pairs, CFG.points)
    assert all(set(accepted[i]) == set(pairs) for i in range(len(CONTRASTS)))  # generation keeps accepted pairs only
    for i, c in enumerate(CONTRASTS):
        a, b = accepted[i][0]
        assert (a.variant, b.variant) == (c.without, c.with_) and a.length == b.length
        assert not a.success and b.success == (c.type == "rg")
    # The tree clips hold no pair design (the old single's contrasts, e.g. stop0/stop1_ball, are no candidates)
    tree = by_layout(of_kind(clips["train"], "tree"))
    assert not any(accepted_contrasts(tree, CFG.points).values())
    # A missing clip, a realised count that breaks minimality, unequal lengths, or a control that differs in a scored
    # event or succeeds rejects the pair; equal lengths of another value don't
    broken = {layout: [c for c in cs if not (layout == 0 and c.variant == "ad_with")] for layout, cs in pairs.items()}
    one = {c.variant: c for c in broken[1]}

    def counted(clip, **counts):
        return dataclasses.replace(clip, counts={**clip.counts, **counts}, scored=clip.scored | {
            e for e, n in counts.items() if n})
    swap = {"kp_with": counted(one["kp_with"], key_picked=2),  # the key picked up twice
            "e2_without": counted(one["e2_without"], entered_room2=1),  # the event in both clips
            "do_without": dataclasses.replace(one["do_without"], length=one["do_without"].length + 1),
            "dk_control_with": counted(one["dk_control_with"], dropped_key_locked_unblocked=1),  # a penalised drop
            "cd_control_without": dataclasses.replace(one["cd_control_without"], success=True),
            **{v: dataclasses.replace(one[v], length=one[v].length + 3) for v in ("b1_control_without",
                                                                                  "b1_control_with")}}
    broken[1] = [swap.get(c.variant, c) for c in broken[1]]
    left = accepted_contrasts(broken, CFG.points)
    index = {c.with_: i for i, c in enumerate(CONTRASTS)}
    assert set(left[index["ad_with"]]) == set(pairs) - {0}
    for v in ("kp_with", "e2_with", "do_with", "dk_control_with", "cd_control_with"):
        assert set(left[index[v]]) == set(pairs) - {1}, v
    assert all(set(left[index[v]]) == set(pairs) for v in ("b1_control_with", "kp_root_with", "br_with"))
    arbitrary, matched, every = candidates(tree)
    counts = candidate_counts(broken, left, arbitrary, matched, every)  # a pair missing a clip is not generated
    assert counts["single"]["kp"] == dict(accepted=7, designed=8, layouts=4, contrasts={
        "kp_root_without/kp_root_with": 4, "kp_without/kp_with": 3})
    assert (counts["single"]["ad"]["designed"], counts["single"]["ad"]["accepted"]) == (3, 3)
    assert "(5 generated pairs rejected)" in candidates_line("train", counts)  # kp, e2, do, dk and cd on layout 1
    for layout, cs in tree.items():
        assert len(every[layout]) == 210 and every[layout] == list(itertools.combinations(cs, 2))
        assert set(arbitrary[layout]) == {(a, b) for a, b in every[layout] if a.scored != b.scored}
        assert sum(len(matched[cat][layout]) for cat in CATEGORIES) == sum(a.score != b.score
                                                                           for a, b in every[layout])


def test_single_sampling(clips):
    accepted = accepted_contrasts(by_layout(of_kind(clips["train"], "pair")), CFG.points)
    rng = rng_from((0, 0, 1))
    for n in (10, 25, 40):
        picked = sample_single(accepted, n, rng)
        per_type = Counter(t for t, _, _ in picked)
        assert len(picked) == n and sorted(per_type.values()) == sorted(quotas(n, CONTRAST_TYPES, rng_from((1,)))
                                                                        .values())
        for t in CONTRAST_TYPES:
            typed = [(a, b) for tt, a, b in picked if tt == t]
            assert len({a.layout for a, _ in typed}) == len(typed)  # layouts without replacement within a type
            contrasts = [c for c in CONTRASTS if c.type == t]
            used = Counter(next(c for c in contrasts if (a.variant, b.variant) == (c.without, c.with_))
                           for a, b in typed)
            assert [used[c] for c in contrasts] == [len(typed) // len(contrasts) + (i < len(typed) % len(contrasts))
                                                    for i in range(len(contrasts))]  # alternating over its designs
    every = sample_single(accepted, None, rng)  # every accepted pair, by type, then layout, then design
    keys = [(CONTRAST_TYPES.index(t), a.layout, PAIR_VARIANTS.index(a.variant)) for t, a, _ in every]
    assert len(every) == 14 * 4 and keys == sorted(set(keys))
    with pytest.raises(QuotaError, match="type br needs 5 pairs"):
        sample_single(accepted, 50, rng)  # 5 per type from 4 layouts


def test_arbitrary_and_matched_sampling(clips):
    layouts = by_layout(of_kind(clips["train"], "tree"))
    arbitrary, matched, _ = candidates(layouts)
    rng = rng_from((0, 0, 2))
    picked = sample_arbitrary(arbitrary, 10, rng)
    per_layout = Counter(a.layout for a, _ in picked)
    assert sorted(per_layout.values()) == [2, 2, 3, 3] and len(set(picked)) == 10
    assert all(a.layout == b.layout and a.scored != b.scored for a, b in picked)
    with pytest.raises(QuotaError, match="arbitrary"):
        sample_arbitrary(arbitrary, 4 * 300, rng)
    counts = dict(SS=3, SF=2, FF=9)
    picked = sample_matched(matched, counts, rng)
    assert Counter(category(a, b) for a, b in picked) == counts and len(set(picked)) == 14
    assert all(a.score != b.score and a.layout == b.layout for a, b in picked)
    ff = [a.layout for a, b in picked if category(a, b) == "FF"]
    assert sorted(Counter(ff).values()) == [2, 2, 2, 3]  # layouts in rounds: each used again once all are used
    with pytest.raises(QuotaError, match="SS needs"):
        sample_matched(matched, dict(SS=10**4), rng)


def test_build_rules(rules, clips, pools):
    for split in ("train", "test"):
        built, counts = rules[split]
        assert set(built) == set(RULES)
        n_layouts = len(by_layout(clips[split]))
        assert len(built["single"]) == (10 if split == "train" else 14 * n_layouts)
        assert len(built["arbitrary"]) == len(built["arbitrary_matched"]) == len(built["single"])
        assert len(built["all"]) == 210 * n_layouts == counts["all"]["pairs"]  # the tree clips' pairs only
        # single pairs the pair clips only, arbitrary, arbitrary_matched and all the tree clips only
        for rule, pairs in built.items():
            assert {clip_kind(c) for p in pairs for c in (p.a, p.b)} == ({"pair"} if rule == "single" else {"tree"})
        # A single pair is one design's 'without' and 'with' clips: equal lengths, its steps shared up to the branch
        # step b; SF only for rg, else FF; the 'with' clip wins a milestone and loses a penalty; Equal for a control
        b = branch_steps(pools[split][0])
        for p in built["single"]:
            name, role = p.a.variant.rsplit("_", 1)
            ctx = CONTEXTS[name]
            assert p.b.variant == {"with": ctx.without, "without": ctx.with_}[role] and p.type == ctx.type
            assert p.a.length == p.b.length and shared_prefix(p.a, p.b) == b[p.a.file] == b[p.b.file]
            assert category(p.a, p.b) == ("SF" if ctx.type == "rg" else "FF")
            assert p.label == ("Equal" if ctx.winner is None else ("Left" if role == ctx.winner else "Right"))
            assert (p.label == "Equal") == control_pair(p.a, p.b) == (ctx.kind == "control")
        mix = Counter(category(p.a, p.b) for p in built["single"])
        assert set(mix) <= {"SF", "FF"} and mix["SF"] == sum(p.type == "rg" for p in built["single"])
        assert Counter(category(p.a, p.b) for p in built["arbitrary_matched"]) == mix  # no SS, as single
        assert counts["arbitrary_matched"]["SS"] > 0  # though the tree clips have SS candidates
        assert all(p.type in CONTRAST_TYPES for p in built["single"])
        for rule, pairs in built.items():
            assert all(p.a.layout == p.b.layout and p.a.split == split for p in pairs)
            assert len({frozenset((p.a.file, p.b.file)) for p in pairs}) == len(pairs)  # each pair once
            assert all((p.label, p.reason) == label(p.a, p.b) for p in pairs)
            assert all(p.type == "" for p in pairs) or rule == "single"
        flipped = sum(p.a.clip_index > p.b.clip_index for p in built["all"])
        assert 0.4 < flipped / len(built["all"]) < 0.6  # the A/B order is drawn
    assert counts["single"]["br"] == dict(accepted=2, designed=2, layouts=2, contrasts={"br_without/br_with": 2})
    assert counts["single"]["kp"]["contrasts"] == {"kp_root_without/kp_root_with": 2, "kp_without/kp_with": 2}
    # Deterministic whatever the order of the clips, and each pool and rule has its own RNG
    again, _ = build_rules(clips["train"][::-1], CFG, "train")
    names = {rule: [(p.a.file, p.b.file) for p in pairs] for rule, pairs in again.items()}
    assert names == {rule: [(p.a.file, p.b.file) for p in pairs] for rule, pairs in rules["train"][0].items()}
    other, _ = build_rules(clips["train"], Config(**{**CFG.to_dict(), "dataset_seed": 1}), "train")
    assert [(p.a.file, p.b.file) for p in other["arbitrary"]] != names["arbitrary"]
    rng = rng_from(pairing_entropy(CFG.dataset_seed, "train", "all"))
    assert [(p.a.file, p.b.file) for p in orient(candidates(by_layout(of_kind(clips["train"], "tree")))[2][0],
                                                 rng)] == names["all"][:210]  # all: no sampling, only the A/B draws


def test_build_rules_needs_the_pair_clips(clips):
    """A pool without single pair clips (a dataset made before them, with or without fast clips) fails, naming
    --add_single; a design missing from every train layout leaves its type's quota unmet, while test takes every
    accepted pair."""
    tree = of_kind(clips["train"], "tree")
    for pool in (tree, tree + [info(True, 6, 20, clip_index=21, variant=FAST)]):
        with pytest.raises(QuotaError, match=r"^train: the pool has no single pair clips .*semantic_prefs\."
                                             r"generate_clips --add_single"):
            build_rules(pool, CFG, "train")
    with pytest.raises(QuotaError, match=r"^train single: type br needs 1 pairs from distinct layouts; slot 1 "
                                         r"\(br_without/br_with\) has no layout left \(0 layouts accept it\)"):
        build_rules([c for c in clips["train"] if not c.variant.startswith("br_")], CFG, "train")
    built, counts = build_rules([c for c in clips["test"] if not c.variant.startswith("br_")], CFG, "test")
    assert len(built["single"]) == len(built["arbitrary"]) == 13 * 2 and counts["single"]["br"]["accepted"] == 0


def test_decimal_point_system(tmp_path):
    """Under a decimal point system, mathematically equal scores tie (annotator.score_of rounds them): two failures
    of equal score are Equal (label rule 3), two successes of equal score go by length (rule 4), and such a pair is
    no arbitrary_matched candidate. A label CSV gives its scores back exactly, even those needing 17 digits."""
    points = {**{e: 0.1 for e in ("key_picked", "ball_removed", "at_door_with_key", "door_opened",
                                  "entered_room2")}, "reached_goal": 1.0,
              **{e: -0.3 for e in ("back_to_room1", "dropped_key_locked_unblocked", "closed_door_in_room1",
                                   "ball_put_back")}}
    stop1_ball = info(score=score_of(["ball_removed"], points), clip_index=2, variant="stop1_ball")
    cd_stop = info(score=score_of(["key_picked", "ball_removed", "at_door_with_key", "door_opened",
                                   "closed_door_in_room1"], points), clip_index=15, variant="cd_stop")
    assert label(stop1_ball, cd_stop) == ("Equal", "equal") == (expected_label(stop1_ball, cd_stop), "equal")
    full = info(True, score_of(["key_picked", "ball_removed", "at_door_with_key", "door_opened", "entered_room2",
                                "reached_goal"], points), 40, clip_index=0, variant="full")
    juggle = info(True, full.score, 60, clip_index=9, variant="juggle")
    assert label(full, juggle) == ("Left", "length")
    _, matched, _ = candidates({0: [stop1_ball, cd_stop]})
    assert not matched["FF"][0]
    odd = info(score=0.1 + 0.2, clip_index=1)  # a score whose repr needs 17 digits
    write_labels(str(tmp_path / "labels.csv"), "all", [make_pair(odd, stop1_ball)])
    back = read_labels(tmp_path / "labels.csv")
    assert back.score_a[0] == 0.1 + 0.2 and repr(back.score_a[0]) == "0.30000000000000004"


def test_label_csv(rules, tmp_path):
    pairs = rules["train"][0]["all"]
    path = tmp_path / "x" / "labels" / "preferences_raw.csv"
    write_labels(str(path), "all", pairs)
    df = read_labels(path)
    assert tuple(df.columns) == PAIR_COLUMNS and len(df) == len(pairs) and set(df.label) <= set(LABELS)
    assert df.to_dict("records") == [pair_row("all", p) for p in pairs]
    assert (df.type == "").all() and df.diff_events.str.contains(";").any() and '"' not in open(path).read()
    trainer = pd.read_csv(path, usecols=["filename", "label"])  # as rm_trainer.load_preference_data reads it
    assert trainer.filename.tolist() == [f"{p.a.file}__{p.b.file}.mp4" for p in pairs]
    assert open(path).readline().startswith("filename,label,iteration,round,rule,")
    # single's file names the pair clips (TT 22-49), each row typed
    path = tmp_path / "s" / "labels" / "preferences_raw.csv"
    write_labels(str(path), "single", rules["test"][0]["single"])
    df = read_labels(path)
    assert {int(stem[-2:]) for name in df.filename for stem in name[:-4].split("__")} <= set(range(22, 50))
    assert set(df.type) <= set(CONTRAST_TYPES) and df.length_tied.all() and '"' not in open(path).read()


def test_bradley_terry():
    rng = np.random.default_rng(0)
    w_true = np.array([-0.5, 0.2, 1.0])
    X = rng.integers(-5, 6, (4000, 3)).astype(float)
    y = (rng.random(4000) < 1 / (1 + np.exp(-X @ w_true))).astype(float)
    w = fit_bradley_terry(X, y, l2=1e-6)
    assert np.allclose(w, w_true, atol=0.1)
    assert np.allclose(fit_bradley_terry(-X, 1 - y, l2=1e-6), w)  # symmetric in A and B (no intercept)
    assert np.allclose(fit_bradley_terry(X, np.full(4000, 0.5)), 0, atol=1e-6)  # all Equal: no preference
    assert np.allclose(fit_bradley_terry(X[:0], y[:0]), 0)
    w = fit_bradley_terry(X, y, l2=500.0)  # the penalised optimum: the gradient of loss + l2/2 |w|^2 vanishes
    p = 1 / (1 + np.exp(-X @ w))
    assert np.abs(X.T @ (p - y) + 500.0 * w).max() < 1e-6 and np.linalg.norm(w) < 0.9 * np.linalg.norm(w_true)


def test_shortcut_scores():
    a, b = info(True, 6, 40), info(False, 5, 100)
    ties = info(True, 5, 100)
    pairs = [make_pair(a, b), make_pair(b, a), make_pair(ties, b), make_pair(info(False, 1), info(False, 1))]
    assert [predict_shorter(p) for p in pairs] == [1.0, 0.0, 0.5, 0.5]
    assert [predict_success_then_shorter(p) for p in pairs] == [1.0, 0.0, 1.0, 0.5]
    scores = score_predictions(pairs, [predict_shorter(p) for p in pairs])
    assert scores["accuracy"] == pytest.approx(2.5 / 3, abs=1e-4) and scores["pairs"] == 3  # Equal pairs: unscored
    assert scores["length_decisive"] == dict(accuracy=1.0, pairs=2)
    assert scores["categories"]["SF"]["pairs"] == 3 and scores["categories"]["FF"] == dict(accuracy=None, pairs=0)
    wrong = score_predictions(pairs, [0.0, 1.0, 0.0, 0.5])
    assert wrong["accuracy"] == 0.0
    # "fewer ... wins": no-op (inert) steps and drops
    calm = info(True, 6, 40, actions=(5, 5, 20, 3, 2, 3, 2), inert=(0, 0, 1, 1, 0, 3, 2))
    busy = info(False, 5, 100, actions=(20, 20, 40, 5, 9, 4, 2), inert=(0, 0, 2, 3, 6, 4, 2))
    assert [predict_fewer(make_pair(calm, busy), k) for k in ("noops", "drops")] == [1.0, 1.0]
    assert [predict_fewer(make_pair(busy, calm), k) for k in ("noops", "drops")] == [0.0, 0.0]
    assert predict_fewer(make_pair(calm, info(actions=(0, 0, 0, 0, 2, 0, 0), inert=(0, 0, 0, 7, 0, 0, 0))),
                         "noops") == 0.5 == predict_fewer(make_pair(calm, calm), "drops")


def test_baselines_and_report(rules, pools):
    built = {split: rules[split][0] for split in rules}
    b = baseline_report(built["train"]["all"], built["test"]["all"], built["test"]["all"])
    assert set(b) == {"shorter", "success_then_shorter", "fewer_noops", "fewer_drops", "more_forwards", "bt_actions",
                      "bt_actions_inert"}
    assert b["bt_actions"]["test"] == b["bt_actions"]["all"] and len(b["bt_actions_inert"]["weights"]) == 14
    # On every within-layout pair the success always wins: "success, then shorter" is right on every SF pair
    assert b["success_then_shorter"]["categories"]["SF"]["accuracy"] == 1.0
    tables = {split: pools[split][0] for split in pools}
    records = {split: dict(replaced_layouts=0, resamples=0, dropped={}) for split in pools}
    report = pair_report(tables, records, built, {split: rules[split][1] for split in rules}, CFG)
    json.dumps(report)  # serialisable
    assert set(report) == {"pools", "real", "candidates", "rules", "baselines", "targets", "single_pools"}
    train = report["pools"]["train"]  # the tree clips
    assert train["clips"] == 84 and set(train["variants"].values()) == {4}
    assert train["scores"]["success"].keys() == {5, 6} and max(train["scores"]["failure"]) == 5
    assert train["events"]["reached_goal"]["clips"] == train["successes"] == 40
    assert sum(m["clips"] for m in train["success_modes"].values()) == 40
    assert train["success_modes"]["late"]["at_clip_len"] == train["success_modes"]["late"]["clips"]
    single = report["rules"]["test"]["single"]  # 2 layouts x 14 pairs, 3 of them controls (Equal, no event differs)
    assert single["pairs"] == 28 and single["differing_events"] == {0: 6, 1: 22} and single["labels"]["Equal"] == 6
    assert single["reasons"] == dict(score=22, goal=0, length=0, equal=6) and single["pairs_per_layout"] == {14: 2}
    assert single["categories"] == dict(SS=0, SF=2, FF=26) and set(single["types"]) == set(CONTRAST_TYPES)
    assert (single["flags"]["length_tied"], single["flags"]["control_pair"]) == (28, 6)
    assert all(w["equal_length"] == 1.0 for w in single["winner_length"].values() if w["decisive"])
    shorter = report["baselines"]["single"]["shorter"]  # length decides no single pair
    assert shorter["accuracy"] == 0.5 and shorter["length_decisive"]["pairs"] == 0
    assert report["rules"]["train"]["all"]["pairs_per_layout"] == {210: 4}
    assert all(r["success_below_failure"] == 0 for rs in report["rules"].values() for r in rs.values())
    assert report["single_pools"] == {split: single_pool_report(df) for split, df in tables.items()}
    assert (report["single_pools"]["train"]["pairs"], report["single_pools"]["test"]["pairs"]) == (56, 28)
    names = [t["target"] for t in report["targets"]]
    assert any("shorter wins' <= 0.60" in n for n in names) and any("differ by <= 0.05" in n for n in names)
    assert all(t["status"] in ("pass", "warn") for t in report["targets"])
    text = summary(report)
    for part in ("pools:", "clips per variant", "scores:", "events (clips)", "success modes", "success lengths",
                 "action mix", "test single pairs: 28 (56 clips", "candidates (before sampling):",
                 "(0 generated pairs rejected)", "rules:", "P(winner shorter)", "fewer idle steps",
                 "shortcut baselines", "BT actions", "targets:"):
        assert part in text, part


def test_single_pool_report(pools):
    """single_pool_report against the generated pair clips: per design its pairs, the 'with' clip's length T, the stage
    start s (the prefix's end), the branch step b, the steps the clips differ on and the 'without' clips' near misses
    and filler; the tree rows are ignored."""
    df, families = pools["test"]
    report = single_pool_report(df)
    json.dumps(report)  # serialisable
    gen = {(c.layout_index, c.variant): c for f in families for c in f.clips if c.clip_index >= PAIR_INDEX_BASE}
    with_ = [c for c in gen.values() if c.variant.endswith("_with")]
    assert (report["pairs"], report["clips"], report["steps"]) == (28, 56, sum(c.length for c in gen.values()))
    assert report["length"] == dict(median=float(np.median([c.length for c in with_])),
                                    p90=round(float(np.percentile([c.length for c in with_], 90)), 2))
    assert list(report["designs"]) == [ctx.name for ctx in PAIR_CONTEXTS]
    for ctx in PAIR_CONTEXTS:
        d = report["designs"][ctx.name]
        w, a = [gen[i, ctx.with_] for i in (0, 1)], [gen[i, ctx.without] for i in (0, 1)]  # per test layout
        s, b, T = [c.segments[0].end for c in w], [c.branch_step for c in w], [c.length for c in w]
        assert ([c.segments[0].end for c in a], [c.branch_step for c in a], [c.length for c in a]) == (s, b, T)
        assert all(x <= y < t for x, y, t in zip(s, b, T))
        assert (d["pairs"], d["type"], d["kind"]) == (2, ctx.type, ctx.kind)
        assert d["length"] == dict(median=float(np.median(T)), min=min(T), max=max(T))
        assert (d["stage_start"], d["stage_steps"]) == (float(np.median(s)), float(np.median(np.subtract(T, s))))
        assert d["differing_steps"] == float(np.median(np.subtract(T, b)))
        assert d["branch_at_stage_start"] == sum(x == y for x, y in zip(s, b)) / 2
        assert d["differing_share_of_stage"] == pytest.approx(np.mean([(t - y) / max(t - x, 1) for x, y, t in
                                                                       zip(s, b, T)]), abs=1e-3)  # 3 decimals
        assert d["near_misses_run"] == sum(bool(c.near_miss) for c in a) / 2
        idle = sum(c.tags[y:].count("filler") for c, y in zip(a, b))
        assert idle == sum(c.tags.count("filler") for c in a)  # the filler only after b
        assert d["without_idle_share"] == pytest.approx(idle / sum(t - y for t, y in zip(T, b)), abs=1e-4)
    for name in ("do", "cd"):  # a single toggle without noise: the stage is its event step, and b = s
        d = report["designs"][name]
        assert (d["stage_steps"], d["differing_steps"], d["branch_at_stage_start"]) == (1, 1, 1.0)
    assert single_pool_report(df[df.clip_index >= PAIR_INDEX_BASE]) == report
    assert single_pool_report(df[df.variant != "br_with"])["designs"]["br"] == dict(pairs=0)
    assert single_pool_report(df[df.clip_index < PAIR_INDEX_BASE])["pairs"] == 0


def test_more_forwards_and_the_pair_mix(pools):
    """"more forwards wins" counts every forward step (a single pair's 'with' clip walks with purpose where its
    'without' clip idles); the single pool report holds the pair clips' action mix, and the report's targets hold it
    against the mix targets (warn only)."""
    df = pools["train"][0]
    clips = clip_infos(df, CFG.points)
    by = {c.variant: c for c in clips if c.layout == clips[0].layout}
    a, w = by["br_without"], by["br_with"]
    f = list(ACTION_LIST).index("forward")
    expected = 0.5 if a.actions[f] == w.actions[f] else float(a.actions[f] > w.actions[f])
    assert predict_more_forwards(make_pair(a, w, "br")) == expected
    assert predict_more_forwards(make_pair(a, a, "br")) == 0.5
    mix = single_pool_report(df)["action_mix"]
    assert set(mix) == {"mix", "deviation"} and "idle_vs_event_free" in mix["deviation"]
