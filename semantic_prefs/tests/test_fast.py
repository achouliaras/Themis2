"""The fast clip (a shortest noise-free solve of a layout within full's events, clip index 21) and the plus_bfs rules.

In memory: the fast clip is a natural success with full's events, only planned steps and its own generator; its
length is the optimum of an independent full-state BFS (written here) on 60 layouts, it is no longer than any
noise-free solve of the planner and shorter than every family success; its state model follows the env step by step
on random actions; the solve is drawn among all shortest ones. The config flag; the len contrast, the
fast_length_pairs and the plus_bfs rules (each its base file plus added pairs with the fast clip; the base rules never
see the fast clips; single_plus_bfs is single's pairs, from the single pair clips, plus len pairs of tree clips); the
plus_bfs report.

End to end on quick pools in tmp_path (2 memory seeds x 1 layout per split, all 21 variants and the 14 single pairs
of each layout, videos on): generate_clips --add_fast leaves every pre-existing file byte-identical (SHA-256 before
and after; the clips CSVs keep their bytes, the family rows and then the pair rows, and get the new rows appended;
synth_dataset.json keeps its fields), and gives the same files as a new dataset with include_fast, which writes the
fast rows after the pair rows; refusal and --overwrite of the fast clips only, which deletes the plus_bfs outputs built
from the old fast clips (make_pairs --add_missing then rebuilds them and the checks pass); make_pairs --add_missing
writes the plus_bfs rules next to the unchanged label files, the same as a full make_pairs; the checks; score_rms and
the group names."""
import json
import os
import shutil
import zlib
from collections import Counter, deque

import numpy as np
import pytest

from semantic_prefs.annotator import MILESTONES, PENALTIES
from semantic_prefs import behaviours
from semantic_prefs.annotator import Annotator
from semantic_prefs.behaviours import (CONTRAST_TYPES, INTENDED, LEN_CONTRAST, PAIR_VARIANTS, PLUS_CONTRAST_TYPES, TREE,
                                       FastModel, LeafPlan, Segment, accepts, count_solves, fast_entropy,
                                       generate_family, generate_fast, generate_pools, generate_single_split,
                                       sample_solve, stage_B, stage_D, stage_G, stage_K, stage_R, stage_U)
from semantic_prefs.config import (ALL_RULES, PAIR_INDEX_BASE, PLUS_BFS_RULES, RULES, VARIANTS, Config, base_rule,
                                   is_plus_bfs)
from semantic_prefs.env import LayoutSelector, make_env, reset_layout, scene_from_reset
from semantic_prefs.generate_clips import ChecksFailed, Refused, add_fast, check_outputs, generate, layout_of, main
from semantic_prefs.make_pairs import check_pairs, make_pairs, pairs_config, recorded_pairs_config
from semantic_prefs.make_pairs import main as pairs_main
from semantic_prefs.pairing import (LABEL_DIRS, REPORT_PLUS_JSON, QuotaError, build_rules, by_layout, candidates,
                                    category, clip_infos, clip_kind, fast_length_pair, label_path, len_quota,
                                    pair_report, pair_row, read_labels, with_fast)
from semantic_prefs.planner import Agent
from semantic_prefs.writer import (CLIPS_CSV, DATA_DIRS, DATASET_JSON, FAST_RECORD, SINGLE_RECORD, VIDEO_DIRS,
                                   aggregate_dir, clip_row, output_hashes, read_clips_csv, read_npz, sha256_of,
                                   write_clips_csv)
from src.utils.enum_types import ModelType

FULL_EVENTS = {e: INTENDED["full"][1].get(e, 0) for e in MILESTONES + PENALTIES}
CFG = Config(memory_seeds=(0, 1), train_layouts_per_seed=2, test_layouts_per_seed=1, train_pairs_per_rule=10,
             include_fast=True, rules=ALL_RULES)
needs_checkpoints = pytest.mark.skipif(not all(os.path.isfile(Config().checkpoint_path(s)) for s in (0, 1)),
                                       reason="needs the group C pretraining checkpoints")


# --- the fast clip --------------------------------------------------------------------------------------------------
def test_fast_clip(layouts):
    cfg, env = Config(), make_env()
    for layout in layouts:
        family = generate_fast(layout, cfg, env)
        assert family.ok and not family.dropped and len(family.clips) == 1
        clip = family.clips[0]
        assert (clip.variant, clip.clip_index, clip.branch_path, clip.parent, clip.branch_step) == \
            ("fast", 21, "fast", "root", 0) and clip.clip_index == len(VARIANTS)
        assert clip.stem == f"traj10_{layout.seed_index:02d}_21"
        assert clip.success and clip.score == 6 and clip.success_mode == "natural" and clip.near_miss is None
        assert {e: clip.counts.get(e, 0) for e in FULL_EVENTS} == FULL_EVENTS  # every scored event once
        assert set(clip.tags) == {"planned"} and clip.eps == clip.waypoint_p == 0.0
        assert clip.dawdle_target is None and clip.filler_start is None and clip.length < cfg.clip_len
        entropy = (0, 0, layout.index, zlib.crc32(b"fast"), 0)
        assert clip.entropy == entropy == fast_entropy(0, "train", layout.index, 0)
        assert clip.segments == (Segment("fast", "fast", 0, clip.length, 0, entropy),)
        assert generate_fast(layout, cfg, make_env()).clips[0].actions == clip.actions  # reproducible
        # As short as any noise-free solve of the planner (random drop cells and ties), shorter than every success
        # of the family
        for seed in range(8):
            reset_layout(env, layout.seed)
            agent = Agent(env, 0.0, 0.0, cfg.action_model, cfg.clip_len, cfg.points, rng=np.random.default_rng(seed))
            for stage in (stage_B, stage_K, stage_D, stage_U, stage_R, stage_G):
                stage(agent, LeafPlan(mode="natural"))
            assert agent.ann.success and agent.t >= clip.length
        others = [c.length for c in generate_family(layout, cfg, env).clips if c.success]
        assert len(others) >= 9 and clip.length < min(others)


# An independent optimum: a BFS over the full state (pose, carried object, ball and key cells, door) with its own
# simulator of MiniGrid's actions, restricted to full's event structure as the fast clip is: no key pickup while the
# ball blocks the door, no key drop, the ball dropped only on a cell that keeps the other free first-room cells
# connected with every object next to one (drop_cells), and the door toggled only to unlock.
DIRS = ((1, 0), (0, 1), (-1, 0), (0, -1))


def _scan(base):
    cells = {}
    for x in range(base.width):
        for y in range(base.height):
            obj = base.grid.get(x, y)
            if obj is not None:
                cells.setdefault(obj.type, set()).add((x, y))
    (ball,), (key,), (door,), (goal,) = (cells[k] for k in ("ball", "key", "door", "goal"))
    return cells["wall"], ball, key, door, goal, (int(base.agent_pos[0]), int(base.agent_pos[1]),
                                                   int(base.agent_dir))


def _droppable(cell, x, y, ball, key, walls, block, door, height):
    if cell[0] >= door[0] or cell == block or cell in walls:
        return False
    room = {(i, j) for i in range(1, door[0]) for j in range(1, height - 1)}
    taken = {c for c in room if c in walls or c in (ball, key)}
    free = room - taken

    def joined(cells):
        if not cells:
            return True
        todo, seen = [min(cells)], {min(cells)}
        while todo:
            cx, cy = todo.pop()
            for n in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                if n in cells and n not in seen:
                    seen.add(n)
                    todo.append(n)
        return seen == cells

    def ok(c):
        rest = free - {c}
        return joined(rest) and all(any(n in rest for n in ((ox + 1, oy), (ox - 1, oy), (ox, oy + 1), (ox, oy - 1)))
                                    for ox, oy in taken)
    options = sorted(c for c in free if c not in (block, (x, y)))
    return cell in ([c for c in options if ok(c)] or options)


def independent_optimum(base):
    walls, ball, key, door, goal, (x0, y0, d0) = _scan(base)
    block = ball
    start = (x0, y0, d0, 0, ball, key, 0)  # carried 0 none, 1 key, 2 ball; door 0 locked, 2 open
    seen, queue = {start}, deque([(start, 0)])
    while queue:
        state, n = queue.popleft()
        x, y, d, carry, b, k, door_state = state
        f = (x + DIRS[d][0], y + DIRS[d][1])
        what = "wall" if f in walls else "door" if f == door else "goal" if f == goal else \
            "ball" if f == b else "key" if f == k else None
        moves = [(x, y, (d - 1) % 4, carry, b, k, door_state), (x, y, (d + 1) % 4, carry, b, k, door_state)]
        if what == "goal":
            return n + 1
        if what is None or (what == "door" and door_state == 2):
            moves.append((*f, d, carry, b, k, door_state))
        if carry == 0 and what == "ball":
            moves.append((x, y, d, 2, None, k, door_state))
        if carry == 0 and what == "key" and b != block:
            moves.append((x, y, d, 1, b, None, door_state))
        if carry == 2 and what is None and _droppable(f, x, y, b, k, walls, block, door, base.height):
            moves.append((x, y, d, 0, f, k, door_state))
        if carry == 1 and what == "door" and door_state == 0:
            moves.append((x, y, d, carry, b, k, 2))
        for nxt in moves:
            if nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, n + 1))
    return None


@pytest.fixture(scope="module")
def many_layouts():
    selector = LayoutSelector()
    return [selector.take(split, i, (0,)) for split in ("train", "test") for i in range(30)]


def test_fast_clip_is_a_shortest_solve(many_layouts):
    """The fast clip's length is the independent optimum on 60 layouts (the stage-by-stage greedy solve was 2 steps
    longer in 10 of the 140 default layouts), e.g. 20 steps on train seed 1000018 (the old clip took 22)."""
    cfg, env = Config(), make_env()
    for layout in many_layouts:
        clip = generate_fast(layout, cfg, env).clips[0]
        reset_layout(env, layout.seed)
        assert clip.length == independent_optimum(env.unwrapped), (layout.split, layout.index, layout.seed)
    layout = layout_of(env, "train", 15, 5, 1, 18, 1000018)  # the default dataset's train layout 15
    clip = generate_fast(layout, cfg, env).clips[0]
    reset_layout(env, layout.seed)
    assert clip.length == independent_optimum(env.unwrapped) == 20


def test_fast_model_follows_the_env(many_layouts):
    """FastModel.step and .events against the env and the Annotator, on random actions (all 7) from the reset."""
    env, rng = make_env(), np.random.default_rng(0)
    for layout in many_layouts[::3]:
        for _ in range(3):
            reset_layout(env, layout.seed)
            base = env.unwrapped
            model, ann = FastModel(base, scene_from_reset(base)), Annotator(base)
            state = model.start
            for t, action in enumerate(rng.choice(7, 200, p=[.2, .2, .3, .1, .1, .08, .02]).tolist()):
                nxt, terminated = model.step(state, action)
                _, reward, done, _, _ = env.step(action)
                events = ann.observe(base, action, done, reward)
                assert model.events(state, action, nxt, terminated) == events and terminated == done, (layout, t)
                carried = None if base.carrying is None else base.carrying.type
                assert nxt[:4] == (*map(int, base.agent_pos), int(base.agent_dir), carried)
                door = base.grid.get(*model.scene.door_pos)
                assert nxt[6] == ("locked" if door.is_locked else "open" if door.is_open else "closed")
                for kind, cell in (("ball", nxt[4]), ("key", nxt[5])):
                    on_grid = [(x, y) for x in range(base.width) for y in range(base.height)
                               if base.grid.get(x, y) is not None and base.grid.get(x, y).type == kind]
                    assert on_grid == ([] if cell is None else [cell])
                if done:
                    break
                state = (*nxt[:7], state[7])


def test_fast_solve_is_drawn_among_all_shortest(layouts):
    """sample_solve draws uniformly among the shortest solves: on a layout with few of them, enough draws give each,
    and every one is a solve of the optimal length within full's events."""
    env = make_env()
    for layout in layouts:
        reset_layout(env, layout.seed)
        model = FastModel(env.unwrapped, scene_from_reset(env.unwrapped))
        solves = model.shortest_solves(100)
        n = count_solves(solves)
        draws = {tuple(sample_solve(solves, np.random.default_rng(seed))) for seed in range(40 * n if n <= 30 else 60)}
        assert all(len(d) == solves[0] for d in draws) and len(draws) <= n
        if n <= 30:
            assert len(draws) == n
        for actions in list(draws)[:5]:
            state = model.start
            for i, action in enumerate(actions):
                state, events, terminated = model.successor(state, action)
                assert terminated == (i == len(actions) - 1)
            assert "reached_goal" in events


def test_fast_is_outside_the_tree():
    def paths(node, prefix=""):
        out = set()
        for child in node.children:
            path = f"{prefix}/{child.name}" if prefix else child.name
            out |= {path} | paths(child, path)
        return out
    assert "fast" not in paths(TREE)  # no family segment shares the fast clip's crc32("fast") entropy


def test_config_flag():
    cfg = Config()
    assert cfg.include_fast is False and cfg.rules == RULES and "fast" not in cfg.variants
    assert ALL_RULES == RULES + PLUS_BFS_RULES and len(PLUS_BFS_RULES) == 4
    assert [base_rule(r) for r in PLUS_BFS_RULES] == list(RULES) and base_rule("single") == "single"
    assert not any(is_plus_bfs(r) for r in RULES) and all(is_plus_bfs(r) for r in PLUS_BFS_RULES)
    with pytest.raises(ValueError, match="need include_fast"):
        Config(rules=ALL_RULES)
    with pytest.raises(ValueError, match="include_fast must be"):
        Config(include_fast=1)
    with pytest.raises(ValueError, match="rules must be"):
        Config(rules=("single_plus",), include_fast=True)
    assert Config(rules=ALL_RULES, include_fast=True).rules == ALL_RULES
    assert Config(**json.loads(Config(include_fast=True).to_json())) == Config(include_fast=True)


# --- pairing with the fast clips (in memory) ------------------------------------------------------------------------
@pytest.fixture(scope="module")
def plus_pools(tmp_path_factory):
    """{split: clips CSV}: 4 train and 2 test families with all 21 variants, the single pairs of their layouts (14
    each), then the fast clips: the rows in a new dataset's order (family, pair, fast)."""
    root, out = tmp_path_factory.mktemp("fast_clips"), {}
    env = make_env()
    for split, (families, _) in generate_pools(CFG, env=env).items():
        layouts = [f.layout for f in families]
        families = list(families) + generate_single_split(CFG, layouts, env)
        fast = [generate_fast(layout, CFG, env) for layout in layouts]
        rows = [clip_row(c, f.layout, "checkpoint.zip", "0" * 32, CFG.points) for f in families + fast
                for c in f.clips]
        write_clips_csv(root / f"{split}.csv", rows)
        out[split] = read_clips_csv(root / f"{split}.csv")
    return out


@pytest.fixture(scope="module")
def plus_clips(plus_pools):
    return {split: clip_infos(df, CFG.points) for split, df in plus_pools.items()}


def names(pairs):
    return [(p.a.file, p.b.file, p.type, p.label, p.reason) for p in pairs]


def test_len_contrast_and_fast_length_pairs(plus_clips):
    # the tree and fast clips, which the plus_bfs rules' added pairs come from (rg_with, a pair clip, is a success
    # with full's scored events, but only single pairs the pair clips)
    layout = [c for c in by_layout(plus_clips["train"])[0] if clip_kind(c) != "pair"]
    clips = {c.variant: c for c in layout}
    fast, full = clips["fast"], clips["full"]
    assert accepts(LEN_CONTRAST, full, fast, CFG.points) and fast.length < full.length
    assert not accepts(LEN_CONTRAST, clips["key_first"], fast, CFG.points)  # key_picked twice: not len's
    same_set = {v for v, c in clips.items() if v != "fast" and fast_length_pair(fast, c)}
    assert same_set == {"full", "key_first", "juggle", "dk_control", "cd_control", "b1_control"}
    assert not fast_length_pair(full, clips["juggle"])  # only pairs with the fast clip
    assert not fast_length_pair(fast, clips["pb_resume"])  # a scored-event difference already
    arbitrary, matched, _ = candidates({0: layout})
    plus_arbitrary, plus_matched, _ = candidates({0: layout}, plus_bfs=True)
    assert len(plus_arbitrary[0]) == len(arbitrary[0]) + len(same_set)
    assert len(plus_matched["SS"][0]) == len(matched["SS"][0]) + len(same_set)
    assert [len(plus_matched[cat][0]) for cat in ("SF", "FF")] == [len(matched[cat][0]) for cat in ("SF", "FF")]
    # single_plus_bfs adds a base type's quota of len pairs to single's train file: 10 to 100 pairs, at least 1
    assert (len_quota(100), len_quota(10), len_quota(5), len_quota(105)) == (10, 1, 1, 10)


def kinds(pairs):
    """The clip kinds (clip_kind: tree, fast, pair) the pairs hold."""
    return {clip_kind(c) for p in pairs for c in (p.a, p.b)}


def test_plus_bfs_rules(plus_clips):
    """Each plus_bfs rule is its base rule's pairs, A/B orders included, followed by added pairs with the fast clip;
    the base rules never see the fast clips. single_plus_bfs is single's pairs (of the single pair clips) and len
    pairs (full vs fast); every other rule pairs tree clips, and the fast clip in the added pairs."""
    base_cfg = Config(**{**CFG.to_dict(), "include_fast": False, "rules": RULES})
    for split, clips in plus_clips.items():
        built, counts = build_rules(clips, CFG, split)
        assert set(built) == set(ALL_RULES) and set(counts) == set(ALL_RULES)
        without = [c for c in clips if c.variant != "fast"]
        base, base_counts = build_rules(without, base_cfg, split)
        for rule in RULES:  # the base rules never see the fast clips
            assert names(built[rule]) == names(base[rule]) and counts[rule] == base_counts[rule]
        assert kinds(built["single"]) == {"pair"} and all(kinds(built[rule]) == {"tree"} for rule in RULES[1:])
        n_layouts = len(by_layout(clips))
        added = {}
        for rule in PLUS_BFS_RULES:
            plus, own = built[rule], built[base_rule(rule)]
            assert names(plus[:len(own)]) == names(own)  # the base file first, as written
            added[rule] = plus[len(own):]
            assert added[rule] and all(with_fast(p.a, p.b) for p in added[rule])
            assert not any(with_fast(p.a, p.b) for p in own) and kinds(added[rule]) == {"tree", "fast"}
        # single_plus_bfs's candidates: single's (the pair designs of the 10 types), then len
        assert {t: counts["single_plus_bfs"][t] for t in CONTRAST_TYPES} == counts["single"]
        lens = added["single_plus_bfs"]
        assert all(p.type == "len" for p in lens)
        assert len(lens) == (len_quota(10) if split == "train" else n_layouts)  # test: every accepted len
        assert len({p.a.layout for p in lens}) == len(lens)
        for p in lens:
            assert {p.a.variant, p.b.variant} == {"full", "fast"} and p.reason == "length"
            assert category(p.a, p.b) == "SS" and pair_row("single_plus_bfs", p)["type"] == "len"
            assert (p.a if p.label == "Left" else p.b).variant == "fast"
        arbitrary, matched = added["arbitrary_plus_bfs"], added["arbitrary_matched_plus_bfs"]
        assert len(arbitrary) == len(matched) == len(lens)
        assert all(p.a.scored != p.b.scored or fast_length_pair(p.a, p.b) for p in arbitrary)
        assert all(p.a.score != p.b.score or fast_length_pair(p.a, p.b) for p in matched)
        assert Counter(category(p.a, p.b) for p in matched) == Counter(category(p.a, p.b) for p in lens)
        assert len(built["all_plus_bfs"]) == 231 * n_layouts == counts["all_plus_bfs"]["pairs"]
        assert len(added["all_plus_bfs"]) == 21 * n_layouts == counts["all_plus_bfs"]["with_fast"]["pairs"]
        assert counts["single_plus_bfs"]["len"] == dict(accepted=n_layouts, designed=n_layouts, layouts=n_layouts,
                                                        contrasts={"full/fast": n_layouts})
        assert counts["arbitrary_plus_bfs"]["with_fast"]["pairs"] == \
            counts["arbitrary_plus_bfs"]["pairs"] - counts["arbitrary"]["pairs"]
        again, _ = build_rules(clips, CFG, split)
        assert all(names(again[rule]) == names(built[rule]) for rule in ALL_RULES)  # reproducible
    # include_fast without fast clips in the pool; a pool without pair clips has no single, plus_bfs or not
    with pytest.raises(Exception, match="no fast clips"):
        build_rules([c for c in plus_clips["train"] if c.variant != "fast"], CFG, "train")
    with pytest.raises(QuotaError, match="no single pair clips.*--add_single"):
        build_rules([c for c in plus_clips["train"] if clip_kind(c) != "pair"], CFG, "train")


def test_plus_bfs_report(plus_pools, plus_clips):
    built = {split: build_rules(plus_clips[split], CFG, split) for split in plus_clips}
    rules, cands = {s: b[0] for s, b in built.items()}, {s: b[1] for s, b in built.items()}
    records = {split: dict(replaced_layouts=0, resamples=0, dropped={}) for split in plus_pools}
    plus = pair_report(plus_pools, records, rules, cands, CFG, "plus_bfs")
    assert set(plus["baselines"]) == set(PLUS_BFS_RULES) and set(plus["rules"]["test"]) == set(PLUS_BFS_RULES)
    assert set(plus["candidates"]["train"]) == set(PLUS_BFS_RULES)
    assert plus["pools"]["train"]["variants"]["fast"] == 4 and plus["fast"]["test"]["clips"] == 2
    assert plus["fast"]["train"]["shortest_success"] == 4  # against the family successes, not rg's 'with' clips
    # the pools' sections are the tree (and fast) clips'; the pair clips have their own
    assert not set(PAIR_VARIANTS) & set(plus["pools"]["train"]["variants"])
    assert plus["single_pools"]["train"]["pairs"] == 4 * 14 and plus["single_pools"]["test"]["clips"] == 2 * 28
    assert plus["rules"]["test"]["single_plus_bfs"]["types"]["len"]["winner_length"]["winner_shorter"] == 1.0
    assert any("single_plus_bfs" in t["target"] for t in plus["targets"])
    # The base report is the one without the fast clips
    base = pair_report(plus_pools, records, rules, cands, CFG, "base")
    without = {split: [c for c in plus_clips[split] if c.variant != "fast"] for split in plus_clips}
    base_cfg = Config(**{**CFG.to_dict(), "include_fast": False, "rules": RULES})
    b = {split: build_rules(without[split], base_cfg, split) for split in without}
    tables = {split: df[df.variant != "fast"] for split, df in plus_pools.items()}
    alone = pair_report(tables, records, {s: x[0] for s, x in b.items()}, {s: x[1] for s, x in b.items()}, base_cfg)
    assert json.dumps(base, sort_keys=True, default=str) == json.dumps(alone, sort_keys=True, default=str)
    assert "fast" not in base and "fast" not in base["pools"]["train"]["variants"]


# --- end to end -----------------------------------------------------------------------------------------------------
def quick(root, **overrides):
    return Config.from_preset("quick", group_root=str(root), **overrides)


@pytest.fixture(scope="module")
def base_dataset(tmp_path_factory):
    """A quick dataset (videos on) with its base label files, without fast clips."""
    root = tmp_path_factory.mktemp("base") / "AEGIS_C_group"
    root.mkdir()
    generate(quick(root), check_sample=2, log=None)
    make_pairs(pairs_config(str(root)), log=None)
    return root


@pytest.fixture(scope="module")
def added(base_dataset, tmp_path_factory):
    """A copy of base_dataset with the fast clips added: (root, hashes before, the dataset JSON before, record)."""
    root = tmp_path_factory.mktemp("added") / "AEGIS_C_group"
    shutil.copytree(base_dataset, root)
    before = output_hashes(str(root))
    with open(os.path.join(aggregate_dir(str(root)), DATASET_JSON)) as f:
        original = json.load(f)
    record = add_fast(str(root), log=None)
    return root, before, original, record


def fast_stems(split):
    return {f"traj{(10 if split == 'train' else 20) + s}_00_21" for s in (0, 1)}


def clip_indices(filenames):
    """The clip indices (TT) of the two clips of each label file row (A__B.mp4)."""
    return [tuple(int(stem[-2:]) for stem in name[:-len(".mp4")].split("__")) for name in filenames]


@needs_checkpoints
def test_add_fast_keeps_every_file(added):
    root, before, original, record = added
    group, agg = str(root), aggregate_dir(str(root))
    after = output_hashes(group)
    csvs = {os.path.join("test", "0", name) for name in CLIPS_CSV.values()}
    dataset = os.path.join("test", "0", DATASET_JSON)
    changed = {rel for rel, digest in before.items() if after[rel] != digest}
    assert changed == csvs | {dataset}  # every other pre-existing file is byte-identical, label files included
    for split, name in CLIPS_CSV.items():  # the CSVs keep their bytes and get the fast rows appended
        path = os.path.join(agg, name)
        b = record["clips_csv_before"][split]
        assert b["sha256"] == before[os.path.join("test", "0", name)] and sha256_of(path, b["bytes"]) == b["sha256"]
        df = read_clips_csv(path)
        assert list(df.file[-2:]) == sorted(fast_stems(split)) and set(df.variant[-2:]) == {"fast"}
        assert (df.variant == "fast").sum() == 2 and set(df.clip_index[df.variant == "fast"]) == {21}
        # before them, the base dataset's rows: the family rows, then the pair rows
        assert [clip_kind(row) for row in df.itertuples()] == ["tree"] * 42 + ["pair"] * 56 + ["fast"] * 2
    with open(os.path.join(agg, DATASET_JSON)) as f:
        now = json.load(f)
    assert {k: now[k] for k in original} == original and set(now) == set(original) | {FAST_RECORD}
    assert SINGLE_RECORD in original  # a dataset made with the pair clips
    assert now[FAST_RECORD] == json.loads(json.dumps(record)) and record["check_failures"] == []
    assert all(r.get("status") == "pass" for r in record["checks"].values())
    assert record["checks"]["preexisting_unchanged"]["unchanged"] == len(before)
    assert record["checks"]["train/fast"]["clips"] == 2 and record["checks"]["train/sample"]["clips"] == 2
    assert record["checks"]["test/single"]["pairs"] == 28  # the whole pools' single check, with the fast clips in
    new = set(after) - set(before)
    expected = {os.path.join(base, folder, stem + ext)
                for split in ("train", "test") for stem in fast_stems(split)
                for folder, ext in ((DATA_DIRS[split], ".npz"), (VIDEO_DIRS[split], ".mp4"))
                for base in (os.path.join("XAI_EVAL", stem[5]), os.path.join("test", "0"))}
    assert new == expected
    assert record["counts"]["train"]["clips"] == 2 and record["rng"].endswith("crc32('fast'), attempt])")
    # The config the dataset records stays as it was; the recorded config has the flag
    from semantic_prefs.generate_clips import recorded_config
    assert now["config"] == original["config"] and recorded_config(group).include_fast


@needs_checkpoints
def test_add_fast_equals_a_new_dataset_with_fast_clips(added, tmp_path):
    """A new dataset with include_fast writes the family rows, the pair rows and then the fast rows, as --add_fast
    appends the fast rows to a dataset with pair clips: the same npz, videos and clips CSVs, the same CSV bytes before
    the pair rows and before the fast rows."""
    root, _, _, added_record = added
    fresh = tmp_path / "AEGIS_C_group"
    fresh.mkdir()
    record = generate(quick(fresh, include_fast=True), check_sample=2, log=None)
    assert record["check_failures"] == [] and record["checks"]["test/fast"]["clips"] == 2
    a = {rel: d for rel, d in output_hashes(str(root)).items() if "synth_dataset" not in rel
         and "synth_labels" not in rel and "synth_test_labels" not in rel and "synth_report" not in rel}
    b = {rel: d for rel, d in output_hashes(str(fresh)).items() if "synth_dataset" not in rel}
    assert a == b  # npz, videos and clips CSVs byte-identical
    assert sum(rel.endswith((f"_{PAIR_INDEX_BASE}.npz", f"_{PAIR_INDEX_BASE}.mp4")) for rel in b) == 4 * 2 * 2
    assert record["config"]["include_fast"] is True and record[FAST_RECORD]["clips_csv_before"]["train"]["bytes"] > 0
    assert record[FAST_RECORD]["clips_csv_before"] == added_record["clips_csv_before"]
    with open(os.path.join(aggregate_dir(str(root)), DATASET_JSON)) as f:
        assert record[SINGLE_RECORD]["clips_csv_before"] == json.load(f)[SINGLE_RECORD]["clips_csv_before"]
    for split in ("train", "test"):
        df = read_clips_csv(os.path.join(aggregate_dir(str(fresh)), CLIPS_CSV[split]))
        assert [clip_kind(row) for row in df.itertuples()] == ["tree"] * 42 + ["pair"] * 56 + ["fast"] * 2
    check_cfg = Config(**{**record["config"], "group_root": str(fresh)})
    assert check_outputs(check_cfg, sample=3, log=None)[1] == []


@needs_checkpoints
def test_add_fast_refusal_and_overwrite(added, tmp_path, monkeypatch):
    root, _, _, record = added
    copy = tmp_path / "AEGIS_C_group"
    shutil.copytree(root, copy)
    with pytest.raises(Refused, match="fast clips exist"):
        add_fast(str(copy), log=None)
    before = output_hashes(str(copy))
    again = add_fast(str(copy), overwrite=True, log=None)
    after = output_hashes(str(copy))
    changed = {rel for rel in before if after.get(rel) != before[rel]}
    assert changed == {os.path.join("test", "0", DATASET_JSON)}  # the same fast clips, byte for byte
    assert again["clips_csv_before"] == record["clips_csv_before"] and again["checks"]["preexisting_unchanged"][
        "status"] == "pass"
    with pytest.raises(Refused, match="not found"):
        add_fast(str(tmp_path / "missing"), log=None)
    # A pre-existing file that changes while the fast clips are added fails the check
    agg = aggregate_dir(str(copy))
    from semantic_prefs import generate_clips
    real = generate_clips.append_clips_csv

    def tamper(path, rows):
        out = real(path, rows)
        with open(os.path.join(agg, LABEL_DIRS["train"], "single", "labels", "preferences_raw.csv"), "a") as f:
            f.write("\n")
        return out
    monkeypatch.setattr(generate_clips, "append_clips_csv", tamper)
    with pytest.raises(ChecksFailed, match="preexisting_unchanged"):
        add_fast(str(copy), overwrite=True, log=None)


@needs_checkpoints
def test_add_fast_overwrite_removes_stale_plus_bfs_files(added, tmp_path, monkeypatch, capsys):
    """--add_fast --overwrite with fast clips that differ from the old ones deletes the plus_bfs label files and
    report built from the old clips (recorded, and the log says to rerun make_pairs --add_missing); add_missing then
    rebuilds them and every pair check passes."""
    root, _, _, _ = added
    copy = tmp_path / "AEGIS_C_group"
    shutil.copytree(root, copy)
    group, agg = str(copy), aggregate_dir(str(copy))
    make_pairs(pairs_config(group), log=None, add_missing=True)
    old = {split: read_labels(label_path(group, split, "all_plus_bfs")) for split in ("train", "test")}
    stems = [f"traj{(10 if split == 'train' else 20) + s}_00_21" for split in ("train", "test") for s in (0, 1)]
    folders = [DATA_DIRS["train"]] * 2 + [DATA_DIRS["test"]] * 2
    actions = {stem: read_npz(os.path.join(agg, folder, stem + ".npz"))["actions"].tolist()
               for stem, folder in zip(stems, folders)}
    real = behaviours.fast_entropy
    monkeypatch.setattr(behaviours, "fast_entropy", lambda seed, split, index, attempt: real(seed + 7, split, index,
                                                                                             attempt))
    lines = []
    record = add_fast(group, overwrite=True, log=lines.append)
    changed = [stem for stem, folder in zip(stems, folders)
               if read_npz(os.path.join(agg, folder, stem + ".npz"))["actions"].tolist() != actions[stem]]
    assert changed  # other shortest solves
    removed = [os.path.join("test", "0", LABEL_DIRS[split], rule) for split in ("train", "test")
               for rule in PLUS_BFS_RULES] + [os.path.join("test", "0", REPORT_PLUS_JSON)]
    assert record["removed_plus_bfs"] == removed and record["check_failures"] == []
    assert record["checks"]["preexisting_unchanged"]["removed_plus_bfs"] == 9  # 8 label files and the report
    assert not any(os.path.exists(os.path.join(group, rel)) for rel in removed)
    assert any("make_pairs --add_missing" in line for line in lines)
    for split in ("train", "test"):
        for rule in RULES:
            assert os.path.isfile(label_path(group, split, rule))  # the base files stay
    report = make_pairs(pairs_config(group), log=None, add_missing=True)
    assert report["written"] == list(PLUS_BFS_RULES) and report["check_failures"] == []
    assert check_pairs(recorded_pairs_config(group), log=None)[1] == []
    new = {split: read_labels(label_path(group, split, "all_plus_bfs")) for split in ("train", "test")}
    assert any(not new[s].equals(old[s]) for s in new)  # built from the new fast clips
    with pytest.raises(Refused, match="9 plus_bfs label outputs"):  # without --overwrite: refused
        add_fast(group, log=None)


@needs_checkpoints
def test_add_fast_cli(base_dataset, tmp_path, capsys):
    root = tmp_path / "AEGIS_C_group"
    shutil.copytree(base_dataset, root)
    main(["--add_fast", "--group_root", str(root)])
    out = capsys.readouterr().out
    assert "check preexisting_unchanged: pass" in out and out.rstrip().endswith("all checks passed")
    assert "train fast clips: 2 of 2 layouts" in out
    with pytest.raises(SystemExit, match="fast clips exist"):
        main(["--add_fast", "--group_root", str(root)])
    for argv in (["--add_fast", "--group_root", str(root), "fps=4"], ["--add_fast", "--check_only"],
                 ["--add_fast", "--preset", "quick", "--group_root", str(root)]):
        with pytest.raises(SystemExit) as e:
            main(argv)
        assert e.value.code == 2
    main(["--check_only", "--group_root", str(root), "--check_sample", "3"])  # the full checks, fast clips included
    out = capsys.readouterr().out
    assert "check train/fast: pass" in out and "check train/single: pass" in out
    assert out.rstrip().endswith("all checks passed")


@needs_checkpoints
def test_add_missing_plus_bfs_rules(added, tmp_path):
    root, _, _, _ = added
    group = str(root)
    copy = tmp_path / "AEGIS_C_group"
    shutil.copytree(root, copy)
    cfg = pairs_config(str(copy))
    assert cfg.rules == ALL_RULES and cfg.include_fast
    with pytest.raises(Refused, match="--overwrite"):
        make_pairs(cfg, log=None)
    hashes = output_hashes(str(copy))
    report = make_pairs(cfg, log=None, add_missing=True)
    after = output_hashes(str(copy))
    assert all(after[rel] == digest for rel, digest in hashes.items())  # base labels and report untouched
    assert report["written"] == list(PLUS_BFS_RULES) and report["check_failures"] == []
    # each plus file: its base file's rows (all but the rule column), then the added pairs. single: 10 train pairs
    # (1 per type) and on test the 28 accepted pairs of the pair clips (14 per layout); single_plus_bfs adds 1 len pair
    # on train (len_quota(10)) and on test the 2 accepted len contrasts, arbitrary_plus_bfs and
    # arbitrary_matched_plus_bfs as many; all_plus_bfs: all's 210 pairs per layout of tree clips, plus 21 with the fast
    sizes = dict(train=dict(single_plus_bfs=11, arbitrary_plus_bfs=11, arbitrary_matched_plus_bfs=11,
                            all_plus_bfs=462),
                 test=dict(single_plus_bfs=30, arbitrary_plus_bfs=30, arbitrary_matched_plus_bfs=30, all_plus_bfs=462))
    for split, rules in sizes.items():
        for rule, n in rules.items():
            df = read_labels(label_path(str(copy), split, rule))
            assert len(df) == n and set(df.rule) == {rule}
            assert report["rules"][split][rule]["pairs"] == n
            own = read_labels(label_path(str(copy), split, base_rule(rule)))
            columns = [c for c in own.columns if c != "rule"]
            assert df[columns].iloc[:len(own)].equals(own[columns])
            assert df.filename.iloc[len(own):].str.contains("_21").all()
            assert not own.filename.str.contains("_21").any()
            # single's rows pair the pair clips, the other rules' and every added pair the tree and fast clips
            pair_rows = [min(tt) >= PAIR_INDEX_BASE for tt in clip_indices(df.filename)]
            assert pair_rows == [base_rule(rule) == "single"] * len(own) + [False] * (n - len(own))
        single = read_labels(label_path(str(copy), split, "single_plus_bfs"))
        assert set(single.type) <= set(PLUS_CONTRAST_TYPES)
        assert (single.type == "len").sum() == (1 if split == "train" else 2)
        assert set(single.reason[single.type == "len"]) == {"length"}
        assert all(sorted(tt) == [0, 21] for tt in clip_indices(single.filename[single.type == "len"]))  # full, fast
    new = set(after) - set(hashes)
    assert new == {os.path.join("test", "0", REPORT_PLUS_JSON)} | {
        os.path.join("test", "0", LABEL_DIRS[split], rule, "labels", "preferences_raw.csv")
        for split in ("train", "test") for rule in PLUS_BFS_RULES}
    with open(os.path.join(aggregate_dir(str(copy)), REPORT_PLUS_JSON)) as f:
        saved = json.load(f)
    assert set(saved["baselines"]) == set(PLUS_BFS_RULES) and saved["fast"]["test"]["clips"] == 2
    assert saved["dataset"]["fast_clips"]["created"] and set(saved["files"]["test"]) == set(PLUS_BFS_RULES)
    assert len([k for k in saved["checks"] if "plus_bfs" in k]) == 16
    with pytest.raises(Refused, match="nothing to add"):
        make_pairs(cfg, log=None, add_missing=True)
    os.remove(label_path(str(copy), "train", "all_plus_bfs"))
    with pytest.raises(Refused, match="one of its two label files"):
        make_pairs(cfg, log=None, add_missing=True)
    os.remove(label_path(str(copy), "test", "all_plus_bfs"))
    with pytest.raises(Refused, match="synth_report_plus_bfs.json exists"):
        make_pairs(cfg, log=None, add_missing=True)
    # --check_only: the rules of both reports
    assert recorded_pairs_config(group).rules == RULES  # fast clips added, but only the base rules' files
    checked = recorded_pairs_config(str(copy))
    assert checked.rules == ALL_RULES and checked.include_fast
    # The same files as make_pairs on a new dataset with fast clips (each rule its own RNG stream)
    fresh = tmp_path / "fresh" / "AEGIS_C_group"
    fresh.mkdir(parents=True)
    generate(quick(fresh, include_fast=True, videos=False), check_sample=1, log=None)
    make_pairs(pairs_config(str(fresh)), log=None)
    for split in ("train", "test"):
        for rule in ALL_RULES:
            if rule != "all_plus_bfs":
                assert sha256_of(label_path(str(fresh), split, rule)) == sha256_of(label_path(str(copy), split, rule))


@needs_checkpoints
def test_plus_bfs_checks_catch_tampering(added, tmp_path):
    root, _, _, _ = added
    copy = tmp_path / "AEGIS_C_group"
    shutil.copytree(root, copy)
    cfg = pairs_config(str(copy))
    make_pairs(cfg, log=None, add_missing=True)
    results, failures = check_pairs(cfg, log=None)
    assert failures == [] and len(results) == 2 + 2 * 2 * 8

    def edit(split, rule, column, value, row=0):
        path = label_path(cfg.group_dir, split, rule)
        df = read_labels(path)
        df.loc[row, column] = value
        df.to_csv(path, index=False)

    edit("train", "all", "filename", "traj10_00_00__traj10_00_21.mp4")             # a base file with a fast clip
    n = len(read_labels(label_path(cfg.group_dir, "test", "arbitrary")))
    edit("test", "arbitrary_plus_bfs", "filename", "traj20_00_00__traj20_00_09.mp4", row=n)  # an added pair: no fast
    df = read_labels(label_path(cfg.group_dir, "test", "single_plus_bfs"))
    edit("test", "single_plus_bfs", "type", "kp", row=int(np.flatnonzero(df.type == "len")[0]))
    path = label_path(cfg.group_dir, "train", "arbitrary_matched_plus_bfs")  # two base rows swapped: same pairs
    df = read_labels(path)
    df.iloc[[0, 1]] = df.iloc[[1, 0]].to_numpy()
    df.to_csv(path, index=False)
    results, failures = check_pairs(cfg, log=None)
    failed = {line.split(":")[0] for line in failures}
    assert {"train/all", "test/arbitrary_plus_bfs", "test/single_plus_bfs", "train/arbitrary_matched_plus_bfs"} <= \
        failed
    assert any("not in the pool" in p for p in results["train/all"]["problems"])
    assert any("an added pair without the fast clip" in p for p in results["test/arbitrary_plus_bfs"]["problems"])
    assert any("not an accepted len contrast" in p for p in results["test/single_plus_bfs"]["problems"])
    assert results["train/arbitrary_matched_plus_bfs"]["problems"] == [
        "the first 10 rows are not arbitrary_matched's file"]


@needs_checkpoints
def test_make_pairs_cli_add_missing(added, tmp_path, capsys):
    root, _, _, _ = added
    copy = tmp_path / "AEGIS_C_group"
    shutil.copytree(root, copy)
    pairs_main(["--add_missing", "--group_root", str(copy)])
    out = capsys.readouterr().out
    assert "report of the plus_bfs rules" in out and out.rstrip().endswith("all checks passed")
    assert "single_plus_bfs br 2" in out and "len 2" in out and "fast clips: train 2 of 2 layouts" in out
    for argv in (["--add_missing", "--overwrite", "--group_root", str(copy)],
                 ["--add_missing", "--check_only", "--group_root", str(copy)]):
        with pytest.raises(SystemExit) as e:
            pairs_main(argv)
        assert e.value.code == 2
    pairs_main(["--check_only", "--group_root", str(copy)])
    assert capsys.readouterr().out.rstrip().endswith("all checks passed")


# --- score_rms and the run script's group names ---------------------------------------------------------------------
def test_group_names():
    from semantic_prefs.score_rms import train_rule
    for rule in ALL_RULES:
        for suffix in ("", "_rm_policy", "_own_mem", "_rm_value_own_mem"):
            group = f"AEGIS_C_synth_{rule}{suffix}"
            assert train_rule(group) == rule
            # train_rm.py's --int_rew_source: every synthetic group is AEGIS (plus_bfs triggers no other variant)
            assert ModelType.get_enum_model_type(group) == ModelType.AEGIS
    with open(os.path.join(os.path.dirname(__file__), "..", "..", "run_synth_rm.sh")) as f:
        script = f.read()
    assert f'ALL_RULES="{" ".join(ALL_RULES)}"' in script


@needs_checkpoints
def test_score_rms_on_plus_bfs_files(added, tmp_path):
    from semantic_prefs.score_rms import score
    from semantic_prefs.tests.test_score_rms import fake_run, per_step
    root, _, _, _ = added
    copy = tmp_path / "AEGIS_C_group"
    shutil.copytree(root, copy)
    make_pairs(pairs_config(str(copy)), log=None, add_missing=True)
    synth_dir, log_dir = aggregate_dir(str(copy)), str(tmp_path / "logs")
    fake_run(log_dir, "AEGIS_C_synth_single_plus_bfs", 0)
    fake_run(log_dir, "AEGIS_C_synth_single", 0, rm_bytes=b"x")
    scores, agg, baselines = score(log_dir, synth_dir, out=str(tmp_path / "out"),
                                   loader=lambda run, env: (per_step(-1), dict(rm_init="none", own_memories=False)),
                                   log=lambda *a: None)
    assert set(scores.train_rule) == {"single_plus_bfs", "single"}
    assert set(scores.loc[scores.split == "test", "file"]) == set(ALL_RULES) | {"pool"}
    assert set(baselines.file) == set(ALL_RULES)
    assert set(baselines.loc[baselines.file == "all_plus_bfs", "fit"]) == {"", *PLUS_BFS_RULES}
    with open(os.path.join(synth_dir, REPORT_PLUS_JSON)) as f:
        plus = json.load(f)
    # -1 per step is "shorter wins" on the plus_bfs files too, and wins every len pair
    for rule in PLUS_BFS_RULES:
        acc = scores[(scores.group == "AEGIS_C_synth_single") & (scores.split == "test") & (scores.file == rule)
                     & (scores.metric == "accuracy") & (scores.breakdown == "overall")].value.iloc[0]
        assert acc == pytest.approx(plus["baselines"][rule]["shorter"]["accuracy"], abs=5e-5)
    lens = scores[(scores.split == "test") & (scores.file == "single_plus_bfs") & (scores.breakdown == "type")
                  & (scores.key == "len")]
    assert len(lens) == 2 and set(lens.value) == {1.0}
    fast_z = scores[(scores.metric == "return_z") & (scores.key == "fast")]
    assert len(fast_z) == 2 and (fast_z.value > 0).all()  # the shortest clips have the highest returns
    # the pool metrics take the held-out pool's family and fast clips (2 x 21 + 2), not its pair clips
    spearman = scores[(scores.split == "test") & (scores.metric == "spearman") & (scores.key == "all")]
    assert len(spearman) == 2 and set(spearman.n) == {44}
