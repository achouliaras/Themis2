"""score_rms on a quick pool generated in tmp_path (2 memory seeds x 1 layout per split, no videos; the pools hold the
family clips and the single pair clips) with stub reward models: a stub paying -1 per step scores exactly as the
report's "shorter wins" (single's pairs, of equal lengths, all tie); a stub paying the pickups gives their events the
expected credit; the re-annotation reproduces the clips CSV; the pool metrics (credit, returns, filler gaps) are those
of the family clips alone (tree_subset); a reward on the idle steps after a failure's behaviour gives each stop
variant its filler gap, and the printed table; a tiny MLPEnsemble gives the same rewards however the clips are batched,
and with own memories the same as RL's step-by-step queries; the run discovery, the training log (kept epoch), the
memory breakdown, the outputs (outside the generator's synth_* outputs), the cache and the CLI."""
import json
import os
import types

import numpy as np
import pandas as pd
import pytest
import torch as th
from gymnasium import spaces
from torch import nn

from semantic_prefs.annotator import EVENTS
from semantic_prefs.behaviours import INTENDED, PAIR_VARIANTS
from semantic_prefs.config import ALL_VARIANTS, PAIR_INDEX_BASE, VARIANTS, Config
from semantic_prefs.generate_clips import generate
from semantic_prefs.make_pairs import make_pairs, pairs_config
from semantic_prefs.pairing import CATEGORIES, LABEL_CSV, LABEL_DIRS, REPORT_JSON, read_labels
from semantic_prefs.score_rms import (GROUP_PREFIX, OUT_NAME, ROW_KEYS, TRAIN_LOG, TRAINING, Pool, Run, aggregate,
                                      cached_rewards, clip_rewards, credit_metrics, filler_metrics, find_runs,
                                      load_pool, main, pair_memory_seeds, pair_metrics, pair_returns, pool_digest,
                                      pool_events, return_metrics, score, score_run, summary_tables, train_rule,
                                      training_log, tree_subset)
from semantic_prefs.writer import PREFIX, aggregate_dir, existing_outputs
from src.algo.common_models.cnns import BatchNormCnnFeaturesExtractor
from src.algo.reward_models.mlp_ensemble import MLPEnsemble
from xplain_rm.common.env_utils import ACTIONS

pytestmark = pytest.mark.skipif(not all(os.path.isfile(Config().checkpoint_path(s)) for s in (0, 1)),
                                reason="needs the group C pretraining checkpoints")
ENV_DIR = os.path.join("MiniGrid-BlockedUnlockPickup-v0", "PPO")
STOPS = tuple(v for v in VARIANTS if not INTENDED[v][0])  # the failure variants, which idle after their behaviour
FILLER_TABLE = "Idle steps after a failure's behaviour minus its steps before"  # the printed filler gap table


class StubRM:
    """r_hat(obs, actions, mems) = reward(actions); never own memories. `calls` counts the r_hat calls."""

    own_memories = False

    def __init__(self, reward):
        self.reward, self.calls = reward, 0

    def r_hat(self, obs, actions, mems):
        self.calls += 1
        assert len(obs) == len(actions) == len(mems) and mems.shape[1:] == (1, 64)
        return self.reward(actions).float()


def per_step(value):
    return StubRM(lambda a: th.full((len(a),), float(value)))


def pickups():
    return StubRM(lambda a: (a == ACTIONS["pickup"]).double())


def idle_rewards(starts, lengths, value):
    """Per-step rewards of clips: `value` on the idle steps after the behaviour (from filler_start on), 0 elsewhere."""
    return [np.where(np.arange(t) >= (t if pd.isna(f) else f), float(value), 0.0) for f, t in zip(starts, lengths)]


def idle_variants(clips, lengths):
    """The family variants (VARIANTS order) with a clip whose idle steps start after at least one step and before its
    end (0 < filler_start < T): the ones filler_metrics reports."""
    found = {v for v, f, t in zip(clips["variant"], clips["filler_start"], lengths) if not pd.isna(f) and 0 < f < t}
    return [v for v in VARIANTS if v in found]


@pytest.fixture(scope="module")
def synth_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("pools") / "AEGIS_C_group"
    root.mkdir()
    generate(Config.from_preset("quick", group_root=str(root), videos=False), check_sample=2, log=None)
    make_pairs(pairs_config(str(root)), log=None)
    return aggregate_dir(str(root))


@pytest.fixture(scope="module")
def pools(synth_dir):
    return {split: load_pool(synth_dir, split) for split in ("train", "test")}


@pytest.fixture(scope="module")
def report(synth_dir):
    with open(os.path.join(synth_dir, REPORT_JSON)) as f:
        return json.load(f)


def test_train_rule():
    assert train_rule("AEGIS_C_synth_single") == "single"
    assert train_rule("AEGIS_C_synth_arbitrary") == "arbitrary"
    assert train_rule("AEGIS_C_synth_arbitrary_matched_rm_policy_own_mem") == "arbitrary_matched"
    assert train_rule("AEGIS_C_synth_arbitrary_own_mem") == "arbitrary"
    assert train_rule("AEGIS_C_synth_all") == "all"
    for bad in ("AEGIS_C_rm_control", "AEGIS_C_synth_singles", "AEGIS_C_synth_"):
        with pytest.raises(ValueError):
            train_rule(bad)


def test_minus_one_per_step_is_shorter_wins(synth_dir, pools, report):
    # R = -length, so the RM predicts "shorter wins" exactly, ties included
    test = pools["test"]
    returns = np.array([r.sum() for r in clip_rewards(per_step(-1), test, batch_clips=5)])
    assert np.array_equal(returns, -test.lengths)
    assert "single" in report["baselines"]
    for rule, baselines in report["baselines"].items():
        labels = read_labels(os.path.join(synth_dir, LABEL_DIRS["test"], rule, LABEL_CSV))
        rows = {(m, b, k): (v, n) for m, b, k, v, n in
                pair_metrics(labels, *pair_returns(labels, dict(zip(test.files, returns))))}
        shorter = baselines["shorter"]
        assert rows["accuracy", "overall", ""] == (pytest.approx(shorter["accuracy"], abs=5e-5), shorter["pairs"])
        # The length-decisive pairs, in a file that has any (the row is left out otherwise)
        decisive = shorter["length_decisive"]
        if decisive["pairs"]:
            assert rows["accuracy", "length_decisive", ""] == (pytest.approx(decisive["accuracy"], abs=5e-5),
                                                               decisive["pairs"])
        else:
            assert ("accuracy", "length_decisive", "") not in rows and decisive["accuracy"] is None
        tied = (labels["length_a"] == labels["length_b"]).to_numpy()
        if rule == "single":
            # A single pair's clips end at the same step (pair-first, cut at the 'with' clip's event): -1 per step
            # ties every pair, as "shorter wins" does
            assert tied.all() and decisive["pairs"] == 0 and rows["accuracy", "overall", ""][0] == 0.5
        for cat in CATEGORIES:
            c = shorter["categories"][cat]
            assert rows.get(("accuracy", "category", cat), (None, 0))[1] == c["pairs"]
            if c["pairs"]:
                assert rows["accuracy", "category", cat][0] == pytest.approx(c["accuracy"], abs=5e-5)
        assert sum(n for (m, b, _), (_, n) in rows.items() if m == "accuracy" and b == "category") == shorter["pairs"]
        equal = (labels["label"] == "Equal").sum()
        if equal:
            # Equal pairs are equal-length failures or tied successes: no return gap (0 / 0 when no pair has one:
            # single's controls)
            gap, n = rows["equal_gap", "overall", ""]
            assert n == equal and (np.isnan(gap) if tied.all() else gap == 0.0)
        # bce of sigmoid(R_B - R_A), here (length_a - length_b), against P(B preferred)
        d = (labels["length_a"] - labels["length_b"]).to_numpy(float)
        y = labels["label"].map(dict(Left=0.0, Right=1.0, Equal=0.5)).to_numpy()
        assert rows["bce", "overall", ""][0] == pytest.approx(np.mean(np.logaddexp(0, d) - y * d))


def test_pair_metrics_ties_and_labels():
    labels = pd.DataFrame(dict(label=["Left", "Right", "Right", "Equal"], length_a=[100] * 4, length_b=[100] * 4,
                               category=["FF"] * 4, reason=["score", "score", "score", "equal"],
                               type=["br", "br", "kp", ""], n_diff_events=[1, 1, 1, 0]))
    r_a, r_b = np.array([1.0, 0.0, 2.0, 1.0]), np.array([0.0, 1.0, 2.0, 3.0])
    rows = {(m, b, k): (v, n) for m, b, k, v, n in pair_metrics(labels, r_a, r_b)}
    assert rows["accuracy", "overall", ""] == (pytest.approx(2.5 / 3), 3)  # the tie scores 0.5
    assert rows["accuracy", "type", "br"] == (1.0, 2) and rows["accuracy", "type", "kp"] == (0.5, 1)
    assert ("accuracy", "length_decisive", "") not in rows and ("accuracy", "n_diff_events", "0") not in rows
    assert rows["equal_gap", "overall", ""] == (pytest.approx(2.0 / (2 / 3)), 1)
    assert ("accuracy", "memory", "matched") not in rows  # only with `matched`
    rows = {(m, b, k): (v, n) for m, b, k, v, n in pair_metrics(labels, r_a, r_b, [True, False, True, True])}
    assert rows["accuracy", "memory", "matched"] == (0.75, 2) and rows["accuracy", "memory", "foreign"] == (1.0, 1)
    with pytest.raises(ValueError, match="Left, Right or Equal"):
        pair_metrics(labels.assign(label=["Left", "Right", "Right", "Tie"]), r_a, r_b)
    with pytest.raises(ValueError, match="not in the pool"):
        pair_returns(pd.DataFrame(dict(filename=["x__y.mp4"])), {"x": 1.0})


def test_equal_gap_per_type():
    # single's control designs: the Equal pairs of a type against its decisive pairs, next to the overall gap
    labels = pd.DataFrame(dict(label=["Left", "Equal", "Right", "Equal", "Left"], length_a=[9] * 5, length_b=[9] * 5,
                               category=["FF"] * 5, reason=["score", "equal", "score", "equal", "score"],
                               type=["dk", "dk", "cd", "cd", "br"], n_diff_events=[1, 0, 1, 0, 1]))
    r_a, r_b = np.array([2.0, 0.0, 0.0, 0.0, 1.0]), np.array([0.0, 1.0, 4.0, 0.5, 0.0])
    rows = {(m, b, k): (v, n) for m, b, k, v, n in pair_metrics(labels, r_a, r_b)}
    assert rows["equal_gap", "type", "dk"] == (pytest.approx(1.0 / 2.0), 1)
    assert rows["equal_gap", "type", "cd"] == (pytest.approx(0.5 / 4.0), 1)
    assert ("equal_gap", "type", "br") not in rows  # no Equal pair
    assert rows["equal_gap", "overall", ""] == (pytest.approx(0.75 / (7.0 / 3)), 2)


def test_cache_key_has_the_clips_contents(tmp_path):
    # The reward cache is reused only for the same RM file and the same clips: names, lengths and contents (a pair
    # clip regenerated under another branch rule keeps its name and length)
    obs, mems = [np.zeros((2, 3, 7, 7), np.uint8)] * 2, [np.zeros((2, 1, 64), np.float32)] * 2
    clips = pd.DataFrame(dict(file=["a", "b"]))
    pool = Pool("test", clips, obs, [np.array([0, 1]), np.array([2, 3])], mems,
                pool_digest(obs, [np.array([0, 1]), np.array([2, 3])], mems))
    calls = []

    def compute():
        calls.append(1)
        return [np.array([1.0, 2.0]), np.array([3.0, 4.0])]
    path = str(tmp_path / "rewards.npz")
    first = cached_rewards(path, "md5", pool, compute)
    again = cached_rewards(path, "md5", pool, compute)
    assert len(calls) == 1 and all(np.array_equal(x, y) for x, y in zip(first, again))
    other_actions = [np.array([0, 1]), np.array([2, 4])]
    other = Pool("test", clips, obs, other_actions, mems, pool_digest(obs, other_actions, mems))
    assert other.digest != pool.digest
    cached_rewards(path, "md5", other, compute)
    assert len(calls) == 2  # same files and lengths, other contents: recomputed
    cached_rewards(path, "other md5", other, compute)
    assert len(calls) == 3


def test_pair_memory_seeds(synth_dir, pools):
    test = pools["test"]
    labels = read_labels(os.path.join(synth_dir, LABEL_DIRS["test"], "all", LABEL_CSV))
    seeds = pair_memory_seeds(labels, test.clips)
    a = labels["filename"].str.split("__").str[0]
    assert np.array_equal(seeds, a.map(dict(zip(test.files, test.clips["memory_seed"]))).to_numpy())
    assert set(seeds) == {0, 1}
    # Pairs across memory seeds are refused
    other = test.clips.assign(memory_seed=np.where(test.clips["file"] == a.iloc[0], 7, test.clips["memory_seed"]))
    with pytest.raises(ValueError, match="different memory seeds"):
        pair_memory_seeds(labels, other)


def write_train_log(run_dir, trainings):
    """rm_train.csv with the trainings (lists of (train loss, val loss) per epoch) appended one after another."""
    rows = [dict(**{"time/total_timesteps": 462848, "time/epochs": e + 1, "train/loss": t, "val/loss": v})
            for losses in trainings for e, (t, v) in enumerate(losses)]
    pd.DataFrame(rows).to_csv(os.path.join(run_dir, TRAIN_LOG), index=False)


def test_training_log(tmp_path):
    assert training_log(str(tmp_path)) is None
    # Two trainings appended: the last one counts; the first lowest validation loss is kept (as the trainer)
    write_train_log(str(tmp_path), [[(1.0, 0.1), (0.5, 0.2)],
                                    [(1.2, 0.7), (0.6, 0.5), (0.3, 0.5), (0.1, float("nan")), (0.05, 0.9)]])
    assert training_log(str(tmp_path)) == dict(kept_epoch=2, epochs=5, kept_val_loss=0.5, kept_train_loss=0.6,
                                               final_train_loss=0.05)


def test_events_and_credit(pools):
    test = pools["test"]
    events = pool_events(test)  # the whole pool: the pair clips, cut at their event, replay as their CSV rows too
    for e in EVENTS:
        clips, steps = events[e]
        assert len(clips) == test.clips[f"count_{e}"].sum()
        assert (steps < test.lengths[clips]).all()
    rewards = clip_rewards(pickups(), test)
    flat = np.concatenate(rewards)
    rows = {(m, k): (v, n) for m, b, k, v, n in credit_metrics(rewards, events) if b == "event"}
    stats = {b: (v, n) for m, b, k, v, n in credit_metrics(rewards, events) if m == "step_reward"}
    assert stats == dict(mean=(pytest.approx(flat.mean()), len(flat)), std=(pytest.approx(flat.std()), len(flat)))
    for e in ("key_picked", "ball_removed", "ball_picked"):  # these fire on pickups, which earn 1
        assert rows["credit", e] == (pytest.approx(1.0 - flat.mean()), len(events[e][0]))
        assert rows["credit_z", e][0] == pytest.approx((1.0 - flat.mean()) / flat.std())
    # The step after a key pickup: by hand
    clips, steps = events["key_picked"]
    after = [rewards[c][t + 1] for c, t in zip(clips, steps) if t + 1 < len(rewards[c])]
    assert rows["credit_next", "key_picked"] == (pytest.approx(np.mean(after) - flat.mean()), len(after))
    assert rows["credit", "door_opened"][0] == pytest.approx(-flat.mean())  # toggles earn nothing
    # A replay that does not reproduce the CSV is refused
    bad = types.SimpleNamespace(clips=test.clips.assign(count_key_picked=test.clips["count_key_picked"] + 1),
                                actions=test.actions)
    with pytest.raises(ValueError, match="does not reproduce"):
        pool_events(bad)


def test_tree_subset(pools):
    # The family clips (0-20) and the fast clip (21) in pool order, wherever the pair clips (22-49) sit: generate_clips
    # writes the family rows, then the pair rows, then the fast rows
    index = [0, 20, 22, 49, 21, 1]
    stub = Pool("test", pd.DataFrame(dict(file=[f"c{i}" for i in range(6)], clip_index=index)),
                [np.full((1, 3, 7, 7), i, np.uint8) for i in range(6)], [np.full(1, i) for i in range(6)],
                [np.full((1, 1, 64), i, np.float32) for i in range(6)])
    tree, keep = tree_subset(stub)
    assert keep.tolist() == [0, 1, 4, 5] and tree.split == "test"
    assert tree.files == ["c0", "c1", "c4", "c5"] and tree.clips.index.tolist() == [0, 1, 2, 3]
    assert [int(x.flat[0]) for x in tree.obs] == [int(x[0]) for x in tree.actions] == [0, 1, 4, 5]
    assert [int(x.flat[0]) for x in tree.mems] == [0, 1, 4, 5]
    # The quick test pool: its family clips, then its pair clips
    test = pools["test"]
    index = test.clips["clip_index"].to_numpy()
    tree, keep = tree_subset(test)
    assert keep.tolist() == [i for i, c in enumerate(index) if c < PAIR_INDEX_BASE] and len(keep) < len(index)
    pd.testing.assert_frame_equal(tree.clips, test.clips.iloc[keep].reset_index(drop=True))
    assert all(tree.obs[j] is test.obs[i] and tree.actions[j] is test.actions[i] and tree.mems[j] is test.mems[i]
               for j, i in enumerate(keep))
    assert set(tree.clips["variant"]) <= set(ALL_VARIANTS)
    assert set(test.clips.loc[index >= PAIR_INDEX_BASE, "variant"]) <= set(PAIR_VARIANTS)


def test_pool_metrics_ignore_pair_clips(pools, tmp_path):
    # score_run's pool metrics (credit, return_z, spearman, filler_gap_z) are those of the family clips alone, their
    # rewards taken at their indices in the pool: the pair clips, cut at their event, count through single's file only
    test = pools["test"]
    tree, _ = tree_subset(test)
    events = pool_events(tree)
    run = Run("AEGIS_C_synth_single", "single", 0, str(tmp_path), "rm.zip", "policy.zip")  # no rm_train.csv
    rows = score_run(run, pickups(), "md5", {"test": test}, events, {}, str(tmp_path / "out"))
    assert {r[3:5] for r in rows} == {("test", "pool")}  # no label file, no training log
    got = {r[5:8]: r[8:] for r in rows}
    rewards = clip_rewards(pickups(), tree)
    returns = np.array([r.sum() for r in rewards])
    expected = (credit_metrics(rewards, events) + return_metrics(returns, tree.clips)
                + filler_metrics(rewards, tree.clips))
    assert sorted(got) == sorted((m, b, k) for m, b, k, _, _ in expected)
    for m, b, k, v, n in expected:
        assert got[m, b, k] == (pytest.approx(v, nan_ok=True), n)
    # None of the pair clips' steps, events, returns or idle steps
    assert got["step_reward", "mean", ""][1] == tree.lengths.sum() < test.lengths.sum()
    count = lambda clips: clips["count_key_picked"].sum()
    assert got["credit", "event", "key_picked"][1] == count(tree.clips) < count(test.clips)
    assert got["spearman", "score", "all"][1] == len(tree.clips) < len(test.clips)
    assert {k for m, _, k in got if m == "filler_gap_z"} == set(idle_variants(tree.clips, tree.lengths))


def test_filler_metrics():
    # One clip per family variant, 20 steps: each stop variant idles from step 10 (stop2 has a second clip, idling
    # from step 15), the successes never. stop0 idles from step 0 and stop5 from step 20 (no steps before, no idle
    # steps): no row. A pair clip's idle steps are no family variant's: no row either.
    starts = {v: 10 for v in STOPS} | {"stop0": 0, "stop5": 20}
    clips = pd.DataFrame(dict(variant=list(VARIANTS) + ["stop2", PAIR_VARIANTS[0]],
                              filler_start=pd.array([starts.get(v) for v in VARIANTS] + [15, 5], dtype="Int64")))
    lengths = [20] * len(clips)
    expected = [v for v in STOPS if v not in ("stop0", "stop5")]
    assert idle_variants(clips, lengths) == expected
    z = 1 / np.concatenate(idle_rewards(clips["filler_start"], lengths, 1)).std()
    gaps = {}  # the rows of a group's run, below
    for sign, rule in ((1, "single"), (-1, "all")):
        # sign on the idle steps, 0 elsewhere: idling pays sign more per step, sign / std in step-reward stds
        rows = filler_metrics(idle_rewards(clips["filler_start"], lengths, sign), clips)
        assert [r[:3] for r in rows] == [("filler_gap_z", "variant", v) for v in expected]
        assert all(np.sign(r[3]) == sign and r[3] == pytest.approx(sign * z) for r in rows)
        assert [r[4] for r in rows] == [2 if v == "stop2" else 1 for v in expected]
        gaps[GROUP_PREFIX + rule] = rows
    # The steps of a variant's clips are pooled: stop2's idle steps average (10 x 1 + 5 x 4) / 15 = 2, its steps
    # before (10 x 0 + 15 x 1) / 25 = 0.6
    rewards = idle_rewards(clips["filler_start"], lengths, 1)
    rewards[len(VARIANTS)] = np.where(np.arange(20) >= 15, 4.0, 1.0)
    gap = dict((r[2], r[3]) for r in filler_metrics(rewards, clips))["stop2"]
    assert gap == pytest.approx(1.4 / np.concatenate(rewards).std())
    # No step-reward spread (a constant reward, exactly representable so the std is exactly 0): no z, the rows kept
    rows = filler_metrics([np.full(20, 0.5)] * len(clips), clips)
    assert [r[2] for r in rows] == expected and all(np.isnan(r[3]) for r in rows)
    # The printed table: a row per variant, a column per group (the mean over its seeds, here one)
    rows = [(group, train_rule(group), 0, "test", "pool", *row) for group, metrics in gaps.items() for row in metrics]
    rows += [(group, train_rule(group), 0, "test", "pool", "step_reward", "mean", "", 0.0, 20) for group in gaps]
    scores = pd.DataFrame(rows, columns=list(ROW_KEYS) + ["value", "n"])
    no_baselines = pd.DataFrame(columns=["baseline", "fit", "file", "breakdown", "key", "value", "n"])
    parts = summary_tables(aggregate(scores), no_baselines).split("\n\n")
    table = next(p for p in parts if p.startswith(FILLER_TABLE)).split("\n")
    assert table[1].split() == ["variant", "single", "all"] and set(table[2]) <= {"-", " "}
    assert [line.split() for line in table[3:]] == [[v, f"{z:.3f}", f"{-z:.3f}"] for v in expected]
    # Without filler gaps, no table
    plain = summary_tables(aggregate(scores[scores["metric"] != "filler_gap_z"]), no_baselines)
    assert "Standardised return per variant" in plain and FILLER_TABLE not in plain


def test_filler_metrics_on_the_pools(pools):
    # A reward of +1 (-1) on the idle steps after a failure's behaviour and 0 elsewhere: a positive (negative) filler
    # gap for each stop variant with such steps, +1 (-1) over the step-reward std
    for split, pool in pools.items():
        tree, _ = tree_subset(pool)
        expected = idle_variants(tree.clips, tree.lengths)
        assert expected and set(expected) <= set(STOPS)
        for sign in (1, -1):
            rewards = idle_rewards(tree.clips["filler_start"], tree.lengths, sign)
            rows = filler_metrics(rewards, tree.clips)
            assert [r[2] for r in rows] == expected, split
            z = sign / np.concatenate(rewards).std()
            assert all(np.sign(r[3]) == sign and r[3] == pytest.approx(z) for r in rows), split
            idle = [v for v, f, t in zip(tree.clips["variant"], tree.clips["filler_start"], tree.lengths)
                    if not pd.isna(f) and 0 < f < t]
            assert [r[4] for r in rows] == [idle.count(v) for v in expected]


def tiny_ensemble(own_memories, transition=False):
    th.manual_seed(0)
    rm = MLPEnsemble(spaces.Box(0, 255, (3, 7, 7), np.uint8), spaces.Discrete(7), optimizer_kwargs=dict(eps=1e-5),
                     model_cnn_features_extractor_class=BatchNormCnnFeaturesExtractor,
                     model_cnn_features_extractor_kwargs=dict(features_dim=64, activation_fn=nn.ReLU, model_type=0),
                     model_features_dim=64, model_latents_dim=16, use_model_rnn=1, ensemble_size=2,
                     own_memories=own_memories, transition=transition)
    rm.train()
    with th.no_grad():  # BatchNorm statistics other than the initial ones
        for _ in range(3):
            obs = th.rand(32, 3, 7, 7) * 255
            rm.r_hat(obs, th.randint(0, 7, (32,)), th.randn(32, 1, 64), next_obs=obs.flip(0))
        if transition:  # Transition weights as after training (they start at zero)
            for member in rm.ensemble_nn:
                member.transition_nn.weight.normal_(0.0, 0.3)
    return rm.eval()


@pytest.mark.parametrize("own_memories", [False, True])
def test_tiny_rm_batching(pools, own_memories):
    test = pools["test"]
    rm = tiny_ensemble(own_memories)
    one, many = clip_rewards(rm, test, batch_clips=1), clip_rewards(rm, test, batch_clips=13)
    assert [len(r) for r in one] == list(test.lengths)
    for a, b in zip(one, many):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)
    with th.no_grad():
        for i in (0, 1, len(test.actions) - 1):
            obs = th.as_tensor(test.obs[i])
            acts = th.as_tensor(test.actions[i])
            if own_memories:
                # RL's query: one step at a time, the RM's memories carried from zero
                mems, steps = rm.init_memories(1, th.device("cpu")), []
                for t in range(len(acts)):
                    r, mems = rm.r_hat_and_memories(obs[t:t + 1], acts[t:t + 1], mems)
                    steps.append(float(r))
                expected = np.array(steps)
            else:
                expected = rm.r_hat(obs, acts, th.as_tensor(test.mems[i])).double().numpy()
            np.testing.assert_allclose(one[i], expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("own_memories", [False, True])
def test_tiny_transition_rm_reads_the_next_observations(pools, own_memories):
    # As in training: the stored next observations, except after a success (the next layout's reset observation)
    test = pools["test"]
    rm = tiny_ensemble(own_memories, transition=True)
    one, many = clip_rewards(rm, test, batch_clips=1), clip_rewards(rm, test, batch_clips=13)
    for a, b in zip(one, many):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)
    successes = test.clips["success"].to_numpy(bool)
    assert successes.any() and (~successes).any()
    for i in range(len(test.actions)):
        np.testing.assert_array_equal(test.next_obs[i][:-1], test.obs[i][1:])
        assert test.next_valid[i][:-1].all() and test.next_valid[i][-1] == (not successes[i])
    with th.no_grad():
        for i in (0, 1, int(np.flatnonzero(successes)[0]), len(test.actions) - 1):
            obs, acts = th.as_tensor(test.obs[i]), th.as_tensor(test.actions[i])
            next_obs, valid = th.as_tensor(test.next_obs[i]), th.as_tensor(test.next_valid[i])
            if own_memories:
                mems, steps = rm.init_memories(1, th.device("cpu")), []
                for t in range(len(acts)):
                    r, mems = rm.r_hat_and_memories(obs[t:t + 1], acts[t:t + 1], mems, next_obs=next_obs[t:t + 1],
                                                    next_valid=valid[t:t + 1])
                    steps.append(float(r))
                expected = np.array(steps)
            else:
                expected = rm.r_hat(obs, acts, th.as_tensor(test.mems[i]), next_obs=next_obs,
                                    next_valid=valid).double().numpy()
            np.testing.assert_allclose(one[i], expected, rtol=1e-5, atol=1e-6)
    # The subset of the family clips keeps their next observations
    tree, keep = tree_subset(test)
    assert all(np.array_equal(tree.next_obs[j], test.next_obs[i]) for j, i in enumerate(keep))


def fake_run(log_dir, group, seed, rm_bytes=b"rm", steps=(462848,)):
    run_dir = os.path.join(log_dir, ENV_DIR, group, "RM_TEST", str(seed))
    os.makedirs(os.path.join(run_dir, "reward_models"))
    with open(os.path.join(run_dir, "pretrain_model_462848.zip"), "wb") as f:
        f.write(b"policy")
    for step in steps:
        with open(os.path.join(run_dir, "reward_models", f"reward_model_step_{step}.zip"), "wb") as f:
            f.write(rm_bytes + str(step).encode())
    return run_dir


def test_find_runs(tmp_path):
    log_dir = str(tmp_path)
    fake_run(log_dir, "AEGIS_C_synth_single", 0, steps=(9, 462848, 10))
    fake_run(log_dir, "AEGIS_C_synth_arbitrary_own_mem", 3)
    fake_run(log_dir, "AEGIS_C_synth_singles", 0)                                         # names no rule
    os.makedirs(os.path.join(log_dir, ENV_DIR, "AEGIS_C_synth_single", "RM_TEST", "1"))  # no reward model yet
    os.makedirs(os.path.join(log_dir, ENV_DIR, "AEGIS_C_rm_control", "RM_TEST", "0"))   # not a synth group
    logged = []
    runs = find_runs(log_dir, log=logged.append)
    assert [(r.group, r.train_rule, r.seed) for r in runs] == [("AEGIS_C_synth_arbitrary_own_mem", "arbitrary", 3),
                                                               ("AEGIS_C_synth_single", "single", 0)]
    assert len(logged) == 1 and "skipping AEGIS_C_synth_singles" in logged[0]
    with pytest.raises(ValueError, match="names no rule"):  # named explicitly: an error
        find_runs(log_dir, ["AEGIS_C_synth_singles"])
    assert runs[1].rm_path.endswith("reward_model_step_462848.zip")  # the highest step, not the newest file
    assert [r.seed for r in find_runs(log_dir, ["AEGIS_C_synth_single"], [0, 1, 2])] == [0]
    assert find_runs(str(tmp_path / "nothing")) == []


def test_score_outputs_and_cache(synth_dir, pools, tmp_path, capsys):
    log_dir, out = str(tmp_path / "logs"), str(tmp_path / "scores")
    # Two seeds of a single group (-1 per step, plus pickups for seed 1) and one seed of an all group
    stubs = {("AEGIS_C_synth_single", 0): lambda: per_step(-1),
             ("AEGIS_C_synth_single", 1): lambda: StubRM(lambda a: (a == ACTIONS["pickup"]).double() - 1),
             ("AEGIS_C_synth_all", 0): pickups}
    for i, (group, seed) in enumerate(stubs):
        run_dir = fake_run(log_dir, group, seed, rm_bytes=bytes([i]))
        if group == "AEGIS_C_synth_single":  # seed 0 kept epoch 1, seed 1 epoch 3; the all run has no log
            write_train_log(run_dir, [[(1.0, 0.5), (0.4, 0.6), (0.2, 0.7)] if seed == 0 else
                                      [(1.0, 0.9), (0.4, 0.6), (0.2, 0.5)]])
    made = []

    def loader(run, env):
        made.append(stubs[run.group, run.seed]())
        return made[-1], dict(rm_init="none", own_memories=False)

    scores, agg, baselines = score(log_dir, synth_dir, out=out, loader=loader, log=print)
    printed = capsys.readouterr().out
    assert all(rm.calls > 0 for rm in made)
    assert set(os.listdir(out)) == {"scores.csv", "baselines.csv", "summary.json", "cache"}
    saved = pd.read_csv(os.path.join(out, "scores.csv"), keep_default_na=False)
    assert tuple(saved.columns) == ROW_KEYS + ("value", "n") and len(saved) == len(scores)
    files = {(s, f) for s, f in zip(scores["split"], scores["file"])}
    assert files == {("test", r) for r in ("single", "arbitrary", "arbitrary_matched", "all", "pool")} | {
        ("train", "single"), ("train", "all")}
    # The fit is on the group's own train file only
    assert set(scores.loc[scores["split"] == "train", ["group", "file"]].itertuples(index=False, name=None)) == {
        ("AEGIS_C_synth_single", "single"), ("AEGIS_C_synth_all", "all")}
    with open(os.path.join(out, "summary.json")) as f:
        summary = json.load(f)
    assert summary["groups"]["AEGIS_C_synth_single"]["seeds"] == [0, 1] and len(summary["runs"]) == 3
    acc = agg[(agg["group"] == "AEGIS_C_synth_single") & (agg["split"] == "test") & (agg["file"] == "single")
              & (agg["metric"] == "accuracy") & (agg["breakdown"] == "overall")].iloc[0]
    per_seed = scores[(scores["group"] == "AEGIS_C_synth_single") & (scores["split"] == "test")
                      & (scores["file"] == "single") & (scores["metric"] == "accuracy")
                      & (scores["breakdown"] == "overall")]["value"]
    assert acc["n_seeds"] == 2 and acc["mean"] == pytest.approx(per_seed.mean())
    assert acc["ci95"] == pytest.approx(12.706 * per_seed.std() / np.sqrt(2), rel=1e-3)
    # The baselines of every test file, the Bradley-Terry ones of 'all' also fitted on each rule
    assert set(baselines["file"]) == {"single", "arbitrary", "arbitrary_matched", "all"}
    assert set(baselines.loc[baselines["file"] == "all", "fit"]) == {"", "single", "arbitrary", "arbitrary_matched",
                                                                      "all"}
    # single's pairs have equal lengths: none of them is length-decisive
    assert set(baselines.loc[(baselines["file"] == "single") & (baselines["breakdown"] == "length_decisive"),
                             "n"]) == {0}
    for header in ("Training (rm_train.csv)", "Held-out 'single'", "Held-out 'all'", "by memory", "per type",
                   "Milestone credit", "per variant", FILLER_TABLE):
        assert header in printed
    # The pool metrics of every run are those of the family clips alone (score's events: pool_events of tree_subset)
    tree, _ = tree_subset(pools["test"])
    pool_rows = scores[(scores["split"] == "test") & (scores["file"] == "pool")]
    assert set(pool_rows.loc[pool_rows["metric"] == "step_reward", "n"]) == {tree.lengths.sum()}
    for _, g in pool_rows.groupby(["group", "seed"]):
        assert len(g.loc[g["metric"] == "step_reward"]) == 2
        assert set(g.loc[g["metric"] == "credit", "key"]) == {e for e in EVENTS if tree.clips[f"count_{e}"].any()}
        assert set(g.loc[g["metric"] == "return_z", "key"]) == set(tree.clips["variant"])
        assert set(g.loc[g["metric"] == "filler_gap_z", "key"]) == set(idle_variants(tree.clips, tree.lengths))
    # The training log: kept epochs, in the scores and the summary, with a warning for epochs 1-2
    training = scores[scores["metric"] == "training"]
    kept = training[training["breakdown"] == "kept_epoch"]
    assert dict(zip(kept["seed"], kept["value"])) == {0: 1.0, 1: 3.0} and set(kept["group"]) == {"AEGIS_C_synth_single"}
    assert set(training["breakdown"]) == set(TRAINING) and set(training["split"]) == {"train"}
    assert [r["training"] and r["training"]["kept_epoch"] for r in summary["runs"]] == [None, 1, 3]
    assert "WARNING: 1 of 3 reward models kept the weights of epoch 1 or 2" in printed
    assert "AEGIS_C_synth_single seed 0" not in printed.split("WARNING")[1] and "single seed 0" in printed
    assert "1 reward models have no rm_train.csv" in printed
    # The memory breakdown: matched + foreign = overall, matched the pairs of the run seed's memory seed
    test_clips = pd.read_csv(os.path.join(synth_dir, "synth_test_clips.csv"))
    for (group, seed), g in scores[(scores["split"] == "test") & (scores["file"] == "all")
                                   & (scores["metric"] == "accuracy")].groupby(["group", "seed"]):
        n = {(b, k): n for b, k, n in zip(g["breakdown"], g["key"], g["n"])}
        assert n["memory", "matched"] + n["memory", "foreign"] == n["overall", ""]
        labels = read_labels(os.path.join(synth_dir, LABEL_DIRS["test"], "all", LABEL_CSV))
        decisive = (labels["label"] != "Equal").to_numpy()
        assert n["memory", "matched"] == ((pair_memory_seeds(labels, test_clips) == seed) & decisive).sum()
    # A second run reads the cached rewards (the stubs are not called); a changed reward model file is rescored
    made.clear()
    again, _, _ = score(log_dir, synth_dir, out=out, loader=loader, log=lambda *a: None)
    assert all(rm.calls == 0 for rm in made)
    pd.testing.assert_frame_equal(again, scores)
    with open(find_runs(log_dir, ["AEGIS_C_synth_all"])[0].rm_path, "ab") as f:
        f.write(b"retrained")
    made.clear()
    score(log_dir, synth_dir, out=out, loader=loader, log=lambda *a: None)
    assert [rm.calls > 0 for rm in made] == [True, False, False]  # all, then single seeds 0 and 1


def test_default_out_is_not_a_generator_output(synth_dir, tmp_path):
    # The default output folder is in test/0 but not synth_*: generate_clips neither counts nor deletes it
    assert not OUT_NAME.startswith(PREFIX)
    log_dir = str(tmp_path / "logs")
    fake_run(log_dir, "AEGIS_C_synth_single", 0)
    group_root = os.path.dirname(os.path.dirname(synth_dir))
    before = existing_outputs(group_root)
    score(log_dir, synth_dir, loader=lambda run, env: (per_step(-1), {}), log=lambda *a: None)
    assert os.path.isfile(os.path.join(synth_dir, OUT_NAME, "scores.csv"))
    assert existing_outputs(group_root) == before


def test_cli(synth_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")  # main() sets it; restored after the test
    with pytest.raises(SystemExit) as e:
        main(["--synth_dir", synth_dir, "--groups", "AEGIS_C_rm_control"])
    assert e.value.code == 2
    with pytest.raises(SystemExit, match="no reward models"):
        main(["--log_dir", str(tmp_path / "logs"), "--synth_dir", synth_dir, "--out", str(tmp_path / "out")])
    fake_run(str(tmp_path / "logs"), GROUP_PREFIX + "single", 0)
    with pytest.raises(SystemExit, match="no reward models"):  # another mode
        main(["--log_dir", str(tmp_path / "logs"), "--synth_dir", synth_dir, "--mode", "XAI_EVAL"])
