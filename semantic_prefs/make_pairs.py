"""Build the pairing rules from the clip pools, write the label CSVs, check the pairs and write the report (SPEC.md,
deliverable 2):

    python3 -m semantic_prefs.make_pairs [--group_root DIR] [--overwrite] [field=value ...]

It reads the pools generate_clips aggregated into test/0 (synth_clips.csv, synth_test_clips.csv) with the config
recorded in synth_dataset.json; the overrides may change only the pairing fields (PAIRING_FIELDS). Per pool it reports
the candidate counts, then samples the rules (pairing.py) and writes, under the group folder,

    test/0/synth_labels/<rule>/labels/preferences_raw.csv        train pool
    test/0/synth_test_labels/<rule>/labels/preferences_raw.csv   held-out pool
    test/0/synth_report.json

checks the pairs and prints the report's summary. If a quota can't be met it fails and writes nothing. Existing label
files are refused unless --overwrite, which deletes make_pairs' outputs (nothing else) once the new pairs are built.
single pairs the single pair clips (clip indices 22-49; a dataset made before them gets them with generate_clips
--add_single), and the other rules the family (tree) clips.

With fast clips in the pools (generate_clips --add_fast, or include_fast) the rules default to the four base rules
and the four *_plus_bfs rules (pairing.py), whose report is test/0/synth_report_plus_bfs.json; the base rules never
see the fast clips. To add the plus_bfs rules next to existing label files, leaving them byte-identical:

    python3 -m semantic_prefs.make_pairs --add_missing [--group_root DIR] [rules=[...]]

writes only the rules whose label files are missing (both pools), and the report of their group (refused if that
report exists, or if one of a rule's two files exists).

    python3 -m semantic_prefs.make_pairs --check_only [--group_root DIR]

reruns the pair checks on existing label files, with the config recorded in synth_report.json (and the rules of
synth_report_plus_bfs.json)."""
import argparse
import dataclasses
import datetime
import functools
import json
import os
import re
import sys
import time
import types
from collections import Counter

from semantic_prefs.annotator import EVENTS, score_of
from semantic_prefs.behaviours import LEN_CONTRAST, PLUS_CONTRASTS, accepts
from semantic_prefs.compose import stale_mixes
from semantic_prefs.config import (ALL_RULES, DEFAULT_GROUP_ROOT, FAST, Config, OutputRootError, base_rule,
                                   is_plus_bfs, parse_overrides, repo_path)
from semantic_prefs.env import SPLITS
from semantic_prefs.generate_clips import ChecksFailed, Refused, recorded_config
from semantic_prefs.pairing import (CATEGORIES, GROUP_RULES, LABEL_DIRS, OUTPUTS, PAIR_COLUMNS, REPORT_JSON, REPORTS,
                                    QuotaError, accepted_contrasts, build_rules, by_layout, category, clip_infos,
                                    clip_kind, contrast_set, fast_candidates, fast_length_pair, label_path, len_quota,
                                    make_pair, pair_row, pair_report, read_labels, rule_group, summary, with_fast,
                                    within_layout_pairs, write_labels)
from semantic_prefs.writer import (CLIPS_CSV, DATA_DIRS, DATASET_JSON, FAST_RECORD, aggregate_dir, git_state,
                                   package_sha1, read_clips_csv, remove_outputs, write_json)
from src.algo.reward_models.rm_trainer import RewardModelTrainer

PAIRING_FIELDS = ("rules", "train_pairs_per_rule", "test_pairs_per_rule")  # the overrides make_pairs accepts
FILENAME = re.compile(r"^(traj\d{2}_\d{2}_\d{2})__(traj\d{2}_\d{2}_\d{2})\.mp4$")
LABEL_VALUES = dict(Left=0.0, Right=1.0, Equal=0.5)  # the trainer's: P(B preferred)
MAX_LISTED = 10


def _quiet(*args):
    pass


# --- config and outputs ---------------------------------------------------------------------------------------------
def pairs_config(group_root=DEFAULT_GROUP_ROOT, **overrides):
    """The config the pools were generated with (synth_dataset.json under `group_root`), with `overrides` of the
    pairing fields; with fast clips in the pools the rules default to every rule (ALL_RULES). Refused if there are no
    pools."""
    other = sorted(set(overrides) - set(PAIRING_FIELDS))
    if other:
        raise ValueError(f"make_pairs overrides only {', '.join(PAIRING_FIELDS)}; {', '.join(other)} belong to the "
                         f"clip generation (rerun generate_clips)")
    path = os.path.join(aggregate_dir(Config(group_root=group_root).group_dir), DATASET_JSON)
    if not os.path.isfile(path):
        raise Refused(f"{path} not found: generate the clip pools first (python3 -m semantic_prefs.generate_clips)")
    cfg = recorded_config(group_root)
    if cfg.include_fast and "rules" not in overrides:
        overrides["rules"] = ALL_RULES
    return dataclasses.replace(cfg, **overrides)


def recorded_pairs_config(group_root=DEFAULT_GROUP_ROOT):
    """The config recorded in synth_report.json (else synth_report_plus_bfs.json) under `group_root`, with that root
    and the rules whose files either report lists."""
    agg = aggregate_dir(Config(group_root=group_root).group_dir)
    reports = []
    for name in REPORTS.values():
        if os.path.isfile(os.path.join(agg, name)):
            with open(os.path.join(agg, name)) as f:
                reports.append(json.load(f))
    if not reports:
        raise Refused(f"{os.path.join(agg, REPORT_JSON)} not found: make the pairs first")
    listed = {rule for report in reports for files in report["files"].values() for rule in files}
    return Config(**{**reports[0]["config"], "group_root": group_root,
                     "include_fast": any(r["config"].get("include_fast", False) for r in reports),
                     "rules": [rule for rule in ALL_RULES if rule in listed]})


def outputs_to_replace(cfg, overwrite):
    """make_pairs' existing outputs in test/0; Refused if there are any without `overwrite`."""
    agg = aggregate_dir(cfg.group_dir)
    existing = [os.path.join(agg, name) for name in OUTPUTS if os.path.lexists(os.path.join(agg, name))]
    if existing and not overwrite:
        raise Refused(f"label files exist under {agg} (e.g. {existing[0]}); pass --overwrite to replace them")
    return existing


def rules_to_add(cfg):
    """add_missing: the rules of cfg.rules whose two label files are both missing, and the report groups they belong
    to. Refused if only one of a rule's files exists, or if the report of a group to write exists (it would change)."""
    agg, missing = aggregate_dir(cfg.group_dir), []
    for rule in (r for r in ALL_RULES if r in cfg.rules):
        have = [os.path.isfile(label_path(cfg.group_dir, split, rule)) for split in SPLITS]
        if any(have) and not all(have):
            raise Refused(f"rule {rule}: one of its two label files exists; use --overwrite to rebuild every rule")
        if not any(have):
            missing.append(rule)
    groups = [g for g in REPORTS if any(rule_group(r) == g for r in missing)]
    for g in groups:
        if os.path.lexists(os.path.join(agg, REPORTS[g])):
            raise Refused(f"{REPORTS[g]} exists, and adding {[r for r in missing if rule_group(r) == g]} would "
                          f"change it; use --overwrite to rebuild every rule")
    return missing, groups


def _group_results(results, failures, group):
    """The checks of one report group: the pool checks and its rules'."""
    keep = lambda name: len(name.split("/")) < 2 or name.split("/")[1] not in ALL_RULES or \
        rule_group(name.split("/")[1]) == group
    return {k: v for k, v in results.items() if keep(k)}, [f for f in failures if keep(f.split(":")[0])]


def make_pairs(cfg, overwrite=False, log=print, add_missing=False):
    """Build every rule on both pools, write the label files of cfg.rules, check them and write the report of each
    rule group (synth_report.json for the base rules, synth_report_plus_bfs.json for the plus_bfs ones). With
    `add_missing` only the rules whose files are missing are written (rules_to_add), with their group's report, and
    nothing is deleted. Returns the report written last (plus_bfs if written; its "written" lists the rules written).
    QuotaError (nothing written) if a quota can't be met; ChecksFailed, after writing the reports,
    if a check fails (the checks cover every rule of cfg.rules). Existing outputs are deleted only once the new
    pairs are built."""
    log, t0 = log or _quiet, time.perf_counter()
    group, agg = cfg.group_dir, aggregate_dir(cfg.group_dir)
    if add_missing:
        existing = []
        write, groups = rules_to_add(cfg)
        if not write:
            raise Refused(f"every label file of {list(cfg.rules)} exists under {agg}: nothing to add")
        log(f"adding the rules {', '.join(write)} (their label files are missing); every existing file is kept")
    else:
        existing = outputs_to_replace(cfg, overwrite)
        write = [r for r in ALL_RULES if r in cfg.rules]
        groups = [g for g in REPORTS if any(rule_group(r) == g for r in write)]
    with open(os.path.join(agg, DATASET_JSON)) as f:
        dataset = json.load(f)
    if dataset.get("check_failures"):
        log(f"warning: generate_clips' checks failed on these pools: {dataset['check_failures']}")
    tables = {split: read_clips_csv(os.path.join(agg, CLIPS_CSV[split])) for split in SPLITS}
    rules, candidates = {}, {}
    for split in SPLITS:
        rules[split], candidates[split] = build_rules(clip_infos(tables[split], cfg.points), cfg, split, log)
    seconds = dict(pairs=time.perf_counter() - t0)
    if existing:
        remove_outputs(existing)
        log(f"removed {len(existing)} existing label outputs under {agg}")
    t0 = time.perf_counter()
    for split in SPLITS:
        for rule in write:
            write_labels(label_path(group, split, rule), rule, rules[split][rule])
    seconds["write"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    reports = {}
    for g in groups:
        files = {split: {rule: repo_path(label_path(group, split, rule)) for rule in GROUP_RULES[g]
                         if rule in cfg.rules and os.path.isfile(label_path(group, split, rule))} for split in SPLITS}
        records = dataset["counts"]
        if g == "plus_bfs" and FAST_RECORD in dataset:  # the fast clips' resamples and drops too
            fast = dataset[FAST_RECORD]["counts"]
            records = {split: {**c, "resamples": c["resamples"] + fast[split]["resamples"],
                               "dropped": {**c["dropped"], **({FAST: fast[split]["dropped"]}
                                                              if fast[split]["dropped"] else {})}}
                       for split, c in records.items()}
        reports[g] = dict(created=datetime.datetime.now().isoformat(timespec="seconds"), config=cfg.to_dict(),
                          git=git_state(), package_sha1=package_sha1(),
                          dataset={k: dataset.get(k) for k in ("created", "git", "package_sha1", "check_failures")},
                          rng="SeedSequence([dataset_seed, split_id, crc32(rule)]) per pool and rule: the sample, "
                              "then the A/B order of each pair", files=files, written=write,
                          **pair_report(tables, records, rules, candidates, cfg, g))
        if g == "plus_bfs":
            reports[g]["dataset"]["fast_clips"] = {k: dataset.get(FAST_RECORD, {}).get(k)
                                                   for k in ("created", "git", "package_sha1", "check_failures")}
    seconds["report"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    results, failures = check_pairs(cfg, log)
    seconds["checks"] = time.perf_counter() - t0
    for name, problem in stale_mixes(agg):
        log(f"warning: {name} is stale ({problem}): rerun python3 -m semantic_prefs.compose with --overwrite, and set "
            f"aside the reward models trained on it")
    for g, report in reports.items():
        own, own_failures = _group_results(results, failures, g)
        report.update(checks=own, check_failures=own_failures, seconds={k: round(v, 2) for k, v in seconds.items()})
        write_json(os.path.join(agg, REPORTS[g]), report)
    report = reports[groups[-1]]
    if failures:
        error = ChecksFailed("; ".join(failures))
        error.report, error.reports = report, reports
        raise error
    return report


# --- checks ---------------------------------------------------------------------------------------------------------
def _listed(problems):
    return problems[:MAX_LISTED] + ([f"... {len(problems) - MAX_LISTED} more"] if len(problems) > MAX_LISTED else [])


def expected_label(a, b):
    """The label rules as one ordering, written independently of pairing.label: success first, then the score, then
    (between successes) the shorter clip."""
    def key(c):
        return c.success, c.score, -c.length if c.success else 0
    return "Left" if key(a) > key(b) else ("Right" if key(a) < key(b) else "Equal")


def expected_reason(label, a, b):
    """The first rule that separates the winner from the loser."""
    if label == "Equal":
        return "equal"
    winner, loser = (a, b) if label == "Left" else (b, a)
    return "score" if winner.score > loser.score else ("goal" if winner.success != loser.success else "length")


def _check_clips(cfg, clips):
    """The pool's clips CSV: each score and success follows from the event counts, and no success scores below a
    failure of its layout (label rule 1 never overrides a score). Returns (problems, {pairs with a success below a
    failure})."""
    problems = [f"{c.file}: score or success differ from its event counts" for c in clips
                if c.score != score_of([e for e in EVENTS if c.counts[e]], cfg.points)
                or c.success != (c.counts["reached_goal"] > 0)]
    below = [(s, f) for layout in by_layout(clips).values() for s in layout if s.success for f in layout
             if not f.success and s.score < f.score]
    problems += [f"{s.file} (success, score {s.score}) scores below {f.file} (failure, {f.score})" for s, f in below]
    return problems, dict(success_below_failure=len(below))


def _read_pairs(rule, df, clips, other_pool):
    """(pairs, problems) of a label file: its format, the pools and layouts of its clips, and every label, reason and
    column recomputed from the clips CSV."""
    if tuple(df.columns) != PAIR_COLUMNS:
        return [], [f"columns {list(df.columns)}"]
    pairs, problems, seen = [], [], set()
    for row in df.to_dict("records"):
        name = row["filename"]
        match = FILENAME.match(name)
        if not match or match[1] == match[2]:
            problems.append(f"{name}: not <A>__<B>.mp4 with two clips")
            continue
        a, b = clips.get(match[1]), clips.get(match[2])
        if a is None or b is None:
            crossed = any(n in other_pool for n in match.groups())
            problems.append(f"{name}: {'a clip of the other pool' if crossed else 'a clip not in the pool'}")
            continue
        if a.layout != b.layout:
            problems.append(f"{name}: crosses layouts ({a.family}, {b.family})")
            continue
        if frozenset((a.file, b.file)) in seen:
            problems.append(f"{name}: the pair is written twice")
        seen.add(frozenset((a.file, b.file)))
        label = expected_label(a, b)
        if row["label"] != label or row["reason"] != expected_reason(label, a, b):
            problems.append(f"{name}: {row['label']} ({row['reason']}), recomputed {label} "
                            f"({expected_reason(label, a, b)})")
        pair = make_pair(a, b, row["type"] if base_rule(rule) == "single" else "")  # its type: _check_single
        expected = pair_row(rule, pair)
        wrong = [c for c in PAIR_COLUMNS if c not in ("label", "reason") and row[c] != expected[c]]
        if wrong:
            problems.append(f"{name}: columns {wrong} differ from the clips CSV's")
        pairs.append(pair)
    return pairs, problems


def _check_single(cfg, split, pairs, clips, rule="single"):
    """Each pair is a pair design of its type (its 'without' and 'with' clips, behaviours.CONTRASTS) meeting the
    acceptance rule (behaviours.accepts). Test with no quota: every accepted pair of the pool's pair clips
    (`clips`). Otherwise the per-type quotas, each type's pairs from distinct layouts, its designs alternating.
    (single_plus_bfs: _check_plus.)"""
    problems, n = [], cfg.pairs_per_rule(split)
    table, types = contrast_set(rule)
    k = len(types)
    contrasts = {}
    for p in pairs:
        match = [c for c in table if c.type == p.type and {c.without, c.with_} == {p.a.variant, p.b.variant}]
        if not match:
            problems.append(f"{p.a.file}__{p.b.file}: not a {p.type or 'typed'} contrast")
            continue
        c = match[0]
        without, with_ = (p.a, p.b) if p.a.variant == c.without else (p.b, p.a)
        if not accepts(c, without, with_, cfg.points):
            problems.append(f"{p.a.file}__{p.b.file}: fails the acceptance rule of {c.type}")
        contrasts[p] = c
    if n is None:
        accepted = {frozenset((a.file, b.file)) for by_contrast in accepted_contrasts(by_layout(clips.values()),
                                                                                       cfg.points, table).values()
                    for a, b in by_contrast.values()}
        if {frozenset((p.a.file, p.b.file)) for p in pairs} != accepted:
            problems.append(f"{len(pairs)} pairs, not the {len(accepted)} accepted pairs")
        return problems
    per_type = Counter(p.type for p in pairs)
    if sum(per_type.values()) != n or not all(per_type[t] in (n // k, n // k + 1) for t in types) \
            or sum(per_type[t] > n // k for t in types) != n % k:
        problems.append(f"pairs per type {dict(per_type)}, not {n} spread over the {k} types")
    for t in types:
        typed = [p for p in pairs if p.type == t]
        if len({p.a.layout for p in typed}) != len(typed):
            problems.append(f"type {t}: a layout used twice")
        slots = Counter(contrasts[p] for p in typed if p in contrasts)
        own = [c for c in table if c.type == t]
        if [slots[c] for c in own] != [len(typed) // len(own) + (i < len(typed) % len(own)) for i in range(len(own))]:
            problems.append(f"type {t}: contrasts {[slots[c] for c in own]} do not alternate")
    return problems


def _check_rule(cfg, split, rule, pairs, clips, read):
    """A base rule's definition on its pool (`clips`, without the fast clips; `read`: the pairs of the files read so
    far, e.g. single's, which sets the sizes; a rule not written is absent)."""
    kind = base_rule(rule)
    if kind == "single":
        return _check_single(cfg, split, pairs, clips, rule)
    problems = []
    if kind == "all":
        every = {frozenset((a.file, b.file)) for layout in by_layout(clips.values()).values()
                 for a, b in within_layout_pairs(layout)}
        if {frozenset((p.a.file, p.b.file)) for p in pairs} != every:
            problems.append(f"{len(pairs)} pairs, not the {len(every)} within-layout pairs")
        return problems
    single = read.get("single")  # every arbitrary rule has single's size; arbitrary_matched its category mix
    if kind == "arbitrary":
        problems += [f"{p.a.file}__{p.b.file}: equal scored-event sets" for p in pairs if p.a.scored == p.b.scored]
        layouts = sorted({c.layout for c in clips.values()})
        problems += _spread(pairs, layouts)
    if kind == "arbitrary_matched":
        problems += [f"{p.a.file}__{p.b.file}: equal scores" for p in pairs if p.a.score == p.b.score]
        if single is not None:
            problems += _mix(pairs, single, "single")
    if single is not None and len(pairs) != len(single):
        problems.append(f"{len(pairs)} pairs, single has {len(single)}")
    return problems


def _spread(pairs, layouts):
    """The pairs are spread evenly over `layouts` (n // L each, one more for n % L of them)."""
    per_layout, n = Counter(p.a.layout for p in pairs), len(pairs)
    if set(per_layout) - set(layouts) or sorted(per_layout[layout] for layout in layouts) != sorted(
            n // len(layouts) + (i < n % len(layouts)) for i in range(len(layouts))):
        return [f"pairs per layout {dict(per_layout)}: not {n} spread evenly over {len(layouts)} layouts"]
    return []


def _mix(pairs, reference, name):
    mix = {cat: sum(category(p.a, p.b) == cat for p in reference) for cat in CATEGORIES}
    got = {cat: sum(category(p.a, p.b) == cat for p in pairs) for cat in CATEGORIES}
    return [] if got == mix else [f"categories {got}, {name}'s are {mix}"]


def _check_plus(cfg, split, rule, df, pairs, base_df, clips, added_len):
    """A plus_bfs rule's definition (pairing.build_plus) on the pool with the fast clips (`clips`): its first rows are
    its base rule's file (`base_df`; every column but rule, A/B orders included), and the added pairs after them all
    have the fast clip. single_plus_bfs: they are accepted len contrasts, len_quota(pairs_per_rule) from distinct
    layouts on train, every accepted one on test. arbitrary_plus_bfs: as many as single_plus_bfs's len pairs
    (`added_len`), each with different scored-event sets or a fast_length_pair, spread evenly over the layouts with
    such candidates. arbitrary_matched_plus_bfs: different scores or a fast_length_pair, in the len pairs'
    categories. all_plus_bfs: every within-layout pair with the fast clip."""
    kind = base = base_rule(rule)
    if base_df is None:
        return [f"{label_path(cfg.group_dir, split, base)} is missing: {rule} is {base}'s pairs and added ones"], []
    columns = [c for c in PAIR_COLUMNS if c != "rule"]
    n0 = len(base_df)
    if len(df) < n0 or df[columns].iloc[:n0].to_dict("records") != base_df[columns].to_dict("records"):
        return [f"the first {n0} rows are not {base}'s file"], []
    added = pairs[n0:] if len(pairs) == len(df) else [p for p in pairs if with_fast(p.a, p.b)]
    problems = [f"{p.a.file}__{p.b.file}: an added pair without the fast clip" for p in added
                if not with_fast(p.a, p.b)]
    layouts = by_layout(clips.values())
    if kind == "single":
        accepted = {frozenset((a.file, b.file)) for a, b in accepted_contrasts(
            layouts, cfg.points, PLUS_CONTRASTS)[PLUS_CONTRASTS.index(LEN_CONTRAST)].values()}
        problems += [f"{p.a.file}__{p.b.file}: not an accepted len contrast" for p in added
                     if p.type != "len" or frozenset((p.a.file, p.b.file)) not in accepted]
        n = cfg.pairs_per_rule(split)
        if n is None and {frozenset((p.a.file, p.b.file)) for p in added} != accepted:
            problems.append(f"{len(added)} added pairs, not the {len(accepted)} accepted len contrasts")
        if n is not None and (len(added) != len_quota(n) or len({p.a.layout for p in added}) != len(added)):
            problems.append(f"{len(added)} added pairs, not len_quota {len_quota(n)} from distinct layouts")
        return problems, added
    fast_arbitrary, _, fast_every = fast_candidates(layouts)
    if kind == "all":
        every = {frozenset((a.file, b.file)) for ps in fast_every.values() for a, b in ps}
        if {frozenset((p.a.file, p.b.file)) for p in added} != every:
            problems.append(f"{len(added)} added pairs, not the {len(every)} within-layout pairs with the fast clip")
        return problems, added
    if kind == "arbitrary":
        problems += [f"{p.a.file}__{p.b.file}: equal scored-event sets" for p in added
                     if p.a.scored == p.b.scored and not fast_length_pair(p.a, p.b)]
        problems += _spread(added, sorted(fast_arbitrary))
    if kind == "arbitrary_matched":
        problems += [f"{p.a.file}__{p.b.file}: equal scores" for p in added
                     if p.a.score == p.b.score and not fast_length_pair(p.a, p.b)]
        if added_len is not None:
            problems += _mix(added, added_len, "single_plus_bfs's len pairs")
    if added_len is not None and len(added) != len(added_len):
        problems.append(f"{len(added)} added pairs, single_plus_bfs adds {len(added_len)}")
    return problems, added


class _EpisodeCounter:
    """Stands in for the trainer's PreferenceBuffer: load_preference_data only adds and separates the episodes."""

    def __init__(self):
        self.episode_index = []

    def add_traj(self, **arrays):
        self.episode_index.append(len(arrays["traj_actions"]))

    def separate_episodes(self):
        pass


def _check_loader(cfg, split, rule, df):
    """The file loads through RewardModelTrainer.load_preference_data with the pool, as RM training reads it
    (--traj_data_dir=test/0 --traj_data_subdir=<the pool's folder>): every pair is known and loads with its label."""
    agg = aggregate_dir(cfg.group_dir)
    names = sorted(name[:-4] for name in os.listdir(os.path.join(agg, DATA_DIRS[split])) if name.endswith(".npz"))
    index = {name: i for i, name in enumerate(names)}
    trainer = types.SimpleNamespace(preference_buffer=_EpisodeCounter())
    train, val, episodes, n_pairs = RewardModelTrainer.load_preference_data(
        trainer, agg, os.path.join(agg, LABEL_DIRS[split], rule), traj_data_subdir=DATA_DIRS[split])
    loaded = sorted((int(i), int(j), float(y)) for d in (train, val)
                    for (i, j), y in zip(d["pair_indices"], d["pair_labels"]))
    pairs = [name[:-4].split("__") for name in df.filename]
    written = sorted((index.get(a, -1), index.get(b, -1), LABEL_VALUES.get(y, -1.0)) for (a, b), y in zip(pairs,
                                                                                                         df.label))
    problems = [] if episodes == len(names) else [f"{episodes} episodes loaded of {len(names)}"]
    if n_pairs != len(df) or loaded != written:
        problems.append(f"{n_pairs} pairs loaded of {len(df)}, or their clips or labels differ")
    if not all(d["pair_mask"].all() for d in (train, val)):
        problems.append("labels the trainer can't map (it stops on them)")
    return problems


def check_pairs(cfg, log=print):
    """The pair checks of SPEC.md (Checks, make_pairs) on the label files of cfg.rules under cfg.group_dir: per pool,
    the clips CSV (no success below a failure); per file, its format, no pair crossing layouts or pools, every label
    and column recomputed from the clips CSV, the rule's definition (single: the acceptance rule), and loading through
    the trainer's loader. Returns (results, failures) like generate_clips.check_outputs."""
    log, agg = log or _quiet, aggregate_dir(cfg.group_dir)
    clips = {split: clip_infos(read_clips_csv(os.path.join(agg, CLIPS_CSV[split])), cfg.points) for split in SPLITS}
    by_file = {split: {c.file: c for c in clips[split]} for split in SPLITS}

    def rule_pool(split, rule):
        """The clips a rule pairs: single the pair clips, the other base rules the tree clips, a plus_bfs rule its
        base rule's and the fast clips (single_plus_bfs: the pair clips, and the tree and fast clips of its len
        pairs). A file naming another clip fails as "not in the pool"."""
        kinds = {"single": {"pair"}}.get(base_rule(rule), {"tree"})
        if is_plus_bfs(rule):
            kinds = kinds | {"fast"} | ({"tree"} if base_rule(rule) == "single" else set())
        return {f: c for f, c in by_file[split].items() if clip_kind(c) in kinds}
    results, failures = {}, []

    def run(name, check, *args):
        t0 = time.perf_counter()
        try:
            problems = check(*args)
        except Exception as e:  # noqa: BLE001 (a crashing check fails, the others still run)
            problems = [f"{type(e).__name__}: {e}"]
        extra = {}
        if isinstance(problems, tuple):
            problems, extra = problems
        extra["seconds"] = round(time.perf_counter() - t0, 2)
        results[name] = dict(problems=_listed(problems), **extra) if problems else dict(status="pass", **extra)
        if problems:
            failures.append(f"{name}: {len(problems)} problems, e.g. {problems[0]}")
        log(f"check {name}: {'pass' if not problems else f'FAIL ({len(problems)}): {problems[:3]}'}"
            + "".join(f", {k} {v}" for k, v in extra.items()))
        return problems

    def check_file(split, rule, df, read, frames):
        """A label file's format, pools, labels and rule; its pairs go to `read` (single's to check the others, the
        len pairs of single_plus_bfs under "len"), and its table to `frames` (a base file, to check its plus_bfs
        file)."""
        other = by_file[SPLITS[1 - SPLITS.index(split)]]
        pool = rule_pool(split, rule)
        pairs, problems = _read_pairs(rule, df, pool, other)
        read[rule], frames[rule] = pairs, df
        if not is_plus_bfs(rule):
            return problems + _check_rule(cfg, split, rule, pairs, pool, read), dict(pairs=len(df))
        base = base_rule(rule)
        if base not in frames and os.path.isfile(label_path(cfg.group_dir, split, base)):
            frames[base] = read_labels(label_path(cfg.group_dir, split, base))
        more, added = _check_plus(cfg, split, rule, df, pairs, frames.get(base), pool, read.get("len"))
        if base == "single":
            read["len"] = added
        return problems + more, dict(pairs=len(df), added=len(added))

    for split in SPLITS:
        run(f"{split}/clips", _check_clips, cfg, clips[split])
        read, frames = {}, {}
        for rule in (r for r in ALL_RULES if r in cfg.rules):
            path = label_path(cfg.group_dir, split, rule)
            if not os.path.isfile(path):
                run(f"{split}/{rule}", lambda p=path: [f"{p} is missing"])
                continue
            df = read_labels(path)
            run(f"{split}/{rule}", check_file, split, rule, df, read, frames)
            run(f"{split}/{rule}/loader", _check_loader, cfg, split, rule, df)
    return results, failures


# --- CLI ------------------------------------------------------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser(prog="python3 -m semantic_prefs.make_pairs", description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--group_root", default=DEFAULT_GROUP_ROOT,
                        help="the group folder holding the pools in test/0 (default: %(default)s)")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace existing label files and report (make_pairs' outputs only)")
    parser.add_argument("--check_only", action="store_true",
                        help="only rerun the pair checks on existing label files, with the recorded config")
    parser.add_argument("--add_missing", action="store_true",
                        help="write only the rules whose label files are missing (e.g. the plus_bfs rules after "
                             "generate_clips --add_fast) and their group's report; existing files are kept")
    parser.add_argument("overrides", nargs="*", metavar="field=value",
                        help=f"pairing overrides of the recorded config: {', '.join(PAIRING_FIELDS)}")
    args = parser.parse_args(argv)
    log = functools.partial(print, flush=True)
    try:
        if args.add_missing and (args.overwrite or args.check_only):
            parser.error("--add_missing keeps every existing file: no --overwrite or --check_only")
        if args.check_only:
            if args.overrides or args.overwrite:
                parser.error("--check_only uses the recorded config: no overrides or --overwrite")
            _, failures = check_pairs(recorded_pairs_config(args.group_root), log)
        else:
            try:
                cfg = pairs_config(args.group_root, **parse_overrides(args.overrides))
            except OutputRootError:
                raise
            except (TypeError, ValueError) as e:
                parser.error(str(e))
            log(f"pools under {aggregate_dir(cfg.group_dir)} (preset {cfg.preset}); rules {', '.join(cfg.rules)}; "
                f"pairs per rule: train {cfg.train_pairs_per_rule}, test "
                f"{cfg.test_pairs_per_rule or 'every accepted single pair'}")
            try:
                last = make_pairs(cfg, args.overwrite, log, args.add_missing)
                reports = {}
                for g in dict.fromkeys(rule_group(r) for r in last["written"]):
                    with open(os.path.join(aggregate_dir(cfg.group_dir), REPORTS[g])) as f:
                        reports[g] = json.load(f)
            except ChecksFailed as e:
                reports = e.reports
            failures = [f for r in reports.values() for f in r["check_failures"]]
            for name, report in reports.items():
                log(f"--- report of the {name} rules ---\n{summary(report)}")
    except (Refused, OutputRootError, QuotaError) as e:  # a refused run: exit code 1
        sys.exit(f"make_pairs: {e}")
    if failures:
        log("CHECKS FAILED:\n" + "\n".join(failures))
        sys.exit(1)
    log("all checks passed")


if __name__ == "__main__":
    main()
