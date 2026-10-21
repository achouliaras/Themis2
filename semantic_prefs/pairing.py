"""The pairing rules, the label rules, pair sampling, the label CSVs and the report (SPEC.md, Decisions: Labels;
Pairing and sizes; Checks and report). Pairs are built from a pool's clips CSV (writer.read_clips_csv), always within
one layout of one pool:

    single             one pair built pair-first (behaviours.PAIR_CONTEXTS: the single pair clips, clip indices 22-49,
                       a 'without' and a 'with' clip of equal length sharing their steps up to a branch step, the
                       'with' clip ending on its event) that meets the acceptance rule (behaviours.CONTRASTS). Train:
                       pairs_per_rule over the 10 types, the quota of a type alternating between its contexts, each
                       pair of a type from another layout. Test (pairs_per_rule None): every accepted pair
    arbitrary          the realised scored-event sets differ by at least one event: n // L pairs per layout (the
                       remainder to layouts drawn by the RNG), uniform within the layout
    arbitrary_matched  single's realised SS/SF/FF counts, filled per category with pairs whose scores differ, the
                       layouts drawn without replacement and drawn again once all are used
    all                every within-layout pair, zero-difference pairs included

arbitrary and arbitrary_matched have single's size. Only single sees the pair clips, and arbitrary, arbitrary_matched
and all are built on the family (tree) clips alone (clip indices 0-20). These four rules never see the fast clips
(clip index 21), so adding fast clips to a dataset leaves them as they were. With fast clips
(config.include_fast) each *_plus_bfs rule is its base rule's file (the same rows, A/B orders included) followed by
added pairs with the fast clip (build_plus), so an RM trained on it differs from the base rule's only by those:

    single_plus_bfs             single + len pairs (fast vs full, tree clips: the same scored events, decided by
                                length). Train:
                                a base type's quota (pairs_per_rule // 10, at least 1) from distinct layouts. Test:
                                every accepted len contrast
    arbitrary_plus_bfs          arbitrary + as many pairs with the fast clip as single_plus_bfs adds, from arbitrary's
                                candidates with the fast clip and the fast_length_pairs (the fast clip against a
                                success with the same scored-event set and another length), spread over the layouts
                                as arbitrary's
    arbitrary_matched_plus_bfs  arbitrary_matched + pairs with the fast clip in the categories of the added len pairs
                                (SS), from pairs whose scores differ or fast_length_pairs
    all_plus_bfs                all + every within-layout pair with the fast clip

Labels come from the realised annotation (label()). Each unordered pair is written once; the rule's pair-sampling RNG,
SeedSequence([dataset_seed, split_id, crc32(rule)]), draws the sample and then the A/B order of every pair (of a
plus_bfs rule: its added pairs), so every rule has its own stream and adding rules changes no other rule's file. The
report of the four base rules is synth_report.json, that of the plus_bfs rules synth_report_plus_bfs.json (with the
pools including the fast clips)."""
import itertools
import json
import os
from collections import Counter
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pandas as pd

from semantic_prefs.annotator import EVENTS, scored_events
from semantic_prefs.behaviours import (CONTRAST_TYPES, CONTRASTS, LEN_CONTRAST, PAIR_CONTEXTS, PLUS_CONTRAST_TYPES,
                                      PLUS_CONTRASTS, accepts, pairing_entropy, rng_from)
from semantic_prefs.calibration import (ACTION_LIST, TOLERANCE, compare, empty_counts, max_abs, mix_from_counts,
                                        real_mix)
from semantic_prefs.config import (ALL_VARIANTS, FAST, PAIR_INDEX_BASE, PLUS_BFS, PLUS_BFS_RULES, RULES, VARIANTS,
                                   base_rule, is_plus_bfs)
from semantic_prefs.env import SPLITS
from semantic_prefs.planner import IDLE_TAGS, TAGS
from semantic_prefs.writer import aggregate_dir

LABEL_DIRS = {"train": "synth_labels", "test": "synth_test_labels"}  # in test/0, a folder per rule
LABEL_CSV = os.path.join("labels", "preferences_raw.csv")            # the trainer reads <rule folder>/labels/...
REPORT_JSON = "synth_report.json"                                    # the base rules (RULES)
REPORT_PLUS_JSON = "synth_report_plus_bfs.json"                      # the plus_bfs rules (PLUS_BFS_RULES)
REPORTS = {"base": REPORT_JSON, "plus_bfs": REPORT_PLUS_JSON}
OUTPUTS = (LABEL_DIRS["train"], LABEL_DIRS["test"], REPORT_JSON, REPORT_PLUS_JSON)  # make_pairs' outputs in test/0
GROUP_RULES = {"base": RULES, "plus_bfs": PLUS_BFS_RULES}

LABELS = ("Left", "Right", "Equal")  # A preferred, B preferred, Equal (the trainer maps them to 0, 1 and 0.5)
REASONS = ("score", "goal", "length", "equal")
CATEGORIES = ("SS", "SF", "FF")
# The control pairs: single's control designs (no scored event differs, the 'with' clip takes the penalty's action
# where it is not penalised: dk_control, cd_control, b1_control; Equal), and the family tree's count-matched controls
# (a *_control success against its penalised *_resume sibling), which the other rules may pair
CONTROL_PAIRS = frozenset(frozenset((c.without, c.with_)) for c in CONTRASTS if c.kind == "control") | frozenset(
    frozenset((f"{t}_control", f"{t}_resume")) for t in ("dk", "cd", "b1"))

# The label CSV: the trainer reads filename and label; iteration and round as in the real CSV; then the diagnostics
PAIR_COLUMNS = ("filename", "label", "iteration", "round", "rule", "category", "type", "family", "variant_a",
                "variant_b", "score_a", "score_b", "success_a", "success_b", "length_a", "length_b", "reason",
                "n_diff_events", "diff_events", "count_diff_events", "shared_prefix", "idle_diff", "action_l1",
                "length_tied", "near_miss_loser", "control_pair")
STRING_COLUMNS = ("filename", "label", "rule", "category", "type", "family", "variant_a", "variant_b", "reason",
                  "diff_events", "count_diff_events")

# Success lengths of the 400 real group C clips; tries 00-02 come from the pretraining networks, as the synthetic
# memories and action mix do (try 03 is the trained network's demonstration)
REAL_LENGTHS = dict(all=dict(successes=181, median=33.0, p90=82.0), pretrain=dict(successes=83, median=63.0, p90=93.0))
# Targets of the action mix per pool (calibration.compare's deviations, limits in calibration.TOLERANCE)
MIX_TARGETS = dict(action="every action within {:g} points of the real pretrain mix",
                   noop="no-op rate within {:g} points of the real pretrain clips'",
                   idle_vs_event_free="idle vs the other event-free steps, every action within {:g} points",
                   idle_noop="idle vs the other event-free steps, no-op rate within {:g} points",
                   carry="idle steps carrying an object vs empty-handed, every action within {:g} points")
# Shortcut baselines with a target: at most SHORTCUT_MAX on the test files of single and arbitrary_matched, which
# differ by at most ARMS_GAP_MAX
SHORTCUT_TARGETS = dict(shorter="'shorter wins'", fewer_noops="'fewer no-ops wins'", fewer_drops="'fewer drops wins'",
                        more_forwards="'more forwards wins'")
SHORTCUT_MAX = 0.60
ARMS_GAP_MAX = 0.05
TRAIN_PAIRS_MIN = 10     # the trainer validates on int(0.1 n) pairs (n <= 100), and training fails without any
BT_FEATURES = ("actions", "actions_inert")  # per-action step counts; effective and inert steps per action
BT_L2 = 0.1


class QuotaError(Exception):
    """A rule's quota can't be met from its candidates."""


def rule_group(rule):
    """'plus_bfs' for the rules with the fast clips, else 'base' (which report holds the rule)."""
    return "plus_bfs" if is_plus_bfs(rule) else "base"


def group_rule(group, base):
    """The rule of `group` that plays `base`'s part (e.g. plus_bfs, single: single_plus_bfs)."""
    return base + (PLUS_BFS if group == "plus_bfs" else "")


def contrast_set(rule):
    """(contrasts, types) a single-like rule draws from: the 14 pair designs over 10 types, plus len for
    single_plus_bfs."""
    return (PLUS_CONTRASTS, PLUS_CONTRAST_TYPES) if is_plus_bfs(rule) else (CONTRASTS, CONTRAST_TYPES)


# --- clips and pairs ------------------------------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class ClipInfo:
    """A clip as the pairing sees it: its clips CSV row."""
    file: str
    split: str
    layout: int
    family: str
    clip_index: int
    variant: str
    score: float
    success: bool
    length: int
    counts: dict         # event -> occurrences, every event
    scored: frozenset    # the scored events that occurred
    idle: int            # filler + dawdle steps
    near_miss: bool      # a failure whose near miss ran
    actions: np.ndarray  # steps per action (ACTION_LIST order)
    inert: np.ndarray    # inert steps per action
    nodes: tuple         # (node, start, end) of its tree nodes from the root (the segments column)


def clip_infos(df, points):
    """ClipInfo of every row of a clips CSV (read with writer.read_clips_csv), in row order."""
    scored = scored_events(points)
    clips = []
    for row in df.to_dict("records"):
        counts = {e: int(row[f"count_{e}"]) for e in EVENTS}
        clips.append(ClipInfo(
            file=row["file"], split=row["split"], layout=int(row["layout_index"]), family=row["family"],
            clip_index=int(row["clip_index"]), variant=row["variant"], score=row["score"],
            success=bool(row["success"]), length=int(row["length"]), counts=counts,
            scored=frozenset(e for e in scored if counts[e]), idle=int(row["steps_idle"]),
            near_miss=row["near_miss"] is True, actions=np.array([row[f"n_{a}"] for a in ACTION_LIST]),
            inert=np.array([sum(row[f"{tag}_{a}_inert"] for tag in TAGS) for a in ACTION_LIST]),
            nodes=tuple((node, start, end) for node, start, end, _ in json.loads(row["segments"]))))
    return clips


def clip_kind(clip):
    """'tree' (a family variant, clip index 0-20), 'fast' (21) or 'pair' (a single pair clip, 22-49)."""
    return "pair" if clip.clip_index >= PAIR_INDEX_BASE else ("fast" if clip.variant == FAST else "tree")


def by_layout(clips):
    """{layout index: its clips in clip-index order}, layouts sorted."""
    layouts = {}
    for clip in sorted(clips, key=lambda c: (c.layout, c.clip_index)):
        layouts.setdefault(clip.layout, []).append(clip)
    return layouts


def label(a, b):
    """(label, reason) of the pair A = a, B = b, by the label rules in order: (1) a success beats a failure; (2) the
    higher score wins; (3) equal scores, both failing: Equal; (4) both succeeding: the shorter clip wins, equal lengths
    are Equal. Reasons: score, goal (equal scores, one success), length, equal. A success scoring below a failure
    (never designed; make_pairs counts it) still wins by rule 1, with reason goal."""
    if a.success != b.success:
        winner, loser = (a, b) if a.success else (b, a)
        return ("Left" if a.success else "Right"), ("score" if winner.score > loser.score else "goal")
    if a.score != b.score:
        return ("Left" if a.score > b.score else "Right"), "score"
    if not a.success:
        return "Equal", "equal"
    if a.length != b.length:
        return ("Left" if a.length < b.length else "Right"), "length"
    return "Equal", "equal"


def category(a, b):
    return {2: "SS", 1: "SF", 0: "FF"}[a.success + b.success]


class Pair(NamedTuple):
    a: ClipInfo  # A, the left clip of A__B
    b: ClipInfo
    type: str    # the single contrast type ("" in the other rules)
    label: str
    reason: str


def make_pair(a, b, type=""):
    return Pair(a, b, type, *label(a, b))


def winner_loser(pair):
    """(winner, loser), or (None, None) for Equal."""
    return {"Left": (pair.a, pair.b), "Right": (pair.b, pair.a)}.get(pair.label, (None, None))


def differing_events(a, b):
    """Scored events that occurred in exactly one of the two clips, in EVENTS order."""
    return [e for e in EVENTS if (e in a.scored) != (e in b.scored)]


def count_differences(a, b):
    """Scored events that occurred in both clips, a different number of times."""
    return [e for e in EVENTS if e in a.scored and e in b.scored and a.counts[e] != b.counts[e]]


def shared_prefix(a, b):
    """Steps the two clips share by construction: up to the end of their deepest common tree node (a single pair's:
    its branch step b)."""
    steps = 0
    for x, y in zip(a.nodes, b.nodes):
        if x != y:
            break
        steps = x[2]
    return steps


def near_miss_loser(pair):
    loser = winner_loser(pair)[1]
    return loser is not None and loser.near_miss


def fast_length_pair(a, b):
    """The fast clip against another success with the same scored-event set and another length: no event differs
    and the label is decided by length (eligible in arbitrary_plus_bfs and arbitrary_matched_plus_bfs)."""
    return ((a.variant == FAST) != (b.variant == FAST)) and a.success and b.success and a.scored == b.scored \
        and a.length != b.length


def with_fast(a, b):
    """The pair has the fast clip."""
    return FAST in (a.variant, b.variant)


def control_pair(a, b):
    return frozenset((a.variant, b.variant)) in CONTROL_PAIRS


def success_below_failure(a, b):
    """The success scores below the failure (label rule 1 overrides the score)."""
    if a.success == b.success:
        return False
    success, failure = (a, b) if a.success else (b, a)
    return success.score < failure.score


def pair_row(rule, pair):
    """The label CSV row of a pair (PAIR_COLUMNS)."""
    a, b = pair.a, pair.b
    diff = differing_events(a, b)
    return dict(filename=f"{a.file}__{b.file}.mp4", label=pair.label, iteration=0, round=0, rule=rule,
                category=category(a, b), type=pair.type, family=a.family, variant_a=a.variant, variant_b=b.variant,
                score_a=a.score, score_b=b.score, success_a=a.success, success_b=b.success, length_a=a.length,
                length_b=b.length, reason=pair.reason, n_diff_events=len(diff), diff_events=";".join(diff),
                count_diff_events=";".join(count_differences(a, b)), shared_prefix=shared_prefix(a, b),
                idle_diff=a.idle - b.idle, action_l1=int(np.abs(a.actions - b.actions).sum()),
                length_tied=a.length == b.length, near_miss_loser=near_miss_loser(pair),
                control_pair=control_pair(a, b))


# --- candidates -----------------------------------------------------------------------------------------------------
def accepted_contrasts(layouts, points, contrasts=CONTRASTS):
    """{contrast index: {layout: (without, with_)}}: the contrasts (behaviours.CONTRASTS, the pair designs, or
    PLUS_CONTRASTS with len) whose two clips exist and meet the acceptance rule (behaviours.accepts) on their realised
    counts."""
    accepted = {i: {} for i in range(len(contrasts))}
    for layout, clips in layouts.items():
        variants = {clip.variant: clip for clip in clips}
        for i, c in enumerate(contrasts):
            a, b = variants.get(c.without), variants.get(c.with_)
            if a is not None and b is not None and accepts(c, a, b, points):
                accepted[i][layout] = (a, b)
    return accepted


def within_layout_pairs(clips):
    """Every unordered pair of one layout's clips, in clip-index order."""
    return list(itertools.combinations(sorted(clips, key=lambda c: c.clip_index), 2))


def candidates(layouts, plus_bfs=False):
    """The candidate pairs per layout (sorted): arbitrary {layout: pairs}, arbitrary_matched {category: {layout:
    pairs}} and all {layout: pairs}. With `plus_bfs` (the pool with the fast clips), the fast_length_pairs are
    candidates of arbitrary and arbitrary_matched too: otherwise the fast clip would enter them only through score
    differences, never against the penalty-free successes it differs from in length alone."""
    extra = fast_length_pair if plus_bfs else (lambda a, b: False)
    every = {layout: within_layout_pairs(clips) for layout, clips in layouts.items()}
    arbitrary = {layout: [(a, b) for a, b in pairs if a.scored != b.scored or extra(a, b)]
                 for layout, pairs in every.items()}
    matched = {cat: {layout: [(a, b) for a, b in pairs if (a.score != b.score or extra(a, b)) and category(a, b) == cat]
                     for layout, pairs in every.items()} for cat in CATEGORIES}
    return arbitrary, matched, every


def candidate_counts(layouts, accepted, arbitrary, matched, every, contrasts=CONTRASTS, types=CONTRAST_TYPES):
    """Candidate counts per type, contrast, rule and category (reported before sampling)."""
    def by_category(pairs_of):
        pairs = [p for ps in pairs_of.values() for p in ps]
        return dict(pairs=len(pairs), **{cat: sum(category(a, b) == cat for a, b in pairs) for cat in CATEGORIES})

    single = {}
    for t in types:
        own = [i for i, c in enumerate(contrasts) if c.type == t]
        designed = sum(all(v in {clip.variant for clip in clips} for v in (contrasts[i].without, contrasts[i].with_))
                       for i in own for clips in layouts.values())
        single[t] = dict(accepted=sum(len(accepted[i]) for i in own), designed=designed,
                         layouts=len(set().union(*(accepted[i] for i in own))),
                         contrasts={f"{contrasts[i].without}/{contrasts[i].with_}": len(accepted[i]) for i in own})
    return dict(single=single, arbitrary=by_category(arbitrary),
                arbitrary_matched={cat: sum(map(len, matched[cat].values())) for cat in CATEGORIES},
                all=by_category(every))


# --- sampling -------------------------------------------------------------------------------------------------------
def quotas(n, keys, rng):
    """n spread over `keys` (in their given, sorted order): n // len(keys) each, one more for the remainder's keys,
    drawn by the RNG."""
    if not keys:
        raise QuotaError(f"{n} pairs over no layouts")
    extra = set(rng.choice(len(keys), n % len(keys), replace=False).tolist()) if n % len(keys) else set()
    return {key: n // len(keys) + (i in extra) for i, key in enumerate(keys)}


def sample_single(accepted, n, rng, where="", contrasts=CONTRASTS, types=CONTRAST_TYPES, rule="single"):
    """[(type, without, with_)]. n None: every accepted contrast, by type, layout and contrast. Otherwise n spread
    over the types (quotas(): 10, or 11 with len for single_plus_bfs); within a type the slots alternate between its
    contrasts (table order), and each slot draws a layout uniformly among those with that contrast accepted and not
    yet used by the type."""
    if n is None:
        layouts = sorted(set().union(*accepted.values()))
        return [(c.type, *accepted[i][layout]) for t in types for layout in layouts
                for i, c in enumerate(contrasts) if c.type == t and layout in accepted[i]]
    picked = []
    for t, quota in quotas(n, types, rng).items():
        own = [i for i, c in enumerate(contrasts) if c.type == t]
        used = set()
        for slot in range(quota):
            i = own[slot % len(own)]
            free = sorted(set(accepted[i]) - used)
            if not free:
                c = contrasts[i]
                raise QuotaError(f"{where}{rule}: type {t} needs {quota} pairs from distinct layouts; slot {slot + 1} "
                                 f"({c.without}/{c.with_}) has no layout left ({len(accepted[i])} layouts accept it)")
            layout = free[int(rng.integers(len(free)))]
            used.add(layout)
            picked.append((t, *accepted[i][layout]))
    return picked


def sample_arbitrary(cands, n, rng, where="", rule="arbitrary"):
    """[(a, b)]: n // L pairs per layout of the pool (cands: {layout: candidate pairs}), the remainder to layouts drawn
    by the RNG, each layout's pairs uniform without replacement among its candidates."""
    picked = []
    for layout, quota in quotas(n, sorted(cands), rng).items():
        pairs = cands[layout]
        if quota > len(pairs):
            raise QuotaError(f"{where}{rule}: layout {layout} needs {quota} pairs, has {len(pairs)} candidates")
        picked += [pairs[i] for i in sorted(rng.choice(len(pairs), quota, replace=False).tolist())]
    return picked


def sample_matched(cands, counts, rng, where="", rule="arbitrary_matched"):
    """[(a, b)]: per category (SS, SF, FF) counts[category] pairs. The layouts with candidates left are drawn without
    replacement, in rounds (a fresh random order once all are used); each draw takes one of the layout's remaining
    candidates uniformly."""
    picked = []
    for cat in CATEGORIES:
        left = {layout: list(pairs) for layout, pairs in sorted(cands[cat].items()) if pairs}
        need, order = counts.get(cat, 0), []
        for _ in range(need):
            if not order:
                order = [layout for layout in left if left[layout]]
                if not order:
                    total = sum(map(len, cands[cat].values()))
                    raise QuotaError(f"{where}{rule}: {cat} needs {need} pairs, has {total} candidates")
                order = [order[i] for i in rng.permutation(len(order))]
            pairs = left[order.pop(0)]
            picked.append(pairs.pop(int(rng.integers(len(pairs)))))
    return picked


def orient(pairs, rng, types=None):
    """Pairs with their A/B order drawn by the RNG (one draw per pair, in order), labelled."""
    types = [""] * len(pairs) if types is None else types
    flips = rng.random(len(pairs)) < 0.5
    out = []
    for (a, b), t, flip in zip(pairs, types, flips):
        a, b = sorted((a, b), key=lambda c: c.clip_index)  # a canonical order first, whatever the rule's
        out.append(make_pair(b, a, t) if flip else make_pair(a, b, t))
    return out


def _build_base(clips, pairs, cfg, split, log=None):
    """The base rules (RULES) of a pool, and their candidate counts: single on its pair clips (`pairs`), arbitrary,
    arbitrary_matched and all on its tree clips (`clips`)."""
    layouts = by_layout(clips)
    pair_layouts = by_layout(pairs)
    accepted = accepted_contrasts(pair_layouts, cfg.points)
    arbitrary, matched, every = candidates(layouts)
    counts = candidate_counts(pair_layouts, accepted, arbitrary, matched, every)
    if log:
        log(candidates_line(split, counts))
    rngs = {rule: rng_from(pairing_entropy(cfg.dataset_seed, split, rule)) for rule in RULES}
    where = f"{split} "
    single = sample_single(accepted, cfg.pairs_per_rule(split), rngs["single"], where)
    mix = Counter(category(a, b) for _, a, b in single)
    sampled = {
        "single": [(a, b) for _, a, b in single],
        "arbitrary": sample_arbitrary(arbitrary, len(single), rngs["arbitrary"], where),
        "arbitrary_matched": sample_matched(matched, mix, rngs["arbitrary_matched"], where),
        "all": [pair for layout in sorted(every) for pair in every[layout]]}
    rules = {rule: orient(pairs, rngs[rule], [t for t, _, _ in single] if rule == "single" else None)
             for rule, pairs in sampled.items()}
    return rules, counts


def len_quota(n):
    """single_plus_bfs's len pairs on a train file of n pairs: a base type's quota (n // 10), at least 1."""
    return max(1, n // len(CONTRAST_TYPES))


def fast_candidates(layouts):
    """The candidates with the fast clip that build_plus adds from: (arbitrary {layout: pairs}, arbitrary_matched
    {category: {layout: pairs}}, all {layout: pairs}), layouts without any left out (sorted)."""
    arbitrary, matched, every = candidates(layouts, plus_bfs=True)
    keep = lambda by: {layout: ps for layout, ps in ((layout, [p for p in pairs if with_fast(*p)])
                                                     for layout, pairs in sorted(by.items())) if ps}
    return keep(arbitrary), {cat: keep(matched[cat]) for cat in CATEGORIES}, keep(every)


def build_plus(clips, pairs, cfg, split, base, log=None):
    """The plus_bfs rules (PLUS_BFS_RULES) of a pool with the fast clips (`clips`: tree and fast clips; `pairs`: the
    single pair clips, whose contrasts are counted for single_plus_bfs), each its base rule's pairs
    (`base`: {rule: [Pair]}, kept with their A/B orders) followed by added pairs with the fast clip, drawn and then
    oriented by the plus rule's RNG:
      single_plus_bfs: len pairs (fast vs full, accepted by behaviours.accepts). Train: len_quota(pairs_per_rule)
        from distinct layouts; test (pairs_per_rule None): every accepted len contrast.
      arbitrary_plus_bfs: as many pairs as single_plus_bfs adds, from arbitrary's candidates with the fast clip and
        the fast_length_pairs (fast_candidates), spread over the layouts as arbitrary's (sample_arbitrary).
      arbitrary_matched_plus_bfs: pairs whose scores differ or fast_length_pairs, in the added len pairs' categories
        (sample_matched).
      all_plus_bfs: every within-layout pair with the fast clip.
    Returns (rules, candidate counts on the pool with the fast clips, with the counts with the fast clip under
    "with_fast"). QuotaError if the pool has no fast clips or a quota can't be met."""
    if not any(c.variant == FAST for c in clips):
        raise QuotaError(f"{split}: include_fast but the pool has no fast clips")
    name = lambda rule: group_rule("plus_bfs", rule)
    layouts = by_layout(clips)
    with_pairs = by_layout(list(clips) + list(pairs))  # single_plus_bfs: the pair designs and len (full vs fast)
    accepted = accepted_contrasts(with_pairs, cfg.points, PLUS_CONTRASTS)
    arbitrary, matched, every = candidates(layouts, plus_bfs=True)
    counts = {name(k): v for k, v in candidate_counts(with_pairs, accepted, arbitrary, matched, every, PLUS_CONTRASTS,
                                                       PLUS_CONTRAST_TYPES).items()}
    fast_arbitrary, fast_matched, fast_every = fast_candidates(layouts)
    flat = lambda by: [p for ps in by.values() for p in ps]
    counts[name("arbitrary")]["with_fast"] = dict(pairs=len(flat(fast_arbitrary)), **{
        cat: sum(category(*p) == cat for p in flat(fast_arbitrary)) for cat in CATEGORIES})
    counts[name("arbitrary_matched")]["with_fast"] = {cat: len(flat(fast_matched[cat])) for cat in CATEGORIES}
    counts[name("all")]["with_fast"] = dict(pairs=len(flat(fast_every)))
    if log:
        log(candidates_line(split, counts))
    rngs = {rule: rng_from(pairing_entropy(cfg.dataset_seed, split, rule)) for rule in PLUS_BFS_RULES}
    where, n = f"{split} ", cfg.pairs_per_rule(split)
    lens = {0: accepted[PLUS_CONTRASTS.index(LEN_CONTRAST)]}
    added_len = sample_single(lens, None if n is None else len_quota(n), rngs[name("single")], where,
                              (LEN_CONTRAST,), ("len",), name("single"))
    mix = Counter(category(a, b) for _, a, b in added_len)
    added = {
        name("single"): [(a, b) for _, a, b in added_len],
        name("arbitrary"): sample_arbitrary(fast_arbitrary, len(added_len), rngs[name("arbitrary")], where,
                                            name("arbitrary")),
        name("arbitrary_matched"): sample_matched(fast_matched, mix, rngs[name("arbitrary_matched")], where,
                                                  name("arbitrary_matched")),
        name("all"): flat(fast_every)}
    rules = {rule: base[base_rule(rule)] + orient(pairs, rngs[rule], ["len"] * len(pairs) if rule == name("single")
                                                  else None)
             for rule, pairs in added.items()}
    return rules, counts


def build_rules(clips, cfg, split, log=None):
    """({rule: [Pair]}, candidate counts {rule: ...}) for one pool's clips (ClipInfo): every rule of RULES (single on
    the pair clips, the others on the tree clips, as without fast clips), and with cfg.include_fast every rule of
    PLUS_BFS_RULES (build_plus: the base rule's pairs and added pairs with the fast clip). Candidate counts are logged
    before sampling; QuotaError if the pool has no pair clips or a quota can't be met."""
    kinds = {kind: [c for c in clips if clip_kind(c) == kind] for kind in ("tree", "fast", "pair")}
    if not kinds["pair"]:
        raise QuotaError(f"{split}: the pool has no single pair clips (a dataset made before them: add them with "
                         f"python3 -m semantic_prefs.generate_clips --add_single --overwrite)")
    rules, counts = _build_base(kinds["tree"], kinds["pair"], cfg, split, log=log)
    if cfg.include_fast:
        plus, plus_counts = build_plus(kinds["tree"] + kinds["fast"], kinds["pair"], cfg, split, rules, log=log)
        rules.update(plus)
        counts.update(plus_counts)
    return rules, counts


# --- label CSVs -----------------------------------------------------------------------------------------------------
def label_path(group_dir, split, rule):
    """test/0/synth_labels/<rule>/labels/preferences_raw.csv (synth_test_labels for the held-out pool)."""
    return os.path.join(aggregate_dir(group_dir), LABEL_DIRS[split], rule, LABEL_CSV)


def labels_table(rule, pairs):
    df = pd.DataFrame([pair_row(rule, pair) for pair in pairs], columns=list(PAIR_COLUMNS))
    for column in ("diff_events", "count_diff_events", "type", "family"):  # names joined with ';', never a comma
        assert not df[column].str.contains(",").any(), column
    return df


def write_labels(path, rule, pairs):
    """Write a rule's label CSV with pandas (fields quoted where needed)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    labels_table(rule, pairs).to_csv(path, index=False)


def read_labels(path):
    """A label CSV with string columns as strings (empty stays empty) and floats exactly as written (round trip, as
    writer.read_clips_csv: the scores compare exactly with the clips CSV's)."""
    return pd.read_csv(path, dtype={c: str for c in STRING_COLUMNS}, keep_default_na=False,
                       float_precision="round_trip")


# --- report ---------------------------------------------------------------------------------------------------------
def _native(x):
    return x.item() if isinstance(x, np.generic) else x


def _histogram(values):
    return dict(sorted(Counter(_native(v) for v in values).items()))


def _ratio(k, n):
    return round(k / n, 4) if n else None


def _median(values):
    values = list(values)
    return round(float(np.median(values)), 2) if values else None


def _p90(values):
    values = list(values)
    return round(float(np.percentile(values, 90)), 2) if values else None


def table_mix(df):
    """calibration.action_mix's result from a clips CSV's action columns (per tag, event_ and idle_carrying_)."""
    families = {}
    for family, rows in df.groupby("family", sort=True):
        counts, inert = families[family] = empty_counts()
        for a in ACTION_LIST:
            for tag in TAGS:
                n, k = int(rows[f"{tag}_{a}"].sum()), int(rows[f"{tag}_{a}_inert"].sum())
                for part in ("all", "idle") if tag in IDLE_TAGS else ("all", "other", "event_free"):
                    counts[part][a] += n
                    inert[part][a] += k  # inert steps fire no event
            counts["event_free"][a] -= int(rows[f"event_{a}"].sum())  # events fire in other steps only
            counts["idle_carrying"][a] = int(rows[f"idle_carrying_{a}"].sum())
            counts["idle_empty"][a] = counts["idle"][a] - counts["idle_carrying"][a]
    return mix_from_counts(families)


def pool_report(df, counts, clip_len, variants=VARIANTS):
    """A pool: clips per variant; resamples, drops and replaced layouts (`counts`: synth_dataset.json's); event
    coverage; score histograms; success modes; success lengths against the real clips; the action mix against the
    real pretrain clips."""
    successes, failures = df[df.success], df[~df.success]
    modes = {}
    for mode in ("natural", "dawdle", "late"):
        lengths = successes.length[successes.success_mode == mode]
        modes[mode] = dict(clips=len(lengths), share=_ratio(len(lengths), len(successes)),
                           median_length=_median(lengths), p90_length=_p90(lengths),
                           at_clip_len=int((lengths == clip_len).sum()))
    mix = table_mix(df)
    return dict(
        layouts=int(df.layout_index.nunique()), clips=len(df), successes=len(successes),
        variants={v: int((df.variant == v).sum()) for v in variants},
        replaced_layouts=counts.get("replaced_layouts"), resamples=counts.get("resamples"),
        dropped=counts.get("dropped"),
        events={e: dict(clips=int((df[f"count_{e}"] > 0).sum()), occurrences=int(df[f"count_{e}"].sum()))
                for e in EVENTS},
        scores=dict(success=_histogram(successes.score), failure=_histogram(failures.score)),
        success_modes=modes,
        near_misses=dict(run=int(failures.near_miss.fillna(False).sum()), failures=len(failures)),
        success_lengths=dict(clips=len(successes), median=_median(successes.length), p90=_p90(successes.length)),
        action_mix=dict(mix=mix, deviation=compare(mix)))


def single_pool_report(df):
    """The single pair clips of a pool (clip indices from 22), per design: pairs, the 'with' clip's length T, the
    stage start s and the branch step b (from the segments), the share of pairs branching at s, the share of the
    stage from b ((T - b) / (T - s): the clips share every step before b and may take the same actions for a while
    after it), and the 'without' clips' near misses and idle steps; and the pair clips' action mix against the real
    pretrain clips (calibration.compare)."""
    pairs = df[df.clip_index >= PAIR_INDEX_BASE]
    out = {}
    for ctx in PAIR_CONTEXTS:
        w, a = pairs[pairs.variant == ctx.with_], pairs[pairs.variant == ctx.without]
        if not len(w):
            out[ctx.name] = dict(pairs=0)
            continue
        s0 = [json.loads(seg)[0][2] for seg in w.segments]
        T, b = w.length.tolist(), w.branch_step.tolist()
        out[ctx.name] = dict(
            pairs=len(w), type=ctx.type, kind=ctx.kind, length=dict(median=_median(T), min=min(T), max=max(T)),
            stage_start=_median(s0), stage_steps=_median([t - x for t, x in zip(T, s0)]),
            differing_steps=_median([t - x for t, x in zip(T, b)]),
            branch_at_stage_start=_ratio(sum(x == y for x, y in zip(b, s0)), len(b)),
            differing_share_of_stage=round(float(np.mean([(t - y) / max(t - x, 1) for t, x, y in zip(T, s0, b)])), 3),
            near_misses_run=_ratio(int(a.near_miss.fillna(False).sum()), len(a)),
            without_idle_share=_ratio(int(a.steps_filler.sum()), int((a.length - a.branch_step).sum())))
    lengths = pairs.length[pairs.variant.str.endswith("_with")]
    mix = table_mix(pairs) if len(pairs) else None
    return dict(pairs=int(pairs.variant.str.endswith("_with").sum()), clips=len(pairs), steps=int(pairs.length.sum()),
                length=dict(median=_median(lengths), p90=_p90(lengths)), designs=out,
                action_mix=dict(mix=mix, deviation=compare(mix)) if mix is not None else None)


def length_stats(pairs):
    """Decisive pairs: P(winner strictly shorter), P(equal lengths) and the median winner - loser length."""
    dl = [w.length - l.length for w, l in map(winner_loser, pairs) if w is not None]
    return dict(decisive=len(dl), winner_shorter=_ratio(sum(d < 0 for d in dl), len(dl)),
                equal_length=_ratio(sum(d == 0 for d in dl), len(dl)), median_difference=_median(dl))


def idle_stats(pairs):
    """Decisive pairs: shares whose winner has fewer, as many, more idle (filler + dawdle) steps than the loser."""
    di = [w.idle - l.idle for w, l in map(winner_loser, pairs) if w is not None]
    return dict(decisive=len(di), fewer=_ratio(sum(d < 0 for d in di), len(di)),
                equal=_ratio(sum(d == 0 for d in di), len(di)), more=_ratio(sum(d > 0 for d in di), len(di)))


def rule_report(rule, pairs, layouts):
    """A rule's pairs on one pool: label and reason counts, differing events, categories, pairs per layout, flags,
    winner length per category (and, for single, winner length and idle steps per type)."""
    per_layout = Counter(p.a.layout for p in pairs)
    report = dict(
        pairs=len(pairs), labels={k: sum(p.label == k for p in pairs) for k in LABELS},
        reasons={k: sum(p.reason == k for p in pairs) for k in REASONS},
        categories={cat: sum(category(p.a, p.b) == cat for p in pairs) for cat in CATEGORIES},
        differing_events=_histogram(len(differing_events(p.a, p.b)) for p in pairs),
        pairs_per_layout=_histogram(per_layout.get(layout, 0) for layout in layouts),
        flags=dict(length_tied=sum(p.a.length == p.b.length for p in pairs),
                   near_miss_loser=sum(map(near_miss_loser, pairs)),
                   control_pair=sum(control_pair(p.a, p.b) for p in pairs)),
        success_below_failure=sum(success_below_failure(p.a, p.b) for p in pairs),
        winner_length={cat: length_stats([p for p in pairs if category(p.a, p.b) == cat]) for cat in CATEGORIES})
    if base_rule(rule) == "single":
        report["types"] = {}
        for t in contrast_set(rule)[1]:
            ps = [p for p in pairs if p.type == t]
            report["types"][t] = dict(pairs=len(ps), winner_length=length_stats(ps), winner_idle=idle_stats(ps))
    return report


def predict_shorter(pair):
    """P(A preferred) of "shorter wins": 1, 0, or 0.5 on a length tie."""
    a, b = pair.a.length, pair.b.length
    return 0.5 if a == b else float(a < b)


def predict_success_then_shorter(pair):
    return float(pair.a.success) if pair.a.success != pair.b.success else predict_shorter(pair)


# Per-clip step counts of the "fewer ... wins" baselines: no-op (inert) steps, and drops (effective and inert)
FEWER_COUNTS = dict(noops=lambda clip: int(clip.inert.sum()),
                    drops=lambda clip: int(clip.actions[ACTION_LIST.index("drop")]))


def predict_fewer(pair, kind):
    """P(A preferred) of "fewer <kind> wins" (FEWER_COUNTS): 1, 0, or 0.5 on a tie."""
    a, b = FEWER_COUNTS[kind](pair.a), FEWER_COUNTS[kind](pair.b)
    return 0.5 if a == b else float(a < b)


def predict_more_forwards(pair):
    """P(A preferred) of "more forwards wins" (every forward step, effective or blocked): 1, 0, or 0.5 on a tie. A
    single pair's 'with' clip walks with purpose where the 'without' clip idles or near-misses."""
    a, b = (int(c.actions[ACTION_LIST.index("forward")]) for c in (pair.a, pair.b))
    return 0.5 if a == b else float(a > b)


def score_predictions(pairs, predictions):
    """Accuracy of P(A preferred) predictions on the decisive pairs (1 right, 0 wrong, 0.5 undecided), overall, on
    the length-decisive pairs (lengths differ) and per category."""
    rows = [(1.0 - abs(q - (p.label == "Left")), p) for p, q in zip(pairs, predictions) if p.label != "Equal"]

    def acc(subset):
        return dict(accuracy=round(float(np.mean([s for s, _ in subset])), 4) if subset else None, pairs=len(subset))
    return dict(**acc(rows), length_decisive=acc([r for r in rows if r[1].a.length != r[1].b.length]),
                categories={cat: acc([r for r in rows if category(r[1].a, r[1].b) == cat]) for cat in CATEGORIES})


def bt_features(clip, kind):
    if kind == "actions":
        return clip.actions.astype(float)
    return np.concatenate([clip.actions - clip.inert, clip.inert]).astype(float)  # actions_inert


def bt_design(pairs, kind):
    """(X, y): feature differences A - B and P(A preferred) of the labels (1 Left, 0 Right, 0.5 Equal)."""
    width = len(ACTION_LIST) * (1 if kind == "actions" else 2)
    X = np.array([bt_features(p.a, kind) - bt_features(p.b, kind) for p in pairs]).reshape(len(pairs), width)
    y = np.array([dict(Left=1.0, Right=0.0, Equal=0.5)[p.label] for p in pairs])
    return X, y


def fit_bradley_terry(X, y, l2=BT_L2):
    """Weights w of P(A preferred) = sigmoid(w . x) for feature differences x = f(A) - f(B): the logistic loss with
    soft labels y plus l2 / 2 |w|^2, minimised by damped Newton steps. Without an intercept the model is symmetric in
    A and B: w is an observation-free reward per counted step."""
    w = np.zeros(X.shape[1])

    def objective(v):
        z = X @ v
        return float(np.sum(np.logaddexp(0.0, z) - y * z) + 0.5 * l2 * v @ v)

    loss = objective(w)
    for _ in range(100):
        p = 0.5 * (1.0 + np.tanh(0.5 * (X @ w)))
        step = np.linalg.solve((X.T * (p * (1 - p))) @ X + l2 * np.eye(len(w)), X.T @ (p - y) + l2 * w)
        t = 1.0
        while objective(w - t * step) > loss and t > 1e-8:
            t /= 2
        w = w - t * step
        loss = objective(w)
        if np.abs(t * step).max() < 1e-10:
            break
    return w


def bt_predictions(w, pairs, kind):
    if not pairs:
        return []
    X, _ = bt_design(pairs, kind)
    return (0.5 * (1.0 + np.sign(X @ w))).tolist()  # 0.5 on a zero margin


def baseline_report(train, test, test_all):
    """A rule's shortcut baselines on its test file: "shorter wins", "success, then shorter", "fewer no-ops wins",
    "fewer drops wins", and Bradley-Terry models on action counts, fitted on the rule's train file and also scored
    on test 'all'."""
    report = dict(shorter=score_predictions(test, [predict_shorter(p) for p in test]),
                  success_then_shorter=score_predictions(test, [predict_success_then_shorter(p) for p in test]),
                  **{f"fewer_{kind}": score_predictions(test, [predict_fewer(p, kind) for p in test])
                     for kind in FEWER_COUNTS},
                  more_forwards=score_predictions(test, [predict_more_forwards(p) for p in test]))
    for kind in BT_FEATURES:
        w = fit_bradley_terry(*bt_design(train, kind))
        names = list(ACTION_LIST) if kind == "actions" else [f"{a}{s}" for s in ("", "_inert") for a in ACTION_LIST]
        report[f"bt_{kind}"] = dict(weights=dict(zip(names, np.round(w, 4).tolist())),
                                    train=score_predictions(train, bt_predictions(w, train, kind)),
                                    test=score_predictions(test, bt_predictions(w, test, kind)),
                                    all=score_predictions(test_all, bt_predictions(w, test_all, kind)))
    return report


def target_report(pools, rules, baselines, group="base", single_pools=None):
    """The targets as pass/warn: per pool, the action mix (MIX_TARGETS, within calibration.TOLERANCE) of its family
    clips and of its single pair clips (`single_pools`); each shortcut baseline of SHORTCUT_TARGETS at most
    SHORTCUT_MAX on the test files of single and arbitrary_matched (their plus_bfs versions for that group, where len
    pairs are decided by length by design), which differ by at most ARMS_GAP_MAX; and at least TRAIN_PAIRS_MIN pairs
    per train file."""
    single, matched = group_rule(group, "single"), group_rule(group, "arbitrary_matched")
    def target(name, value, limit, at_most=True):
        ok = value is not None and (value <= limit if at_most else value >= limit)
        return dict(target=name, value=None if value is None else round(value, 4), limit=limit,
                    status="pass" if ok else "warn")

    targets = []
    for split, pool in pools.items():
        dev = pool["action_mix"]["deviation"]
        targets += [target(f"{split} action mix: {text.format(TOLERANCE[name])}", max_abs(dev[name]), TOLERANCE[name])
                    for name, text in MIX_TARGETS.items()]
        mix = (single_pools or {}).get(split, {}).get("action_mix")
        if mix is not None:  # the pair clips: the 'with' clips' behaviour against the 'without' clips' idle tails
            targets += [target(f"{split} single pair clips' action mix: {text.format(TOLERANCE[name])}",
                               max_abs(mix["deviation"][name]), TOLERANCE[name]) for name, text in MIX_TARGETS.items()]
    for kind, name in SHORTCUT_TARGETS.items():
        acc = {rule: baselines[rule][kind]["accuracy"] for rule in (single, matched) if rule in baselines}
        for rule, value in acc.items():
            targets.append(target(f"test {rule}: {name} <= {SHORTCUT_MAX:.2f}", value, SHORTCUT_MAX))
        if len(acc) == 2 and None not in acc.values():
            targets.append(target(f"test {single} vs {matched}: {name} differ by <= {ARMS_GAP_MAX:.2f}",
                                  abs(acc[single] - acc[matched]), ARMS_GAP_MAX))
    for rule, r in rules["train"].items():
        targets.append(target(f"train {rule}: at least {TRAIN_PAIRS_MIN} pairs (RM training needs a validation "
                              f"pair)", r["pairs"], TRAIN_PAIRS_MIN, at_most=False))
    return targets


def fast_report(df):
    """The fast clips of a pool: count, lengths, and against the other successes of their layouts (full's length,
    the shortest other success)."""
    fast = df[df.variant == FAST]
    full = dict(zip(df.layout_index[df.variant == "full"], df.length[df.variant == "full"]))
    others = df[df.success & (df.variant != FAST)].groupby("layout_index").length.min().to_dict()
    to_full = [full[i] - n for i, n in zip(fast.layout_index, fast.length) if i in full]
    to_next = [others[i] - n for i, n in zip(fast.layout_index, fast.length) if i in others]
    return dict(clips=len(fast), layouts=int(df.layout_index.nunique()),
                lengths=dict(min=_native(fast.length.min()) if len(fast) else None, median=_median(fast.length),
                             max=_native(fast.length.max()) if len(fast) else None),
                full_minus_fast=dict(median=_median(to_full), min=min(to_full, default=None)),
                shortest_success=sum(d > 0 for d in to_next), next_success_minus_fast=dict(
                    median=_median(to_next), min=min(to_next, default=None)))


def pair_report(tables, records, rules, candidates_, cfg, group="base"):
    """The report's pool, candidate, rule, baseline and target sections of a rule group (base: the rules of RULES,
    on the pools without the fast clips, as before fast clips existed; plus_bfs: those of PLUS_BFS_RULES, on the
    pools with them, plus a fast section). tables: {split: clips CSV}; records: {split: synth_dataset.json's counts};
    rules: {split: {rule: [Pair]}} (every rule of the group); candidates_: {split: {rule: counts}}."""
    plus = group == "plus_bfs"
    pair_tables = {split: df[df.clip_index >= PAIR_INDEX_BASE] for split, df in tables.items()}
    tables = {split: df[df.clip_index < (PAIR_INDEX_BASE if plus else ALL_VARIANTS.index(FAST))]
              for split, df in tables.items()}  # the tree clips (with the fast clips for plus_bfs)
    pools = {split: pool_report(tables[split], records[split], cfg.clip_len, ALL_VARIANTS if plus else VARIANTS)
             for split in SPLITS}
    layouts = {split: sorted(tables[split].layout_index.unique().tolist()) for split in SPLITS}
    written = [rule for rule in GROUP_RULES[group] if rule in cfg.rules]
    every = group_rule(group, "all")
    baselines = {rule: baseline_report(rules["train"][rule], rules["test"][rule], rules["test"][every])
                 for rule in written}
    reports = {split: {rule: rule_report(rule, rules[split][rule], layouts[split]) for rule in written}
               for split in SPLITS}
    out = dict(pools=pools, real=dict(lengths=REAL_LENGTHS, action_mix=real_mix()),
               candidates={split: {rule: c for rule, c in candidates_[split].items() if rule_group(rule) == group}
                           for split in SPLITS},
               rules=reports, baselines=baselines)
    out["single_pools"] = {split: single_pool_report(pair_tables[split]) for split in SPLITS}
    out["targets"] = target_report(pools, reports, baselines, group, out["single_pools"])
    if plus:
        out["fast"] = {split: fast_report(tables[split]) for split in SPLITS}
    return out


# --- the printed summary --------------------------------------------------------------------------------------------
def _fmt(x, digits=2):
    return "-" if x is None else f"{x:.{digits}f}"


def _counts(d):
    return ", ".join(f"{k} {v}" for k, v in d.items())


def candidates_line(split, counts):
    """One line per rule group present in `counts` ({rule: candidate counts})."""
    lines = []
    for group in ("base", "plus_bfs"):
        name = lambda base: group_rule(group, base)
        if name("single") not in counts:
            continue
        single, arbitrary, every = counts[name("single")], counts[name("arbitrary")], counts[name("all")]
        rejected = sum(s["designed"] - s["accepted"] for s in single.values())  # pairs generated, not accepted
        matched = {c: counts[name("arbitrary_matched")][c] for c in CATEGORIES}
        lines.append(f"{split} candidates: {name('single')} " + ", ".join(f"{t} {s['accepted']}"
                                                                         for t, s in single.items())
                     + f" ({rejected} generated pairs rejected); {name('arbitrary')} {arbitrary['pairs']} "
                     f"({_counts({c: arbitrary[c] for c in CATEGORIES})}); {name('arbitrary_matched')} "
                     f"{_counts(matched)}; {name('all')} {every['pairs']} "
                     f"({_counts({c: every[c] for c in CATEGORIES})})")
        if "with_fast" in arbitrary:  # plus_bfs: the pairs with the fast clip, which build_plus adds from
            lines.append(f"{split} candidates with the fast clip (added to the base files): {name('arbitrary')} "
                         f"{arbitrary['with_fast']['pairs']} "
                         f"({_counts({c: arbitrary['with_fast'][c] for c in CATEGORIES})}); "
                         f"{name('arbitrary_matched')} {_counts(counts[name('arbitrary_matched')]['with_fast'])}; "
                         f"{name('all')} {every['with_fast']['pairs']}")
    return "\n".join(lines)


def _pool_lines(split, pool):
    modes, near, lengths = pool["success_modes"], pool["near_misses"], pool["success_lengths"]
    dev, mix = pool["action_mix"]["deviation"], pool["action_mix"]["mix"]
    real = {k: f"{v['median']:.0f}/{v['p90']:.0f}" for k, v in REAL_LENGTHS.items()}
    mode_text = ", ".join(f"{m} {v['clips']} ({_fmt(v['share'])}; length median {_fmt(v['median_length'], 0)}, p90 "
                          f"{_fmt(v['p90_length'], 0)})" for m, v in modes.items())
    actions = ", ".join(f"{a} {mix['overall'][a]:.1f} ({d:+.1f})" for a, d in dev["action"].items())
    idle = ", ".join(f"{a} {mix['idle'][a]:.1f}/{mix['event_free'][a]:.1f}" for a in mix["idle"])
    carry = ", ".join(f"{a} {mix['idle_empty'][a]:.1f}/{mix['idle_carrying'][a]:.1f}" for a in mix["idle"])
    passed = ", ".join(f"{k} {'pass' if v else 'warn'}" for k, v in dev["passed"].items())
    noops = mix["noops"]
    return [
        f"{split}: {pool['layouts']} layouts, {pool['clips']} clips ({pool['successes']} successes); "
        f"{pool['replaced_layouts']} layouts replaced, {pool['resamples']} resamples, dropped {pool['dropped']}",
        "  clips per variant: " + _counts(pool["variants"]),
        f"  scores: successes {pool['scores']['success']}, failures {pool['scores']['failure']}",
        "  events (clips): " + _counts({e: v["clips"] for e, v in pool["events"].items()}),
        f"  success modes: {mode_text}; late successes at the clip length: {modes['late']['at_clip_len']}/"
        f"{modes['late']['clips']}; near misses run in {near['run']}/{near['failures']} failures",
        f"  success lengths: median {_fmt(lengths['median'], 0)}, p90 {_fmt(lengths['p90'], 0)} (real: all clips "
        f"{real['all']}, pretrain clips {real['pretrain']})",
        f"  action mix, percent (synth - real pretrain): {actions}; no-op {mix['noop']:.1f} ({dev['noop']:+.1f}); "
        f"targets {passed}",
        f"  idle (filler + dawdle) / other event-free steps: {idle}; no-op {_fmt(noops['idle'], 1)}/"
        f"{_fmt(noops['event_free'], 1)}; max |idle - event-free| {_fmt(max_abs(dev['idle_vs_event_free']), 1)} "
        f"(against every other step {_fmt(max_abs(dev['idle_vs_other']), 1)}, no-op {_fmt(noops['other'], 1)})",
        f"  idle steps empty-handed / carrying an object: {carry}; max |difference| {_fmt(max_abs(dev['carry']), 1)}",
    ]


def _rule_lines(split, rule, r):
    length = ", ".join(f"{cat} {_fmt(v['winner_shorter'])} ({_fmt(v['median_difference'], 0)})"
                       for cat, v in r["winner_length"].items() if v["decisive"])
    lines = [f"{split} {rule}: {r['pairs']} pairs; labels {_counts(r['labels'])}; reasons {_counts(r['reasons'])}; "
             f"{_counts(r['categories'])}",
             f"  differing events {{events: pairs}} {r['differing_events']}; pairs per layout {{pairs: layouts}} "
             f"{r['pairs_per_layout']}; flags {_counts(r['flags'])}; success below failure "
             f"{r['success_below_failure']}",
             f"  P(winner shorter) (median winner - loser length) per category: {length}"]
    if "types" in r:
        lines.append("  per type, P(winner shorter) (median length difference) / winner fewer idle steps: " + ", ".join(
            f"{t} {_fmt(v['winner_length']['winner_shorter'])} ({_fmt(v['winner_length']['median_difference'], 0)})"
            f" / {_fmt(v['winner_idle']['fewer'])}" for t, v in r["types"].items() if v["pairs"]))
    return lines


def _baseline_line(rule, b):
    def acc(s):
        cats = " ".join(f"{c} {_fmt(v['accuracy'])}" for c, v in s["categories"].items() if v["pairs"])
        return f"{_fmt(s['accuracy'])} [{_fmt(s['length_decisive']['accuracy'])}] ({cats})"
    bt = "; ".join(f"BT {kind}: test {acc(b[f'bt_{kind}']['test'])}, all {_fmt(b[f'bt_{kind}']['all']['accuracy'])}"
                   for kind in BT_FEATURES)
    fewer = "; ".join(f"fewer {kind} {acc(b[f'fewer_{kind}'])}" for kind in FEWER_COUNTS)
    return (f"{rule}: shorter {acc(b['shorter'])}; success, then shorter {acc(b['success_then_shorter'])}; {fewer}; "
            f"more forwards {acc(b['more_forwards'])}; {bt}")


def summary(report):
    """The printed summary of a report: every item of SPEC.md's Report list."""
    lines = ["pools:"]
    for split, pool in report["pools"].items():
        lines += _pool_lines(split, pool)
    if "fast" in report:
        lines.append("fast clips: " + "; ".join(
            f"{split} {f['clips']} of {f['layouts']} layouts, length min {f['lengths']['min']} median "
            f"{_fmt(f['lengths']['median'], 0)} max {f['lengths']['max']}; full - fast median "
            f"{_fmt(f['full_minus_fast']['median'], 0)}; the shortest success of its layout in {f['shortest_success']}"
            for split, f in report["fast"].items()))
    for split, sp in report.get("single_pools", {}).items():
        designs = ", ".join(f"{name} {d['pairs']} (T {_fmt(d['length']['median'], 0)}, b=s "
                            f"{_fmt(d['branch_at_stage_start'])}, from b {_fmt(d['differing_steps'], 0)} of "
                            f"{_fmt(d['stage_steps'], 0)})" for name, d in sp["designs"].items() if d["pairs"])
        lines.append(f"{split} single pairs: {sp['pairs']} ({sp['clips']} clips, {sp['steps']} steps; length median "
                     f"{_fmt(sp['length']['median'], 0)}, p90 {_fmt(sp['length']['p90'], 0)}); per design, pairs "
                     f"(median T, share branching at the stage start s, median steps from b of the stage's): "
                     f"{designs}")
    lines.append("candidates (before sampling):")
    lines += [candidates_line(split, counts) for split, counts in report["candidates"].items()]
    lines.append("rules:")
    for split, rules in report["rules"].items():
        for rule, r in rules.items():
            lines += _rule_lines(split, rule, r)
    lines.append("shortcut baselines on test (decisive pairs, length ties 0.5) [length-decisive pairs] (per category); "
                 "BT fitted on the rule's train file:")
    lines += ["  " + _baseline_line(rule, b) for rule, b in report["baselines"].items()]
    lines.append("targets:")
    lines += [f"  {t['status']}: {t['target']} (value {_fmt(t['value'], 3)})" for t in report["targets"]]
    if "checks" in report:
        failed = report["check_failures"]
        lines.append(f"checks: {len(report['checks']) - len(failed)} of {len(report['checks'])} passed"
                     + "".join(f"\n  FAIL {line}" for line in failed))
    return "\n".join(lines)
