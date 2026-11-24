import numpy as np

# -------------------------------------------------------------------------------------------------------------------
# --- The synthetic teacher's query selection (B-Pref, Lee et al. 2021, Section 5.3 and Appendix C) ---
# -------------------------------------------------------------------------------------------------------------------
# Pairs of one reward-learning round's episodes: whole, cut to their first steps, or B-Pref's random segments
# (`PreferenceBuffer.sample_queries`). Uniform draws the pairs directly; the others draw `query_candidates` x n pairs
# uniformly (B-Pref's large_batch) and keep n of them:
#   Disagreement   the largest spread (std) over the ensemble members of their preference probabilities
#   Entropy        the largest entropy of the reward model's preference probability
#   KCenter        coverage: greedy k-center on the pairs' features (B-Pref's KCenterGreedy), against the pairs
#                  already labelled. The features are the mean observations of each side, which work at any length,
#                  or B-Pref's concatenated states, which need a fixed length
#   KCenterDisagreement / KCenterEntropy   the half of the candidates with the largest disagreement / entropy, then
#                  KCenter on them
# (The human pipeline's samplers, which work on video files, are video_pipeline.py's: these six among them, on the
# recorded clips, in bpref_human.py.)
SYNTHETIC_STRATEGIES = ("Uniform", "Disagreement", "Entropy", "KCenter", "KCenterDisagreement", "KCenterEntropy")
# The strategies that need the ensemble members trained each on its own loss: with the loss on the members' mean
# return only their mean is fitted, so their spread is not an uncertainty
MEMBER_STRATEGIES = ("Disagreement", "KCenterDisagreement")
KCENTER_FEATURES = ("mean", "states")


def uniform_pairs(episode_ids: np.ndarray, n_pairs: int) -> np.ndarray:
    """
    B-Pref's uniform sampling for whole episodes: min(n_pairs, N (N - 1) / 2) distinct unordered pairs of the N
    episodes, drawn uniformly without replacement, in random order and each in a random order: (n, 2) episode ids.
    """
    ids = np.asarray(episode_ids)
    n_episodes = len(ids)
    total = n_episodes * (n_episodes - 1) // 2
    k = min(int(n_pairs), total)
    if k <= 0:
        return np.empty((0, 2), dtype=ids.dtype if ids.size else int)
    if total <= 1_000_000:
        first, second = np.triu_indices(n_episodes, k=1)
        chosen = np.random.choice(total, size=k, replace=False)
        pairs = np.stack([first[chosen], second[chosen]], axis=1)
    else:
        seen, rows = set(), []
        while len(rows) < k:
            i, j = np.random.randint(n_episodes, size=2)
            if i != j and (min(i, j), max(i, j)) not in seen:
                seen.add((min(i, j), max(i, j)))
                rows.append((i, j))
        pairs = np.array(rows)
    swap = np.random.rand(k) < 0.5
    pairs[swap] = pairs[swap, ::-1]
    return ids[pairs]


def uniform_segment_pairs(episode_ids: np.ndarray, n_pairs: int) -> np.ndarray:
    """
    The episodes of B-Pref's segment queries (`get_queries`): each side drawn on its own, uniformly and with replacement,
    so that a pair can hold two segments of one episode: (n_pairs, 2) episode ids.
    """
    ids = np.asarray(episode_ids)
    return np.stack([np.random.choice(ids, size=n_pairs), np.random.choice(ids, size=n_pairs)], axis=1)


def distinct_queries(queries: np.ndarray) -> np.ndarray:
    """
    Queries (n, 2, 3) without those whose sides are one slice, and without repeats of a pair in either order, keeping the
    first of each. B-Pref does not need this: its long, equal episodes rarely give the same window twice. Here episodes
    shorter than the length stay whole, so that the same slice is drawn again and again, and a slice against itself
    has the highest possible entropy.
    """
    seen, keep = set(), []
    for i, (side1, side2) in enumerate(queries.tolist()):
        key = tuple(sorted((tuple(side1), tuple(side2))))
        if side1 != side2 and key not in seen:
            seen.add(key)
            keep.append(i)
    return queries[keep]


def segment_starts(starts: np.ndarray, ends: np.ndarray, length: int) -> np.ndarray:
    """
    The first row of a window of `length` steps drawn uniformly from each episode (rows [start, end)); an episode of at
    most `length` steps has only its own start. Every window can be drawn: B-Pref's code draws the offset from
    T - H values, which leaves out the last window, so that an episode's last step is never queried. There B-Pref's
    rewards are dense; here the only reward is at that step.
    """
    room = np.maximum(np.asarray(ends) - np.asarray(starts) - length, 0)
    return np.asarray(starts) + np.floor(np.random.rand(len(room)) * (room + 1)).astype(np.int64)


def preference_probabilities(returns: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """
    Each predictor's probability that the second episode of each pair is preferred (Bradley-Terry on the returns, as
    the preference loss): returns (predictors, episodes) indexed by the pairs' entries -> (predictors, pairs).
    """
    returns = np.asarray(returns, dtype=np.float64)  # (in float32 a gap above 17.5 rounds to 1, which the entropy cannot take)
    diff = returns[:, pairs[:, 1]] - returns[:, pairs[:, 0]]
    return 0.5 * (1.0 + np.tanh(0.5 * diff))  # the sigmoid, without overflow


def disagreement_scores(member_returns: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """B-Pref's ensemble disagreement: the std over the members of their preference probabilities, per pair."""
    return preference_probabilities(member_returns, pairs).std(axis=0)


def entropy_scores(predictor_returns: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """B-Pref's entropy: the entropy of each predictor's preference probability, averaged over the predictors."""
    p = np.clip(preference_probabilities(predictor_returns, pairs), 1e-12, 1 - 1e-12)
    return (-(p * np.log(p) + (1 - p) * np.log(1 - p))).mean(axis=0)


def _min_distances(points: np.ndarray, others: np.ndarray) -> np.ndarray:
    # Euclidean distance of each point to its nearest other point (without the points x others x features array)
    squared = (points * points).sum(1)[:, None] + (others * others).sum(1)[None] - 2.0 * points @ others.T
    return np.sqrt(np.maximum(squared, 0.0)).min(axis=1)


def kcenter_greedy(candidates: np.ndarray, labelled: np.ndarray, n: int) -> np.ndarray:
    """
    B-Pref's coverage selection (KCenterGreedy): n candidates, each the farthest (Euclidean, from its nearest one) from
    the labelled points and the candidates selected before it. Without labelled points the first pick is the first
    candidate (they are in random order). candidates (C, features), labelled (L, features) -> indices of candidates.
    """
    candidates = np.asarray(candidates, dtype=np.float64)
    n = min(int(n), len(candidates))
    dist = np.full(len(candidates), np.inf)
    if len(labelled):
        dist = _min_distances(candidates, np.asarray(labelled, dtype=np.float64))
    selected = []
    for _ in range(n):
        i = int(np.argmax(dist))
        selected.append(i)
        dist = np.minimum(dist, np.sqrt(((candidates - candidates[i]) ** 2).sum(axis=1)))
        dist[selected] = -np.inf  # (a candidate equal to a selected one would tie at 0)
    return np.array(selected, dtype=int)


def select_pairs(strategy: str, candidates: np.ndarray, n: int, member_returns=None, predictor_returns=None,
                 candidate_features=None, labelled_features=None) -> np.ndarray:
    """
    Indices of the n candidate pairs a strategy queries. Disagreement needs `member_returns` (members, episodes),
    Entropy `predictor_returns` (predictors, episodes), KCenter the pairs' features (candidates' and labelled pairs').
    """
    if strategy not in SYNTHETIC_STRATEGIES:
        raise ValueError(f"Unknown sampling strategy '{strategy}' for the synthetic teacher: one of {SYNTHETIC_STRATEGIES}")
    n = min(int(n), len(candidates))
    if strategy == "Uniform":
        return np.arange(n)

    def top(scores, k):
        return np.argsort(-scores, kind="stable")[:k]
    if strategy in ("Disagreement", "Entropy"):
        scores = (disagreement_scores(member_returns, candidates) if strategy == "Disagreement"
                  else entropy_scores(predictor_returns, candidates))
        return top(scores, n)
    pool = np.arange(len(candidates))
    if strategy != "KCenter":
        # B-Pref's hybrids: k-center on the most uncertain half of the candidates
        scores = (disagreement_scores(member_returns, candidates) if strategy == "KCenterDisagreement"
                  else entropy_scores(predictor_returns, candidates))
        pool = top(scores, max(n, len(candidates) // 2))
    chosen = kcenter_greedy(candidate_features[pool], labelled_features, n)
    return pool[chosen]
