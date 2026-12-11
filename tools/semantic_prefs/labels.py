"""The label rule of a pair of annotated clips (README.md, The label rule). A clip here is anything with the success,
score and length of its annotation (compose.RealClip)."""

LABELS = ("Left", "Right", "Equal")  # A preferred, B preferred, Equal (the trainer maps them to 0, 1 and 0.5)
REASONS = ("score", "goal", "length", "equal")
CATEGORIES = ("SS", "SF", "FF")


def label(a, b):
    """(label, reason) of the pair A = a, B = b, by the label rules in order: (1) a success beats a failure; (2) the
    higher score wins; (3) equal scores, both failing: Equal; (4) both succeeding: the shorter clip wins, equal lengths
    are Equal. Reasons: score, goal (equal scores, one success), length, equal. A success scoring below a failure
    still wins by rule 1, with reason goal."""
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
    """SS (two successes), SF (one) or FF (none)."""
    return {2: "SS", 1: "SF", 0: "FF"}[a.success + b.success]
