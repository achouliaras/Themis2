"""Phase tagging: every step gets exactly one phase, equal to the latest-in-task phase whose definition (README.md) holds."""
import numpy as np

from tools.xplain_rm.common.env_utils import find_object_by_id, free_floor_cells, restore_state
from tools.xplain_rm.semantic_ablation.anchors import anchors_frame, phase_counts
from tools.xplain_rm.semantic_ablation.edits import Composite, SetAgentPose, SetCarrying, SetDoorState
from tools.xplain_rm.semantic_ablation.phases import PHASES, UNCLASSIFIED, phase_of, raw_phase_matches
from tools.xplain_rm.semantic_ablation.tests.helpers import apply_in_place, preserved


def test_every_rollout_step_has_exactly_one_phase(base_env, episodes):
    for episode in episodes.values():
        for t, snap in enumerate(episode.snapshots):
            restore_state(base_env, snap)
            phase = phase_of(base_env, episode.scene)
            matches = raw_phase_matches(base_env, episode.scene)
            assert phase == episode.phases[t]
            assert phase in PHASES, f"{episode.key} t={t} is {phase}"
            assert matches and phase == matches[-1], f"{episode.key} t={t}: {phase} vs raw {matches}"


def test_precedence_matches_raw_definitions_on_edited_states(base_env, episodes):
    """Door states, carrying and teleports reach combinations real rollouts rarely produce (e.g. door_unlocked)."""
    rng = np.random.default_rng(0)
    seen = set()
    for episode in episodes.values():
        scene = episode.scene
        for t in rng.choice(episode.n_steps, size=min(10, episode.n_steps), replace=False):
            restore_state(base_env, episode.snapshots[t])
            cells = free_floor_cells(base_env) + [scene.door_pos]
            for _ in range(8):
                edit = Composite(edits=(
                    SetDoorState(door_id=scene.door_id, state=str(rng.choice(["open", "closed", "locked"]))),
                    SetCarrying(obj_id=rng.choice([None, scene.ball_id, scene.key_id])),
                    SetAgentPose(pos=cells[rng.integers(len(cells))], direction=int(rng.integers(4))),
                ))
                with preserved(base_env):
                    try:
                        apply_in_place(edit, base_env, scene)
                    except AssertionError:
                        continue   # invalid combination (e.g. teleport onto a closed door)
                    if any(find_object_by_id(base_env, oid)[0] is None for oid in (scene.ball_id, scene.key_id)):
                        continue   # an object was displaced out of the world: outside the phase model
                    matches = raw_phase_matches(base_env, scene)
                    phase = phase_of(base_env, scene)
                    assert phase == (matches[-1] if matches else UNCLASSIFIED), (phase, matches)
                    seen.add(phase)
    assert {"door_unlocked", "door_open", "goal_room", "carrying_key"} <= seen


def test_report_phase_counts(episodes, anchors):
    counts = phase_counts(episodes)
    anchor_counts = anchors_frame(anchors).groupby(["phase", "seed_split"]).size().unstack(fill_value=0)
    print("\nsteps per phase (quick preset):\n", counts.to_string())
    print("\nanchors per phase (quick preset):\n", anchor_counts.to_string())
    print("\nphases with no steps:", [p for p in PHASES if p not in counts.index])
    assert set(counts.index) <= set(PHASES)
