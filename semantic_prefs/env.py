"""The env, the layout of a seed (the double reset), the scene fixed at reset, layout signatures, and the selection of
the synthetic layouts under the layout filters of SPEC.md."""
import hashlib
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

from minigrid.core.world_object import Ball, Door, Goal, Key, Wall

from xplain_rm.common.env_utils import obs_img_to_model_input
from xplain_rm.common.model_loading import make_single_env  # importing it registers the repo env
from xplain_rm.semantic_ablation.anchors import heldout_seed, reset_like_trajectory_generation

ENV_NAME = "MiniGrid-BlockedUnlockPickup-v0"
RESET_CONVENTION = "double"  # reset(seed=seed), then reset(): the seed's second layout, as in the real clips

# The pools, in selection order (a test candidate is checked against every train layout). Candidates are the seeds
# SEED_BASE[split] + k, k = 0, 1, ...; "calib" holds the action-model calibration layouts.
SPLITS = ("train", "test")
SEED_BASE = {"train": 10**6, "test": 2 * 10**6, "calib": 3 * 10**6}

# Layouts the synthetic ones must differ from, both played after the double reset: the 100 real layouts (seed
# run * 1000 + env * 100, runs and envs 0-9) and xplain_rm's held-out layouts heldout_seed(k), k < 1000 (its
# semantic-ablation top-up budget).
REAL_SEEDS = tuple(run * 1000 + env * 100 for run in range(10) for env in range(10))
XPLAIN_HELDOUT_SEEDS = tuple(heldout_seed(k) for k in range(1000))
LAYOUT_FILTERS = ("goal_behind_door", "real", "heldout")


def make_env():
    """The wrapped single env (ImgObsWrapper, rgb_array rendering) of the repo's BlockedUnlockPickup with a goal
    square. Observations are HWC (7, 7, 3) uint8."""
    env = make_single_env(ENV_NAME)()
    # Without the repo env registered, gym.make silently returns MiniGrid's own box-pickup task
    assert type(env.unwrapped).__module__ == "src.env.minigrid_envs", type(env.unwrapped)
    return env


def reset_layout(env, seed):
    """Reset `env` to the layout of `seed` the way trajectory generation does (the double reset); returns the first
    observation (HWC)."""
    return reset_like_trajectory_generation(env, seed)


def model_obs(img):
    """The npz row of an observation: CHW (3, 7, 7) uint8."""
    return obs_img_to_model_input(img)[0]


def agent_pose(base_env):
    """(x, y, dir) as ints (MiniGrid stores np.int64)."""
    return int(base_env.agent_pos[0]), int(base_env.agent_pos[1]), int(base_env.agent_dir)


@dataclass(frozen=True)
class Scene:
    """Cells fixed at reset. Positions only: objects are re-fetched from the grid, since a deepcopy replaces them."""
    door_pos: tuple
    blocking_cell: tuple  # the ball's reset cell, the only first-room cell next to the door
    goal_pos: tuple


def _task_objects(base_env):
    """{type: (x, y)} of the ball, door, goal and key on the grid, each exactly once (true at reset)."""
    found = {}
    for x in range(base_env.width):
        for y in range(base_env.height):
            cell = base_env.grid.get(x, y)
            if isinstance(cell, (Ball, Door, Goal, Key)):
                assert cell.type not in found, f"more than one {cell.type}"
                found[cell.type] = (x, y)
    assert set(found) == {"ball", "door", "goal", "key"}, f"task objects found: {sorted(found)}"
    return found


def scene_from_reset(base_env):
    """The Scene of a freshly reset env. Objects are identified by type: the ball's colour can equal the door's."""
    objs = _task_objects(base_env)
    dx, dy = objs["door"]
    door = base_env.grid.get(dx, dy)
    assert door.is_locked and not door.is_open, "door not locked at reset"
    # A door in the vertical wall between the rooms, the second room at larger x
    assert isinstance(base_env.grid.get(dx, dy - 1), Wall) and isinstance(base_env.grid.get(dx, dy + 1), Wall)
    assert objs["ball"] == (dx - 1, dy), "the ball is not on the cell left of the door"
    goal = (int(base_env.goal_pos[0]), int(base_env.goal_pos[1]))
    assert objs["goal"] == goal and goal[0] > dx, (objs["goal"], goal)
    assert int(base_env.agent_pos[0]) < dx, "the agent does not start in the first room"
    return Scene(door_pos=(dx, dy), blocking_cell=(dx - 1, dy), goal_pos=goal)


def goal_behind_door(scene):
    """The goal is the second-room cell next to the door, so entering the second room reaches it."""
    return scene.goal_pos == (scene.door_pos[0] + 1, scene.door_pos[1])


def exact_signature(base_env):
    """grid.encode() bytes plus the agent pose."""
    return (base_env.grid.encode().tobytes(),) + agent_pose(base_env)


def structural_signature(base_env):
    """Door, key and goal cells and the agent pose, as 9 ints (colours ignored). Call it at reset."""
    objs = _task_objects(base_env)
    return objs["door"] + objs["key"] + objs["goal"] + agent_pose(base_env)


@lru_cache(maxsize=None)
def layout_signatures(seeds):
    """Structural signatures of the layouts of `seeds` (a tuple), after the double reset."""
    env = make_env()
    signatures = set()
    for seed in seeds:
        reset_layout(env, seed)
        signatures.add(structural_signature(env.unwrapped))
    env.close()
    return frozenset(signatures)


@dataclass(frozen=True)
class Layout:
    """A kept layout: layout `index` of its split, with its memory seed, env seed and signatures at reset."""
    split: str
    index: int        # layout i within the split
    memory_seed: int  # memory_seeds[i % n]: the policy whose memories its clips carry
    seed_index: int   # i // n: the layout's index within (split, memory seed), EE in the file names
    candidate: int    # k: env seed = SEED_BASE[split] + k
    seed: int
    scene: Scene
    exact: tuple
    structural: tuple

    @property
    def exact_id(self):
        """SHA-1 hex digest of the exact signature."""
        return hashlib.sha1(self.exact[0] + bytes(self.exact[1:])).hexdigest()

    @property
    def structural_id(self):
        dx, dy, kx, ky, gx, gy, ax, ay, d = self.structural
        return f"door={dx},{dy} key={kx},{ky} goal={gx},{gy} agent={ax},{ay} dir={d}"

    def record(self):
        """The layout's fields for CSVs and JSON (ints and strings only)."""
        return dict(split=self.split, layout_index=self.index, memory_seed=self.memory_seed,
                    seed_index=self.seed_index, candidate=self.candidate, env_seed=self.seed,
                    reset_convention=RESET_CONVENTION, exact_signature=self.exact_id,
                    structural_signature=self.structural_id)


class LayoutSelector:
    """Hands out each split's candidates in order (seed SEED_BASE[split] + k, k = 0, 1, ...), skipping a candidate
    that fails a layout filter or repeats a layout already handed out in any split. Filters and repeats compare
    structural signatures, which an exact match implies. Uses its own env."""

    def __init__(self, filters=LAYOUT_FILTERS):
        unknown = set(filters) - set(LAYOUT_FILTERS)
        if unknown:
            raise ValueError(f"unknown layout filters {sorted(unknown)}; known: {LAYOUT_FILTERS}")
        self.filters = tuple(filters)
        self.excluded = {"real": layout_signatures(REAL_SEEDS) if "real" in self.filters else frozenset(),
                         "heldout": layout_signatures(XPLAIN_HELDOUT_SEEDS) if "heldout" in self.filters
                         else frozenset()}
        self.env = make_env()
        self.taken = set()                                # structural signatures handed out
        self.next_candidate = {split: 0 for split in SEED_BASE}
        self.skipped = {split: Counter() for split in SEED_BASE}  # split -> first failed filter -> candidates

    def reasons(self, scene, structural):
        """The filters a layout fails ("duplicate": already handed out), in check order; empty if it is kept."""
        failed = []
        if "goal_behind_door" in self.filters and goal_behind_door(scene):
            failed.append("goal_behind_door")
        failed += [name for name in ("real", "heldout") if structural in self.excluded[name]]
        if structural in self.taken:
            failed.append("duplicate")
        return failed

    def take(self, split, index, memory_seeds):
        """The split's next kept layout, as layout `index` (memory seed memory_seeds[index % n]). A layout whose
        family fails is replaced by calling this again with the same index."""
        base_env = self.env.unwrapped
        while True:
            k = self.next_candidate[split]
            self.next_candidate[split] += 1
            seed = SEED_BASE[split] + k
            reset_layout(self.env, seed)
            scene = scene_from_reset(base_env)
            structural = structural_signature(base_env)
            failed = self.reasons(scene, structural)
            if failed:
                self.skipped[split][failed[0]] += 1
                continue
            self.taken.add(structural)
            n = len(memory_seeds)
            return Layout(split=split, index=index, memory_seed=int(memory_seeds[index % n]), seed_index=index // n,
                          candidate=k, seed=seed, scene=scene, exact=exact_signature(base_env),
                          structural=structural)


def select_layouts(cfg, selector=None):
    """{split: [Layout]}: the first cfg.n_layouts(split) kept layouts of each split, train first, without
    replacements. Pass a LayoutSelector to read its skip counts afterwards."""
    selector = selector if selector is not None else LayoutSelector(cfg.layout_filters)
    return {split: [selector.take(split, i, cfg.memory_seeds) for i in range(cfg.n_layouts(split))]
            for split in SPLITS}
