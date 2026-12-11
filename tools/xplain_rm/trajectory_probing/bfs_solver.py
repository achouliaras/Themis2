from tools.xplain_rm.common.env_utils import ACTIONS, find_world_objects
from tools.xplain_rm.common.navigation import bfs_actions_to_interact, walkable_real


def bfs_actions_to_adjacent(base_env, target_pos):
    """Shortest turn/forward action sequence from the agent's current state to a cell adjacent to
    `target_pos`, ending with the agent facing `target_pos` (ready to pickup/toggle/drop/enter it).
    Uses the env's real dynamics; see `tools.xplain_rm.common.navigation` for other predicates."""
    return bfs_actions_to_interact(base_env, target_pos, walkable_real)


def navigate_and_act(base_env, target_pos, final_action_name):
    actions = bfs_actions_to_adjacent(base_env, target_pos)
    if actions is None:
        return []
    seq = actions + ([final_action_name] if final_action_name else [])
    return [ACTIONS[a] for a in seq]


def make_scripted_solver():
    """Returns a policy(base_env) -> action callable that plans one stage at a time from live grid state:
    pickup ball -> drop it at spawn -> pickup key -> toggle door -> walk onto goal.

    Plans from live grid state (not hardcoded coordinates), so it keeps working across different
    seeds/layouts of MiniGrid-BlockedUnlockPickup-v0.
    """
    state = {'plan': None, 'stage': 0, 'queue': [], 'spawn': None}

    def policy(base_env):
        if state['plan'] is None:
            state['spawn'] = tuple(base_env.agent_pos)
            objs = find_world_objects(base_env)
            state['plan'] = [
                (objs['Ball'][0], 'pickup'),
                (state['spawn'], 'drop'),
                (objs['Key'][0], 'pickup'),
                (objs['Door'][0], 'toggle'),
                (objs['Goal'][0], 'forward'),
            ]
        while not state['queue']:
            if state['stage'] >= len(state['plan']):
                return ACTIONS['done']
            target, final_action = state['plan'][state['stage']]
            state['stage'] += 1
            state['queue'] = navigate_and_act(base_env, target, final_action)
        return state['queue'].pop(0)

    return policy
