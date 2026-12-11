import torch as th
from stable_baselines3.common.utils import obs_as_tensor

from tools.xplain_rm.common.env_utils import obs_img_to_model_input, reset_to_seed


def rollout_probe(env, model, r_model, action_source, seed=0, max_steps=60, record_frames=False):
    """Roll out `action_source` from a seeded reset, recording the RM's reward at every step.

    `action_source` is either a fixed list of actions, or a callable policy(base_env) -> action
    (e.g. the scripted solver, which needs to see live grid state).
    """
    single_env, base_env, img = reset_to_seed(env, seed)
    device = model.device
    policy_mems = th.zeros((1, model.policy.gru_layers, model.policy.dim_policy_features), device=device)
    # A reward model with its own memories carries them over the episode; otherwise it reads the policy's
    own_memories = getattr(r_model.policy, 'own_memories', False)
    rm_mems = r_model.policy.init_memories(1, device) if own_memories else None

    log = dict(actions=[], rm_reward=[], disagreement=[], cum_rm_reward=[],
               extrinsic_reward=0.0, solved=False, steps=0, frames=[])
    if record_frames:
        log['frames'].append(base_env.render())

    cum = 0.0
    for t in range(max_steps):
        if callable(action_source):
            action = action_source(base_env)
        else:
            if t >= len(action_source):
                break
            action = int(action_source[t])

        obs_tensor = obs_as_tensor(obs_img_to_model_input(img), device)
        act_tensor = th.as_tensor([action], dtype=th.int64, device=device)
        with th.no_grad():
            r_val, dis = r_model.policy.r_hat(obs_tensor, act_tensor, rm_mems if own_memories else policy_mems,
                                              get_disagreement=True)
            _, _, _, next_mems = model.policy.forward(obs_tensor, policy_mems)
            if own_memories:
                rm_mems = r_model.policy.next_memories(obs_tensor, rm_mems)

        img, ext_rew, terminated, truncated, info = single_env.step(action)
        done = terminated or truncated

        cum += r_val.item()
        log['actions'].append(action)
        log['rm_reward'].append(r_val.item())
        log['disagreement'].append(dis.squeeze(-1).item())
        log['cum_rm_reward'].append(cum)
        log['steps'] = t + 1
        if record_frames:
            log['frames'].append(base_env.render())

        policy_mems = next_mems.detach().clone()
        if done:
            log['extrinsic_reward'] = float(ext_rew)
            log['solved'] = bool(ext_rew > 0)
            break

    return log
