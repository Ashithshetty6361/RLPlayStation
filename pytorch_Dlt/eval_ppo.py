import argparse
import os
import time
import yaml
import json
import glob
import torch

# Prefer gymnasium, fallback to gym
try:
    import gymnasium as gym
except Exception:
    import gym

from agents.ppo_agent import PPONetwork, PPOAgent


def build_env(env_name: str):
    try:
        return gym.make(env_name, render_mode='human')
    except TypeError:
        return gym.make(env_name)
    except Exception:
        return gym.make(env_name)


def load_weights(agent, model_path: str):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    # ✅ PyTorch 2.6 fix: weights_only=False
    obj = torch.load(model_path, map_location=agent.device, weights_only=False)

    if isinstance(obj, dict) and 'model_state' in obj:
        agent.network.load_state_dict(obj['model_state'])
    else:
        agent.network.load_state_dict(obj)

    agent.network.eval()
    print(f"✅ Loaded model weights from: {model_path}")


def play(agent, env, episodes: int, delay: float):
    reset_out = env.reset()
    state = reset_out[0] if isinstance(reset_out, tuple) else reset_out

    for ep in range(episodes):
        if ep > 0:
            ro = env.reset()
            state = ro[0] if isinstance(ro, tuple) else ro

        done = False
        total_reward = 0.0
        steps = 0

        while not done:
            action = agent.act(state)
            step_out = env.step(action)

            if isinstance(step_out, tuple) and len(step_out) == 5:
                state, reward, terminated, truncated, _ = step_out
                done = bool(terminated or truncated)
            elif isinstance(step_out, tuple) and len(step_out) >= 4:
                state, reward, done, _ = step_out[:4]
            else:
                state = step_out[0]
                reward = step_out[1] if len(step_out) > 1 else 0.0
                done = bool(step_out[2]) if len(step_out) > 2 else False

            total_reward += reward
            steps += 1

            if delay > 0:
                time.sleep(delay)

        print(f"Episode {ep+1}: reward={total_reward:.2f}, steps={steps}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate PPO agent with visualization delay")
    parser.add_argument('--model', type=str, help='Path to model file (.pth or .ckpt)')
    parser.add_argument('--env', type=str, help='Gym environment')
    parser.add_argument('--episodes', type=int, default=1)
    parser.add_argument('--delay', type=float, default=0.03)
    parser.add_argument('--device', type=str, choices=['cpu', 'cuda'])
    args = parser.parse_args()

    # ✅ Correct __file__ usage
    cfg_path = os.path.join(os.path.dirname(__file__), 'config.yaml')
    config = {}

    if os.path.exists(cfg_path):
        with open(cfg_path, 'r') as f:
            config = yaml.safe_load(f)

    env_name = args.env or config.get('env_name', 'LunarLander-v3')
    device = args.device or config.get('device', 'cpu')

    if device == 'cuda' and not torch.cuda.is_available():
        print("⚠️ CUDA requested but not available, using CPU.")
        device = 'cpu'

    env = build_env(env_name)
    obs_space = env.observation_space
    act_space = env.action_space

    if not hasattr(obs_space, 'shape') or obs_space.shape is None:
        raise SystemExit("❌ Vector observation space required.")

    if not hasattr(act_space, 'n'):
        raise SystemExit("❌ Discrete action space required.")

    input_dim = obs_space.shape[0]
    output_dim = act_space.n

    ppo_cfg = config.get('ppo', {}) if isinstance(config, dict) else {}
    hidden_layers = ppo_cfg.get('hidden_layers', [128, 128])
    activation = getattr(torch.nn, ppo_cfg.get('activation', 'ReLU'))

    network = PPONetwork(input_dim, output_dim, hidden_layers, activation)

    agent = PPOAgent(
        env,
        network,
        lr=float(ppo_cfg.get('lr', 3e-4)),
        gamma=float(ppo_cfg.get('gamma', 0.99)),
        clip_epsilon=float(ppo_cfg.get('clip_epsilon', 0.2)),
        device=device,
        config=config,
    )

    # ✅ Auto-detect model if not provided
    model_path = args.model
    if model_path is None:
        best_json = os.path.join(os.path.dirname(__file__), 'models', 'best_agent.json')
        if os.path.exists(best_json):
            try:
                with open(best_json, 'r') as f:
                    best_info = json.load(f)
                best_agent = (best_info.get('agent') or best_info.get('name', '')).lower()
                if best_agent == 'ppo':
                    model_path = best_info.get('model_path') or (
                        os.path.join(best_info.get('save_path', 'results'),
                                     best_info.get('model_file', ''))
                    )
            except Exception:
                pass

        if model_path is None and os.path.isdir('results'):
            candidates = glob.glob(os.path.join('results', 'best_ppo.*'))
            if candidates:
                def score(p):
                    base = os.path.basename(p)
                    ext_score = 1 if base.endswith('.ckpt') else 0
                    try:
                        mtime = os.path.getmtime(p)
                    except Exception:
                        mtime = 0
                    return (ext_score, mtime)
                model_path = sorted(candidates, key=score, reverse=True)[0]

    if model_path is None or not os.path.exists(model_path):
        raise SystemExit("❌ Could not find PPO model. Pass --model")

    load_weights(agent, model_path)

    try:
        play(agent, env, args.episodes, args.delay)
    finally:
        try:
            env.close()
        except Exception:
            pass


# ✅ Correct block
if __name__ == "__main__":
    main()
