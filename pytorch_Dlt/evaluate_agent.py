import gymnasium as gym
import torch
import torch.nn as nn
import yaml
import os
import time
import glob
from utils.video_utils import record_video_wrapper

# Import the specific agent class to check its type later
from agents.dqn_agent import DQNAgent

def main():
    # --- 1. Load Configuration from UI ---
    config_path = os.path.join(os.path.dirname(__file__), 'config.yaml')
    with open(config_path) as f:
        config = yaml.safe_load(f)

    # --- 2. Determine Settings from Config ---
    agent_name = config.get('play_agent_type', 'ppo').lower()
    env_name = config['env_name']
    model_path = config['load_model_path']
    device = config['device']
    render_mode = config['render_mode']
    record_video_flag = config['record_video']
    episodes_to_play = config.get('episodes_to_play', 1)

    # --- 3. Dynamically Import Generic Agent and Network Classes ---
    try:
        agent_module = __import__(f'agents.{agent_name}_agent', fromlist=['*'])
        AgentClass = getattr(agent_module, f'{agent_name.upper()}Agent')
        if agent_name in ['ppo', 'a2c']:
            NetworkClass = getattr(agent_module, 'PPONetwork' if agent_name == 'ppo' else 'ActorCriticNetwork')
    except (ImportError, AttributeError) as e:
        print(f"Error importing classes for agent '{agent_name}': {e}"); exit()

    # --- 4. Set up the Environment ---
    env_kwargs = {}
    if "LunarLander" in env_name:
        env_params = config.get('environment_params', {}).get(env_name, {})
        env_kwargs['gravity'] = env_params.get('gravity', -10.0)
        if env_params.get('enable_wind', False):
            env_kwargs['enable_wind'] = True
            env_kwargs['wind_power'] = env_params.get('wind_power', 0.0)
    
    env = gym.make(env_name, render_mode=render_mode, **env_kwargs)
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    # --- 5. Initialize Agent and Network ---
    if agent_name in ['ppo', 'a2c']:
        net_cfg = config.get(agent_name, {})
        hidden_layers = net_cfg.get('hidden_layers', [128, 128])
        activation = getattr(nn, net_cfg.get('activation', 'ReLU' if agent_name == 'ppo' else 'Tanh'))
        network = NetworkClass(obs_dim, action_dim, hidden_layers, activation)
        agent = AgentClass(env=env, network=network, config=config, device=device)
    elif agent_name == 'dqn':
        agent = AgentClass(env=env, config=config, device=device)
    else:
        print(f"Error: Agent initialization not defined for '{agent_name}'"); exit()

    # --- 6. Load Model Weights ---
    agent.load_model(model_path)
    agent.network.eval()

    # --- 7. Configure Agent for Evaluation (THE CRITICAL FIX FOR DQN) ---
    if isinstance(agent, DQNAgent):
        # For DQN, we MUST set its internal epsilon to 0 for greedy evaluation.
        # This forces it to always choose the best action.
        agent.epsilon = 0.0
        print("DQN Agent detected. Epsilon set to 0 for deterministic evaluation.")

    # --- 8. Wrap Environment for Video Recording ---
    video_dir = None
    env_to_play = env
    if record_video_flag:
        env_to_play, video_dir = record_video_wrapper(env, env_name, agent_name, episodes_to_record=episodes_to_play)

    # --- 9. Run Evaluation Loop ---
    print(f"Starting playback for {episodes_to_play} episodes...")
    all_rewards = []
    for ep in range(episodes_to_play):
        state, _ = env_to_play.reset()
        done, truncated = False, False
        total_reward, steps = 0, 0
        while not (done or truncated):
            # This generic call now works for ALL agents because the DQN
            # agent's internal state has been correctly modified.
            action = agent.act(state)
            
            next_state, reward, done, truncated, _ = env_to_play.step(action)
            total_reward += reward
            state = next_state
            steps += 1
        
        all_rewards.append(total_reward)
        print(f"Episode {ep + 1}: Reward = {total_reward:.2f}, Steps = {steps}")

    # --- 10. Clean Up and Report Results ---
    env_to_play.close()
    if env is not env_to_play: env.close()
    print("\n--- Playback Complete ---")
    if len(all_rewards) > 1:
        print(f"Average Reward over {len(all_rewards)} episodes: {sum(all_rewards) / len(all_rewards):.2f}")

    # --- 11. Send ALL Video Paths back to the UI ---
    if record_video_flag and video_dir:
        time.sleep(1)
        mp4_files = sorted(glob.glob(os.path.join(video_dir, "*.mp4")), key=os.path.getmtime)
        for video_path in mp4_files:
            print(f"VIDEO_PATH_FOR_STREAMLIT: {video_path}")

if __name__ == '__main__':
    main()