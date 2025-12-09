import torch
import torch.nn as nn

# Import the network classes from your agent files
from agents.dqn_agent import QNetwork
from agents.ppo_agent import PPONetwork
from agents.a2c_agent import ActorCriticNetwork

def print_model_summary(model, model_name="Model"):
    """
    Prints a summary of a PyTorch model, including layers and parameter counts.
    This version uses robust formatting that is compatible with all Python 3 versions.
    """
    print("-" * 65)
    print(f"{model_name} Summary")
    print("-" * 65)
    # Define the column headers
    header = f"{'Layer (type)':<40} {'Output Shape':<15} {'Param #':>10}"
    print(header)
    print("=" * 65)
    
    total_params = 0
    # We only want to print the direct children modules, not every submodule.
    for name, module in model.named_children():
        # Check if the child module has its own children (like nn.Sequential)
        is_container = any(module.named_children())
        if is_container:
            # If it's a container (like the 'model' or 'feature' Sequential blocks), iterate through its layers
            for sub_name, sub_module in module.named_children():
                if isinstance(sub_module, nn.Linear):
                    param_count = sum(p.numel() for p in sub_module.parameters())
                    total_params += param_count
                    output_shape = f"[-1, {sub_module.out_features}]"
                    layer_name_str = f"{name}.{sub_name} ({sub_module.__class__.__name__})"
                    # Print formatted row
                    print(f"{layer_name_str:<40} {output_shape:<15} {param_count:>10,}")
        elif isinstance(module, nn.Linear):
            # If it's a standalone Linear layer (like 'actor' or 'critic')
            param_count = sum(p.numel() for p in module.parameters())
            total_params += param_count
            output_shape = f"[-1, {module.out_features}]"
            layer_name_str = f"{name} ({module.__class__.__name__})"
            print(f"{layer_name_str:<40} {output_shape:<15} {param_count:>10,}")

    print("=" * 65)
    print(f"Total params: {total_params:,}")
    print(f"Trainable params: {total_params:,}")
    print("-" * 65)
    print("\n")


def main():
    # Define the dimensions for the Lunar Lander environment
    STATE_SIZE = 8
    ACTION_SIZE = 4

    # --- DQN Model Summary ---
    dqn_network = QNetwork(input_dim=STATE_SIZE, output_dim=ACTION_SIZE, hidden_layers=[64, 64])
    print_model_summary(dqn_network, "DQN (QNetwork)")

    # --- PPO Model Summary ---
    ppo_network = PPONetwork(input_dim=STATE_SIZE, output_dim=ACTION_SIZE, hidden_layers=[128, 128])
    print_model_summary(ppo_network, "PPO (PPONetwork)")

    # --- A2C Model Summary ---
    # Note: The A2C network architecture is identical to PPO in this project.
    a2c_network = ActorCriticNetwork(input_dim=STATE_SIZE, output_dim=ACTION_SIZE, hidden_layers=[128, 128])
    print_model_summary(a2c_network, "A2C (ActorCriticNetwork)")


if __name__ == '__main__':
    main()