"""
TD3 Training Script - Simulation Mode
Trains the TD3 agent in a simulated environment before real hardware deployment
"""

import numpy as np
import time
from arm_controller import RoboticArm
from td3_agent import TD3Agent
import matplotlib.pyplot as plt


def generate_random_target():
    """Generate a random target position in the camera frame"""
    # Random position within camera frame (640x480)
    center_x = np.random.randint(150, 490)  # Keep away from edges
    center_y = np.random.randint(100, 380)
    
    target = {
        'center': (center_x, center_y),
        'class': np.random.choice(['person', 'bottle', 'scissors', 'cup']),
        'confidence': np.random.uniform(0.7, 0.95),
        'bbox': (center_x - 40, center_y - 40, center_x + 40, center_y + 40)
    }
    
    return target


def train_td3_agent(num_episodes=10, steps_per_episode=100, save_path='td3_surgical_arm_trained.pth'):
    """
    Train TD3 agent in simulation
    
    Args:
        num_episodes: Number of training episodes
        steps_per_episode: Number of steps per episode
        save_path: Path to save the trained model
    """
    print("="*70)
    print("TD3 TRAINING - SIMULATION MODE")
    print("="*70)
    print(f"Episodes: {num_episodes}")
    print(f"Steps per episode: {steps_per_episode}")
    print("="*70 + "\n")
    
    # Initialize components
    arm = RoboticArm()
    agent = TD3Agent(state_dim=12, action_dim=6, max_action=15.0)
    
    # Training metrics
    episode_rewards = []
    episode_losses = []
    
    # Training loop
    for episode in range(num_episodes):
        # Reset arm to center position
        arm.reset_position()
        agent.previous_joints = None  # Reset velocity tracking
        
        episode_reward = 0
        episode_critic_loss = []
        episode_actor_loss = []
        
        # Generate a target for this episode
        target = generate_random_target()
        
        print(f"\n[Episode {episode + 1}/{num_episodes}] Target: {target['class']} at {target['center']}")
        
        # Episode loop
        for step in range(steps_per_episode):
            # Get current state
            state = agent.get_state(arm, [target], target)
            
            # Select action with exploration noise
            action = agent.select_action(state, noise=0.2)
            
            # Apply action to arm
            agent.apply_action(arm, action)
            arm.update_smooth()  # Smooth movement
            
            # Get next state
            next_state = agent.get_state(arm, [target], target)
            
            # Calculate reward
            reward = agent.calculate_reward(arm, [target], target)
            episode_reward += reward
            
            # Check if episode is done (near limits or centered target)
            collision_risk, _ = arm.check_collision_risk()
            
            # Calculate if target is centered (success condition)
            center_x, center_y = target['center']
            current_base = arm.joints['base']
            current_shoulder = arm.joints['shoulder']
            
            # Simple heuristic: target centered if arm is pointing at it
            target_centered = abs(center_x - 320) < 50 and abs(center_y - 240) < 50
            
            done = collision_risk or target_centered
            
            # Store experience in replay buffer
            agent.replay_buffer.append((state, action, reward, next_state, done))
            
            # Train the agent (if enough samples)
            if len(agent.replay_buffer) >= 256:
                critic_loss, actor_loss = agent.train_step(batch_size=256)
                
                if critic_loss is not None:
                    episode_critic_loss.append(critic_loss)
                if actor_loss is not None:
                    episode_actor_loss.append(actor_loss)
            
            # Print progress
            if step % 20 == 0:
                print(f"  Step {step}/{steps_per_episode} | Reward: {reward:.2f} | "
                      f"Buffer: {len(agent.replay_buffer)} | "
                      f"Base: {arm.joints['base']:.1f}° | "
                      f"Shoulder: {arm.joints['shoulder']:.1f}°")
            
            if done:
                if target_centered:
                    print(f"  ✓ Target centered! Episode complete at step {step}")
                else:
                    print(f"  ⚠ Collision risk detected at step {step}")
                break
        
        # Episode summary
        avg_critic_loss = np.mean(episode_critic_loss) if episode_critic_loss else 0
        avg_actor_loss = np.mean(episode_actor_loss) if episode_actor_loss else 0
        
        episode_rewards.append(episode_reward)
        episode_losses.append(avg_critic_loss)
        
        print(f"\n[Episode {episode + 1} Summary]")
        print(f"  Total Reward: {episode_reward:.2f}")
        print(f"  Avg Critic Loss: {avg_critic_loss:.4f}")
        print(f"  Avg Actor Loss: {avg_actor_loss:.4f}" if avg_actor_loss else "  Actor Loss: Not updated yet")
        print(f"  Replay Buffer Size: {len(agent.replay_buffer)}")
        print(f"  Training Iterations: {agent.total_iterations}")
        
        # Save checkpoint every episode
        if (episode + 1) % 5 == 0 or episode == num_episodes - 1:
            checkpoint_path = f'td3_checkpoint_ep{episode + 1}.pth'
            agent.save(checkpoint_path)
            print(f"  💾 Checkpoint saved: {checkpoint_path}")
    
    # Save final trained model
    print("\n" + "="*70)
    print("TRAINING COMPLETE!")
    print("="*70)
    agent.save(save_path)
    print(f"✓ Final model saved to: {save_path}")
    print(f"✓ Total training iterations: {agent.total_iterations}")
    print(f"✓ Replay buffer size: {len(agent.replay_buffer)}")
    
    # Plot training progress
    plot_training_progress(episode_rewards, episode_losses, num_episodes)
    
    return agent, episode_rewards, episode_losses


def plot_training_progress(rewards, losses, num_episodes):
    """Plot training metrics"""
    try:
        plt.figure(figsize=(12, 5))
        
        # Plot rewards
        plt.subplot(1, 2, 1)
        plt.plot(rewards, 'b-', linewidth=2)
        plt.xlabel('Episode')
        plt.ylabel('Total Reward')
        plt.title('Training Rewards Over Time')
        plt.grid(True, alpha=0.3)
        
        # Plot losses
        plt.subplot(1, 2, 2)
        plt.plot(losses, 'r-', linewidth=2)
        plt.xlabel('Episode')
        plt.ylabel('Critic Loss')
        plt.title('Training Loss Over Time')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('td3_training_progress.png', dpi=150, bbox_inches='tight')
        print(f"\n✓ Training plot saved to: td3_training_progress.png")
        plt.show()
    except Exception as e:
        print(f"\n⚠ Could not create plot: {e}")


def test_trained_agent(agent, num_tests=5):
    """Test the trained agent"""
    print("\n" + "="*70)
    print("TESTING TRAINED AGENT")
    print("="*70)
    
    arm = RoboticArm()
    
    for test in range(num_tests):
        print(f"\nTest {test + 1}/{num_tests}")
        arm.reset_position()
        agent.previous_joints = None
        
        target = generate_random_target()
        print(f"Target: {target['class']} at {target['center']}")
        
        total_reward = 0
        for step in range(50):
            state = agent.get_state(arm, [target], target)
            action = agent.select_action(state, noise=0)  # No exploration noise
            agent.apply_action(arm, action)
            arm.update_smooth()
            
            reward = agent.calculate_reward(arm, [target], target)
            total_reward += reward
            
            if step % 10 == 0:
                print(f"  Step {step}: Reward {reward:.2f} | Base {arm.joints['base']:.1f}°")
        
        print(f"Test {test + 1} Total Reward: {total_reward:.2f}")
    
    print("\n" + "="*70)


if __name__ == "__main__":
    # Train the agent (10 episodes for quick testing, increase later)
    trained_agent, rewards, losses = train_td3_agent(
        num_episodes=10,
        steps_per_episode=100,
        save_path='td3_surgical_arm_trained.pth'
    )
    
    # Test the trained agent
    test_trained_agent(trained_agent, num_tests=5)
    
    print("\n✓ Training and testing complete!")
    print("✓ You can now use 'td3_surgical_arm_trained.pth' in your main program")
    print("\nTo continue training, run this script again with more episodes.")