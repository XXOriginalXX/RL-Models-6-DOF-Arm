"""
TD3 (Twin Delayed DDPG) Agent for Intelligent Arm Control
Reinforcement Learning agent for autonomous navigation and collision avoidance
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque
import random


class Actor(nn.Module):
    """Actor network for TD3"""
    def __init__(self, state_dim, action_dim, max_action):
        super(Actor, self).__init__()
        self.l1 = nn.Linear(state_dim, 256)
        self.l2 = nn.Linear(256, 256)
        self.l3 = nn.Linear(256, action_dim)
        self.max_action = max_action
    
    def forward(self, state):
        x = F.relu(self.l1(state))
        x = F.relu(self.l2(x))
        x = torch.tanh(self.l3(x)) * self.max_action
        return x


class Critic(nn.Module):
    """Critic network (Q-function) for TD3"""
    def __init__(self, state_dim, action_dim):
        super(Critic, self).__init__()
        # Q1 architecture
        self.l1 = nn.Linear(state_dim + action_dim, 256)
        self.l2 = nn.Linear(256, 256)
        self.l3 = nn.Linear(256, 1)
        
        # Q2 architecture
        self.l4 = nn.Linear(state_dim + action_dim, 256)
        self.l5 = nn.Linear(256, 256)
        self.l6 = nn.Linear(256, 1)
    
    def forward(self, state, action):
        sa = torch.cat([state, action], 1)
        
        q1 = F.relu(self.l1(sa))
        q1 = F.relu(self.l2(q1))
        q1 = self.l3(q1)
        
        q2 = F.relu(self.l4(sa))
        q2 = F.relu(self.l5(q2))
        q2 = self.l6(q2)
        
        return q1, q2


class TD3Agent:
    """TD3 Agent for robotic arm control"""
    def __init__(self, state_dim=12, action_dim=6, max_action=15.0):
        """
        state_dim: 6 joint angles + 6 joint velocities = 12
        action_dim: 6 joint angle deltas
        max_action: maximum angle change per step (degrees)
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[TD3] Using device: {self.device}")
        
        self.actor = Actor(state_dim, action_dim, max_action).to(self.device)
        self.actor_target = Actor(state_dim, action_dim, max_action).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        
        self.critic = Critic(state_dim, action_dim).to(self.device)
        self.critic_target = Critic(state_dim, action_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=3e-4)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=3e-4)
        
        self.max_action = max_action
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # Replay buffer
        self.replay_buffer = deque(maxlen=100000)
        
        # TD3 hyperparameters
        self.discount = 0.99
        self.tau = 0.005
        self.policy_noise = 0.2
        self.noise_clip = 0.5
        self.policy_freq = 2
        
        self.total_iterations = 0
        
        # For tracking
        self.previous_joints = None
        
    def select_action(self, state, noise=0.1):
        """Select action using current policy with optional exploration noise"""
        state = torch.FloatTensor(state.reshape(1, -1)).to(self.device)
        action = self.actor(state).cpu().data.numpy().flatten()
        
        # Add exploration noise
        if noise > 0:
            action = action + np.random.normal(0, noise * self.max_action, size=self.action_dim)
            action = np.clip(action, -self.max_action, self.max_action)
        
        return action
    
    def get_state(self, arm, detections=None, target_position=None):
        """
        Construct state vector from arm and environment
        State: [6 joint angles, 6 joint velocities]
        """
        # Current joint angles (normalized to -1, 1)
        joints = np.array([arm.joints[j] for j in ['base', 'shoulder', 'elbow', 'wrist1', 'wrist2', 'wrist3']])
        joints_normalized = (joints - 90) / 90.0  # Normalize around center position
        
        # Calculate joint velocities
        if self.previous_joints is None:
            velocities = np.zeros(6)
        else:
            velocities = joints - self.previous_joints
            velocities = velocities / 15.0  # Normalize velocity
        
        self.previous_joints = joints.copy()
        
        # Combine into state vector
        state = np.concatenate([joints_normalized, velocities])
        
        return state
    
    def calculate_reward(self, arm, detections, target_object=None):
        """
        Calculate reward based on:
        - Distance to target object
        - Collision risk
        - Smooth movement
        """
        reward = 0.0
        
        # Penalty for being near joint limits
        collision_risk, risk_joint = arm.check_collision_risk()
        if collision_risk:
            reward -= 5.0
        
        # Reward for centering object in frame
        if target_object and detections:
            center_x, center_y = target_object['center']
            frame_center_x, frame_center_y = 320, 240
            
            # Distance from center (normalized)
            distance = np.sqrt((center_x - frame_center_x)**2 + (center_y - frame_center_y)**2)
            max_distance = np.sqrt(320**2 + 240**2)
            
            # Reward for being close to center
            reward += (1.0 - distance / max_distance) * 10.0
        
        # Penalty for large movements (encourage smoothness)
        if self.previous_joints is not None:
            current_joints = np.array([arm.joints[j] for j in ['base', 'shoulder', 'elbow', 'wrist1', 'wrist2', 'wrist3']])
            movement = np.abs(current_joints - self.previous_joints)
            reward -= np.sum(movement) * 0.1
        
        return reward
    
    def train_step(self, batch_size=256):
        """Train the TD3 networks on a batch of experiences"""
        
        if len(self.replay_buffer) < batch_size:
            return None, None  # Not enough samples yet
        
        # Sample batch from replay buffer
        batch = random.sample(self.replay_buffer, batch_size)
        state, action, reward, next_state, done = zip(*batch)
        
        state = torch.FloatTensor(np.array(state)).to(self.device)
        action = torch.FloatTensor(np.array(action)).to(self.device)
        reward = torch.FloatTensor(reward).unsqueeze(1).to(self.device)
        next_state = torch.FloatTensor(np.array(next_state)).to(self.device)
        done = torch.FloatTensor(done).unsqueeze(1).to(self.device)
        
        # ===== CRITIC UPDATE =====
        with torch.no_grad():
            # Target policy smoothing
            noise = (torch.randn_like(action) * self.policy_noise).clamp(
                -self.noise_clip, self.noise_clip
            )
            next_action = (self.actor_target(next_state) + noise).clamp(
                -self.max_action, self.max_action
            )
            
            # Compute target Q-values
            target_Q1, target_Q2 = self.critic_target(next_state, next_action)
            target_Q = torch.min(target_Q1, target_Q2)
            target_Q = reward + (1 - done) * self.discount * target_Q
        
        # Current Q estimates
        current_Q1, current_Q2 = self.critic(state, action)
        
        # Critic loss
        critic_loss = F.mse_loss(current_Q1, target_Q) + F.mse_loss(current_Q2, target_Q)
        
        # Optimize critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()
        
        actor_loss_value = None
        
        # ===== ACTOR UPDATE (delayed) =====
        self.total_iterations += 1
        if self.total_iterations % self.policy_freq == 0:
            # Actor loss
            actor_loss = -self.critic(state, self.actor(state))[0].mean()
            actor_loss_value = actor_loss.item()
            
            # Optimize actor
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()
            
            # Update target networks
            for param, target_param in zip(self.critic.parameters(), 
                                           self.critic_target.parameters()):
                target_param.data.copy_(
                    self.tau * param.data + (1 - self.tau) * target_param.data
                )
            
            for param, target_param in zip(self.actor.parameters(), 
                                           self.actor_target.parameters()):
                target_param.data.copy_(
                    self.tau * param.data + (1 - self.tau) * target_param.data
                )
        
        return critic_loss.item(), actor_loss_value
    
    def autonomous_control(self, arm, detections):
        """
        Autonomous control using TD3 policy
        Returns action to be applied to arm
        """
        if not detections:
            return None
        
        # Select target object (highest priority)
        target = self.select_target(detections)
        
        # Get current state
        state = self.get_state(arm, detections, target)
        
        # Select action using policy (with minimal noise for deployment)
        action = self.select_action(state, noise=0.05)
        
        # Calculate reward for learning
        reward = self.calculate_reward(arm, detections, target)
        
        return action, target, reward
    
    def select_target(self, detections):
        """Select target object for tracking"""
        if not detections:
            return None
        
        # Priority: person > surgical tools > other objects
        priority_order = ['person', 'scissors', 'knife', 'bottle', 'cup', 'bowl']
        
        for priority_class in priority_order:
            for det in detections:
                if det['class'] == priority_class:
                    return det
        
        # Return highest confidence detection
        return max(detections, key=lambda x: x['confidence'])
    
    def apply_action(self, arm, action):
        """Apply TD3 action to robotic arm"""
        joint_names = ['base', 'shoulder', 'elbow', 'wrist1', 'wrist2', 'wrist3']
        
        for i, joint_name in enumerate(joint_names):
            if i < len(action):
                # Scale action to reasonable movement
                delta = float(action[i])
                arm.move_delta(joint_name, delta)
    
    def save(self, filename):
        """Save model weights"""
        torch.save({
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'actor_target': self.actor_target.state_dict(),
            'critic_target': self.critic_target.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict(),
            'total_iterations': self.total_iterations
        }, filename)
        print(f"[TD3] Model saved to {filename}")
    
    def load(self, filename):
        """Load model weights"""
        try:
            checkpoint = torch.load(filename, map_location=self.device)
            self.actor.load_state_dict(checkpoint['actor'])
            self.critic.load_state_dict(checkpoint['critic'])
            self.actor_target.load_state_dict(checkpoint['actor_target'])
            self.critic_target.load_state_dict(checkpoint['critic_target'])
            self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer'])
            self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer'])
            self.total_iterations = checkpoint.get('total_iterations', 0)
            print(f"[TD3] Model loaded from {filename}")
            print(f"[TD3] Training iterations: {self.total_iterations}")
            return True
        except Exception as e:
            print(f"[TD3] Could not load model: {e}")
            print(f"[TD3] Starting with fresh untrained model")
            return False