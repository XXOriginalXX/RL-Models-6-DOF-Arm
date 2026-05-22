"""
Robotic Arm Controller Module
Handles 6-DOF arm joint control and light management
"""

import numpy as np
import time


class RoboticArm:
    def __init__(self):
        # 6-DOF servo positions (0-180 degrees)
        self.joints = {
            'base': 90,        # Base rotation
            'shoulder': 90,    # Shoulder pitch
            'elbow': 90,       # Elbow pitch
            'wrist1': 90,      # Wrist roll
            'wrist2': 90,      # Wrist pitch
            'wrist3': 90       # Wrist yaw/light rotation
        }
        
        # Joint limits for safety
        self.limits = {
            'base': (0, 180),
            'shoulder': (0, 180),
            'elbow': (0, 180),
            'wrist1': (0, 180),
            'wrist2': (0, 180),
            'wrist3': (0, 180)
        }
        
        # Light control
        self.light_intensity = 80  # 0-100%
        self.light_color_temp = 5000  # Kelvin (3000=warm, 6500=cool)
        
        # Movement smoothing
        self.target_joints = self.joints.copy()
        self.smooth_factor = 0.3
        
    def move_joint(self, joint_name, target_angle):
        """Move specific joint to target angle"""
        if joint_name not in self.joints:
            print(f"[ERROR] Invalid joint: {joint_name}")
            return False
        
        # Apply limits
        min_angle, max_angle = self.limits[joint_name]
        target_angle = np.clip(target_angle, min_angle, max_angle)
        
        # Set target for smooth movement
        self.target_joints[joint_name] = target_angle
        
        print(f"[ARM] {joint_name}: {self.joints[joint_name]:.1f}° → {target_angle:.1f}°")
        return True
    
    def move_delta(self, joint_name, delta_angle):
        """Move joint by relative amount"""
        if joint_name in self.joints:
            new_angle = self.joints[joint_name] + delta_angle
            return self.move_joint(joint_name, new_angle)
        return False
    
    def update_smooth(self):
        """Smooth interpolation towards target positions"""
        for joint_name in self.joints:
            current = self.joints[joint_name]
            target = self.target_joints[joint_name]
            
            # Exponential smoothing
            self.joints[joint_name] = current + (target - current) * self.smooth_factor
    
    def set_light(self, intensity=None, color_temp=None):
        """Control surgical light parameters"""
        if intensity is not None:
            self.light_intensity = np.clip(intensity, 0, 100)
            print(f"[LIGHT] Intensity: {self.light_intensity}%")
        
        if color_temp is not None:
            self.light_color_temp = np.clip(color_temp, 2700, 6500)
            color_name = "warm" if color_temp < 4000 else "neutral" if color_temp < 5500 else "cool"
            print(f"[LIGHT] Color: {color_name} ({self.light_color_temp}K)")
    
    def reset_position(self):
        """Reset all joints to center position"""
        print("[ARM] Resetting to center position")
        for joint in self.joints:
            self.target_joints[joint] = 90
    
    def get_arduino_command(self):
        """Generate Arduino serial command string"""
        # Format: base,shoulder,elbow,wrist1,wrist2,wrist3,light_intensity
        values = [int(self.joints[joint]) for joint in ['base', 'shoulder', 'elbow', 'wrist1', 'wrist2', 'wrist3']]
        values.append(int(self.light_intensity))
        
        return ",".join(map(str, values))
    
    def get_position_vector(self):
        """Get current joint positions as numpy array"""
        return np.array([self.joints[j] for j in ['base', 'shoulder', 'elbow', 'wrist1', 'wrist2', 'wrist3']])
    
    def check_collision_risk(self):
        """Check if any joint is near limits"""
        for joint_name, angle in self.joints.items():
            min_angle, max_angle = self.limits[joint_name]
            if angle < min_angle + 10 or angle > max_angle - 10:
                return True, joint_name
        return False, None