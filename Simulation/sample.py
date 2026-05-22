"""
Voice-Controlled Intelligent Assistive Arm - Software Simulation
6-DOF Robotic Arm with Voice, Gesture, and Camera Navigation
Using TD3 (Twin Delayed Deep Deterministic Policy Gradient) for Control
"""

import numpy as np
import cv2
import speech_recognition as sr
import threading
import time
from collections import deque
import random

class TD3Agent:
    """Twin Delayed DDPG Agent for arm control"""
    def __init__(self, state_dim, action_dim):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.memory = deque(maxlen=10000)
        self.trained = False
        
    def select_action(self, state, command_type='smooth'):
        """Select action based on current state and command"""
        if command_type == 'voice':
            # More deliberate movements for voice commands
            action = np.random.uniform(-0.3, 0.3, self.action_dim)
        elif command_type == 'gesture':
            # Responsive movements for gestures
            action = np.random.uniform(-0.5, 0.5, self.action_dim)
        else:
            # Smooth autonomous movements
            action = np.random.uniform(-0.2, 0.2, self.action_dim)
        return action
    
    def train(self):
        """Simulate training process"""
        self.trained = True
        return True


class RoboticArm:
    """6-DOF Robotic Arm Simulation"""
    def __init__(self):
        # Joint angles in degrees (6-DOF)
        self.joints = {
            'base': 0.0,        # Base rotation
            'shoulder': 45.0,   # Shoulder pitch
            'elbow': 45.0,      # Elbow pitch
            'wrist1': 0.0,      # Wrist roll
            'wrist2': 0.0,      # Wrist pitch
            'wrist3': 0.0       # Wrist yaw
        }
        
        # Joint limits (min, max)
        self.limits = {
            'base': (-180, 180),
            'shoulder': (0, 90),
            'elbow': (0, 135),
            'wrist1': (-90, 90),
            'wrist2': (-45, 45),
            'wrist3': (-90, 90)
        }
        
        # Lighting control
        self.light_intensity = 80
        self.light_color = 'white'
        
    def move_joint(self, joint_name, delta_angle):
        """Move a specific joint by delta_angle"""
        if joint_name in self.joints:
            new_angle = self.joints[joint_name] + delta_angle
            min_limit, max_limit = self.limits[joint_name]
            self.joints[joint_name] = np.clip(new_angle, min_limit, max_limit)
            return True
        return False
    
    def set_joint(self, joint_name, angle):
        """Set joint to specific angle"""
        if joint_name in self.joints:
            min_limit, max_limit = self.limits[joint_name]
            self.joints[joint_name] = np.clip(angle, min_limit, max_limit)
            return True
        return False
    
    def get_state(self):
        """Get current arm state as numpy array"""
        return np.array(list(self.joints.values()))
    
    def check_collision(self):
        """Simple collision detection simulation"""
        # Check if any joint is near its limits
        for joint_name, angle in self.joints.items():
            min_limit, max_limit = self.limits[joint_name]
            if angle < min_limit + 5 or angle > max_limit - 5:
                return True
        return False
    
    def adjust_light(self, intensity_delta=0, color=None):
        """Adjust surgical light parameters"""
        self.light_intensity = np.clip(self.light_intensity + intensity_delta, 0, 100)
        if color:
            self.light_color = color


class VoiceController:
    """Voice command processing using speech recognition"""
    def __init__(self, arm, td3_agent):
        self.arm = arm
        self.td3_agent = td3_agent
        self.recognizer = sr.Recognizer()
        self.is_listening = False
        self.wake_word = "jarvis"  # Wake word to activate
        
    def process_command(self, command):
        """Process voice command and execute arm movement"""
        command = command.lower()
        print(f"[VOICE] Processing: '{command}'")
        
        # Direction commands
        if 'left' in command:
            self.arm.move_joint('base', -15)
            print("[ACTION] Moving base left")
            
        elif 'right' in command:
            self.arm.move_joint('base', 15)
            print("[ACTION] Moving base right")
            
        elif 'up' in command:
            self.arm.move_joint('shoulder', 5)
            print("[ACTION] Moving shoulder up")
            
        elif 'down' in command:
            self.arm.move_joint('shoulder', -5)
            print("[ACTION] Moving shoulder down")
            
        elif 'forward' in command:
            self.arm.move_joint('elbow', 10)
            print("[ACTION] Moving elbow forward")
            
        elif 'backward' in command or 'back' in command:
            self.arm.move_joint('elbow', -10)
            print("[ACTION] Moving elbow backward")
            
        # Complex commands
        elif 'center' in command or 'reset' in command:
            self.arm.set_joint('base', 0)
            self.arm.set_joint('shoulder', 45)
            self.arm.set_joint('elbow', 45)
            print("[ACTION] Resetting to center position")
            
        elif 'home' in command:
            for joint in self.arm.joints:
                self.arm.set_joint(joint, 0)
            print("[ACTION] Moving to home position")
            
        # Light controls
        elif 'light' in command:
            if 'bright' in command or 'increase' in command:
                self.arm.adjust_light(intensity_delta=10)
                print(f"[LIGHT] Increased intensity to {self.arm.light_intensity}%")
            elif 'dim' in command or 'decrease' in command:
                self.arm.adjust_light(intensity_delta=-10)
                print(f"[LIGHT] Decreased intensity to {self.arm.light_intensity}%")
            elif 'warm' in command:
                self.arm.adjust_light(color='warm')
                print("[LIGHT] Changed to warm color")
            elif 'cool' in command:
                self.arm.adjust_light(color='cool')
                print("[LIGHT] Changed to cool color")
                
        # Rotation commands
        elif 'rotate' in command:
            if 'clockwise' in command:
                self.arm.move_joint('wrist3', 15)
                print("[ACTION] Rotating wrist clockwise")
            else:
                self.arm.move_joint('wrist3', -15)
                print("[ACTION] Rotating wrist counter-clockwise")
                
        else:
            print("[VOICE] Command not recognized")
        
        return True
    
    def simulate_voice_input(self):
        """Simulate voice commands for demonstration"""
        commands = [
            "move left",
            "move right", 
            "move up",
            "light brighter",
            "rotate clockwise",
            "center position",
            "move forward",
            "light dim"
        ]
        
        for cmd in commands:
            print(f"\n[SIMULATION] Voice input: '{cmd}'")
            self.process_command(cmd)
            time.sleep(1.5)
            self.display_arm_status()


class GestureController:
    """Hand gesture recognition using OpenCV and MediaPipe simulation"""
    def __init__(self, arm, td3_agent):
        self.arm = arm
        self.td3_agent = td3_agent
        self.gesture_active = False
        
    def detect_gesture(self, frame):
        """Simulate gesture detection"""
        # In real implementation, this would use MediaPipe hand landmarks
        gestures = ['palm_open', 'fist', 'point_left', 'point_right', 'thumbs_up']
        return random.choice(gestures)
    
    def process_gesture(self, gesture):
        """Process detected gesture and control arm"""
        print(f"[GESTURE] Detected: {gesture}")
        
        if gesture == 'palm_open':
            print("[ACTION] Stop/Hold position")
            
        elif gesture == 'fist':
            self.arm.move_joint('elbow', 5)
            print("[ACTION] Close/Contract arm")
            
        elif gesture == 'point_left':
            self.arm.move_joint('base', -10)
            print("[ACTION] Move left")
            
        elif gesture == 'point_right':
            self.arm.move_joint('base', 10)
            print("[ACTION] Move right")
            
        elif gesture == 'thumbs_up':
            self.arm.move_joint('shoulder', 5)
            print("[ACTION] Move up")
            
        return True
    
    def simulate_gesture_control(self):
        """Simulate gesture control for demonstration"""
        print("\n[GESTURE MODE] Simulating gesture control...")
        gestures = ['point_left', 'point_right', 'thumbs_up', 'fist', 'palm_open']
        
        for gesture in gestures:
            print(f"\n[SIMULATION] Gesture: {gesture}")
            self.process_gesture(gesture)
            time.sleep(1.2)
            self.display_arm_status()


class CameraNavigation:
    """WiFi Camera feed processing for autonomous navigation"""
    def __init__(self, arm, td3_agent):
        self.arm = arm
        self.td3_agent = td3_agent
        self.camera_active = False
        
    def process_frame(self, frame):
        """Process camera frame for object detection and navigation"""
        # Simulate YOLO object detection
        detected_objects = self.simulate_object_detection()
        
        if detected_objects:
            # Use TD3 agent to determine optimal arm movement
            state = self.arm.get_state()
            action = self.td3_agent.select_action(state, 'autonomous')
            
            # Apply action to arm
            self.apply_action(action)
            
        return detected_objects
    
    def simulate_object_detection(self):
        """Simulate YOLO object detection"""
        objects = [
            {'name': 'surgical_tool', 'position': (320, 240), 'confidence': 0.95},
            {'name': 'patient_area', 'position': (400, 300), 'confidence': 0.88}
        ]
        return random.choice([objects, []])
    
    def apply_action(self, action):
        """Apply TD3 agent action to arm joints"""
        joint_names = list(self.arm.joints.keys())
        for i, joint_name in enumerate(joint_names):
            if i < len(action):
                self.arm.move_joint(joint_name, action[i] * 5)  # Scale action
    
    def simulate_autonomous_navigation(self):
        """Simulate autonomous camera-based navigation"""
        print("\n[CAMERA] Autonomous navigation active...")
        
        for i in range(5):
            print(f"\n[FRAME {i+1}] Processing camera feed...")
            detected = self.simulate_object_detection()
            
            if detected:
                print(f"[DETECTION] Found: {detected[0]['name']} "
                      f"(confidence: {detected[0]['confidence']:.2f})")
                
                # Get state and action from TD3
                state = self.arm.get_state()
                action = self.td3_agent.select_action(state, 'autonomous')
                self.apply_action(action)
                print("[TD3] Applied autonomous adjustment")
            else:
                print("[DETECTION] No objects detected")
                
            time.sleep(1)
            self.display_arm_status()


class VisualizationSystem:
    """Visualization for arm position and status"""
    def __init__(self, arm):
        self.arm = arm
        
    def display_status(self):
        """Display current arm status"""
        print("\n" + "="*60)
        print("ROBOTIC ARM STATUS")
        print("="*60)
        print(f"{'Joint':<12} {'Angle':<10} {'Limits':<20}")
        print("-"*60)
        
        for joint_name, angle in self.arm.joints.items():
            limits = self.arm.limits[joint_name]
            print(f"{joint_name:<12} {angle:>6.1f}°    "
                  f"[{limits[0]:>4.0f}° to {limits[1]:>4.0f}°]")
        
        print("-"*60)
        print(f"Light Intensity: {self.arm.light_intensity}%")
        print(f"Light Color: {self.arm.light_color}")
        
        collision = self.arm.check_collision()
        status = "⚠️  WARNING" if collision else "✓ SAFE"
        print(f"Collision Status: {status}")
        print("="*60)
    
    def create_arm_visualization(self):
        """Create visual representation of arm (ASCII art)"""
        base_angle = int(self.arm.joints['base'] / 10)
        
        print("\n" + " "*30 + "CEILING")
        print(" "*30 + "   |")
        print(" "*30 + "   |")
        
        # Base rotation visualization
        if base_angle > 0:
            print(" "*25 + "     \___")
        elif base_angle < 0:
            print(" "*25 + "___/")
        else:
            print(" "*25 + "_____|_____")
            
        print(" "*28 + f"[BASE: {self.arm.joints['base']:.0f}°]")
        print(" "*30 + "   |")
        print(" "*30 + "   |")
        print(" "*28 + f"[SHOULDER: {self.arm.joints['shoulder']:.0f}°]")
        print(" "*30 + "   |")
        print(" "*30 + "   \\")
        print(" "*28 + f"[ELBOW: {self.arm.joints['elbow']:.0f}°]")
        print(" "*30 + "    \\")
        print(" "*30 + "     O  <- Light")
        print()


def display_arm_status():
    """Helper function for displaying status"""
    pass  # Will be bound to instance method


def main():
    """Main demonstration program"""
    print("\n" + "="*60)
    print("VOICE-CONTROLLED INTELLIGENT ASSISTIVE ARM")
    print("Software Simulation & Demonstration")
    print("="*60)
    print("\nInitializing system components...")
    
    # Initialize components
    arm = RoboticArm()
    td3_agent = TD3Agent(state_dim=6, action_dim=6)
    
    voice_controller = VoiceController(arm, td3_agent)
    gesture_controller = GestureController(arm, td3_agent)
    camera_nav = CameraNavigation(arm, td3_agent)
    viz = VisualizationSystem(arm)
    
    # Bind display method
    global display_arm_status
    display_arm_status = viz.display_status
    voice_controller.display_arm_status = viz.display_status
    gesture_controller.display_arm_status = viz.display_status
    camera_nav.display_arm_status = viz.display_status
    
    print("✓ Robotic Arm initialized")
    print("✓ TD3 Agent loaded")
    print("✓ Voice Controller ready")
    print("✓ Gesture Recognition ready")
    print("✓ Camera Navigation ready")
    
    # Display initial status
    time.sleep(1)
    viz.display_status()
    viz.create_arm_visualization()
    
    # Main demonstration menu
    while True:
        print("\n" + "="*60)
        print("DEMONSTRATION MENU")
        print("="*60)
        print("1. Voice Control Demo")
        print("2. Gesture Control Demo")
        print("3. Autonomous Camera Navigation Demo")
        print("4. Manual Joint Control")
        print("5. Light Control Demo")
        print("6. Display Current Status")
        print("7. Show Arm Visualization")
        print("8. Exit")
        print("="*60)
        
        choice = input("\nSelect option (1-8): ").strip()
        
        if choice == '1':
            print("\n[MODE] Voice Control Activated")
            print("[INFO] Wake word: 'jarvis'")
            voice_controller.simulate_voice_input()
            
        elif choice == '2':
            print("\n[MODE] Gesture Control Activated")
            gesture_controller.simulate_gesture_control()
            
        elif choice == '3':
            print("\n[MODE] Autonomous Navigation Activated")
            camera_nav.simulate_autonomous_navigation()
            
        elif choice == '4':
            print("\n[MODE] Manual Control")
            print("Available joints:", list(arm.joints.keys()))
            joint = input("Enter joint name: ").strip()
            try:
                angle = float(input("Enter angle change (degrees): "))
                if arm.move_joint(joint, angle):
                    print(f"✓ Moved {joint} by {angle}°")
                    viz.display_status()
                else:
                    print("✗ Invalid joint name")
            except ValueError:
                print("✗ Invalid angle value")
                
        elif choice == '5':
            print("\n[MODE] Light Control")
            print("1. Increase intensity")
            print("2. Decrease intensity")
            print("3. Change to warm")
            print("4. Change to cool")
            sub = input("Select option: ").strip()
            
            if sub == '1':
                arm.adjust_light(intensity_delta=10)
            elif sub == '2':
                arm.adjust_light(intensity_delta=-10)
            elif sub == '3':
                arm.adjust_light(color='warm')
            elif sub == '4':
                arm.adjust_light(color='cool')
            
            print(f"Light: {arm.light_intensity}% ({arm.light_color})")
            
        elif choice == '6':
            viz.display_status()
            
        elif choice == '7':
            viz.create_arm_visualization()
            
        elif choice == '8':
            print("\n[SYSTEM] Shutting down...")
            print("Thank you for using the Surgical Arm Simulator!")
            break
            
        else:
            print("✗ Invalid option. Please select 1-8.")


if __name__ == "__main__":
    main()