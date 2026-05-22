"""
Camera Navigation Module with YOLO Object Detection
DroidCam integration for front-view navigation with TD3 control
NOW WITH ONLINE LEARNING CAPABILITY
"""

import cv2
import numpy as np
from ultralytics import YOLO
import time
from td3_agent import TD3Agent


class CameraNavigation:
    def __init__(self, arm, droidcam_ip="192.168.1.5", port=4747, enable_online_learning=False):
        self.arm = arm
        self.enable_online_learning = enable_online_learning
        
        # Try multiple DroidCam connection methods
        self.droidcam_url = f"http://{droidcam_ip}:{port}/video"
        print(f"[CAMERA] Attempting to connect to DroidCam at {self.droidcam_url}")
        
        # Try with different OpenCV backends
        self.cap = None
        for backend in [cv2.CAP_FFMPEG, cv2.CAP_ANY]:
            self.cap = cv2.VideoCapture(self.droidcam_url, backend)
            time.sleep(1)
            if self.cap.isOpened():
                print(f"[CAMERA] Connected to DroidCam successfully!")
                break
        
        # Fallback to alternate cameras
        if not self.cap or not self.cap.isOpened():
            print("[CAMERA] DroidCam connection failed. Trying device camera 1...")
            self.cap = cv2.VideoCapture(1)
            
        if not self.cap.isOpened():
            print("[CAMERA] Using primary webcam (device 0)")
            self.cap = cv2.VideoCapture(0)
        
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        # Load YOLO model
        print("[YOLO] Loading YOLOv8 model...")
        try:
            self.model = YOLO('yolov8n.pt')  # Nano model for speed
            print("[YOLO] Model loaded successfully")
        except Exception as e:
            print(f"[YOLO] Error loading model: {e}")
            print("[YOLO] Download with: pip install ultralytics")
            self.model = None
        
        # Object tracking
        self.tracked_objects = []
        self.target_object = None
        
        # TD3 Agent for intelligent control
        print("[TD3] Initializing reinforcement learning agent...")
        self.td3_agent = TD3Agent(state_dim=12, action_dim=6, max_action=15.0)
        
        # Try to load pre-trained model
        loaded = self.td3_agent.load('td3_surgical_arm_trained.pth')
        if not loaded:
            print("[TD3] No pre-trained model found. Run 'train_td3_simulation.py' first!")
            print("[TD3] Agent will use random policy until trained.")
        
        # Online learning tracking
        self.previous_state = None
        self.previous_action = None
        self.frame_count = 0
        self.training_step_interval = 10  # Train every 10 frames
        
        # Autonomous control parameters
        self.frame_center = (320, 240)
        self.deadzone = 50  # pixels
        self.collision_threshold = 100  # pixels from edges
        
        # Relevant objects for surgical environment
        self.relevant_classes = [
            'person', 'bottle', 'cup', 'bowl', 'knife', 'scissors',
            'book', 'clock', 'cell phone', 'keyboard', 'mouse'
        ]
    
    def process_frame(self):
        """Process DroidCam frame with YOLO detection"""
        ret, frame = self.cap.read()
        
        if not ret:
            return False, None, []
        
        h, w = frame.shape[:2]
        detections = []
        obstacle_zones = {'left': False, 'right': False, 'up': False, 'down': False}
        
        if self.model is not None:
            # Run YOLO detection
            results = self.model(frame, conf=0.5, verbose=False)
            
            # Process detections
            for result in results:
                boxes = result.boxes
                
                for box in boxes:
                    # Get box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                    
                    # Get class and confidence
                    cls = int(box.cls[0])
                    conf = float(box.conf[0])
                    class_name = self.model.names[cls]
                    
                    # Filter relevant objects
                    if class_name in self.relevant_classes:
                        # Calculate center
                        center_x = (x1 + x2) // 2
                        center_y = (y1 + y2) // 2
                        
                        # Determine obstacle zones
                        frame_center_x, frame_center_y = w // 2, h // 2
                        
                        # Check if object is in movement path
                        if center_x < frame_center_x - 100:
                            obstacle_zones['left'] = True
                        if center_x > frame_center_x + 100:
                            obstacle_zones['right'] = True
                        if center_y < frame_center_y - 100:
                            obstacle_zones['up'] = True
                        if center_y > frame_center_y + 100:
                            obstacle_zones['down'] = True
                        
                        detection = {
                            'class': class_name,
                            'confidence': conf,
                            'bbox': (x1, y1, x2, y2),
                            'center': (center_x, center_y),
                            'obstacle_zones': obstacle_zones.copy()
                        }
                        detections.append(detection)
                        
                        # Draw bounding box
                        color = (0, 255, 0) if conf > 0.7 else (0, 255, 255)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        
                        # Draw label
                        label = f"{class_name} {conf:.2f}"
                        cv2.putText(frame, label, (x1, y1 - 10),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                        
                        # Draw center point
                        cv2.circle(frame, (center_x, center_y), 5, (0, 0, 255), -1)
        
        # Draw collision zones overlay
        self.draw_collision_zones(frame, obstacle_zones)
        
        # Draw frame center crosshair
        cv2.line(frame, (w//2 - 20, h//2), (w//2 + 20, h//2), (255, 0, 0), 2)
        cv2.line(frame, (w//2, h//2 - 20), (w//2, h//2 + 20), (255, 0, 0), 2)
        
        # Show detection count
        cv2.putText(frame, f"Objects: {len(detections)}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Show learning status
        if self.enable_online_learning:
            cv2.putText(frame, "LEARNING: ON", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(frame, f"Buffer: {len(self.td3_agent.replay_buffer)}", (10, 85),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Store obstacle info for TD3
        self.obstacle_zones = obstacle_zones
        
        return ret, frame, detections
    
    def draw_collision_zones(self, frame, obstacle_zones):
        """Draw visual overlay for obstacle detection zones"""
        h, w = frame.shape[:2]
        overlay = frame.copy()
        
        # Define zone rectangles
        zone_size = 150
        
        # Left zone
        if obstacle_zones['left']:
            cv2.rectangle(overlay, (0, h//2 - zone_size), (zone_size, h//2 + zone_size), (0, 0, 255), -1)
            cv2.putText(frame, "OBSTACLE", (10, h//2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Right zone
        if obstacle_zones['right']:
            cv2.rectangle(overlay, (w - zone_size, h//2 - zone_size), (w, h//2 + zone_size), (0, 0, 255), -1)
            cv2.putText(frame, "OBSTACLE", (w - 120, h//2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Top zone
        if obstacle_zones['up']:
            cv2.rectangle(overlay, (w//2 - zone_size, 0), (w//2 + zone_size, zone_size), (0, 0, 255), -1)
            cv2.putText(frame, "OBSTACLE", (w//2 - 60, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Bottom zone
        if obstacle_zones['down']:
            cv2.rectangle(overlay, (w//2 - zone_size, h - zone_size), (w//2 + zone_size, h), (0, 0, 255), -1)
            cv2.putText(frame, "OBSTACLE", (w//2 - 60, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Blend overlay
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
    
    def autonomous_adjust(self, detections):
        """Autonomous arm adjustment using TD3 with obstacle avoidance and online learning"""
        if not detections:
            return
        
        self.frame_count += 1
        
        # Use TD3 agent for intelligent control with obstacle awareness
        result = self.td3_agent.autonomous_control(self.arm, detections)
        
        if result:
            action, target, reward = result
            
            # Get current state for learning
            current_state = self.td3_agent.get_state(self.arm, detections, target)
            
            # Check obstacle zones before applying action
            safe_action = self.check_action_safety(action)
            
            # Apply safe action to arm
            self.td3_agent.apply_action(self.arm, safe_action)
            
            # ONLINE LEARNING: Store experience and train
            if self.enable_online_learning and self.previous_state is not None:
                # Check if episode should end
                collision_risk, _ = self.arm.check_collision_risk()
                done = collision_risk
                
                # Store transition in replay buffer
                self.td3_agent.replay_buffer.append(
                    (self.previous_state, self.previous_action, reward, current_state, done)
                )
                
                # Train periodically
                if self.frame_count % self.training_step_interval == 0 and len(self.td3_agent.replay_buffer) >= 256:
                    critic_loss, actor_loss = self.td3_agent.train_step(batch_size=256)
                    if critic_loss is not None:
                        print(f"[TD3 LEARNING] Critic Loss: {critic_loss:.4f} | Buffer: {len(self.td3_agent.replay_buffer)}")
            
            # Store for next iteration
            self.previous_state = current_state
            self.previous_action = safe_action
            
            print(f"[TD3] Tracking: {target['class']} | Reward: {reward:.2f}")
            
            # Show if action was modified
            if not np.array_equal(action, safe_action):
                print(f"[TD3] ⚠️ Action modified for collision avoidance")
            
            # Check for collision risk
            collision_risk, risk_joint = self.arm.check_collision_risk()
            if collision_risk:
                print(f"[WARNING] {risk_joint} near limit")
    
    def check_action_safety(self, action):
        """Check if action would cause collision with detected obstacles"""
        safe_action = action.copy()
        
        # action[0] is base rotation (left/right)
        if action[0] < 0 and hasattr(self, 'obstacle_zones') and self.obstacle_zones.get('left'):
            safe_action[0] = 0  # Block left movement
            print("[TD3] ❌ Blocked LEFT - obstacle detected")
        
        if action[0] > 0 and hasattr(self, 'obstacle_zones') and self.obstacle_zones.get('right'):
            safe_action[0] = 0  # Block right movement
            print("[TD3] ❌ Blocked RIGHT - obstacle detected")
        
        # action[1] is shoulder (up/down)
        if action[1] > 0 and hasattr(self, 'obstacle_zones') and self.obstacle_zones.get('up'):
            safe_action[1] = 0  # Block upward movement
            print("[TD3] ❌ Blocked UP - obstacle detected")
        
        if action[1] < 0 and hasattr(self, 'obstacle_zones') and self.obstacle_zones.get('down'):
            safe_action[1] = 0  # Block downward movement
            print("[TD3] ❌ Blocked DOWN - obstacle detected")
        
        return safe_action
    
    def select_target(self, detections):
        """Select target object for tracking"""
        if not detections:
            return None
        
        # Priority: person > surgical tools > other objects
        priority_order = ['person', 'scissors', 'knife', 'bottle', 'cup']
        
        for priority_class in priority_order:
            for det in detections:
                if det['class'] == priority_class:
                    return det
        
        # Return highest confidence detection
        return max(detections, key=lambda x: x['confidence'])
    
    def release(self):
        """Release camera resources"""
        self.cap.release()