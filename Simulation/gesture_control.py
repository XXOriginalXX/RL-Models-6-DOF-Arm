"""
Gesture Control Module
Hand gesture recognition using MediaPipe
"""

import cv2
import mediapipe as mp
import numpy as np
import time


class GestureController:
    def __init__(self, arm):
        self.arm = arm
        
        # MediaPipe hands setup
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils
        
        # Laptop camera
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        # Gesture cooldown to prevent rapid triggering
        self.last_gesture_time = 0
        self.gesture_cooldown = 0.8  # Increased cooldown
        
        self.current_gesture = None
        self.gesture_confirmed_count = 0
        self.gesture_confirmation_needed = 3  # Need 3 frames to confirm
    
    def get_frame(self):
        """Read frame from laptop camera"""
        return self.cap.read()
    
    def detect_gesture(self, hand_landmarks):
        """Detect hand gesture from landmarks"""
        landmarks = hand_landmarks.landmark
        
        # Get fingertip and base positions
        thumb_tip = landmarks[4]
        index_tip = landmarks[8]
        middle_tip = landmarks[12]
        ring_tip = landmarks[16]
        pinky_tip = landmarks[20]
        
        # Get PIP joints (middle of fingers)
        thumb_pip = landmarks[3]
        index_pip = landmarks[6]
        middle_pip = landmarks[10]
        ring_pip = landmarks[14]
        pinky_pip = landmarks[18]
        
        # Check which fingers are extended (more reliable detection)
        fingers_up = []
        
        # Thumb - check x distance
        if abs(thumb_tip.x - thumb_pip.x) > 0.04:
            fingers_up.append(1)
        else:
            fingers_up.append(0)
        
        # Other fingers - check y distance with larger threshold
        threshold = 0.05
        if (index_pip.y - index_tip.y) > threshold:
            fingers_up.append(1)
        else:
            fingers_up.append(0)
            
        if (middle_pip.y - middle_tip.y) > threshold:
            fingers_up.append(1)
        else:
            fingers_up.append(0)
            
        if (ring_pip.y - ring_tip.y) > threshold:
            fingers_up.append(1)
        else:
            fingers_up.append(0)
            
        if (pinky_pip.y - pinky_tip.y) > threshold:
            fingers_up.append(1)
        else:
            fingers_up.append(0)
        
        # Gesture recognition
        total_fingers = sum(fingers_up)
        
        if total_fingers == 5:
            return 'open_palm'
        elif total_fingers == 0:
            return 'fist'
        elif fingers_up == [0, 1, 0, 0, 0]:  # Only index
            return 'point'
        elif fingers_up == [1, 0, 0, 0, 0]:  # Only thumb
            return 'thumbs_up'
        elif fingers_up == [0, 1, 1, 0, 0]:  # Peace sign
            return 'peace'
        elif fingers_up[1:4] == [1, 1, 1]:  # Three middle fingers
            return 'three'
        
        return None
    
    def execute_gesture(self, gesture):
        """Execute arm movement based on gesture"""
        # Check cooldown
        current_time = time.time()
        if current_time - self.last_gesture_time < self.gesture_cooldown:
            return
        
        if gesture == 'point':
            self.arm.move_delta('base', -8)
            self.last_gesture_time = current_time
        
        elif gesture == 'peace':
            self.arm.move_delta('base', 8)
            self.last_gesture_time = current_time
        
        elif gesture == 'thumbs_up':
            self.arm.move_delta('shoulder', 8)
            self.last_gesture_time = current_time
        
        elif gesture == 'fist':
            self.arm.move_delta('elbow', -8)
            self.last_gesture_time = current_time
        
        elif gesture == 'three':
            self.arm.move_delta('elbow', 8)
            self.last_gesture_time = current_time
        
        elif gesture == 'open_palm':
            # Hold/Stop - no action
            pass
    
    def process_frame(self, frame):
        """Process frame for hand gesture detection"""
        # Flip for mirror view
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        
        # Convert to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process with MediaPipe
        results = self.hands.process(rgb_frame)
        
        # Draw hand landmarks and detect gestures
        detected_gesture = None
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Draw landmarks with better visibility
                self.mp_draw.draw_landmarks(
                    frame, 
                    hand_landmarks, 
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_draw.DrawingSpec(color=(0, 255, 0), thickness=3, circle_radius=4),
                    self.mp_draw.DrawingSpec(color=(255, 0, 0), thickness=3)
                )
                
                # Detect gesture
                gesture = self.detect_gesture(hand_landmarks)
                if gesture:
                    detected_gesture = gesture
        
        # Gesture confirmation logic (reduce false positives)
        if detected_gesture:
            if detected_gesture == self.current_gesture:
                self.gesture_confirmed_count += 1
            else:
                self.current_gesture = detected_gesture
                self.gesture_confirmed_count = 1
            
            # Execute only if confirmed
            if self.gesture_confirmed_count >= self.gesture_confirmation_needed:
                self.execute_gesture(detected_gesture)
                
                # Display confirmed gesture with feedback
                cv2.rectangle(frame, (10, 10), (w - 10, 80), (0, 255, 0), -1)
                cv2.putText(frame, f"GESTURE: {detected_gesture.upper()}", (20, 50),
                          cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
        else:
            self.current_gesture = None
            self.gesture_confirmed_count = 0
        
        # Always show current detected gesture (even if not confirmed)
        if detected_gesture:
            cv2.putText(frame, f"Detecting: {detected_gesture}", (10, h - 80),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        
        # Gesture guide
        cv2.putText(frame, "Point: Left | Peace: Right | Thumbs: Up", (10, h - 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, "Fist: Elbow- | Three: Elbow+ | Palm: Stop", (10, h - 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return frame
    
    def release(self):
        """Release camera resources"""
        self.cap.release()
        self.hands.close()