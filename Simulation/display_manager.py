"""
Display Manager Module
Manages all visualization and Arduino command display
"""

import cv2
import numpy as np


class DisplayManager:
    def __init__(self, arm):
        self.arm = arm
        
    def add_arm_status(self, frame):
        """Add arm joint status overlay to frame"""
        y_offset = 60
        
        # Background panel
        cv2.rectangle(frame, (5, 45), (250, 240), (0, 0, 0), -1)
        cv2.rectangle(frame, (5, 45), (250, 240), (255, 255, 255), 2)
        
        # Title
        cv2.putText(frame, "ARM STATUS", (15, 65),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        y_offset = 90
        for joint_name, angle in self.arm.joints.items():
            # Joint name and angle
            text = f"{joint_name}: {int(angle)}"
            cv2.putText(frame, text, (15, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Visual bar
            bar_length = int((angle / 180) * 100)
            cv2.rectangle(frame, (130, y_offset - 10), (230, y_offset), (50, 50, 50), -1)
            cv2.rectangle(frame, (130, y_offset - 10), (130 + bar_length, y_offset), (0, 255, 0), -1)
            
            y_offset += 25
        
        # Light status
        cv2.putText(frame, f"Light: {int(self.arm.light_intensity)}%", (15, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        
        # Collision warning
        at_risk, risk_joint = self.arm.check_collision_risk()
        if at_risk:
            cv2.putText(frame, f"! {risk_joint} near limit", (10, frame.shape[0] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        
        return frame
    
    def add_detection_info(self, frame, detections):
        """Add detection information to navigation frame"""
        # Background panel
        panel_height = 60 + len(detections) * 25
        cv2.rectangle(frame, (5, 5), (350, panel_height), (0, 0, 0), -1)
        cv2.rectangle(frame, (5, 5), (350, panel_height), (0, 255, 255), 2)
        
        # Title
        cv2.putText(frame, "YOLO OBJECT DETECTION", (15, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        # Detection list
        y_offset = 55
        if detections:
            for i, det in enumerate(detections[:5]):  # Show max 5
                text = f"{i+1}. {det['class']} ({det['confidence']:.2f})"
                cv2.putText(frame, text, (15, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                y_offset += 25
        else:
            cv2.putText(frame, "No objects detected", (15, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
        
        return frame
    
    def create_command_window(self):
        """Create virtual Arduino serial monitor window"""
        # Create black canvas
        window = np.zeros((500, 600, 3), dtype=np.uint8)
        
        # Header
        cv2.rectangle(window, (0, 0), (600, 50), (40, 40, 40), -1)
        cv2.putText(window, "Arduino Serial Commands (Virtual)", (20, 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        # Command format explanation
        y_offset = 80
        cv2.putText(window, "Command Format:", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)
        y_offset += 30
        
        cv2.putText(window, "base,shoulder,elbow,wrist1,wrist2,wrist3,light", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        y_offset += 40
        
        # Current command
        cv2.rectangle(window, (10, y_offset - 5), (590, y_offset + 35), (0, 50, 0), -1)
        cv2.rectangle(window, (10, y_offset - 5), (590, y_offset + 35), (0, 255, 0), 2)
        
        command = self.arm.get_arduino_command()
        cv2.putText(window, f">> {command}", (20, y_offset + 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        y_offset += 60
        
        # Individual joint values breakdown
        cv2.putText(window, "Current Joint Positions:", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)
        y_offset += 35
        
        joint_names = ['Base', 'Shoulder', 'Elbow', 'Wrist1', 'Wrist2', 'Wrist3']
        for i, (joint_name, joint_key) in enumerate(zip(joint_names, self.arm.joints.keys())):
            angle = int(self.arm.joints[joint_key])
            
            # Joint name
            cv2.putText(window, f"{joint_name}:", (30, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Angle value
            cv2.putText(window, f"{angle}", (150, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # Visual bar
            bar_length = int((angle / 180) * 200)
            cv2.rectangle(window, (200, y_offset - 12), (400, y_offset - 2), (50, 50, 50), -1)
            cv2.rectangle(window, (200, y_offset - 12), (200 + bar_length, y_offset - 2), (0, 255, 0), -1)
            
            y_offset += 30
        
        # Light intensity
        cv2.putText(window, f"Light Intensity:", (30, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(window, f"{int(self.arm.light_intensity)}%", (150, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
        
        light_bar = int((self.arm.light_intensity / 100) * 200)
        cv2.rectangle(window, (200, y_offset - 12), (400, y_offset - 2), (50, 50, 50), -1)
        cv2.rectangle(window, (200, y_offset - 12), (200 + light_bar, y_offset - 2), (255, 255, 0), -1)
        
        # Note about Arduino
        y_offset += 50
        cv2.putText(window, "Note: When hardware is connected, this command", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)
        y_offset += 20
        cv2.putText(window, "will be sent via Serial to Arduino at 9600 baud.", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)
        
        return window