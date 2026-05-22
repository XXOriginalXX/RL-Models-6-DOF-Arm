"""
Main Entry Point - Voice-Controlled Intelligent Assistive Arm
Run this file to start the system with TRAINED TD3 agent
"""

import cv2
import threading
from queue import Queue
from arm_controller import RoboticArm
from voice_control import VoiceController
from gesture_control import GestureController
from camera_navigation import CameraNavigation
from display_manager import DisplayManager


def main():
    print("="*70)
    print("VOICE-CONTROLLED INTELLIGENT ASSISTIVE ARM")
    print("6-DOF Robotic Arm with AI Navigation")
    print("="*70)
    
    # Initialize core components
    print("\n[INIT] Initializing robotic arm...")
    arm = RoboticArm()
    
    print("[INIT] Loading YOLO object detection model...")
    # Set enable_online_learning=True to continue learning during operation
    camera_nav = CameraNavigation(
        arm, 
        droidcam_ip="192.168.1.5",
        enable_online_learning=False  # Set to True for continuous learning
    )
    
    print("[INIT] Initializing gesture recognition...")
    gesture_controller = GestureController(arm)
    
    print("[INIT] Starting voice control system...")
    command_queue = Queue()
    voice_controller = VoiceController(arm, command_queue)
    
    print("[INIT] Setting up display manager...")
    display_manager = DisplayManager(arm)
    
    # Start voice control in background
    voice_thread = threading.Thread(target=voice_controller.listen_continuous, daemon=True)
    voice_thread.start()
    
    print("\n" + "="*70)
    print("SYSTEM READY")
    print("="*70)
    print("IMPORTANT: Make sure you've trained the model first!")
    print("  Run: python train_td3_simulation.py")
    print("")
    print("Voice Control: Say 'jarvis' then your command")
    print("Gesture Control: Show hand gestures to laptop camera")
    print("Navigation: YOLO + TD3 AI on DroidCam for collision avoidance")
    print("")
    print("Keyboard Controls:")
    print("  'q' - Quit")
    print("  'a' - Toggle autonomous TD3 mode")
    print("  's' - Save TD3 model")
    print("  'l' - Toggle online learning")
    print("="*70 + "\n")
    
    # Check if model is trained
    if camera_nav.td3_agent.total_iterations == 0:
        print("⚠️  WARNING: TD3 model appears UNTRAINED!")
        print("⚠️  The arm will move randomly until trained.")
        print("⚠️  Please run 'python train_td3_simulation.py' first.\n")
    else:
        print(f"✓ TD3 model loaded with {camera_nav.td3_agent.total_iterations} training iterations")
        print(f"✓ Replay buffer size: {len(camera_nav.td3_agent.replay_buffer)}\n")
    
    # Main loop - handle cameras and display
    autonomous_mode = False
    frame_count = 0
    
    try:
        while True:
            frame_count += 1
            
            # Update arm smooth movement
            arm.update_smooth()
            
            # Gesture control from laptop camera
            ret_gesture, gesture_frame = gesture_controller.get_frame()
            if ret_gesture:
                gesture_frame = gesture_controller.process_frame(gesture_frame)
                gesture_frame = display_manager.add_arm_status(gesture_frame)
                
                # Add mode indicator
                mode_text = "AUTONOMOUS: ON" if autonomous_mode else "MANUAL MODE"
                mode_color = (0, 255, 0) if autonomous_mode else (150, 150, 150)
                cv2.putText(gesture_frame, mode_text, (gesture_frame.shape[1] - 250, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, mode_color, 2)
                
                # Add learning status
                if camera_nav.enable_online_learning:
                    cv2.putText(gesture_frame, "LEARNING: ON", (gesture_frame.shape[1] - 250, 60),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                
                cv2.imshow('Gesture Control (Laptop Camera)', gesture_frame)
            
            # Navigation and object detection from DroidCam
            ret_nav, nav_frame, detections = camera_nav.process_frame()
            if ret_nav:
                nav_frame = display_manager.add_detection_info(nav_frame, detections)
                
                # Autonomous navigation if enabled
                if autonomous_mode and detections and frame_count % 3 == 0:  # Every 3 frames
                    camera_nav.autonomous_adjust(detections)
                
                # Add TD3 status
                td3_text = "TD3: ACTIVE" if autonomous_mode else "TD3: STANDBY"
                cv2.putText(nav_frame, td3_text, (nav_frame.shape[1] - 200, nav_frame.shape[0] - 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                
                # Add training iterations count
                cv2.putText(nav_frame, f"Iterations: {camera_nav.td3_agent.total_iterations}", 
                           (nav_frame.shape[1] - 200, nav_frame.shape[0] - 45),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                cv2.imshow('AI Navigation (DroidCam - Front View)', nav_frame)
            
            # Arduino command display window - update every frame
            command_window = display_manager.create_command_window()
            cv2.imshow('Arduino Commands (Virtual Serial Output)', command_window)
            
            # Keyboard controls
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('a'):
                autonomous_mode = not autonomous_mode
                mode = "ENABLED" if autonomous_mode else "DISABLED"
                print(f"\n[MODE] TD3 Autonomous Navigation {mode}")
            elif key == ord('s'):
                camera_nav.td3_agent.save('td3_surgical_arm_trained.pth')
                print("[SAVE] TD3 model saved successfully")
            elif key == ord('l'):
                camera_nav.enable_online_learning = not camera_nav.enable_online_learning
                mode = "ENABLED" if camera_nav.enable_online_learning else "DISABLED"
                print(f"\n[MODE] Online Learning {mode}")
                if camera_nav.enable_online_learning:
                    print("[INFO] Model will continue learning from experience")
                else:
                    print("[INFO] Model will use current policy without learning")
    
    except KeyboardInterrupt:
        print("\n\n[SYSTEM] Shutting down gracefully...")
    
    finally:
        # Save model before exit if learning was enabled
        if camera_nav.enable_online_learning and len(camera_nav.td3_agent.replay_buffer) > 0:
            print("[AUTO-SAVE] Saving learned model...")
            camera_nav.td3_agent.save('td3_surgical_arm_online_learned.pth')
        
        gesture_controller.release()
        camera_nav.release()
        cv2.destroyAllWindows()
        print("[SYSTEM] All systems stopped. Goodbye!")


if __name__ == "__main__":
    main()