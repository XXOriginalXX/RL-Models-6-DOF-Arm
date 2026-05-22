"""
Voice Control Module - IMPROVED WITH DEBUGGING
Speech recognition and command processing
"""

import speech_recognition as sr
import time


class VoiceController:
    def __init__(self, arm, command_queue):
        self.arm = arm
        self.command_queue = command_queue
        self.recognizer = sr.Recognizer()
        self.microphone = sr.Microphone()
        
        # Wake word
        self.wake_word = "jarvis"
        self.is_active = False
        
        # IMPROVED: Adjust recognition settings
        self.recognizer.energy_threshold = 300  # Lowered for better sensitivity
        self.recognizer.dynamic_energy_threshold = True
        self.recognizer.dynamic_energy_adjustment_damping = 0.15
        self.recognizer.dynamic_energy_ratio = 1.5
        self.recognizer.pause_threshold = 0.8  # Shorter pause detection
        
        # Adjust for ambient noise
        print("[VOICE] Calibrating microphone for ambient noise...")
        try:
            with self.microphone as source:
                self.recognizer.adjust_for_ambient_noise(source, duration=2)
                print(f"[VOICE] Energy threshold set to: {self.recognizer.energy_threshold}")
        except Exception as e:
            print(f"[VOICE] Warning: Could not calibrate microphone: {e}")
        
        print("[VOICE] Calibration complete")
    
    def listen_continuous(self):
        """Continuously listen for wake word and commands"""
        print(f"\n{'='*60}")
        print(f"[VOICE] 🎤 VOICE CONTROL ACTIVE")
        print(f"[VOICE] Wake word: '{self.wake_word}'")
        print(f"[VOICE] Say '{self.wake_word}' followed by your command")
        print(f"{'='*60}\n")
        
        consecutive_errors = 0
        max_consecutive_errors = 5
        
        while True:
            try:
                with self.microphone as source:
                    print("[VOICE] 👂 Listening...", end='\r')
                    
                    # Listen with timeout
                    audio = self.recognizer.listen(
                        source, 
                        timeout=3,  # Wait up to 3 seconds for speech to start
                        phrase_time_limit=4  # Allow up to 4 seconds of speech
                    )
                
                print("[VOICE] 🔄 Processing...       ", end='\r')
                
                try:
                    # Recognize speech using Google Speech Recognition
                    text = self.recognizer.recognize_google(audio).lower()
                    consecutive_errors = 0  # Reset error counter
                    
                    # DEBUG: Always show what was heard
                    print(f"[VOICE] 📝 Heard: '{text}'                    ")
                    
                    if not self.is_active:
                        # Wait for wake word
                        if self.wake_word in text:
                            self.is_active = True
                            print(f"[VOICE] ✅ ACTIVATED! Say your command now...")
                            
                            # Check if command is in same utterance
                            words_after_wake = text.split(self.wake_word, 1)
                            if len(words_after_wake) > 1 and words_after_wake[1].strip():
                                # Command was said in same breath
                                command = words_after_wake[1].strip()
                                print(f"[VOICE] 🎯 Command: '{command}'")
                                success = self.process_command(command)
                                if success:
                                    print("[VOICE] ✅ Command executed successfully")
                                else:
                                    print("[VOICE] ❌ Command not recognized")
                                self.is_active = False
                                print(f"[VOICE] Waiting for '{self.wake_word}'...\n")
                    else:
                        # Process command
                        print(f"[VOICE] 🎯 Processing command: '{text}'")
                        success = self.process_command(text)
                        if success:
                            print("[VOICE] ✅ Command executed successfully")
                        else:
                            print("[VOICE] ❌ Command not recognized")
                            print("[VOICE] Try: left, right, up, down, forward, back, light bright/dim, reset")
                        self.is_active = False
                        print(f"[VOICE] Waiting for '{self.wake_word}'...\n")
                
                except sr.UnknownValueError:
                    # Speech not understood
                    if self.is_active:
                        print("[VOICE] ❌ Could not understand. Please try again with '{self.wake_word}'")
                        self.is_active = False
                    else:
                        print("[VOICE] 🔇 (No clear speech detected)                    ", end='\r')
                
                except sr.RequestError as e:
                    consecutive_errors += 1
                    print(f"\n[ERROR] ⚠️  Speech service error: {e}")
                    if consecutive_errors >= max_consecutive_errors:
                        print(f"[ERROR] Too many consecutive errors. Check internet connection.")
                        print(f"[ERROR] Waiting 10 seconds before retry...")
                        time.sleep(10)
                        consecutive_errors = 0
                    else:
                        time.sleep(2)
            
            except sr.WaitTimeoutError:
                # No speech detected in timeout period
                print("[VOICE] ⏱️  (Listening timeout - no speech)                    ", end='\r')
                continue
            
            except KeyboardInterrupt:
                print("\n[VOICE] Voice control stopped by user")
                break
            
            except Exception as e:
                print(f"\n[VOICE] ⚠️  Unexpected error: {e}")
                time.sleep(1)
                continue
    
    def process_command(self, command):
        """Parse and execute voice commands"""
        cmd = command.lower().strip()
        
        # Remove wake word if it's still in the command
        cmd = cmd.replace(self.wake_word, '').strip()
        
        print(f"[VOICE] 🔍 Analyzing: '{cmd}'")
        
        # Direction commands - Base
        if 'left' in cmd and 'wrist' not in cmd:
            print("[VOICE] 👈 Moving base LEFT")
            self.arm.move_delta('base', -15)
            return True
        
        elif 'right' in cmd and 'wrist' not in cmd:
            print("[VOICE] 👉 Moving base RIGHT")
            self.arm.move_delta('base', 15)
            return True
        
        # Direction commands - Shoulder
        elif 'up' in cmd and 'light' not in cmd and 'wrist' not in cmd:
            print("[VOICE] ⬆️  Moving shoulder UP")
            self.arm.move_delta('shoulder', 10)
            return True
        
        elif 'down' in cmd and 'light' not in cmd and 'wrist' not in cmd:
            print("[VOICE] ⬇️  Moving shoulder DOWN")
            self.arm.move_delta('shoulder', -10)
            return True
        
        # Direction commands - Elbow
        elif 'forward' in cmd and 'wrist' not in cmd:
            print("[VOICE] ➡️  Moving elbow FORWARD")
            self.arm.move_delta('elbow', 10)
            return True
        
        elif ('backward' in cmd or 'back' in cmd) and 'wrist' not in cmd:
            print("[VOICE] ⬅️  Moving elbow BACKWARD")
            self.arm.move_delta('elbow', -10)
            return True
        
        # Wrist 1 (Roll)
        elif 'wrist roll' in cmd or 'wrist one' in cmd or 'wrist 1' in cmd:
            if 'clockwise' in cmd or 'right' in cmd:
                print("[VOICE] 🔄 Wrist roll CLOCKWISE")
                self.arm.move_delta('wrist1', 15)
            elif 'counter' in cmd or 'left' in cmd:
                print("[VOICE] 🔄 Wrist roll COUNTER-CLOCKWISE")
                self.arm.move_delta('wrist1', -15)
            else:
                print("[VOICE] 🔄 Wrist roll CLOCKWISE (default)")
                self.arm.move_delta('wrist1', 15)
            return True
        
        # Wrist 2 (Pitch)
        elif 'wrist pitch' in cmd or 'wrist two' in cmd or 'wrist 2' in cmd:
            if 'up' in cmd:
                print("[VOICE] ⬆️  Wrist pitch UP")
                self.arm.move_delta('wrist2', 10)
            elif 'down' in cmd:
                print("[VOICE] ⬇️  Wrist pitch DOWN")
                self.arm.move_delta('wrist2', -10)
            else:
                print("[VOICE] ⬆️  Wrist pitch UP (default)")
                self.arm.move_delta('wrist2', 10)
            return True
        
        # Wrist 3 (Yaw/Rotation)
        elif 'rotate' in cmd or 'wrist yaw' in cmd or 'wrist three' in cmd or 'wrist 3' in cmd:
            if 'clockwise' in cmd or 'right' in cmd:
                print("[VOICE] 🔄 Wrist rotate CLOCKWISE")
                self.arm.move_delta('wrist3', 20)
            else:
                print("[VOICE] 🔄 Wrist rotate COUNTER-CLOCKWISE")
                self.arm.move_delta('wrist3', -20)
            return True
        
        # Position presets
        elif 'center' in cmd or 'reset' in cmd:
            print("[VOICE] 🎯 Resetting to CENTER position")
            self.arm.reset_position()
            return True
        
        elif 'home' in cmd:
            print("[VOICE] 🏠 Moving to HOME position")
            for joint in self.arm.joints:
                self.arm.move_joint(joint, 0)
            return True
        
        # Light control
        elif 'light' in cmd:
            if 'bright' in cmd or 'increase' in cmd or 'up' in cmd:
                print("[VOICE] 💡 Increasing light brightness")
                self.arm.set_light(intensity=self.arm.light_intensity + 15)
            elif 'dim' in cmd or 'decrease' in cmd or 'down' in cmd:
                print("[VOICE] 💡 Decreasing light brightness")
                self.arm.set_light(intensity=self.arm.light_intensity - 15)
            elif 'warm' in cmd:
                print("[VOICE] 💡 Setting light to WARM")
                self.arm.set_light(color_temp=3000)
            elif 'cool' in cmd or 'cold' in cmd:
                print("[VOICE] 💡 Setting light to COOL")
                self.arm.set_light(color_temp=6500)
            elif 'neutral' in cmd:
                print("[VOICE] 💡 Setting light to NEUTRAL")
                self.arm.set_light(color_temp=5000)
            return True
        
        # Emergency
        elif 'stop' in cmd or 'emergency' in cmd:
            print("[EMERGENCY] 🛑 STOP command received!")
            return True
        
        else:
            print(f"[VOICE] ❌ Command '{cmd}' not recognized")
            return False