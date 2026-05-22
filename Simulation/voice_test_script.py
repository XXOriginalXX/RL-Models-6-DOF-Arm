"""
Voice Recognition Test Script
Use this to diagnose microphone and speech recognition issues
"""

import speech_recognition as sr
import time

def test_microphone():
    """Test microphone availability and setup"""
    print("="*60)
    print("MICROPHONE TEST")
    print("="*60)
    
    recognizer = sr.Recognizer()
    
    # List available microphones
    print("\nAvailable microphones:")
    mic_list = sr.Microphone.list_microphone_names()
    for i, name in enumerate(mic_list):
        print(f"  [{i}] {name}")
    
    if not mic_list:
        print("❌ No microphones found!")
        return None
    
    # Select default microphone
    print(f"\n✅ Using default microphone: {mic_list[0] if mic_list else 'None'}")
    
    try:
        microphone = sr.Microphone()
        print("✅ Microphone initialized successfully")
        return microphone
    except Exception as e:
        print(f"❌ Error initializing microphone: {e}")
        return None

def test_ambient_noise(recognizer, microphone):
    """Test ambient noise calibration"""
    print("\n" + "="*60)
    print("AMBIENT NOISE CALIBRATION")
    print("="*60)
    print("Please be quiet for 2 seconds...")
    
    try:
        with microphone as source:
            recognizer.adjust_for_ambient_noise(source, duration=2)
            print(f"✅ Energy threshold: {recognizer.energy_threshold}")
            print(f"✅ Dynamic threshold: {recognizer.dynamic_energy_threshold}")
    except Exception as e:
        print(f"❌ Calibration error: {e}")

def test_simple_recognition(recognizer, microphone):
    """Test basic speech recognition"""
    print("\n" + "="*60)
    print("SPEECH RECOGNITION TEST")
    print("="*60)
    print("Please say something (you have 5 seconds)...")
    
    try:
        with microphone as source:
            audio = recognizer.listen(source, timeout=5, phrase_time_limit=5)
            print("✅ Audio captured successfully")
            print("🔄 Processing with Google Speech Recognition...")
            
            text = recognizer.recognize_google(audio)
            print(f"✅ Recognized: '{text}'")
            return True
    
    except sr.WaitTimeoutError:
        print("❌ Timeout: No speech detected")
        return False
    except sr.UnknownValueError:
        print("❌ Could not understand audio")
        return False
    except sr.RequestError as e:
        print(f"❌ API error: {e}")
        print("⚠️  Check your internet connection!")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False

def test_wake_word_detection(recognizer, microphone, wake_word="jarvis"):
    """Test wake word detection specifically"""
    print("\n" + "="*60)
    print("WAKE WORD DETECTION TEST")
    print("="*60)
    print(f"Wake word: '{wake_word}'")
    print(f"Please say '{wake_word}' followed by a command")
    print("Example: 'jarvis move left'")
    print("\nListening for 3 attempts...")
    
    for attempt in range(1, 4):
        print(f"\n[Attempt {attempt}/3] Say '{wake_word}' now...")
        
        try:
            with microphone as source:
                audio = recognizer.listen(source, timeout=5, phrase_time_limit=5)
                print("  🔄 Processing...")
                
                text = recognizer.recognize_google(audio).lower()
                print(f"  📝 Heard: '{text}'")
                
                if wake_word in text:
                    print(f"  ✅ WAKE WORD DETECTED!")
                    
                    # Check for command after wake word
                    parts = text.split(wake_word, 1)
                    if len(parts) > 1 and parts[1].strip():
                        command = parts[1].strip()
                        print(f"  🎯 Command detected: '{command}'")
                    else:
                        print(f"  ℹ️  No command after wake word")
                    return True
                else:
                    print(f"  ❌ Wake word NOT detected")
        
        except sr.WaitTimeoutError:
            print("  ⏱️  Timeout: No speech detected")
        except sr.UnknownValueError:
            print("  ❌ Could not understand audio")
        except sr.RequestError as e:
            print(f"  ❌ API error: {e}")
        except Exception as e:
            print(f"  ❌ Error: {e}")
    
    print("\n❌ Wake word detection failed after 3 attempts")
    return False

def test_continuous_listening(recognizer, microphone, wake_word="jarvis"):
    """Test continuous listening mode"""
    print("\n" + "="*60)
    print("CONTINUOUS LISTENING TEST")
    print("="*60)
    print(f"Say '{wake_word}' to test. Press Ctrl+C to stop.")
    print("="*60 + "\n")
    
    try:
        while True:
            try:
                with microphone as source:
                    print("👂 Listening...", end='\r')
                    audio = recognizer.listen(source, timeout=3, phrase_time_limit=4)
                    
                    text = recognizer.recognize_google(audio).lower()
                    print(f"📝 Heard: '{text}'                    ")
                    
                    if wake_word in text:
                        print(f"✅ WAKE WORD DETECTED: '{wake_word}'")
                        parts = text.split(wake_word, 1)
                        if len(parts) > 1 and parts[1].strip():
                            print(f"🎯 Command: '{parts[1].strip()}'")
                        print()
            
            except sr.WaitTimeoutError:
                print("⏱️  (No speech)                    ", end='\r')
            except sr.UnknownValueError:
                print("🔇 (Unclear speech)                    ", end='\r')
            except sr.RequestError as e:
                print(f"\n❌ API error: {e}")
                time.sleep(2)
    
    except KeyboardInterrupt:
        print("\n\n✅ Test stopped by user")

def main():
    """Run all diagnostic tests"""
    print("\n" + "="*60)
    print("VOICE RECOGNITION DIAGNOSTIC TOOL")
    print("="*60)
    
    recognizer = sr.Recognizer()
    
    # Test 1: Microphone
    microphone = test_microphone()
    if microphone is None:
        print("\n❌ Cannot proceed without microphone")
        return
    
    time.sleep(1)
    
    # Test 2: Ambient noise
    test_ambient_noise(recognizer, microphone)
    time.sleep(1)
    
    # Test 3: Simple recognition
    success = test_simple_recognition(recognizer, microphone)
    if not success:
        print("\n⚠️  Basic recognition failed. Check microphone and internet!")
        return
    
    time.sleep(1)
    
    # Test 4: Wake word detection
    wake_word = input("\nEnter wake word to test (default: jarvis): ").strip().lower() or "jarvis"
    success = test_wake_word_detection(recognizer, microphone, wake_word)
    
    if success:
        print("\n✅ All tests passed!")
        
        # Test 5: Continuous listening
        choice = input("\nTest continuous listening? (y/n): ").strip().lower()
        if choice == 'y':
            test_continuous_listening(recognizer, microphone, wake_word)
    else:
        print("\n⚠️  Wake word detection issues found")
        print("\nTroubleshooting tips:")
        print("1. Speak clearly and at a moderate pace")
        print("2. Reduce background noise")
        print("3. Move closer to the microphone")
        print("4. Try saying the wake word more distinctly")
        print("5. Check microphone permissions in system settings")
        print("6. Ensure internet connection is stable")
    
    print("\n" + "="*60)
    print("DIAGNOSTIC COMPLETE")
    print("="*60)

if __name__ == "__main__":
    main()