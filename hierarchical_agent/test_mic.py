"""Test microphone input to diagnose audio issues."""

import pyaudio
import numpy as np
import time

RATE = 16000
CHUNK = 4096

def list_audio_devices():
    """List all available audio devices."""
    p = pyaudio.PyAudio()
    print("\n📋 Available Audio Devices:")
    print("=" * 60)
    
    input_devices = []
    for i in range(p.get_device_count()):
        info = p.get_device_info_by_index(i)
        if info['maxInputChannels'] > 0:
            input_devices.append((i, info['name']))
            print(f"🎤 [{i}] {info['name']}")
            print(f"    Input channels: {info['maxInputChannels']}, Rate: {info['defaultSampleRate']}")
    
    p.terminate()
    return input_devices

def test_microphone(device_index=None):
    """Test microphone input with visual feedback."""
    p = pyaudio.PyAudio()
    
    print(f"\n🎤 Testing microphone..." + (f" (Device: {device_index})" if device_index else ""))
    print("Speak into your microphone. You should see audio levels.")
    print("Press Ctrl+C to stop.\n")
    
    try:
        stream = p.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=RATE,
            input=True,
            input_device_index=device_index,
            frames_per_buffer=CHUNK
        )
        
        print("🎤 Level: ░░░░░░░░░░░░░░░░░░░░| RMS:    0")
        
        while True:
            data = stream.read(CHUNK, exception_on_overflow=False)
            samples = np.frombuffer(data, dtype=np.int16)
            rms = np.sqrt(np.mean(samples.astype(np.float32) ** 2))
            
            # Scale to 0-20 bars
            bars = min(int(rms / 200), 20)
            
            # Print with carriage return to overwrite
            print(f"\r🎤 Level: {'█' * bars}{'░' * (20 - bars)}| RMS:{int(rms):5d}", end="", flush=True)
            
    except KeyboardInterrupt:
        print("\n\n⏹️  Test stopped.")
    except Exception as e:
        print(f"\n❌ Error: {e}")
    finally:
        stream.stop_stream()
        stream.close()
        p.terminate()

def main():
    print("=" * 60)
    print("🎤 Microphone Test Tool")
    print("=" * 60)
    
    # List devices
    devices = list_audio_devices()
    
    if not devices:
        print("\n❌ No input devices found!")
        return
    
    print("\n" + "=" * 60)
    
    # Try default device first
    print("\nTesting with DEFAULT device...")
    test_microphone()
    
    # If default didn't work well, let user select
    print("\n" + "=" * 60)
    print("If you didn't see audio levels above, try a different device.")
    print("=" * 60)
    
    try:
        choice = input("\nEnter device number to test (or press Enter to exit): ").strip()
        if choice:
            device_index = int(choice)
            test_microphone(device_index)
    except ValueError:
        print("Invalid input.")

if __name__ == "__main__":
    main()
