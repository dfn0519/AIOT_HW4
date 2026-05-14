import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

def test_mediapipe():
    print("Testing MediaPipe Tasks API...")
    try:
        base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
        options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
        print("Successfully initialized HandLandmarker options (requires .task file to run fully)")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_mediapipe()
    print(f"MediaPipe version: {mp.__version__}")
