import os
import cv2
import numpy as np
import joblib

# Global variable for landmarker
landmarker = None

def init_landmarker():
    global landmarker
    try:
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
        
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        model_path = os.path.join(base_dir, 'hand_landmarker.task')
        
        if not os.path.exists(model_path):
            print(f"Error: {model_path} not found. Run download_model.py first.")
            return False
            
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
        landmarker = vision.HandLandmarker.create_from_options(options)
        print("Using MediaPipe Tasks API")
        return True
    except Exception as e:
        print(f"MediaPipe Tasks API initialization failed: {e}")
        try:
            import mediapipe as mp
            # Fallback to solutions if available
            global mp_hands
            mp_hands = mp.solutions.hands
            global hands_solutions
            hands_solutions = mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)
            print("Using MediaPipe Solutions API (Legacy)")
            return True
        except Exception as e2:
            print(f"MediaPipe Solutions API also failed: {e2}")
            return False

def extract_landmarks(image):
    global landmarker
    # Convert to RGB
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    if landmarker: # Tasks API
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        detection_result = landmarker.detect(mp_image)
        
        if not detection_result.hand_landmarks:
            return None
            
        hand_landmarks = detection_result.hand_landmarks[0]
        landmark_list = []
        for lm in hand_landmarks:
            landmark_list.extend([lm.x, lm.y, lm.z])
    else: # Solutions API Fallback
        results = hands_solutions.process(image_rgb)
        if not results.multi_hand_landmarks:
            return None
        hand_landmarks = results.multi_hand_landmarks[0]
        landmark_list = []
        for lm in hand_landmarks.landmark:
            landmark_list.extend([lm.x, lm.y, lm.z])
            
    # 1. Translation Normalization: Relative to wrist (landmark 0)
    base_x, base_y, base_z = landmark_list[0], landmark_list[1], landmark_list[2]
    temp_landmarks = []
    for i in range(0, len(landmark_list), 3):
        temp_landmarks.append(landmark_list[i] - base_x)
        temp_landmarks.append(landmark_list[i+1] - base_y)
        temp_landmarks.append(landmark_list[i+2] - base_z)
        
    # 2. Scale Normalization: Divide by the maximum distance found
    # This makes the model invariant to hand size or distance from camera
    max_dist = 0
    for i in range(0, len(temp_landmarks), 3):
        dist = np.sqrt(temp_landmarks[i]**2 + temp_landmarks[i+1]**2 + temp_landmarks[i+2]**2)
        if dist > max_dist:
            max_dist = dist
            
    if max_dist == 0: max_dist = 1
    
    normalized = [x / max_dist for x in temp_landmarks]
        
    return normalized

def process_dataset(folder_path):
    data = []
    labels = []
    label_map = {'rock': 0, 'paper': 1, 'scissors': 2}
    
    for category, label_idx in label_map.items():
        category_path = os.path.join(folder_path, category)
        if not os.path.exists(category_path):
            subdirs = [d for d in os.listdir(folder_path) if os.path.isdir(os.path.join(folder_path, d))]
            if subdirs:
                category_path = os.path.join(folder_path, subdirs[0], category)
        
        if not os.path.exists(category_path):
            print(f"Warning: Folder not found for {category}")
            continue
            
        print(f"Processing {category}...")
        count = 0
        for filename in os.listdir(category_path):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                img_path = os.path.join(category_path, filename)
                img = cv2.imread(img_path)
                if img is not None:
                    lms = extract_landmarks(img)
                    if lms:
                        data.append(lms)
                        labels.append(label_idx)
                        count += 1
        print(f"Extracted {count} samples for {category}")
        
    return np.array(data), np.array(labels)

def main():
    if not init_landmarker():
        print("Failed to initialize MediaPipe. Exiting.")
        return
        
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    train_dir = os.path.join(base_dir, 'dataset', 'train')
    test_dir = os.path.join(base_dir, 'dataset', 'test')
    
    print("=== Step 1: Extracting Training Landmarks ===")
    X_train, y_train = process_dataset(train_dir)
    
    print("\n=== Step 2: Extracting Testing Landmarks ===")
    X_test, y_test = process_dataset(test_dir)
    
    save_path = os.path.join(base_dir, 'train', 'landmark_data.joblib')
    joblib.dump({'X_train': X_train, 'y_train': y_train, 'X_test': X_test, 'y_test': y_test}, save_path)
    print(f"\nAll landmarks saved to {save_path}")

if __name__ == "__main__":
    import mediapipe as mp
    main()
