import os
import cv2
import numpy as np
import joblib
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support

def init_landmarker():
    try:
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
        
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        model_path = os.path.join(base_dir, 'hand_landmarker.task')
        
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
        return vision.HandLandmarker.create_from_options(options)
    except:
        return None

def extract_lms(image, detector):
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    import mediapipe as mp
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
    res = detector.detect(mp_image)
    if not res.hand_landmarks: return None
    lms = res.hand_landmarks[0]
    landmark_list = []
    for lm in lms: landmark_list.extend([lm.x, lm.y, lm.z])
    
    # 1. Translation
    base_x, base_y, base_z = landmark_list[0], landmark_list[1], landmark_list[2]
    temp = []
    for i in range(0, len(landmark_list), 3):
        temp.append(landmark_list[i] - base_x)
        temp.append(landmark_list[i+1] - base_y)
        temp.append(landmark_list[i+2] - base_z)
        
    # 2. Scale
    max_dist = 0
    for i in range(0, len(temp), 3):
        dist = np.sqrt(temp[i]**2 + temp[i+1]**2 + temp[i+2]**2)
        if dist > max_dist: max_dist = dist
    if max_dist == 0: max_dist = 1
    normalized = [x / max_dist for x in temp]
    
    return normalized

def main():
    model_path = 'best_landmark_model.pkl'
    test_dir = '../dataset/test'
    
    if not os.path.exists(model_path):
        print(f"Error: {model_path} not found.")
        return
    
    detector = init_landmarker()
    if not detector:
        print("Error: Could not init MediaPipe.")
        return

    print("Loading model...")
    clf = joblib.load(model_path)
    
    label_map = {'rock': 0, 'paper': 1, 'scissors': 2}
    X_test, y_test = [], []

    print("Evaluating on test set...")
    for category, label_idx in label_map.items():
        category_path = os.path.join(test_dir, category)
        if not os.path.exists(category_path): continue
        
        for filename in os.listdir(category_path):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                img = cv2.imread(os.path.join(category_path, filename))
                if img is not None:
                    lms = extract_lms(img, detector)
                    if lms:
                        X_test.append(lms)
                        y_test.append(label_idx)

    y_pred = clf.predict(X_test)
    print("\nTest Results:")
    print(classification_report(y_test, y_pred, target_names=['Rock', 'Paper', 'Scissors']))

if __name__ == "__main__":
    main()
