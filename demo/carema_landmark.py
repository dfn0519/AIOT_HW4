import cv2
import mediapipe as mp
import joblib
import numpy as np
import os

# Robust initialization for MediaPipe
def init_mediapipe():
    try:
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
        
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        model_path = os.path.join(base_dir, 'hand_landmarker.task')
        
        if not os.path.exists(model_path):
            print(f"Error: {model_path} not found. Run download_model.py first.")
            return None, "tasks"
            
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options, 
            num_hands=1,
            running_mode=vision.RunningMode.VIDEO
        )
        landmarker = vision.HandLandmarker.create_from_options(options)
        return landmarker, "tasks"
    except Exception as e:
        print(f"MediaPipe Tasks API failed: {e}")
        try:
            import mediapipe.solutions.hands as mp_hands
            import mediapipe.solutions.drawing_utils as mp_draw
            hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.7)
            return (hands, mp_draw), "solutions"
        except Exception as e2:
            print(f"MediaPipe Solutions API failed: {e2}")
            return None, None

def draw_landmarks_manual(frame, landmarks, w, h):
    # Connections for hand skeleton
    connections = [
        (0,1), (1,2), (2,3), (3,4),
        (0,5), (5,6), (6,7), (7,8),
        (5,9), (9,10), (10,11), (11,12),
        (9,13), (13,14), (14,15), (15,16),
        (13,17), (17,18), (18,19), (19,20),
        (0,17)
    ]
    
    # Draw points
    points = []
    for lm in landmarks:
        cx, cy = int(lm.x * w), int(lm.y * h)
        points.append((cx, cy))
        cv2.circle(frame, (cx, cy), 5, (0, 255, 255), -1)
    
    # Draw connections
    for connection in connections:
        p1 = points[connection[0]]
        p2 = points[connection[1]]
        cv2.line(frame, p1, p2, (0, 255, 0), 2)

def extract_features(landmarks):
    landmark_list = []
    for lm in landmarks:
        landmark_list.extend([lm.x, lm.y, lm.z])
    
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
    
    return np.array(normalized).reshape(1, -1)

def main():
    detector, mode = init_mediapipe()
    if not detector:
        print("❌ Could not initialize MediaPipe.")
        return
    
    model_path = os.path.join(os.path.dirname(__file__), 'best_landmark_model.pkl')
    if not os.path.exists(model_path):
        print(f"❌ Model not found at {model_path}. Train the model first.")
        return
    
    print(f"⏳ Loading model ({mode} mode)...")
    model = joblib.load(model_path)
    label_map = {0: 'Rock (石頭)', 1: 'Paper (布)', 2: 'Scissors (剪刀)'}
    
    cap = cv2.VideoCapture(0)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frame_timestamp_ms = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        hand_lms = None
        if mode == "tasks":
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
            res = detector.detect_for_video(mp_image, int(frame_timestamp_ms))
            frame_timestamp_ms += (1000 / fps)
            if res.hand_landmarks:
                hand_lms = res.hand_landmarks[0]
                draw_landmarks_manual(frame, hand_lms, w, h)
        else: # solutions
            hands_obj, mp_draw = detector
            res = hands_obj.process(img_rgb)
            if res.multi_hand_landmarks:
                hand_lms = res.multi_hand_landmarks[0].landmark
                mp_draw.draw_landmarks(frame, res.multi_hand_landmarks[0], mp.solutions.hands.HAND_CONNECTIONS)

        prediction_text = "No Hand"
        if hand_lms:
            features = extract_features(hand_lms)
            probs = model.predict_proba(features)[0]
            idx = np.argmax(probs)
            conf = probs[idx]
            if conf > 0.7:
                prediction_text = f"{label_map[idx]} ({conf*100:.1f}%)"
            else:
                prediction_text = "Error (其他手勢)"

        cv2.rectangle(frame, (10, 10), (400, 60), (0, 0, 0), -1)
        cv2.putText(frame, prediction_text, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Hand Gesture Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
