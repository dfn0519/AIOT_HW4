import joblib
import numpy as np
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import os

def evaluate_model(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted')
    rec = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    print(f"\n--- {name} Results ---")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print("\nDetailed Report:")
    print(classification_report(y_test, y_pred, target_names=['Rock', 'Paper', 'Scissors']))
    
    return {'name': name, 'acc': acc, 'prec': prec, 'rec': rec, 'f1': f1, 'model': model}

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, 'train', 'landmark_data.joblib')
    
    if not os.path.exists(data_path):
        print(f"Error: Landmark data not found at {data_path}. Run extract_landmarks.py first.")
        return
        
    print("Loading landmark data...")
    data = joblib.load(data_path)
    X_train, y_train = data['X_train'], data['y_train']
    X_test, y_test = data['X_test'], data['y_test']
    
    print(f"Data loaded. Train: {len(X_train)}, Test: {len(X_test)}")
    
    # Model 1: SVM (RBF Kernel)
    print("\nTraining Model A: SVM (RBF)...")
    svm_model = SVC(kernel='rbf', probability=True, C=10.0)
    svm_model.fit(X_train, y_train)
    results_svm = evaluate_model("SVM", svm_model, X_test, y_test)
    
    # Model 2: Random Forest
    print("\nTraining Model B: Random Forest...")
    rf_model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    rf_model.fit(X_train, y_train)
    results_rf = evaluate_model("Random Forest", rf_model, X_test, y_test)
    
    # Compare and save best
    best = results_svm if results_svm['acc'] >= results_rf['acc'] else results_rf
    print(f"\nBest Model: {best['name']} with {best['acc']:.4f} accuracy")
    
    demo_dir = os.path.join(base_dir, 'demo')
    os.makedirs(demo_dir, exist_ok=True)
    model_save_path = os.path.join(demo_dir, 'best_landmark_model.pkl')
    joblib.dump(best['model'], model_save_path)
    print(f"Best model saved to {model_save_path}")

if __name__ == "__main__":
    main()
