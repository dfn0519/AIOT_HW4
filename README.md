# AIoT Homework 4 - Raspberry Pi Hand Gesture Recognition (Landmark-based)

本專案實作了一套基於 **MediaPipe Hand Landmarks** 的手勢辨識系統，專為 Raspberry Pi 4 設計。透過偵測手部 21 個關鍵點（格點）作為模型輸入，提升了辨識的穩定性與效率。

## 專案功能
- **關鍵點偵測**：使用 MediaPipe 即時繪製手部格點與骨架。
- **雙模型比較**：實作並比較了 SVM 與 Random Forest 兩種架構。
- **即時展示**：支援鏡頭即時預測 Rock, Paper, Scissors 及 Error 手勢。
- **效能優化**：相較於原始像素訓練，Landmark 方式更適合樹莓派等低運算資源設備。

## 目錄結構
```text
RSP_demo-main/
├── dataset/             # 訓練與測試資料集
├── demo/
│   ├── carema_landmark.py    # [主要] 即時相機展示程式
│   ├── test_landmark.py      # 測試集效能評估
│   └── best_landmark_model.pkl # 訓練好的最強模型
├── train/
│   ├── extract_landmarks.py  # 特徵提取腳本
│   ├── train_advanced.py     # 模型訓練與比較腳本
│   └── landmark_data.joblib   # 提取出的座標數據
├── download_model.py    # 下載 MediaPipe 必要模型檔
└── README.md            # 本文件
```

## 安裝教學 (樹莓派/PC)

### 1. 安裝環境依賴
```bash
pip install mediapipe scikit-learn opencv-python numpy joblib
```

### 2. 下載偵測模型
```bash
python download_model.py
```

## 使用說明

### 第一步：模型訓練 (Train)
若要自行重新訓練模型，請依序執行：
1. **提取特徵座標**：
   ```bash
   python train/extract_landmarks.py
   ```
2. **比較模型並儲存**：
   ```bash
   python train/train_advanced.py
   ```

### 第二步：效能評估 (Test)
執行以下指令來產出模型在測試集上的 Accuracy, Precision, Recall 與 F1-score：
```bash
python demo/test_landmark.py
```

### 第三步：即時展示 (Demo)
開啟相機進行手勢辨識（會顯示手部格點）：
```bash
python demo/carema_landmark.py
```
*   按 `q` 鍵可退出相機畫面。

## 模型效能摘要
| 模型 | 準確率 (Accuracy) | 優點 |
| :--- | :--- | :--- |
| **SVM (RBF)** | **88.1%** | 在座標空間中分類邊界清晰，泛化能力強。 |
| Random Forest | 51.2% | 對於座標型數據較容易產生過擬合。 |

---
## 作者與協作
- **AI 協作**：本專案程式碼架構與優化由 Antigravity (Google DeepMind) 協助完成。
