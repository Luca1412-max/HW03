import os
import time
import urllib.request
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import torch
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from data import IDX_TO_LABEL
#from models import StrongCNN
from models import CNN

# 防呆機制：滑鼠快速甩到螢幕角落可強制中斷
pyautogui.FAILSAFE = True

# 手勢對應快捷鍵：{原始標籤: (顯示名稱, pyautogui 按鍵, 冷卻秒數)}
# 實測後可隨時依手感增減或替換類別編號
#GESTURE_ACTIONS = {
#    11: ("L -> Next Slide", "right", 1.2),
#    1: ("B -> Prev Slide", "left", 1.2),
#    5: ("F -> Play/Pause", "playpause", 1.5),
#    23: ("Y -> Volume Up", "volumeup", 0.25),
#    0: ("A -> Volume Down", "volumedown", 0.25),
#}

#GESTURE_ACTIONS = {
#    1: ("B -> Volume Up", "volumeup", 0.25),
#    0: ("A -> Volume Down", "volumedown", 0.25),
#}

GESTURE_ACTIONS = {
    1: ("B -> Play/Pause", "playpause", 2),
    0: ("A -> Volume Down", "volumedown", 0.25),
}

CONF_THRESHOLD = 0.85   # CNN 信心度門檻
STABLE_FRAMES = 8       # 連續命中幾幀才觸發
BBOX_PADDING = 0.12     # 手部框四周留白比例（25%，避免切到指尖）

#CKPT_PATH = os.path.join("results", "strong_cnn_best.pt")
CKPT_PATH = os.path.join("results", "cnn_seed0.pt")
MP_MODEL_PATH = os.path.join("results", "hand_landmarker.task")
MP_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)


def ensure_mp_model(model_path: str) -> None:
    """若本機尚未有 MediaPipe 手部偵測模型檔，自動下載。"""
    if os.path.exists(model_path):
        return
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    print("首次執行，正在下載 MediaPipe hand_landmarker.task ...")
    urllib.request.urlretrieve(MP_MODEL_URL, model_path)
    print(f"下載完成：{model_path}")


#def load_cnn(ckpt_path: str, device) -> StrongCNN:
#    model = StrongCNN(num_classes=24)
#    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
#    model.to(device).eval()
#    return model

def load_cnn(ckpt_path: str, device) -> CNN:
    model = CNN(num_classes=24)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.to(device).eval()
    return model


def create_hand_detector(model_path: str):
    base_options = mp_python.BaseOptions(model_asset_path=model_path)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    return vision.HandLandmarker.create_from_options(options)


def crop_hand_square(frame: np.ndarray, hand_landmarks, pad_ratio: float = 0.25):
    """依據 MediaPipe 21 個關鍵點裁切置中正方形手部 ROI（超出畫面補邊不變形）。"""
    h, w, _ = frame.shape
    xs = [lm.x * w for lm in hand_landmarks]
    ys = [lm.y * h for lm in hand_landmarks]

    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    cx = (min_x + max_x) / 2.0
    cy = (min_y + max_y) / 2.0
    side = max(max_x - min_x, max_y - min_y) * (1.0 + 2.0 * pad_ratio)
    side = max(side, 60.0)
    half = side / 2.0

    x1, y1 = int(round(cx - half)), int(round(cy - half))
    x2, y2 = int(round(cx + half)), int(round(cy + half))

    # 若方框超出影像邊界，計算所需 padding
    pad_left = max(0, -x1)
    pad_top = max(0, -y1)
    pad_right = max(0, x2 - w)
    pad_bottom = max(0, y2 - h)

    cx1, cy1 = max(0, x1), max(0, y1)
    cx2, cy2 = min(w, x2), min(h, y2)
    crop = frame[cy1:cy2, cx1:cx2]

    if pad_left or pad_top or pad_right or pad_bottom:
        crop = cv2.copyMakeBorder(
            crop, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_REPLICATE
        )

    return crop, (cx1, cy1, cx2, cy2)


def preprocess_roi(roi_bgr: np.ndarray):
    """將手部 ROI 轉為與訓練集一致的 (1, 1, 28, 28) 灰階正規化張量。"""
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (28, 28), interpolation=cv2.INTER_AREA)
    norm = small.astype(np.float32) / 255.0
    tensor = torch.from_numpy(norm).unsqueeze(0).unsqueeze(0)
    return tensor, small


@torch.no_grad()
def main():
    if not os.path.exists(CKPT_PATH):
        raise FileNotFoundError(f"找不到模型權重：{CKPT_PATH}，請確認目前位於 gesture_demo 目錄下。")

    ensure_mp_model(MP_MODEL_PATH)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cnn = load_cnn(CKPT_PATH, device)
    detector = create_hand_detector(MP_MODEL_PATH)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        detector.close()
        raise RuntimeError("無法開啟攝影機（index=0），請確認鏡頭未被其他程式佔用。")

    print("=== MediaPipe + HW02 CNN 手勢控制 Demo 已啟動 ===")
    print("預設為 DRY RUN 模式（只顯示結果不真的按鍵）")
    print("按 'd' 切換 DRY RUN / ACTIVE | 按 'q' 離開")

    history = deque(maxlen=STABLE_FRAMES)
    last_trigger_time = {}
    last_action_text = "Ready"
    last_action_ts = 0.0
    dry_run = True  # 預設先開乾跑，測穩再按 d 啟用真實按鍵
    start_ts = time.perf_counter()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape

            # Stage 1: MediaPipe 自動偵測手部位置
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int((time.perf_counter() - start_ts) * 1000)
            result = detector.detect_for_video(mp_image, timestamp_ms)

            preview_28 = None
            orig_label = None
            conf = 0.0
            bbox = None

            if result.hand_landmarks:
                hand_lms = result.hand_landmarks[0]
                roi_bgr, bbox = crop_hand_square(frame, hand_lms, pad_ratio=BBOX_PADDING)

                if roi_bgr.size > 0:
                    # Stage 2: HW02 CNN 進行 24 類手勢分類
                    inp, preview_28 = preprocess_roi(roi_bgr)
                    probs = torch.softmax(cnn(inp.to(device)), dim=1)[0]
                    conf_t, pred_idx = probs.max(dim=0)
                    conf = float(conf_t.item())
                    orig_label = IDX_TO_LABEL[int(pred_idx.item())]

                if conf >= CONF_THRESHOLD and orig_label in GESTURE_ACTIONS:
                    history.append(orig_label)
                else:
                    history.append(None)
            else:
                history.append(None)

            # 計算連續穩定度
            stable_count = 0
            if history and history[-1] is not None:
                target = history[-1]
                for item in reversed(history):
                    if item == target:
                        stable_count += 1
                    else:
                        break
            progress = stable_count / STABLE_FRAMES

            # Stage 3: 達標且過冷卻時間 -> 觸發快捷鍵
            now = time.time()
            if stable_count >= STABLE_FRAMES:
                target = history[-1]
                name, key, cooldown = GESTURE_ACTIONS[target]
                if now - last_trigger_time.get(target, 0.0) >= cooldown:
                    if not dry_run:
                        pyautogui.press(key)
                    last_trigger_time[target] = now
                    last_action_text = f"{'[DRY] ' if dry_run else ''}TRIGGER: {name}"
                    last_action_ts = now
                    print(last_action_text)
                    if key not in ("volumeup", "volumedown"):
                        history.clear()

            # ===== 繪製畫面 UI =====
            if bbox is not None:
                x1, y1, x2, y2 = bbox
                box_color = (0, 220, 0) if progress > 0 else (255, 190, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

                # 在框下方畫穩定度進度條
                bar_w = max(x2 - x1, 60)
                fill_w = int(bar_w * progress)
                cv2.rectangle(frame, (x1, min(h - 16, y2 + 6)), (x1 + bar_w, min(h - 4, y2 + 18)), (60, 60, 60), -1)
                if fill_w > 0:
                    cv2.rectangle(frame, (x1, min(h - 16, y2 + 6)), (x1 + fill_w, min(h - 4, y2 + 18)), (0, 220, 0), -1)

            # 右上角顯示實際送進 CNN 的 28x28 灰階小圖
            if preview_28 is not None:
                preview_big = cv2.resize(preview_28, (112, 112), interpolation=cv2.INTER_NEAREST)
                preview_bgr = cv2.cvtColor(preview_big, cv2.COLOR_GRAY2BGR)
                frame[10:122, w - 122 : w - 10] = preview_bgr
                cv2.putText(
                    frame, "CNN Input (28x28)", (w - 126, 138),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1,
                )

            # 左上角狀態文字
            if orig_label is not None:
                pred_text = f"Pred: Class {orig_label} ({conf:.2f})"
            else:
                pred_text = "No hand detected"
            cv2.putText(frame, pred_text, (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

            mode_text = "Mode: DRY RUN (press 'd')" if dry_run else "Mode: ACTIVE (press 'd')"
            mode_color = (0, 200, 255) if dry_run else (0, 255, 120)
            cv2.putText(frame, mode_text, (15, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.55, mode_color, 2)

            if now - last_action_ts < 2.0:
                cv2.putText(frame, last_action_text, (15, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 255), 2)

            cv2.putText(frame, "Press 'q' to quit", (15, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)
            cv2.imshow("MediaPipe + HW02 CNN Gesture Control", frame)

            key_pressed = cv2.waitKey(1) & 0xFF
            if key_pressed == ord("q"):
                break
            elif key_pressed == ord("d"):
                dry_run = not dry_run
                history.clear()
                print(f"切換乾跑模式：dry_run={dry_run}")
    finally:
        detector.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()