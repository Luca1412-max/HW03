import os
import time
import urllib.request
from collections import deque
import tkinter as tk
from tkinter import ttk, messagebox

import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import torch
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from PIL import Image, ImageTk

from models import CNN

pyautogui.FAILSAFE = True

# 避免直接引用 data.py 而依賴 scikit-learn
ORIGINAL_LABELS = [i for i in range(25) if i != 9]
IDX_TO_LABEL = {idx: orig for idx, orig in enumerate(ORIGINAL_LABELS)}

# 目前綁定的高穩定度手勢：{原始標籤: (顯示名稱, pyautogui 按鍵, 冷卻秒數)}
GESTURE_ACTIONS = {
    1: ("B -> Volume Up", "volumeup", 0.25),
    0: ("A -> Volume Down", "volumedown", 0.25),
}

CKPT_PATH = os.path.join("results", "cnn_seed0.pt")
MP_MODEL_PATH = os.path.join("results", "hand_landmarker.task")
MP_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)


def ensure_mp_model(model_path: str) -> None:
    if os.path.exists(model_path):
        return
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    urllib.request.urlretrieve(MP_MODEL_URL, model_path)


def crop_hand_square(frame: np.ndarray, hand_landmarks, pad_ratio: float = 0.12):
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
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (28, 28), interpolation=cv2.INTER_AREA)
    norm = small.astype(np.float32) / 255.0
    tensor = torch.from_numpy(norm).unsqueeze(0).unsqueeze(0)
    return tensor, small


class GestureControlApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("HW02 手勢控制小工具 (MediaPipe + PyTorch CNN)")
        self.root.geometry("940x540")
        self.root.resizable(False, False)
        self.root.configure(bg="#1e1e2e")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        # 狀態變數
        self.running = False
        self.cap = None
        self.detector = None
        self.start_ts = 0.0
        self.stable_frames = 8
        self.history = deque(maxlen=self.stable_frames)
        self.last_trigger_time = {}
        self.dry_run_var = tk.BooleanVar(value=True)
        self.conf_var = tk.DoubleVar(value=0.85)
        self.padding_var = tk.DoubleVar(value=0.12)

        # 載入 CNN 模型
        if not os.path.exists(CKPT_PATH):
            messagebox.showerror("錯誤", f"找不到模型權重：{CKPT_PATH}\n請確認位於 gesture_demo 目錄下執行。")
            raise FileNotFoundError(CKPT_PATH)

        ensure_mp_model(MP_MODEL_PATH)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.cnn = CNN(num_classes=24)
        self.cnn.load_state_dict(torch.load(CKPT_PATH, map_location=self.device, weights_only=True))
        self.cnn.to(self.device).eval()

        self._build_ui()
        self.photo_main = None
        self.photo_preview = None

    def _build_ui(self):
        # 左側：攝影機畫面
        left_frame = tk.Frame(self.root, bg="#181825", width=640, height=480)
        left_frame.pack(side=tk.LEFT, padx=16, pady=16)
        left_frame.pack_propagate(False)

        self.video_label = tk.Label(
            left_frame,
            text="點擊右側「啟動鏡頭」開始偵測",
            fg="#cdd6f4",
            bg="#181825",
            font=("Microsoft JhengHei", 13),
        )
        self.video_label.pack(expand=True, fill=tk.BOTH)

        # 右側：控制面板
        right_frame = tk.Frame(self.root, bg="#1e1e2e", width=260)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(0, 16), pady=16)

        tk.Label(
            right_frame, text="CNN Input (28×28)", fg="#cdd6f4", bg="#1e1e2e",
            font=("Microsoft JhengHei", 10, "bold"),
        ).pack(anchor="w")

        #self.preview_label = tk.Label(right_frame, bg="#11111b", width=112, height=112)
        #self.preview_label.pack(pady=(6, 12))
        preview_box = tk.Frame(right_frame, bg="#11111b", width=112, height=112)
        preview_box.pack(pady=(6, 12))
        preview_box.pack_propagate(False)
        self.preview_label = tk.Label(preview_box, bg="#11111b")
        self.preview_label.pack(fill=tk.BOTH, expand=True)

        self.pred_var = tk.StringVar(value="預測：尚未偵測")
        tk.Label(
            right_frame, textvariable=self.pred_var, fg="#89b4fa", bg="#1e1e2e",
            font=("Microsoft JhengHei", 11, "bold"),
        ).pack(anchor="w")

        self.action_var = tk.StringVar(value="動作：Ready")
        tk.Label(
            right_frame, textvariable=self.action_var, fg="#f9e2af", bg="#1e1e2e",
            font=("Microsoft JhengHei", 10),
        ).pack(anchor="w", pady=(4, 12))

        # 穩定度進度條
        tk.Label(
            right_frame, text="連續穩定度", fg="#a6adc8", bg="#1e1e2e",
            font=("Microsoft JhengHei", 9),
        ).pack(anchor="w")
        self.progress = ttk.Progressbar(right_frame, maximum=100, length=230)
        self.progress.pack(fill=tk.X, pady=(4, 12))

        # DRY RUN 開關
        chk = tk.Checkbutton(
            right_frame,
            text="DRY RUN 模式（不送出按鍵）",
            variable=self.dry_run_var,
            bg="#1e1e2e",
            fg="#a6e3a1",
            selectcolor="#313244",
            activebackground="#1e1e2e",
            activeforeground="#a6e3a1",
            font=("Microsoft JhengHei", 9),
        )
        chk.pack(anchor="w", pady=(0, 10))

        # 信心度門檻滑桿
        self.conf_text = tk.StringVar(value=f"信心度門檻：{self.conf_var.get():.2f}")
        tk.Label(
            right_frame, textvariable=self.conf_text, fg="#cdd6f4", bg="#1e1e2e",
            font=("Microsoft JhengHei", 9),
        ).pack(anchor="w")
        tk.Scale(
            right_frame,
            from_=0.50,
            to=0.99,
            resolution=0.01,
            orient=tk.HORIZONTAL,
            variable=self.conf_var,
            bg="#1e1e2e",
            fg="#cdd6f4",
            highlightthickness=0,
            troughcolor="#313244",
            command=lambda _: self.conf_text.set(f"信心度門檻：{self.conf_var.get():.2f}"),
        ).pack(fill=tk.X, pady=(0, 10))

        # 已綁定手勢說明
        hint = "綁定手勢：\n  Class 1 (B) → 音量調大\n  Class 0 (A) → 音量調小"
        tk.Label(
            right_frame, text=hint, justify=tk.LEFT, fg="#a6adc8", bg="#313244",
            font=("Microsoft JhengHei", 9), padx=8, pady=6,
        ).pack(fill=tk.X, pady=(0, 14))

        # 啟動 / 停止按鈕
        self.toggle_btn = tk.Button(
            right_frame,
            text="啟動鏡頭",
            command=self.toggle_camera,
            bg="#a6e3a1",
            fg="#11111b",
            font=("Microsoft JhengHei", 11, "bold"),
            relief=tk.FLAT,
            pady=6,
        )
        self.toggle_btn.pack(fill=tk.X)

    def _create_detector(self):
        base_options = mp_python.BaseOptions(model_asset_path=MP_MODEL_PATH)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.6,
        )
        return vision.HandLandmarker.create_from_options(options)

    def toggle_camera(self):
        if not self.running:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                messagebox.showerror("錯誤", "無法開啟攝影機（index=0）。")
                return
            self.detector = self._create_detector()
            self.history.clear()
            self.start_ts = time.perf_counter()
            self.running = True
            self.toggle_btn.config(text="停止鏡頭", bg="#f38ba8")
            self.update_frame()
        else:
            self.stop_camera()

    def stop_camera(self):
        self.running = False
        if self.detector is not None:
            self.detector.close()
            self.detector = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.toggle_btn.config(text="啟動鏡頭", bg="#a6e3a1")
        self.progress["value"] = 0
        self.pred_var.set("預測：已停止")

    @torch.no_grad()
    def update_frame(self):
        if not self.running or self.cap is None:
            return

        ret, frame = self.cap.read()
        if ret:
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = int((time.perf_counter() - self.start_ts) * 1000)
            result = self.detector.detect_for_video(mp_image, ts_ms)

            preview_28 = None
            orig_label = None
            conf = 0.0
            bbox = None

            if result.hand_landmarks:
                roi_bgr, bbox = crop_hand_square(
                    frame, result.hand_landmarks[0], pad_ratio=self.padding_var.get()
                )
                if roi_bgr.size > 0:
                    inp, preview_28 = preprocess_roi(roi_bgr)
                    probs = torch.softmax(self.cnn(inp.to(self.device)), dim=1)[0]
                    conf_t, pred_idx = probs.max(dim=0)
                    conf = float(conf_t.item())
                    orig_label = IDX_TO_LABEL[int(pred_idx.item())]

                if conf >= self.conf_var.get() and orig_label in GESTURE_ACTIONS:
                    self.history.append(orig_label)
                else:
                    self.history.append(None)
            else:
                self.history.append(None)

            stable_count = 0
            if self.history and self.history[-1] is not None:
                target = self.history[-1]
                for item in reversed(self.history):
                    if item == target:
                        stable_count += 1
                    else:
                        break
            pct = int(100 * stable_count / self.stable_frames)
            self.progress["value"] = pct

            now = time.time()
            if stable_count >= self.stable_frames:
                target = self.history[-1]
                name, key, cooldown = GESTURE_ACTIONS[target]
                if now - self.last_trigger_time.get(target, 0.0) >= cooldown:
                    dry = self.dry_run_var.get()
                    if not dry:
                        pyautogui.press(key)
                    self.last_trigger_time[target] = now
                    prefix = "[DRY] " if dry else ""
                    self.action_var.set(f"動作：{prefix}{name}")
                    if key not in ("volumeup", "volumedown"):
                        self.history.clear()

            # 繪製方框
            if bbox is not None:
                x1, y1, x2, y2 = bbox
                color = (0, 220, 0) if stable_count > 0 else (255, 190, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            if orig_label is not None:
                self.pred_var.set(f"預測：Class {orig_label} ({conf:.2f})")
            else:
                self.pred_var.set("預測：未偵測到手")

            # 更新主畫面
            disp_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            disp_img = Image.fromarray(disp_rgb).resize((640, 480), Image.BILINEAR)
            self.photo_main = ImageTk.PhotoImage(disp_img)
            self.video_label.config(image=self.photo_main, text="")

            # 更新 28x28 預覽
            if preview_28 is not None:
                prev_img = Image.fromarray(preview_28).resize((112, 112), Image.NEAREST)
                self.photo_preview = ImageTk.PhotoImage(prev_img)
                self.preview_label.config(image=self.photo_preview)

        self.root.after(15, self.update_frame)

    def on_close(self):
        self.stop_camera()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = GestureControlApp(root)
    root.mainloop()