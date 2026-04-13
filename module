import os
import time
import threading
import hashlib
from datetime import datetime
import tkinter as tk
from tkinter import messagebox, ttk

import joblib
from sklearn.ensemble import RandomForestClassifier
from gtts import gTTS
from playsound import playsound


# =========================
# 1) Training Data
# =========================
X = [
    [500, 700], [510, 720], [495, 710],
    [300, 800], [290, 780], [310, 790],
    [650, 650], [670, 640], [660, 630],
]

y = [
    "مرحبا", "مرحبا", "مرحبا",
    "نعم", "نعم", "نعم",
    "لا", "لا", "لا",
]


# =========================
# 2) Train Model
# =========================
model_file = "gesture_model.joblib"
model = None


def train_model():
    trained = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
    )
    trained.fit(X, y)
    return trained


def load_or_train_model():
    if os.path.exists(model_file):
        try:
            return joblib.load(model_file), "Model loaded from file"
        except Exception:
            pass
    trained = train_model()
    return trained, "Model trained from sample data"


# =========================
# 3) Audio Cache
# =========================
audio_folder = "audio_cache"
os.makedirs(audio_folder, exist_ok=True)

translations = {
    "ar": {
        "مرحبا": "مرحبا",
        "نعم": "نعم",
        "لا": "لا",
    },
    "en": {
        "مرحبا": "Hello",
        "نعم": "Yes",
        "لا": "No",
    },
}


def ensure_audio_files() -> None:
    # Pre-create core audio files for both languages to reduce first-play delay.
    base_texts = ["مرحبا", "نعم", "لا"]
    for lang in ("ar", "en"):
        for source_text in base_texts:
            out_text = translations[lang][source_text]
            ensure_tts_file(out_text, lang)


# =========================
# 4) Cooldown for Repeats
# =========================
last_result = ""
last_time = 0.0
cooldown = 2.0


def make_audio_path(text: str, lang: str) -> str:
    # Windows playsound can fail on non-ASCII filenames, so use hash-based ASCII names.
    digest = hashlib.md5(f"{lang}:{text}".encode("utf-8")).hexdigest()
    return os.path.abspath(os.path.join(audio_folder, f"{lang}_{digest}.mp3"))


def ensure_tts_file(text: str, lang: str) -> str:
    file_path = make_audio_path(text, lang)
    if not os.path.exists(file_path):
        tts = gTTS(text=text, lang=lang)
        tts.save(file_path)
    return file_path


def speak(text: str, lang: str = "ar") -> None:
    global last_result, last_time

    now = time.time()
    if f"{lang}:{text}" == last_result and (now - last_time) < cooldown:
        return

    try:
        file_path = ensure_tts_file(text, lang)
    except Exception as e:
        print("TTS generation failed:", e)
        return

    def play_worker(path: str):
        try:
            playsound(path)
        except Exception as e:
            print("Audio playback failed:", e)

    if os.path.exists(file_path):
        threading.Thread(target=play_worker, args=(file_path,), daemon=True).start()
        last_result = f"{lang}:{text}"
        last_time = now


def predict_with_confidence(sample):
    prediction = model.predict([sample])[0]
    confidence = 0.0
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba([sample])[0]
        confidence = float(max(probs)) * 100.0
    return prediction, confidence


class GestureApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Gesture AI Studio")
        self.root.geometry("980x680")
        self.root.minsize(900, 620)
        self.root.configure(bg="#0f172a")

        self.current_text_var = tk.StringVar(value="النص المكتشف: -")
        self.current_translation_var = tk.StringVar(value="الترجمة: -")
        self.current_conf_var = tk.StringVar(value="الثقة: -")
        self.status_var = tk.StringVar(value="جاهز")
        self.language_var = tk.StringVar(value="ar")
        self.last_translated_text = ""
        self._apply_styles()

        header = tk.Frame(root, bg="#0b1220", height=72)
        header.pack(fill="x")
        header.pack_propagate(False)
        tk.Label(
            header,
            text="Gesture AI Studio",
            font=("Segoe UI", 20, "bold"),
            fg="#e2e8f0",
            bg="#0b1220",
        ).pack(side="left", padx=18)
        tk.Label(
            header,
            text="Realtime Gesture -> Text -> Speech",
            font=("Segoe UI", 10),
            fg="#94a3b8",
            bg="#0b1220",
        ).pack(side="right", padx=18)

        body = tk.Frame(root, bg="#0f172a")
        body.pack(fill="both", expand=True, padx=14, pady=14)
        body.grid_columnconfigure(0, weight=0, minsize=320)
        body.grid_columnconfigure(1, weight=1)
        body.grid_rowconfigure(1, weight=1)

        left_card = tk.Frame(body, bg="#111827", bd=1, relief="solid", highlightbackground="#1f2937")
        left_card.grid(row=0, column=0, rowspan=2, sticky="nsew", padx=(0, 12))
        left_card.grid_columnconfigure(0, weight=1)

        tk.Label(left_card, text="Control Panel", font=("Segoe UI", 13, "bold"), bg="#111827", fg="#f8fafc").grid(
            row=0, column=0, sticky="w", padx=14, pady=(14, 4)
        )
        tk.Label(left_card, text="Sensors Input", font=("Segoe UI", 10), bg="#111827", fg="#9ca3af").grid(
            row=1, column=0, sticky="w", padx=14, pady=(0, 8)
        )

        sensor_frame = tk.Frame(left_card, bg="#111827")
        sensor_frame.grid(row=2, column=0, sticky="ew", padx=14)
        sensor_frame.grid_columnconfigure(1, weight=1)

        tk.Label(sensor_frame, text="Sensor 1", bg="#111827", fg="#e5e7eb", font=("Segoe UI", 10)).grid(
            row=0, column=0, sticky="w", pady=4
        )
        self.sensor1_entry = ttk.Entry(sensor_frame, width=18)
        self.sensor1_entry.grid(row=0, column=1, sticky="ew", pady=4, padx=(10, 0))

        tk.Label(sensor_frame, text="Sensor 2", bg="#111827", fg="#e5e7eb", font=("Segoe UI", 10)).grid(
            row=1, column=0, sticky="w", pady=4
        )
        self.sensor2_entry = ttk.Entry(sensor_frame, width=18)
        self.sensor2_entry.grid(row=1, column=1, sticky="ew", pady=4, padx=(10, 0))

        lang_box = tk.LabelFrame(
            left_card,
            text="Output Language",
            bg="#111827",
            fg="#cbd5e1",
            font=("Segoe UI", 10, "bold"),
            padx=10,
            pady=8,
        )
        lang_box.grid(row=3, column=0, sticky="ew", padx=14, pady=(14, 10))
        tk.Radiobutton(
            lang_box, text="العربية", variable=self.language_var, value="ar", bg="#111827", fg="#f1f5f9",
            activebackground="#111827", selectcolor="#1f2937"
        ).pack(anchor="w")
        tk.Radiobutton(
            lang_box, text="English", variable=self.language_var, value="en", bg="#111827", fg="#f1f5f9",
            activebackground="#111827", selectcolor="#1f2937"
        ).pack(anchor="w")

        actions = tk.Frame(left_card, bg="#111827")
        actions.grid(row=4, column=0, sticky="ew", padx=14, pady=(2, 14))
        actions.grid_columnconfigure(0, weight=1)
        actions.grid_columnconfigure(1, weight=1)

        self._make_button(actions, "Predict + Speak", self.predict_from_inputs, "accent").grid(
            row=0, column=0, columnspan=2, sticky="ew", pady=4
        )
        self._make_button(actions, "Run Demo Samples", self.run_demo_samples).grid(row=1, column=0, columnspan=2, sticky="ew", pady=4)
        self._make_button(actions, "Replay Last Voice", self.replay_voice).grid(row=2, column=0, columnspan=2, sticky="ew", pady=4)
        self._make_button(actions, "Save History", self.save_history).grid(row=3, column=0, sticky="ew", pady=4, padx=(0, 4))
        self._make_button(actions, "Clear", self.clear_history, "danger").grid(row=3, column=1, sticky="ew", pady=4, padx=(4, 0))
        self._make_button(actions, "Save Model", self.save_model).grid(row=4, column=0, sticky="ew", pady=4, padx=(0, 4))
        self._make_button(actions, "Load Model", self.load_model).grid(row=4, column=1, sticky="ew", pady=4, padx=(4, 0))

        result_card = tk.Frame(body, bg="#111827", bd=1, relief="solid", highlightbackground="#1f2937")
        result_card.grid(row=0, column=1, sticky="ew")
        result_card.grid_columnconfigure(0, weight=1)

        tk.Label(result_card, text="Live Result", bg="#111827", fg="#f8fafc", font=("Segoe UI", 13, "bold")).grid(
            row=0, column=0, sticky="w", padx=14, pady=(12, 2)
        )
        tk.Label(result_card, textvariable=self.current_text_var, bg="#111827", fg="#60a5fa", font=("Segoe UI", 18, "bold")).grid(
            row=1, column=0, sticky="w", padx=14, pady=3
        )
        tk.Label(result_card, textvariable=self.current_translation_var, bg="#111827", fg="#34d399", font=("Segoe UI", 15)).grid(
            row=2, column=0, sticky="w", padx=14, pady=3
        )
        tk.Label(result_card, textvariable=self.current_conf_var, bg="#111827", fg="#c4b5fd", font=("Segoe UI", 11, "bold")).grid(
            row=3, column=0, sticky="w", padx=14, pady=(2, 12)
        )

        history_card = tk.Frame(body, bg="#111827", bd=1, relief="solid", highlightbackground="#1f2937")
        history_card.grid(row=1, column=1, sticky="nsew", pady=(12, 0))
        history_card.grid_columnconfigure(0, weight=1)
        history_card.grid_rowconfigure(1, weight=1)

        tk.Label(history_card, text="Prediction History", bg="#111827", fg="#f8fafc", font=("Segoe UI", 13, "bold")).grid(
            row=0, column=0, sticky="w", padx=14, pady=(12, 8)
        )
        self.history_list = tk.Listbox(
            history_card,
            font=("Consolas", 10),
            bg="#0b1220",
            fg="#dbeafe",
            selectbackground="#1d4ed8",
            bd=0,
            highlightthickness=1,
            highlightbackground="#1f2937",
        )
        self.history_list.grid(row=1, column=0, sticky="nsew", padx=14, pady=(0, 14))

        status = tk.Label(
            root,
            textvariable=self.status_var,
            anchor="w",
            font=("Segoe UI", 10),
            fg="#cbd5e1",
            bg="#0b1220",
            padx=12,
        )
        status.pack(fill="x", side="bottom")

    def _apply_styles(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure(
            "TEntry",
            fieldbackground="#0b1220",
            foreground="#e2e8f0",
            bordercolor="#334155",
            insertcolor="#e2e8f0",
            padding=6,
        )

    def _make_button(self, parent, text, command, kind="normal"):
        palette = {
            "normal": {"bg": "#1f2937", "fg": "#e5e7eb", "abg": "#374151"},
            "accent": {"bg": "#2563eb", "fg": "#ffffff", "abg": "#1d4ed8"},
            "danger": {"bg": "#b91c1c", "fg": "#ffffff", "abg": "#991b1b"},
        }[kind]
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=palette["bg"],
            fg=palette["fg"],
            activebackground=palette["abg"],
            activeforeground=palette["fg"],
            relief="flat",
            bd=0,
            font=("Segoe UI", 10, "bold"),
            cursor="hand2",
            padx=8,
            pady=8,
        )

    def add_history(self, text):
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.history_list.insert(tk.END, f"[{stamp}] {text}")
        self.history_list.yview_moveto(1)

    def set_status(self, msg):
        self.status_var.set(msg)

    def translate_text(self, arabic_text):
        lang = self.language_var.get()
        return translations.get(lang, {}).get(arabic_text, arabic_text)

    def predict_and_output(self, sample):
        result_ar, confidence = predict_with_confidence(sample)
        translated = self.translate_text(result_ar)
        self.last_translated_text = translated
        self.current_text_var.set(f"النص المكتشف: {result_ar}")
        self.current_translation_var.set(f"الترجمة: {translated}")
        self.current_conf_var.set(f"الثقة: {confidence:.1f}%")
        self.add_history(f"{result_ar} -> {translated} ({confidence:.1f}%)")
        speak(translated, self.language_var.get())
        self.set_status(f"Last prediction from sample: {sample}")

    def predict_from_inputs(self):
        try:
            s1 = float(self.sensor1_entry.get().strip())
            s2 = float(self.sensor2_entry.get().strip())
        except ValueError:
            messagebox.showerror("Input Error", "Please enter valid numeric values for both sensors.")
            return

        self.predict_and_output([s1, s2])

    def run_demo_samples(self):
        demo_samples = [[505, 710], [295, 790], [665, 640]]
        self.set_status("Running demo samples...")

        def worker():
            for sample in demo_samples:
                self.root.after(0, lambda s=sample: self.predict_and_output(s))
                time.sleep(2)
            self.root.after(0, lambda: self.set_status("Demo completed"))

        threading.Thread(target=worker, daemon=True).start()

    def save_history(self):
        if self.history_list.size() == 0:
            messagebox.showinfo("Info", "History is empty.")
            return

        filename = f"gesture_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        with open(filename, "w", encoding="utf-8") as f:
            for i in range(self.history_list.size()):
                f.write(self.history_list.get(i) + "\n")

        self.set_status(f"History saved to: {filename}")
        messagebox.showinfo("Saved", f"History saved successfully:\n{filename}")

    def clear_history(self):
        self.history_list.delete(0, tk.END)
        self.set_status("History cleared")

    def replay_voice(self):
        if not self.last_translated_text:
            messagebox.showinfo("Info", "No voice to replay yet.")
            return
        speak(self.last_translated_text, self.language_var.get())
        self.set_status("Replayed last translation")

    def save_model(self):
        try:
            joblib.dump(model, model_file)
            self.set_status(f"Model saved: {model_file}")
            messagebox.showinfo("Saved", f"Model saved successfully:\n{model_file}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save model:\n{e}")

    def load_model(self):
        global model
        if not os.path.exists(model_file):
            messagebox.showinfo("Info", "No saved model file found yet.")
            return
        try:
            model = joblib.load(model_file)
            self.set_status(f"Model loaded: {model_file}")
            messagebox.showinfo("Loaded", f"Model loaded successfully:\n{model_file}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load model:\n{e}")


def main():
    global model
    model, model_msg = load_or_train_model()
    ensure_audio_files()
    root = tk.Tk()
    app = GestureApp(root)
    app.set_status(f"Ready - {model_msg}")
    root.mainloop()


if __name__ == "__main__":
    main()
