# Gesture AI Studio

A desktop app that predicts hand-gesture classes from sensor values, then outputs text and speech in Arabic or English.

## Features

- Gesture prediction using a trained RandomForest model
- Live text, translation, and confidence score
- Text-to-speech playback (Arabic / English)
- Prediction history save/clear
- Save and load trained model (`gesture_model.joblib`)

## Requirements

- Python 3.10+
- Windows (tested)

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

## Run

```powershell
$env:PYTHONIOENCODING='utf-8'
python -X utf8 gesture_text_speech_gui.py
```

## Notes

- `audio_cache/` is generated automatically for speech files.
- Enter numeric values in Sensor 1 and Sensor 2, then click `Predict + Speak`.
