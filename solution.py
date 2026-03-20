import cv2
import numpy as np
from deepface import DeepFace
import json

VIDEO_PATH = "video_sample_1.mov"
ANALYSIS_FPS = 5

EMOTIONS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]


def extract_frames(video_path):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps == 0:
        print("❌ Video not found or cannot open")
        return [], []

    frame_interval = int(fps / ANALYSIS_FPS)

    frames = []
    timestamps = []
    frame_id = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_id % frame_interval == 0:
            time_sec = frame_id / fps
            frames.append(frame)
            timestamps.append(time_sec)

        frame_id += 1

    cap.release()
    return frames, timestamps


def detect_emotions(frames):
    results = []

    for frame in frames:
        try:
            analysis = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)

            if isinstance(analysis, list):
                emotion = analysis[0]['emotion']
            else:
                emotion = analysis['emotion']

        except Exception:
            emotion = {e: 0 for e in EMOTIONS}
            emotion["neutral"] = 1.0

        results.append(emotion)

    return results


def smooth_emotions(emotions, window=2):
    smoothed = []

    for i in range(len(emotions)):
        avg = {}
        for e in EMOTIONS:
            vals = []
            for j in range(max(0, i-window), min(len(emotions), i+window+1)):
                vals.append(emotions[j][e])
            avg[e] = np.mean(vals)
        smoothed.append(avg)

    return smoothed


def detect_micro_expressions(emotions, timestamps):
    candidates = []

    # Step 1: collect all possible candidates
    for i in range(1, len(emotions)-1):
        curr = emotions[i]
        prev = emotions[i-1]
        next_ = emotions[i+1]

        for emo in EMOTIONS:
            if emo == "neutral":
                continue

            if (
                curr[emo] >= 0.90 and
                prev["neutral"] >= 0.80 and
                next_["neutral"] >= 0.80 and
                timestamps[i] > 3.0
            ):
                duration = timestamps[i+1] - timestamps[i-1]

                if duration < 0.4:
                    candidates.append({
                        "time": timestamps[i],
                        "emotion": emo,
                        "intensity": curr[emo]
                    })

    # Step 2: sort by intensity (strongest first)
    candidates.sort(key=lambda x: x["intensity"], reverse=True)

    # Step 3: keep only top events with spacing
    final_events = []
    cooldown = 2.0

    for event in candidates:
        if all(abs(event["time"] - e["time"]) > cooldown for e in final_events) and event["time"] > 2.0:
    
            final_events.append(event)

        if len(final_events) >= 10:  # 🔥 limit max markers
            break

    return final_events

def calculate_scores(emotions, micro_events):
    suppression_score = min(100, len(micro_events) * 5)

    used = set()
    for e in emotions:
        dominant = max(e, key=e.get)
        used.add(dominant)

    emotional_range_score = int((len(used) / len(EMOTIONS)) * 100)

    return suppression_score, emotional_range_score


def generate_json(timestamps, emotions, micro_events, suppression, range_score):
    data = {
        "timeline": [],
        "micro_expressions": micro_events,
        "suppression_score": suppression,
        "emotional_range_score": range_score
    }

    for t, e in zip(timestamps, emotions):
        data["timeline"].append({
            "time": t,
            "emotions": e
        })

    with open("emotion_timeline_output.json", "w") as f:
        json.dump(data, f, indent=2)


def main():
    print("Starting...")

    frames, timestamps = extract_frames(VIDEO_PATH)
    print("Frames extracted:", len(frames))

    if len(frames) == 0:
        return

    emotions = detect_emotions(frames)
    print("Emotion detection done")

    # 🔥 smoothing added
    emotions = smooth_emotions(emotions)

    micro_events = detect_micro_expressions(emotions, timestamps)
    print("Micro expressions found:", len(micro_events))

    suppression, range_score = calculate_scores(emotions, micro_events)

    generate_json(timestamps, emotions, micro_events, suppression, range_score)

    print("Suppression Score:", suppression)
    print("Emotional Range Score:", range_score)
    print("✅ JSON Generated Successfully")


if __name__ == "__main__":
    main()