import cv2
import tempfile
import os
import numpy as np

from PIL import Image
from detector import detect_deepfake


def analyze_video(video_file, max_frames=10):

    # Save uploaded video temporarily
    temp_file = tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".mp4"
    )

    try:
        temp_file.write(video_file.getbuffer())
        temp_file.close()

        cap = cv2.VideoCapture(temp_file.name)

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if total_frames <= 0:
            raise ValueError("Unable to read video.")

        frame_indices = np.linspace(
            0,
            total_frames - 1,
            min(max_frames, total_frames),
            dtype=int
        )

        results = []

        for index in frame_indices:

            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))

            success, frame = cap.read()

            if success:

                frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                image = Image.fromarray(frame)

                result = detect_deepfake(image)

                results.append(result)

        cap.release()

        if not results:
            raise ValueError("No frames could be extracted.")

        avg_fake = np.mean([
            r["fake_score"] for r in results
        ])

        avg_real = np.mean([
            r["real_score"] for r in results
        ])

        prediction = (
            "Fake" if avg_fake >= avg_real else "Real"
        )

        confidence = max(avg_fake, avg_real)

        return {
            "prediction": prediction,
            "confidence": round(float(confidence), 2),
            "fake_score": round(float(avg_fake), 2),
            "real_score": round(float(avg_real), 2),
            "frames_analyzed": len(results)
        }

    finally:
        if os.path.exists(temp_file.name):
            os.remove(temp_file.name)