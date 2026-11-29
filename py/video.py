import cv2
import numpy as np

def load_frame(
    video_path: str,
    frame_index: int = 0,
) -> np.ndarray:
    """Read a video frame at native resolution."""

    cap = cv2.VideoCapture(video_path)

    try:
        if not cap.isOpened():
            raise ValueError(f"Could not open {video_path}")

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ret, frame = cap.read()

        if not ret:
            raise ValueError(f"Could not read frame {frame_index}")

        return frame

    finally:
        cap.release()