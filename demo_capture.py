"""Standalone webcam demonstration for capture.py (not the final main.py)."""
import os
import cv2
from capture import (
    save_photo, toggle_recording, record_frame, is_recording,
    draw_recording_indicator, release_capture,
)


def main():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) if os.name == 'nt' else cv2.VideoCapture(0)
    if not cap.isOpened() and os.name == 'nt':
        cap.release()
        cap = cv2.VideoCapture(0)
    try:
        if not cap.isOpened():
            print('Cannot open webcam. Check camera permissions or close other camera apps.')
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        fps = cap.get(cv2.CAP_PROP_FPS)
        print('S: photo | R: start/stop recording | Q: quit')
        window = 'Face Filter Studio - Capture Demo'
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print('Cannot read camera frame.')
                break
            frame = cv2.flip(frame, 1)
            if is_recording():
                record_frame(frame)
            cv2.imshow(window, draw_recording_indicator(frame))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('s'), ord('S')):
                save_photo(frame)
            elif key in (ord('r'), ord('R')):
                was_recording = is_recording()
                toggle_recording(frame, fps)
                if not was_recording and is_recording():
                    record_frame(frame)
            elif key in (ord('q'), ord('Q')):
                break
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        release_capture()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
