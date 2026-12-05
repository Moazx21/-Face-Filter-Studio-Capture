# Face Filter Studio — Person 10
## Photo Capture, Video Recording & Testing

### Setup
Copy `capture.py` into the same folder as `main.py`. Install dependencies in the project's existing Python environment:

```bash
python -m pip install opencv-python numpy
```

Run the independent automated tests (no webcam or MediaPipe model needed):

```bash
python test_capture.py
```

### Integration contract
`capture.py` receives the final processed `uint8` frame. BGR is preferred; grayscale and BGRA are also accepted and converted to BGR. It never opens a webcam, polls the keyboard, or creates a window. Photos and video exclude the optional REC indicator if the integration below is followed.

| Function | Return / responsibility |
| --- | --- |
| `save_photo(frame, output_dir=None)` | Saved PNG `Path`, or `None` |
| `start_recording(frame, fps=30.0, output_dir=None)` | New video `Path`, or `None` |
| `record_frame(frame)` | `True` if submitted to the writer; otherwise `False` |
| `stop_recording()` | Finalized, first-frame-verified video `Path`, or `None` |
| `toggle_recording(frame=None, fps=30.0, output_dir=None)` | Starts/stops recording; returns path or `None` |
| `is_recording()` | Boolean session state |
| `get_recording_duration()` | Elapsed wall-clock seconds; 0 if idle |
| `draw_recording_indicator(frame)` | Display copy, with red REC dot and timer when active |
| `release_capture()` | Finalizes an active recording; safe to call while idle |

### Main.py integration example
The following is a **template for the team leader**, not a replacement for the team's final main.py. It assumes `cap`, `landmarker`, `frame` processing and the existing filter-selection logic already exist. Only the main loop reads keyboard commands. `processed_frame` must be the final image returned by the existing pipeline.

```python
import cv2
from camera import read_frame, release_camera
from controls import get_key_command
from capture import (
    save_photo, toggle_recording, is_recording,
    record_frame, draw_recording_indicator, release_capture,
)

# Choose a fixed FPS close to the measured processed-frame rate.
# Camera FPS is an initial estimate, not necessarily the processing FPS.
recording_fps = cap.get(cv2.CAP_PROP_FPS)

try:
    while True:
        frame = read_frame(cap)
        if frame is None:
            break

        # Existing main.py processing goes here:
        # flip (if needed), detect face, apply filters/effects.
        # Replace the following line with the existing final output.
        processed_frame = frame

        if is_recording():
            record_frame(processed_frame)

        cv2.imshow("Face Filter Studio",
                   draw_recording_indicator(processed_frame))

        command = get_key_command()  # only one waitKey per loop
        if command == "capture_photo":
            save_photo(processed_frame)
        elif command == "toggle_recording":
            was_recording = is_recording()
            toggle_recording(processed_frame, recording_fps)
            if not was_recording and is_recording():
                record_frame(processed_frame)  # include the displayed start frame
        elif command == "exit":
            break
        else:
            # Keep the team's existing filter-selection logic here.
            pass
finally:
    release_capture()
    release_camera(cap)
    landmarker.close()
    cv2.destroyAllWindows()
```

### Output and design decisions
- `S` saves a lossless PNG; `R` starts/stops the video; `Q` closes safely, using the commands in the supplied `controls.py`.
- Output folders are automatically created beside `capture.py`: `captures/photos/` and `captures/videos/`.
- File names contain a timestamp, microseconds and a random suffix to avoid overwrites.
- MP4 (`mp4v`) is tried first; AVI (`MJPG`) is a fallback if the writer cannot open.
- Video is silent. The project requirements do not specify microphone audio.
- Video has a fixed output FPS. If the real processing rate differs, playback speed and REC timer may differ; choose FPS based on observed processing throughput. No audio/timestamp synchronization or frame duplication is implemented.
- Resolution is established from the first processed frame. Odd dimensions are padded by one pixel if needed. Unexpected resolution changes are rejected.
- The module supports one recording session, called sequentially from the main thread.
- `VideoWriter.write()` cannot confirm each encoded frame; stop checks the first frame, and automated tests decode all frames of sample clips.
- The final integrated main.py and tasks 7–8 were not supplied. Live testing on the target laptop remains necessary, including codec availability and playback.
