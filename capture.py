"""Photo Capture, Video Recording & Testing | Face Filter Studio.

Receives the final processed OpenCV frame from main.py (BGR, uint8).
Does not open a camera, read the keyboard, or create an OpenCV window.
Requires: opencv-python, numpy.
"""

from datetime import datetime
from pathlib import Path
from time import monotonic
from uuid import uuid4
import math

import cv2
import numpy as np


CAPTURES_DIR = Path(__file__).resolve().parent / "captures"
DEFAULT_FPS = 30.0

# Try MP4 first, then AVI if the available OpenCV backend cannot encode MP4.
VIDEO_FORMATS = (("mp4v", ".mp4"), ("MJPG", ".avi"))

_writer = None
_video_path = None
_frame_size = None
_started_at = None
_frames_written = 0


def _output_path(directory, prefix, extension):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return directory / f"{prefix}_{timestamp}_{uuid4().hex[:8]}{extension}"


def _prepare_frame(frame):
    """Validate a uint8 image and normalize it to contiguous, three-channel BGR."""
    if not isinstance(frame, np.ndarray) or frame.size == 0:
        return None
    if frame.dtype != np.uint8:
        return None
    if frame.ndim == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    elif frame.ndim == 3:
        channels = frame.shape[2]
        if channels == 1:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif channels == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        elif channels != 3:
            return None
    else:
        return None
    return np.ascontiguousarray(frame)


def _safe_fps(fps):
    try:
        fps = float(fps)
    except (TypeError, ValueError, OverflowError):
        return DEFAULT_FPS
    return fps if math.isfinite(fps) and 0 < fps <= 240 else DEFAULT_FPS


def _remove_file(path):
    if path is not None:
        try:
            path.unlink(missing_ok=True)
        except OSError as error:
            print(f"[capture] WARNING: could not remove {path}: {error}")


def save_photo(frame, output_dir=None):
    """Save a processed frame as PNG. Return its Path, or None on failure."""
    path = None
    try:
        image = _prepare_frame(frame)
        if image is None:
            print("[capture] ERROR: invalid photo frame.")
            return None
        directory = CAPTURES_DIR / "photos" if output_dir is None else output_dir
        path = _output_path(directory, "photo", ".png")
        # Encode first, then use Python file I/O for Unicode paths on Windows.
        ok, encoded = cv2.imencode(".png", image)
        if not ok:
            raise OSError("PNG encoding failed")
        path.write_bytes(encoded.tobytes())
    except (OSError, cv2.error, ValueError, TypeError) as error:
        _remove_file(path)
        print(f"[capture] ERROR: could not save photo: {error}")
        return None
    print(f"[capture] Photo saved: {path}")
    return path


def is_recording():
    """Return True while a recording session is active."""
    return _writer is not None


def start_recording(frame, fps=DEFAULT_FPS, output_dir=None):
    """Open a video writer using the actual frame size; return Path or None.

    Does not write the first frame: call record_frame() once per processed frame.
    An existing session is not replaced. Invalid FPS uses DEFAULT_FPS.
    """
    global _writer, _video_path, _frame_size, _started_at, _frames_written

    if is_recording():
        print("[capture] Recording is already active.")
        return None
    try:
        image = _prepare_frame(frame)
        if image is None:
            print("[capture] ERROR: invalid initial video frame.")
            return None
        height, width = image.shape[:2]
        # Common video encoders need even dimensions. Pad odd edges rather than
        # allowing the encoder to silently crop one row or column.
        size = (width + width % 2, height + height % 2)
        directory = CAPTURES_DIR / "videos" if output_dir is None else output_dir
        fps = _safe_fps(fps)
        for codec, extension in VIDEO_FORMATS:
            path = _output_path(directory, "video", extension)
            candidate = None
            try:
                fourcc = cv2.VideoWriter_fourcc(*codec)
                candidate = cv2.VideoWriter(str(path), cv2.CAP_FFMPEG, fourcc, fps, size)
                if candidate.isOpened():
                    _writer = candidate
                    _video_path = path
                    _frame_size = (width, height)
                    _started_at = monotonic()
                    _frames_written = 0
                    print(f"[capture] Recording started: {path} ({fps:g} FPS, {codec})")
                    return path
            except (cv2.error, OSError) as error:
                print(f"[capture] WARNING: {codec} unavailable: {error}")
            finally:
                if candidate is not None and candidate is not _writer:
                    candidate.release()
            _remove_file(path)
    except (OSError, cv2.error, ValueError, TypeError) as error:
        print(f"[capture] ERROR: could not start recording: {error}")
        return None
    print("[capture] ERROR: no supported video writer could be opened.")
    return None


def record_frame(frame):
    """Write one final processed frame; return True if submitted successfully.

    A changed resolution or invalid frame is rejected, not silently resized.
    OpenCV write() does not return a per-frame encoder-success status.
    """
    global _frames_written
    if not is_recording():
        return False
    try:
        image = _prepare_frame(frame)
        if image is None:
            print("[capture] WARNING: invalid video frame skipped.")
            return False
        height, width = image.shape[:2]
        if (width, height) != _frame_size:
            print("[capture] WARNING: frame resolution changed; frame skipped.")
            return False
        if width % 2 or height % 2:
            image = cv2.copyMakeBorder(image, 0, height % 2, 0, width % 2,
                                       cv2.BORDER_REPLICATE)
        _writer.write(image)
        _frames_written += 1
        return True
    except (cv2.error, OSError, ValueError, TypeError) as error:
        print(f"[capture] ERROR: could not write video frame: {error}")
        return False


def get_recording_duration():
    """Return elapsed wall-clock recording time in seconds (0 when inactive)."""
    return monotonic() - _started_at if _started_at is not None else 0.0


def stop_recording():
    """Finalize the active video and return its Path, or None on failure.

    Empty recordings are removed. The first frame must be readable after release.
    """
    global _writer, _video_path, _frame_size, _started_at, _frames_written
    if not is_recording():
        return None
    writer, path, count = _writer, _video_path, _frames_written
    _writer = _video_path = _frame_size = _started_at = None
    _frames_written = 0
    try:
        writer.release()
        if count == 0:
            _remove_file(path)
            print("[capture] No frames recorded; empty video removed.")
            return None
        if not path.is_file() or path.stat().st_size == 0:
            raise OSError("video file is missing or empty")
        # Open the saved FILE, never a webcam, to check that it can be decoded.
        reader = cv2.VideoCapture(str(path))
        try:
            ok, first_frame = reader.read()
            if not ok or first_frame is None:
                raise OSError("saved video could not be decoded")
        finally:
            reader.release()
    except (OSError, cv2.error) as error:
        print(f"[capture] ERROR: video finalization/validation failed: {error}")
        print(f"[capture] Check the output file: {path}")
        return None
    print(f"[capture] Video saved: {path} ({count} frames submitted)")
    return path


def toggle_recording(frame=None, fps=DEFAULT_FPS, output_dir=None):
    """Start if idle, stop if active. Return the opened/saved Path or None.

    Use is_recording() to determine the resulting state.
    """
    if is_recording():
        return stop_recording()
    return start_recording(frame, fps, output_dir)


def draw_recording_indicator(frame):
    """Return a display-only copy with a red REC dot and elapsed timer."""
    image = _prepare_frame(frame)
    if image is None:
        return frame
    display = image.copy()
    if not is_recording():
        return display
    seconds = int(get_recording_duration())
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    label = f"REC {hours:02d}:{minutes:02d}:{seconds:02d}"
    cv2.rectangle(display, (8, 8), (220, 42), (25, 25, 25), -1)
    cv2.circle(display, (22, 25), 6, (0, 0, 255), -1)
    cv2.putText(display, label, (36, 31), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return display


def release_capture():
    """Safe cleanup for main.py's finally block; return saved Path or None."""
    return stop_recording()
