"""Webcam capture, staggered MediaPipe Segmentation + Pose tracking, and neon rendering."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
import os
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Optional, Sequence

import cv2
import numpy as np

from config import (
    CAMERA_FPS,
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    CHEST_DROP_RATIO,
    COLOR_BG,
    CORE_LERP_FAST_DIST,
    CORE_LERP_MAX,
    CORE_LERP_MIN,
    CORE_LERP_SLOW_DIST,
    CORE_RADIUS,
    HANDS_JOIN_DIST_NORM,
    HANDS_JOIN_ENTER_FRAMES,
    HANDS_JOIN_EXIT_FRAMES,
    HANDS_RELEASE_DIST_NORM,
    HAND_LERP_ALPHA,
    HAND_LOST_GRACE_FRAMES,
    HAND_POSE_MIN_VISIBILITY,
    LIMB_LERP_ALPHA,
    LIMB_MIN_VISIBILITY,
    MASK_CENTROID_MIN_PIXELS,
    MASK_TEMPORAL_ALPHA,
    MASK_THRESHOLD,
    MODEL_PATH,
    MODEL_URL,
    POSE_HEIGHT,
    POSE_MIN_TRACKING_CONF,
    POSE_MIN_VISIBILITY,
    POSE_MODEL_PATH,
    POSE_MODEL_URL,
    POSE_WIDTH,
    SEG_FRAME_STRIDE,
    SEG_HEIGHT,
    SEG_WIDTH,
    SILHOUETTE_SCALE,
    VIRTUAL_H,
    VIRTUAL_W,
)

# Avoid noisy stderr warnings when ~/.config is read-only (e.g., restricted environments)
if "MPLCONFIGDIR" not in os.environ:
    _cfg_dir = Path.home() / ".config"
    if not os.access(_cfg_dir, os.W_OK):
        os.environ["MPLCONFIGDIR"] = "/tmp/mplconfig"

import mediapipe as mp  # noqa: E402


_TINT_PALETTES = {
    "normal": {
        "fill": np.array([0, 178, 232], dtype=np.uint8),
        "glow": np.array([0.0, 0.55, 0.88], dtype=np.float32),
        "edge": np.array([150, 255, 255], dtype=np.uint8),
    },
    "hit_flash": {
        "fill": np.array([255, 45, 95], dtype=np.uint8),
        "glow": np.array([1.0, 0.16, 0.34], dtype=np.float32),
        "edge": np.array([255, 200, 215], dtype=np.uint8),
    },
    "invuln_dim": {
        "fill": np.array([0, 75, 108], dtype=np.uint8),
        "glow": np.array([0.0, 0.22, 0.38], dtype=np.float32),
        "edge": np.array([85, 175, 200], dtype=np.uint8),
    },
    "heal_glow": {
        "fill": np.array([38, 225, 138], dtype=np.uint8),
        "glow": np.array([0.12, 0.95, 0.52], dtype=np.float32),
        "edge": np.array([195, 255, 225], dtype=np.uint8),
    },
    "shield_glow": {
        "fill": np.array([60, 140, 245], dtype=np.uint8),
        "glow": np.array([0.18, 0.55, 1.0], dtype=np.float32),
        "edge": np.array([200, 230, 255], dtype=np.uint8),
    },
    "gold_glow": {
        "fill": np.array([245, 198, 42], dtype=np.uint8),
        "glow": np.array([0.98, 0.78, 0.15], dtype=np.float32),
        "edge": np.array([255, 245, 180], dtype=np.uint8),
    },
    "rainbow_glow": {
        "fill": np.array([255, 105, 220], dtype=np.uint8),
        "glow": np.array([0.95, 0.35, 0.82], dtype=np.float32),
        "edge": np.array([255, 225, 250], dtype=np.uint8),
    },
}

# Pose limb indices & connections (shoulders, elbows, wrists, hips, knees, ankles)
_LIMB_JOINT_INDICES = (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)
_LIMB_CONNECTIONS = (
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (23, 24),
    (23, 25),
    (25, 27),
    (24, 26),
    (26, 28),
)

# Pose hand landmark indices
_POSE_LEFT_WRIST = 15
_POSE_RIGHT_WRIST = 16
_POSE_LEFT_INDEX = 19
_POSE_RIGHT_INDEX = 20

_ASPECT_Y_SCALE = float(VIRTUAL_H) / float(VIRTUAL_W)


@dataclass
class HandState:
    """Tracked Pose hand cursor and two-hands-joined grab state in virtual coords."""

    hand_id: str  # "Left" or "Right"
    pos: tuple[float, float]
    is_joined: bool = False
    confidence: float = 1.0


@dataclass
class TrackingFrame:
    """Snapshot of silhouette, binary mask, Vital Core, Pose limbs, and two-hand grab."""

    binary_mask: np.ndarray
    stylized_rgb: np.ndarray
    coverage: float
    camera_ok: bool
    error_msg: str
    core_pos: tuple[float, float]
    tracking_source: str  # "pose", "mask", or "memory"
    core_trail: list[tuple[float, float]]
    hands: list[HandState] = field(default_factory=list)
    limb_segments: list[tuple[tuple[float, float], tuple[float, float]]] = field(
        default_factory=list
    )
    limb_joints: list[tuple[float, float]] = field(default_factory=list)
    hands_joined: bool = False
    grab_pos: Optional[tuple[float, float]] = None
    hands_norm_dist: Optional[float] = None
    capture_fps: float = 0.0


def _landmark_xy(lm: Any) -> tuple[float, float]:
    """Extract (x, y) from either a MediaPipe landmark object or a sequence."""
    if hasattr(lm, "x") and hasattr(lm, "y"):
        return float(lm.x), float(lm.y)
    return float(lm[0]), float(lm[1])


def _is_valid_pose_lm(
    lm: Any, min_visibility: float
) -> Optional[tuple[float, float]]:
    """Return normalized (x, y) if Pose landmark passes visibility and bounds."""
    vis = getattr(lm, "visibility", 1.0)
    vis_val = float(1.0 if vis is None else vis)
    if vis_val < min_visibility:
        return None
    nx, ny = _landmark_xy(lm)
    if -0.10 <= nx <= 1.10 and -0.10 <= ny <= 1.10:
        return nx, ny
    return None


def _iso_norm_dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Compute aspect-corrected normalized Euclidean distance (in frame-width units)."""
    return math.hypot(a[0] - b[0], (a[1] - b[1]) * _ASPECT_Y_SCALE)


def compute_adaptive_core_alpha(dist: float) -> float:
    """Adaptive Lerp alpha: gentle (0.30) when still, fast (0.85) on rapid dodges."""
    if dist <= CORE_LERP_SLOW_DIST:
        return CORE_LERP_MIN
    if dist >= CORE_LERP_FAST_DIST:
        return CORE_LERP_MAX
    frac = (dist - CORE_LERP_SLOW_DIST) / max(
        1e-5, CORE_LERP_FAST_DIST - CORE_LERP_SLOW_DIST
    )
    return CORE_LERP_MIN + frac * (CORE_LERP_MAX - CORE_LERP_MIN)


def extract_pose_hands(
    pose_lms: Optional[Sequence[Any]],
    min_visibility: float = HAND_POSE_MIN_VISIBILITY,
) -> tuple[
    Optional[tuple[float, float]],
    Optional[tuple[float, float]],
    Optional[float],
]:
    """Extract normalized left/right hand centers and min isotropic distance from Pose."""
    if pose_lms is None or len(pose_lms) <= _POSE_RIGHT_WRIST:
        return None, None, None

    lw = _is_valid_pose_lm(pose_lms[_POSE_LEFT_WRIST], min_visibility)
    rw = _is_valid_pose_lm(pose_lms[_POSE_RIGHT_WRIST], min_visibility)
    li = (
        _is_valid_pose_lm(pose_lms[_POSE_LEFT_INDEX], min_visibility)
        if len(pose_lms) > _POSE_LEFT_INDEX
        else None
    )
    ri = (
        _is_valid_pose_lm(pose_lms[_POSE_RIGHT_INDEX], min_visibility)
        if len(pose_lms) > _POSE_RIGHT_INDEX
        else None
    )

    if lw is not None and li is not None:
        left_hand: Optional[tuple[float, float]] = (
            0.5 * (lw[0] + li[0]),
            0.5 * (lw[1] + li[1]),
        )
    else:
        left_hand = lw if lw is not None else li

    if rw is not None and ri is not None:
        right_hand: Optional[tuple[float, float]] = (
            0.5 * (rw[0] + ri[0]),
            0.5 * (rw[1] + ri[1]),
        )
    else:
        right_hand = rw if rw is not None else ri

    min_dist: Optional[float] = None
    if left_hand is not None and right_hand is not None:
        dists = [_iso_norm_dist(left_hand, right_hand)]
        if lw is not None and rw is not None:
            dists.append(_iso_norm_dist(lw, rw))
        if li is not None and ri is not None:
            dists.append(_iso_norm_dist(li, ri))
        min_dist = min(dists)

    return left_hand, right_hand, min_dist


def ensure_model_downloaded(
    model_path: Path = MODEL_PATH,
    url: str = MODEL_URL,
) -> Path:
    """Download a MediaPipe model asset if missing or empty."""
    model_path = Path(model_path)
    if model_path.exists() and model_path.stat().st_size > 0:
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = model_path.with_suffix(model_path.suffix + ".tmp")
    try:
        urllib.request.urlretrieve(url, tmp_path)
        if not tmp_path.exists() or tmp_path.stat().st_size == 0:
            raise RuntimeError(f"Downloaded model file is empty: {model_path}")
        os.replace(tmp_path, model_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return model_path


def _aspect_fill_resize(
    frame_bgr: np.ndarray, target_w: int, target_h: int
) -> np.ndarray:
    """Center-crop to match target aspect ratio (e.g. 4:3 -> 16:9) without stretching."""
    fh, fw = frame_bgr.shape[:2]
    if fw == target_w and fh == target_h:
        return frame_bgr

    target_aspect = target_w / max(1, target_h)
    src_aspect = fw / max(1, fh)
    if abs(src_aspect - target_aspect) > 0.02:
        if src_aspect < target_aspect:
            new_h = max(1, int(round(fw / target_aspect)))
            y0 = max(0, (fh - new_h) // 2)
            frame_bgr = frame_bgr[y0 : y0 + new_h, :]
        else:
            new_w = max(1, int(round(fh * target_aspect)))
            x0 = max(0, (fw - new_w) // 2)
            frame_bgr = frame_bgr[:, x0 : x0 + new_w]

    return cv2.resize(frame_bgr, (target_w, target_h), interpolation=cv2.INTER_LINEAR)


class SilhouetteSegmenter:
    """High-FPS webcam/demo segmenter + Pose limbs, adaptive Core, and Two-Hands grab."""

    def __init__(
        self,
        camera_index: int = 0,
        display_size: tuple[int, int] = (VIRTUAL_W, VIRTUAL_H),
        seg_size: tuple[int, int] = (SEG_WIDTH, SEG_HEIGHT),
        pose_size: tuple[int, int] = (POSE_WIDTH, POSE_HEIGHT),
        silhouette_scale: float = SILHOUETTE_SCALE,
        demo_mode: bool = False,
        auto_start: bool = True,
    ) -> None:
        self.camera_index = camera_index
        self._disp_w, self._disp_h = display_size
        self._seg_w, self._seg_h = seg_size
        self._pose_w, self._pose_h = pose_size
        self._scale = float(np.clip(silhouette_scale, 0.45, 1.0))
        self.demo_mode = demo_mode

        # Scaled silhouette placement rectangle at internal seg_size (bottom-center anchor)
        self._sw = max(1, int(round(self._seg_w * self._scale)))
        self._sh = max(1, int(round(self._seg_h * self._scale)))
        self._sx = (self._seg_w - self._sw) // 2
        self._sy = self._seg_h - self._sh

        self._lock = threading.Lock()
        self._seg_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._cap: Optional[cv2.VideoCapture] = None

        # MediaPipe Selfie Segmentation + Pose backends (MediaPipe Hands intentionally removed)
        self._backend: Optional[str] = None
        self._task_segmenter = None
        self._solution_segmenter = None
        self._pose_backend: Optional[str] = None
        self._pose_landmarker = None
        self._solution_pose = None
        self._last_ts_ms = 0

        # Staggered inference & capture FPS telemetry
        self._frame_count = 0
        self._capture_timestamps: deque[float] = deque(maxlen=30)
        self._capture_fps = 0.0
        self._last_capture_ts = 0.0
        self._mask_seq = 0
        self._bg_seq = 0

        # Render-side upscale cache (keyed by mask_seq / bg_seq)
        self._cached_mask_key: Optional[tuple[int, str]] = None
        self._cached_mask_data: Optional[
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = None
        self._cached_frame_key: Optional[tuple[int, int, bool, str, bool]] = None
        self._cached_frame_data: Optional[tuple[np.ndarray, np.ndarray]] = None

        # Smoothing and morphological kernels at seg_size (256x144)
        self._alpha = MASK_TEMPORAL_ALPHA
        self._threshold = MASK_THRESHOLD
        self._prev_conf: Optional[np.ndarray] = None
        self._morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._edge_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

        # Shared small-resolution buffers (seg_h, seg_w)
        self._frame_rgb_small = np.zeros((self._seg_h, self._seg_w, 3), dtype=np.uint8)
        self._mask_small = np.zeros((self._seg_h, self._seg_w), dtype=np.uint8)
        self._edge_small = np.zeros((self._seg_h, self._seg_w), dtype=np.uint8)
        self._glow_small = np.zeros((self._seg_h, self._seg_w), dtype=np.uint8)
        self._raw_coverage = 0.0

        # Vital-core tracking state in logical virtual display coords
        self._core_x = self._disp_w * 0.5
        self._core_y = self._disp_h * 0.55
        self._core_locked = False
        self._tracking_source = "memory"
        self._core_trail: deque[tuple[float, float]] = deque(maxlen=10)

        # Limb joint smoothing state
        self._limb_joints_smooth: dict[int, tuple[float, float]] = {}
        self._limb_miss_counts: dict[int, int] = {}
        self._limb_segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
        self._limb_joints: list[tuple[float, float]] = []

        # Two-hands Pose tracking & join-gesture hysteresis
        self._hand_smooth: dict[str, HandState] = {}
        self._hand_miss_counts: dict[str, int] = {}
        self._hand_vel: dict[str, tuple[float, float]] = {}
        self._hands: list[HandState] = []
        self._hands_joined = False
        self._join_enter_cnt = 0
        self._join_exit_cnt = 0
        self._grab_pos: Optional[tuple[float, float]] = None
        self._hands_norm_dist: Optional[float] = None

        # Reusable full-resolution dark background template
        self._dark_bg_full = np.full(
            (self._disp_h, self._disp_w, 3), COLOR_BG, dtype=np.uint8
        )

        self._has_frame = False
        self._camera_ok = True if demo_mode else False
        self._error_msg = ""

        # Demo silhouette and interactive two-hand state
        self._demo_x = 0.5
        self._demo_y = 0.64
        self._demo_crouch = False
        self._demo_signal_lost = False
        self._demo_target_x: Optional[float] = None
        self._demo_target_y: Optional[float] = None
        self._demo_hand_x = 0.65
        self._demo_hand_y = 0.52
        self._demo_grab = False
        self._demo_hands_override: Optional[list[HandState]] = None
        self._demo_bg_small = self._build_demo_background()

        if not self.demo_mode:
            self._init_mediapipe()
        else:
            self._update_demo_frame()

        if auto_start:
            self.start()

    @property
    def silhouette_scale(self) -> float:
        """Configured scale factor for the segmented player silhouette."""
        return self._scale

    @property
    def capture_fps(self) -> float:
        """Live capture + MediaPipe inference FPS (0.0 when camera stalls > 1.5s)."""
        with self._lock:
            fps = self._capture_fps
            last_ts = self._last_capture_ts
        if not self.demo_mode and last_ts > 0.0 and (time.perf_counter() - last_ts) > 1.5:
            return 0.0
        return fps

    def get_silhouette_bounds(self) -> tuple[int, int, int, int]:
        """Return (x, y, w, h) of the silhouette zone in logical display coords."""
        if self._scale >= 0.999:
            return (0, 0, self._disp_w, self._disp_h)
        dx = int(round(self._sx * self._disp_w / self._seg_w))
        dy = int(round(self._sy * self._disp_h / self._seg_h))
        dw = int(round(self._sw * self._disp_w / self._seg_w))
        dh = self._disp_h - dy
        return (dx, dy, dw, dh)

    def _place_scaled_rgb(self, raw_rgb_small: np.ndarray) -> np.ndarray:
        """Place RGB thumbnail according to `silhouette_scale` without touching mask."""
        if self._scale >= 0.999:
            return raw_rgb_small
        scaled_rgb = cv2.resize(
            raw_rgb_small, (self._sw, self._sh), interpolation=cv2.INTER_AREA
        )
        placed_rgb = np.full((self._seg_h, self._seg_w, 3), COLOR_BG, dtype=np.uint8)
        placed_rgb[self._sy : self._sy + self._sh, self._sx : self._sx + self._sw] = scaled_rgb
        return placed_rgb

    def _place_scaled_silhouette(
        self, raw_mask_small: np.ndarray, raw_rgb_small: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Scale mask and RGB frame to `silhouette_scale` and anchor bottom-center."""
        raw_coverage = float(np.count_nonzero(raw_mask_small)) / float(raw_mask_small.size)
        if self._scale >= 0.999:
            return raw_mask_small, raw_rgb_small, raw_coverage

        scaled_mask = cv2.resize(
            raw_mask_small, (self._sw, self._sh), interpolation=cv2.INTER_AREA
        )
        scaled_mask = np.where(scaled_mask > 127, np.uint8(255), np.uint8(0))
        placed_mask = np.zeros((self._seg_h, self._seg_w), dtype=np.uint8)
        placed_mask[self._sy : self._sy + self._sh, self._sx : self._sx + self._sw] = scaled_mask
        placed_rgb = self._place_scaled_rgb(raw_rgb_small)
        return placed_mask, placed_rgb, raw_coverage

    def _build_demo_background(self) -> np.ndarray:
        """Create a subtle futuristic studio gradient for --demo mode."""
        bg = np.zeros((self._seg_h, self._seg_w, 3), dtype=np.uint8)
        y_grad = np.linspace(14, 42, self._seg_h, dtype=np.uint8)[:, None]
        bg[:, :, 0] = 10
        bg[:, :, 1] = y_grad // 2
        bg[:, :, 2] = y_grad + 20
        return bg

    def _init_mediapipe(self) -> None:
        """Initialize MediaPipe ImageSegmenter (256x144) and PoseLandmarker (320x180)."""
        tasks_error: Optional[Exception] = None
        try:
            model_path = ensure_model_downloaded(MODEL_PATH, MODEL_URL)
            base_options = mp.tasks.BaseOptions(model_asset_path=str(model_path))
            options = mp.tasks.vision.ImageSegmenterOptions(
                base_options=base_options,
                running_mode=mp.tasks.vision.RunningMode.VIDEO,
                output_confidence_masks=True,
                output_category_mask=False,
            )
            self._task_segmenter = mp.tasks.vision.ImageSegmenter.create_from_options(
                options
            )
            self._backend = "tasks"
        except Exception as exc:
            tasks_error = exc

        if self._backend is None:
            if hasattr(mp, "solutions") and hasattr(mp.solutions, "selfie_segmentation"):
                self._solution_segmenter = (
                    mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1)
                )
                self._backend = "solutions"
            else:
                raise RuntimeError(
                    f"No se pudo inicializar MediaPipe Selfie Segmentation: {tasks_error}"
                )

        # Lightweight Pose tracker (chest core, limbs, and two-hands grab)
        try:
            pose_path = ensure_model_downloaded(POSE_MODEL_PATH, POSE_MODEL_URL)
            pose_opts = mp.tasks.vision.PoseLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(pose_path)),
                running_mode=mp.tasks.vision.RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=0.5,
                min_pose_presence_confidence=0.5,
                min_tracking_confidence=POSE_MIN_TRACKING_CONF,
                output_segmentation_masks=False,
            )
            self._pose_landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(
                pose_opts
            )
            self._pose_backend = "tasks"
        except Exception:
            if hasattr(mp, "solutions") and hasattr(mp.solutions, "pose"):
                try:
                    self._solution_pose = mp.solutions.pose.Pose(
                        static_image_mode=False,
                        model_complexity=0,
                        smooth_landmarks=True,
                        min_detection_confidence=0.5,
                        min_tracking_confidence=POSE_MIN_TRACKING_CONF,
                    )
                    self._pose_backend = "solutions"
                except Exception:
                    self._pose_backend = None

    def start(self) -> None:
        """Start the background capture/segmentation thread (if not already running)."""
        if self._thread is not None and self._thread.is_alive():
            return

        self._stop_event.clear()
        if self.demo_mode:
            self._camera_ok = True
            self._error_msg = ""
            self._update_demo_frame()
            return

        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            cap.release()
            self._camera_ok = False
            self._error_msg = (
                f"No se pudo abrir la cámara web (índice {self.camera_index}). "
                "Conecta una cámara o ejecuta con --demo."
            )
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._cap = cap
        self._camera_ok = True
        self._error_msg = ""
        self._thread = threading.Thread(
            target=self._capture_loop, name="SegmentationCapture", daemon=True
        )
        self._thread.start()

    def _capture_loop(self) -> None:
        """Continuously grab webcam frames, mirror them, and run staggered inference."""
        consecutive_failures = 0
        while not self._stop_event.is_set():
            cap = self._cap
            if cap is None or not cap.isOpened():
                with self._lock:
                    self._camera_ok = False
                    self._error_msg = "La cámara web se desconectó."
                break

            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                consecutive_failures += 1
                if consecutive_failures >= 30:
                    with self._lock:
                        self._camera_ok = False
                        self._error_msg = "Error leyendo frames de la cámara web."
                    break
                time.sleep(0.01)
                continue

            consecutive_failures = 0
            try:
                self.process_frame(frame_bgr, flip=True)
            except Exception as exc:
                with self._lock:
                    self._camera_ok = False
                    self._error_msg = f"Error de segmentación: {exc}"
                break

    def _run_mediapipe_frame(
        self,
        pose_rgb: np.ndarray,
        seg_rgb: np.ndarray,
        run_seg: bool = True,
    ) -> tuple[
        Optional[np.ndarray],
        Optional[tuple[float, float]],
        dict[int, tuple[float, float]],
        tuple[
            Optional[tuple[float, float]],
            Optional[tuple[float, float]],
            Optional[float],
        ],
    ]:
        """Run Pose every frame (320x180) and Selfie Segmentation staggered (256x144)."""
        shoulders_chest: Optional[tuple[float, float]] = None
        raw_joints: dict[int, tuple[float, float]] = {}
        raw_pose_hands: tuple[
            Optional[tuple[float, float]],
            Optional[tuple[float, float]],
            Optional[float],
        ] = (None, None, None)
        conf: Optional[np.ndarray] = None

        with self._seg_lock:
            ts_ms = max(int(time.monotonic() * 1000), self._last_ts_ms + 1)
            self._last_ts_ms = ts_ms

            # 1. Selfie Segmentation (runs every SEG_FRAME_STRIDE frames at 256x144)
            if run_seg:
                if self._backend == "tasks" and self._task_segmenter is not None:
                    seg_mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=seg_rgb)
                    result = self._task_segmenter.segment_for_video(seg_mp_img, ts_ms)
                    masks = result.confidence_masks
                    if not masks:
                        conf = np.zeros((self._seg_h, self._seg_w), dtype=np.float32)
                    else:
                        person_idx = 1 if len(masks) >= 2 else 0
                        conf = (
                            masks[person_idx]
                            .numpy_view()
                            .squeeze()
                            .astype(np.float32, copy=True)
                        )
                elif (
                    self._backend == "solutions"
                    and self._solution_segmenter is not None
                ):
                    result = self._solution_segmenter.process(seg_rgb)
                    if result.segmentation_mask is None:
                        conf = np.zeros((self._seg_h, self._seg_w), dtype=np.float32)
                    else:
                        conf = result.segmentation_mask.astype(np.float32, copy=True)
                else:
                    raise RuntimeError("Backend de MediaPipe no inicializado.")

            # 2. Pose Landmarker (runs EVERY frame at 320x180 for zero-lag Core + Hands)
            pose_lms: Optional[Sequence[Any]] = None
            if self._pose_backend == "tasks" and self._pose_landmarker is not None:
                pose_mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=pose_rgb)
                pose_res = self._pose_landmarker.detect_for_video(pose_mp_img, ts_ms)
                if pose_res.pose_landmarks:
                    pose_lms = pose_res.pose_landmarks[0]
            elif self._pose_backend == "solutions" and self._solution_pose is not None:
                pose_res = self._solution_pose.process(pose_rgb)
                if pose_res.pose_landmarks is not None:
                    pose_lms = pose_res.pose_landmarks.landmark

            if pose_lms is not None:
                if len(pose_lms) > 12:
                    shoulders_chest = self._chest_from_landmarks(
                        pose_lms[11], pose_lms[12]
                    )
                if len(pose_lms) > 28:
                    raw_joints = self._extract_limb_joints(pose_lms)
                raw_pose_hands = extract_pose_hands(pose_lms)

        return conf, shoulders_chest, raw_joints, raw_pose_hands

    def _to_virtual_xy(self, nx: float, ny: float) -> tuple[float, float]:
        """Map normalized [0..1] camera coords into virtual 1280x720 bounds."""
        bx, by, bw, bh = self.get_silhouette_bounds()
        return (bx + nx * bw, by + ny * bh)

    def _extract_limb_joints(
        self, pose_lms: Sequence[Any]
    ) -> dict[int, tuple[float, float]]:
        """Extract visible limb joints mapped into virtual canvas coordinates."""
        joints: dict[int, tuple[float, float]] = {}
        for idx in _LIMB_JOINT_INDICES:
            if idx >= len(pose_lms):
                continue
            coords = _is_valid_pose_lm(pose_lms[idx], LIMB_MIN_VISIBILITY)
            if coords is None:
                continue
            vx, vy = self._to_virtual_xy(coords[0], coords[1])
            joints[idx] = (
                float(np.clip(vx, 0.0, self._disp_w)),
                float(np.clip(vy, 0.0, self._disp_h)),
            )
        return joints

    def _update_limb_smoothing(
        self, raw_joints: dict[int, tuple[float, float]]
    ) -> tuple[list[tuple[tuple[float, float], tuple[float, float]]], list[tuple[float, float]]]:
        """Smooth visible limb joints and build glowing skeletal segments."""
        for idx in _LIMB_JOINT_INDICES:
            if idx in raw_joints:
                tx, ty = raw_joints[idx]
                if idx in self._limb_joints_smooth:
                    px, py = self._limb_joints_smooth[idx]
                    self._limb_joints_smooth[idx] = (
                        px + LIMB_LERP_ALPHA * (tx - px),
                        py + LIMB_LERP_ALPHA * (ty - py),
                    )
                else:
                    self._limb_joints_smooth[idx] = (tx, ty)
                self._limb_miss_counts[idx] = 0
            elif idx in self._limb_joints_smooth:
                miss = self._limb_miss_counts.get(idx, 0) + 1
                self._limb_miss_counts[idx] = miss
                if miss >= 3:
                    self._limb_joints_smooth.pop(idx, None)
                    self._limb_miss_counts.pop(idx, None)

        segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
        for a, b in _LIMB_CONNECTIONS:
            if a in self._limb_joints_smooth and b in self._limb_joints_smooth:
                segments.append(
                    (self._limb_joints_smooth[a], self._limb_joints_smooth[b])
                )
        joints = list(self._limb_joints_smooth.values())
        self._limb_segments = segments
        self._limb_joints = joints
        return segments, joints

    def _update_pose_hands_smoothing(
        self,
        raw_pose_hands: tuple[
            Optional[tuple[float, float]],
            Optional[tuple[float, float]],
            Optional[float],
        ],
    ) -> list[HandState]:
        """Smooth Left/Right Pose hand positions and evaluate two-hands-joined grab hysteresis."""
        raw_left_norm, raw_right_norm, raw_norm_dist = raw_pose_hands
        side_inputs = {"Left": raw_left_norm, "Right": raw_right_norm}

        for side, norm_xy in side_inputs.items():
            if norm_xy is not None:
                vx, vy = self._to_virtual_xy(norm_xy[0], norm_xy[1])
                vx = float(np.clip(vx, 8.0, self._disp_w - 8.0))
                vy = float(np.clip(vy, 8.0, self._disp_h - 8.0))
                if side not in self._hand_smooth:
                    self._hand_smooth[side] = HandState(side, (vx, vy), self._hands_joined, 1.0)
                    self._hand_vel[side] = (0.0, 0.0)
                else:
                    prev = self._hand_smooth[side]
                    dist = math.hypot(vx - prev.pos[0], vy - prev.pos[1])
                    alpha = min(0.98, HAND_LERP_ALPHA + dist / 240.0)
                    sx = prev.pos[0] + alpha * (vx - prev.pos[0])
                    sy = prev.pos[1] + alpha * (vy - prev.pos[1])
                    ovx, ovy = self._hand_vel.get(side, (0.0, 0.0))
                    self._hand_vel[side] = (
                        0.5 * ovx + 0.5 * (sx - prev.pos[0]),
                        0.5 * ovy + 0.5 * (sy - prev.pos[1]),
                    )
                    self._hand_smooth[side] = HandState(side, (sx, sy), self._hands_joined, 1.0)
                self._hand_miss_counts[side] = 0
            elif side in self._hand_smooth:
                miss = self._hand_miss_counts.get(side, 0) + 1
                self._hand_miss_counts[side] = miss
                if miss >= HAND_LOST_GRACE_FRAMES:
                    self._hand_smooth.pop(side, None)
                    self._hand_miss_counts.pop(side, None)
                    self._hand_vel.pop(side, None)
                else:
                    t = self._hand_smooth[side]
                    vx, vy = self._hand_vel.get(side, (0.0, 0.0))
                    decay = 0.75 ** miss
                    nx = float(np.clip(t.pos[0] + vx * decay, 8.0, self._disp_w - 8.0))
                    ny = float(np.clip(t.pos[1] + vy * decay, 8.0, self._disp_h - 8.0))
                    self._hand_smooth[side] = HandState(side, (nx, ny), self._hands_joined, 0.85)

        if "Left" in self._hand_smooth and "Right" in self._hand_smooth:
            lx, ly = self._hand_smooth["Left"].pos
            rx, ry = self._hand_smooth["Right"].pos
            self._grab_pos = (0.5 * (lx + rx), 0.5 * (ly + ry))

            _, _, bw, bh = self.get_silhouette_bounds()
            dx_n = (lx - rx) / max(1.0, float(bw))
            dy_n = (ly - ry) / max(1.0, float(bh))
            smooth_dist = math.hypot(dx_n, dy_n * _ASPECT_Y_SCALE)
            eff_dist = (
                min(smooth_dist, raw_norm_dist)
                if raw_norm_dist is not None
                else smooth_dist
            )
            self._hands_norm_dist = eff_dist

            if not self._hands_joined:
                self._join_exit_cnt = 0
                if eff_dist <= HANDS_JOIN_DIST_NORM:
                    self._join_enter_cnt += 1
                    if self._join_enter_cnt >= HANDS_JOIN_ENTER_FRAMES:
                        self._hands_joined = True
                        self._join_enter_cnt = 0
                else:
                    self._join_enter_cnt = 0
            else:
                self._join_enter_cnt = 0
                if eff_dist >= HANDS_RELEASE_DIST_NORM:
                    self._join_exit_cnt += 1
                    if self._join_exit_cnt >= HANDS_JOIN_EXIT_FRAMES:
                        self._hands_joined = False
                        self._join_exit_cnt = 0
                else:
                    self._join_exit_cnt = 0
        else:
            self._grab_pos = None
            self._hands_norm_dist = None
            self._join_enter_cnt = 0
            if self._hands_joined:
                self._join_exit_cnt += 1
                if self._join_exit_cnt >= HANDS_JOIN_EXIT_FRAMES:
                    self._hands_joined = False
                    self._join_exit_cnt = 0

        self._hands = [
            HandState(hs.hand_id, hs.pos, self._hands_joined, hs.confidence)
            for hs in self._hand_smooth.values()
        ]
        return self._hands

    def _chest_from_landmarks(
        self, left_shoulder: object, right_shoulder: object
    ) -> Optional[tuple[float, float]]:
        """Compute virtual-canvas chest center from left/right shoulder landmarks."""
        vis_l = getattr(left_shoulder, "visibility", 1.0)
        vis_r = getattr(right_shoulder, "visibility", 1.0)
        vis_l_val = float(1.0 if vis_l is None else vis_l)
        vis_r_val = float(1.0 if vis_r is None else vis_r)
        if vis_l_val < POSE_MIN_VISIBILITY or vis_r_val < POSE_MIN_VISIBILITY:
            return None

        lx_n, ly_n = _landmark_xy(left_shoulder)
        rx_n, ry_n = _landmark_xy(right_shoulder)
        if not (-0.08 <= lx_n <= 1.08 and -0.08 <= rx_n <= 1.08):
            return None
        if not (-0.08 <= ly_n <= 1.08 and -0.08 <= ry_n <= 1.08):
            return None

        lx, ly = self._to_virtual_xy(lx_n, ly_n)
        rx, ry = self._to_virtual_xy(rx_n, ry_n)
        return self._chest_from_virtual_shoulders((lx, ly), (rx, ry))

    @staticmethod
    def _chest_from_virtual_shoulders(
        left_xy: tuple[float, float], right_xy: tuple[float, float]
    ) -> tuple[float, float]:
        """Midpoint of shoulders shifted downward by 15% of inter-shoulder distance."""
        mid_x = 0.5 * (left_xy[0] + right_xy[0])
        mid_y = 0.5 * (left_xy[1] + right_xy[1])
        dist = math.hypot(right_xy[0] - left_xy[0], right_xy[1] - left_xy[1])
        return (mid_x, mid_y + CHEST_DROP_RATIO * dist)

    def _centroid_from_mask(
        self, placed_mask: np.ndarray
    ) -> Optional[tuple[float, float]]:
        """Tier-2 fallback: compute upper/central torso centroid from silhouette mask."""
        ys, xs = np.nonzero(placed_mask)
        if len(xs) < MASK_CENTROID_MIN_PIXELS:
            return None

        y_min = int(ys.min())
        y_max = int(ys.max())
        h_span = max(1, y_max - y_min)
        band = (ys >= y_min + 0.18 * h_span) & (ys <= y_min + 0.58 * h_span)
        if int(np.count_nonzero(band)) >= 15:
            cx_s = float(xs[band].mean())
            cy_s = float(ys[band].mean())
        else:
            cx_s = float(xs.mean())
            cy_s = float(ys.mean())

        return (
            cx_s * self._disp_w / max(1, self._seg_w),
            cy_s * self._disp_h / max(1, self._seg_h),
        )

    def _apply_core_target(
        self,
        pose_target: Optional[tuple[float, float]],
        placed_mask: np.ndarray,
    ) -> tuple[tuple[float, float], str]:
        """3-tier tracking (Pose -> Mask Centroid -> Memory) with adaptive Lerp."""
        target: Optional[tuple[float, float]] = None
        source = "memory"

        if pose_target is not None:
            target = pose_target
            source = "pose"
        else:
            centroid = self._centroid_from_mask(placed_mask)
            if centroid is not None:
                target = centroid
                source = "mask"

        if target is not None:
            margin = float(CORE_RADIUS + 8)
            tx = float(np.clip(target[0], margin, self._disp_w - margin))
            ty = float(np.clip(target[1], margin, self._disp_h - margin))
            if not self._core_locked:
                self._core_x = tx
                self._core_y = ty
                self._core_locked = True
            else:
                dx = tx - self._core_x
                dy = ty - self._core_y
                alpha = compute_adaptive_core_alpha(math.hypot(dx, dy))
                self._core_x += alpha * dx
                self._core_y += alpha * dy

        self._tracking_source = source
        self._core_trail.append((self._core_x, self._core_y))
        return (self._core_x, self._core_y), source

    def _compute_edges_and_glow(self, mask_small: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute lightweight neon edge and halo at internal 256x144 resolution."""
        dilated = cv2.dilate(mask_small, self._edge_kernel, iterations=1)
        edge_small = cv2.morphologyEx(mask_small, cv2.MORPH_GRADIENT, self._edge_kernel)
        glow_ring = cv2.subtract(dilated, mask_small)
        glow_small = cv2.GaussianBlur(glow_ring, (7, 7), 0)
        return edge_small, glow_small

    def process_frame(
        self, frame_bgr: np.ndarray, flip: bool = True
    ) -> tuple[np.ndarray, np.ndarray]:
        """Synchronously process a BGR frame (Pose every frame, Seg every Nth frame)."""
        pose_bgr = _aspect_fill_resize(frame_bgr, self._pose_w, self._pose_h)
        if flip:
            pose_bgr = cv2.flip(pose_bgr, 1)
        pose_rgb = np.ascontiguousarray(cv2.cvtColor(pose_bgr, cv2.COLOR_BGR2RGB))
        seg_rgb = np.ascontiguousarray(
            cv2.resize(pose_rgb, (self._seg_w, self._seg_h), interpolation=cv2.INTER_LINEAR)
        )

        if self._backend is None:
            self._init_mediapipe()

        run_seg = (self._frame_count % max(1, SEG_FRAME_STRIDE) == 0) or (
            self._prev_conf is None
        )
        self._frame_count += 1

        conf, pose_target, raw_joints, raw_pose_hands = self._run_mediapipe_frame(
            pose_rgb, seg_rgb, run_seg=run_seg
        )

        new_mask = False
        if conf is not None:
            if conf.shape != (self._seg_h, self._seg_w):
                conf = cv2.resize(
                    conf, (self._seg_w, self._seg_h), interpolation=cv2.INTER_LINEAR
                )

            if self._prev_conf is None:
                smooth = conf
            else:
                smooth = self._alpha * conf + (1.0 - self._alpha) * self._prev_conf
            self._prev_conf = smooth

            raw_mask = (smooth >= self._threshold).astype(np.uint8) * 255
            raw_mask = cv2.morphologyEx(
                raw_mask, cv2.MORPH_CLOSE, self._morph_kernel, iterations=1
            )
            raw_mask = cv2.dilate(raw_mask, self._morph_kernel, iterations=1)
            raw_mask = cv2.GaussianBlur(raw_mask, (5, 5), 0)
            raw_mask = np.where(raw_mask > 110, np.uint8(255), np.uint8(0))

            mask_small, placed_rgb, raw_coverage = self._place_scaled_silhouette(
                raw_mask, seg_rgb
            )
            edge_small, glow_small = self._compute_edges_and_glow(mask_small)
            new_mask = True
        else:
            placed_rgb = self._place_scaled_rgb(seg_rgb)
            mask_small = self._mask_small
            edge_small = self._edge_small
            glow_small = self._glow_small
            raw_coverage = self._raw_coverage

        now = time.perf_counter()
        self._capture_timestamps.append(now)
        if len(self._capture_timestamps) >= 2:
            span = self._capture_timestamps[-1] - self._capture_timestamps[0]
            cap_fps = (
                (len(self._capture_timestamps) - 1) / span if span > 1e-4 else self._capture_fps
            )
        else:
            cap_fps = self._capture_fps

        with self._lock:
            self._apply_core_target(pose_target, mask_small)
            self._update_limb_smoothing(raw_joints)
            self._update_pose_hands_smoothing(raw_pose_hands)
            self._frame_rgb_small = placed_rgb
            self._bg_seq += 1
            if new_mask:
                self._mask_small = mask_small
                self._edge_small = edge_small
                self._glow_small = glow_small
                self._raw_coverage = raw_coverage
                self._mask_seq += 1
            self._capture_fps = cap_fps
            self._last_capture_ts = now
            self._has_frame = True

        return mask_small, placed_rgb

    # ------------------------------------------------------------------
    # Demo mode synthetic silhouette & two-hands controls (--demo)
    # ------------------------------------------------------------------
    def set_demo_signal_lost(self, lost: bool) -> None:
        """Simulate camera obstruction in --demo mode to test Tier-3 memory fallback."""
        if not self.demo_mode:
            return
        with self._lock:
            self._demo_signal_lost = bool(lost)
        self._update_demo_frame()

    def set_demo_grab(self, active: bool) -> None:
        """Join or separate the two synthetic hands in --demo mode."""
        if not self.demo_mode:
            return
        with self._lock:
            self._demo_grab = bool(active)
        self._update_demo_frame()

    def set_demo_fist(self, closed: bool) -> None:
        """Compatibility alias for `set_demo_grab`."""
        self.set_demo_grab(closed)

    def set_demo_hand_pos(self, norm_x: float, norm_y: float) -> None:
        """Move the synthetic demo two-hand midpoint to normalized virtual coordinates."""
        if not self.demo_mode:
            return
        with self._lock:
            self._demo_hand_x = float(np.clip(norm_x, 0.04, 0.96))
            self._demo_hand_y = float(np.clip(norm_y, 0.05, 0.95))
        self._update_demo_frame()

    def set_demo_hands(self, hands: Optional[list[HandState]]) -> None:
        """Override demo hands explicitly (used for deterministic tests) or pass None to clear."""
        if not self.demo_mode:
            return
        with self._lock:
            self._demo_hands_override = hands
        self._update_demo_frame()

    def set_demo_target(self, norm_x: float, norm_y: float) -> None:
        """Move synthetic demo silhouette directly toward normalized screen coords."""
        if not self.demo_mode:
            return
        with self._lock:
            self._demo_target_x = float(np.clip(norm_x, 0.08, 0.92))
            self._demo_target_y = float(np.clip(norm_y, 0.22, 0.90))

    def step_demo(
        self, dx: float, dy: float, crouch: bool, dt: float
    ) -> None:
        """Update synthetic silhouette position from keyboard/mouse input."""
        if not self.demo_mode:
            return
        with self._lock:
            if abs(dx) > 1e-4 or abs(dy) > 1e-4:
                self._demo_target_x = None
                self._demo_target_y = None
                speed = 0.72
                self._demo_x = float(np.clip(self._demo_x + dx * speed * dt, 0.08, 0.92))
                self._demo_y = float(np.clip(self._demo_y + dy * speed * dt, 0.22, 0.90))
            elif self._demo_target_x is not None and self._demo_target_y is not None:
                blend = min(1.0, dt * 14.0)
                self._demo_x += (self._demo_target_x - self._demo_x) * blend
                self._demo_y += (self._demo_target_y - self._demo_y) * blend
            self._demo_crouch = crouch
        self._update_demo_frame()

    def _update_demo_frame(self) -> None:
        """Rasterize synthetic silhouette, limbs, chest core, and two demo hands."""
        with self._lock:
            nx = self._demo_x
            ny = self._demo_y
            crouch = self._demo_crouch
            signal_lost = self._demo_signal_lost
            hand_nx = self._demo_hand_x
            hand_ny = self._demo_hand_y
            demo_grab = self._demo_grab
            hands_override = self._demo_hands_override

        mask = np.zeros((self._seg_h, self._seg_w), dtype=np.uint8)
        pose_target: Optional[tuple[float, float]] = None
        raw_joints: dict[int, tuple[float, float]] = {}

        if not signal_lost:
            cx = int(nx * self._seg_w)
            feet_y = int(ny * self._seg_h) + int(self._seg_h * 0.28)
            feet_y = min(self._seg_h - 2, max(int(self._seg_h * 0.42), feet_y))

            scale = 0.64 if crouch else 1.0
            body_h = int(self._seg_h * 0.56 * scale)
            top_y = max(4, feet_y - body_h)
            torso_w = max(8, int(self._seg_w * (0.068 if crouch else 0.058)))

            head_r = max(6, int(self._seg_h * 0.085))
            head_y = top_y + head_r
            cv2.circle(mask, (cx, head_y), head_r, 255, -1)

            neck_top = head_y + head_r - 2
            shoulder_y = neck_top + max(4, int(body_h * 0.08))
            cv2.rectangle(
                mask,
                (cx - head_r // 2, neck_top),
                (cx + head_r // 2, shoulder_y + 3),
                255,
                -1,
            )

            hip_y = top_y + int(body_h * 0.56)
            torso_pts = np.array(
                [
                    [cx - torso_w, shoulder_y],
                    [cx + torso_w, shoulder_y],
                    [cx + int(torso_w * 0.85), hip_y],
                    [cx - int(torso_w * 0.85), hip_y],
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(mask, [torso_pts], 255)
            cv2.ellipse(
                mask,
                (cx, shoulder_y + 3),
                (torso_w, max(4, int(head_r * 0.55))),
                0,
                0,
                360,
                255,
                -1,
            )

            arm_thick = max(5, int(torso_w * 0.44))
            arm_span_x = int(torso_w * (1.75 if not crouch else 1.55))
            arm_end_y = hip_y + (0 if crouch else int(body_h * 0.08))
            l_sh = (cx - torso_w + 2, shoulder_y + 4)
            r_sh = (cx + torso_w - 2, shoulder_y + 4)
            l_el = ((l_sh[0] + cx - arm_span_x) // 2, (l_sh[1] + arm_end_y) // 2 + 2)
            r_el = ((r_sh[0] + cx + arm_span_x) // 2, (r_sh[1] + arm_end_y) // 2 + 2)
            l_wr = (cx - arm_span_x, arm_end_y)
            r_wr = (cx + arm_span_x, arm_end_y)
            cv2.line(mask, l_sh, l_wr, 255, arm_thick)
            cv2.line(mask, r_sh, r_wr, 255, arm_thick)

            leg_thick = max(6, int(torso_w * 0.50))
            leg_dx = int(torso_w * 0.48)
            l_hip = (cx - leg_dx, hip_y - 2)
            r_hip = (cx + leg_dx, hip_y - 2)
            l_ank = (cx - leg_dx - 3, feet_y)
            r_ank = (cx + leg_dx + 3, feet_y)
            l_kne = ((l_hip[0] + l_ank[0]) // 2, (l_hip[1] + l_ank[1]) // 2)
            r_kne = ((r_hip[0] + r_ank[0]) // 2, (r_hip[1] + r_ank[1]) // 2)
            cv2.line(mask, l_hip, l_ank, 255, leg_thick)
            cv2.line(mask, r_hip, r_ank, 255, leg_thick)

            bx, by, bw, bh = self.get_silhouette_bounds()

            def to_v(pt: tuple[int, int]) -> tuple[float, float]:
                return (
                    bx + (pt[0] / self._seg_w) * bw,
                    by + (pt[1] / self._seg_h) * bh,
                )

            pose_target = self._chest_from_virtual_shoulders(
                to_v((cx - torso_w, shoulder_y)), to_v((cx + torso_w, shoulder_y))
            )
            raw_joints = {
                11: to_v((cx - torso_w, shoulder_y)),
                12: to_v((cx + torso_w, shoulder_y)),
                13: to_v(l_el),
                14: to_v(r_el),
                15: to_v(l_wr),
                16: to_v(r_wr),
                23: to_v(l_hip),
                24: to_v(r_hip),
                25: to_v(l_kne),
                26: to_v(r_kne),
                27: to_v(l_ank),
                28: to_v(r_ank),
            }

        mask_small, placed_rgb, raw_coverage = self._place_scaled_silhouette(
            mask, self._demo_bg_small
        )
        edge_small, glow_small = self._compute_edges_and_glow(mask_small)

        now = time.perf_counter()
        with self._lock:
            self._apply_core_target(pose_target, mask_small)
            if signal_lost:
                self._limb_joints_smooth.clear()
                self._limb_miss_counts.clear()
                self._limb_segments = []
                self._limb_joints = []
                self._hand_smooth.clear()
                self._hand_miss_counts.clear()
                self._hand_vel.clear()
                self._hands = []
                self._hands_joined = False
                self._grab_pos = None
                self._hands_norm_dist = None
            else:
                self._update_limb_smoothing(raw_joints)
                self._hand_smooth.clear()
                self._hand_miss_counts.clear()
                self._hand_vel.clear()
                if hands_override is not None:
                    self._hands = list(hands_override)
                    joined_flag = any(h.is_joined for h in self._hands)
                    if len(self._hands) >= 2:
                        p0, p1 = self._hands[0].pos, self._hands[1].pos
                        self._grab_pos = (0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]))
                        dx_n = (p0[0] - p1[0]) / max(1.0, float(self._disp_w))
                        dy_n = (p0[1] - p1[1]) / max(1.0, float(self._disp_h))
                        dist_n = math.hypot(dx_n, dy_n * _ASPECT_Y_SCALE)
                        self._hands_norm_dist = dist_n
                        self._hands_joined = joined_flag or (dist_n <= HANDS_JOIN_DIST_NORM)
                    elif len(self._hands) == 1:
                        self._grab_pos = self._hands[0].pos if joined_flag else None
                        self._hands_norm_dist = 0.0 if joined_flag else None
                        self._hands_joined = joined_flag
                    else:
                        self._grab_pos = None
                        self._hands_norm_dist = None
                        self._hands_joined = False
                else:
                    mx = float(np.clip(hand_nx * self._disp_w, 18.0, self._disp_w - 18.0))
                    my = float(np.clip(hand_ny * self._disp_h, 18.0, self._disp_h - 18.0))
                    offset = 8.0 if demo_grab else 110.0
                    lx = float(np.clip(mx - offset, 8.0, self._disp_w - 8.0))
                    rx = float(np.clip(mx + offset, 8.0, self._disp_w - 8.0))
                    self._hands_joined = bool(demo_grab)
                    self._grab_pos = (0.5 * (lx + rx), my)
                    self._hands_norm_dist = abs(rx - lx) / max(1.0, float(self._disp_w))
                    self._hands = [
                        HandState("Left", (lx, my), self._hands_joined, 1.0),
                        HandState("Right", (rx, my), self._hands_joined, 1.0),
                    ]
            self._frame_rgb_small = placed_rgb
            self._mask_small = mask_small
            self._edge_small = edge_small
            self._glow_small = glow_small
            self._raw_coverage = raw_coverage
            self._mask_seq += 1
            self._bg_seq += 1
            self._last_capture_ts = now
            self._has_frame = True
            self._camera_ok = True

    def get_tracking_frame(
        self,
        show_camera_bg: bool = True,
        tint_mode: str = "normal",
        pure_black: bool = False,
    ) -> TrackingFrame:
        """Return latest stylized silhouette (upscaled 256x144->1280x720), Core, Limbs & Hands."""
        if pure_black:
            show_camera_bg = False

        with self._lock:
            mask_seq = self._mask_seq
            bg_seq = self._bg_seq
            raw_coverage = self._raw_coverage
            has_frame = self._has_frame
            camera_ok = self._camera_ok
            error_msg = self._error_msg
            core_pos = (self._core_x, self._core_y)
            tracking_source = self._tracking_source
            core_trail = list(self._core_trail)
            hands = [
                HandState(h.hand_id, h.pos, h.is_joined, h.confidence)
                for h in self._hands
            ]
            limb_segments = list(self._limb_segments)
            limb_joints = list(self._limb_joints)
            hands_joined = self._hands_joined
            grab_pos = self._grab_pos
            hands_norm_dist = self._hands_norm_dist
            cap_fps = self._capture_fps
            last_ts = self._last_capture_ts

            eff_bg_seq = bg_seq if show_camera_bg else 0
            frame_cache_hit = (
                has_frame
                and self._cached_frame_key
                == (mask_seq, eff_bg_seq, show_camera_bg, tint_mode, pure_black)
                and self._cached_frame_data is not None
            )
            mask_cache_hit = (
                has_frame
                and self._cached_mask_key == (mask_seq, tint_mode)
                and self._cached_mask_data is not None
            )
            frame_small = None if frame_cache_hit or not show_camera_bg else self._frame_rgb_small.copy()
            mask_small = None if mask_cache_hit else self._mask_small.copy()
            edge_small = None if mask_cache_hit else self._edge_small.copy()
            glow_small = None if mask_cache_hit else self._glow_small.copy()

        if not self.demo_mode and last_ts > 0.0 and (time.perf_counter() - last_ts) > 1.5:
            cap_fps = 0.0

        if not has_frame:
            empty_mask = np.zeros((self._disp_h, self._disp_w), dtype=np.uint8)
            return TrackingFrame(
                binary_mask=empty_mask,
                stylized_rgb=(
                    np.zeros_like(self._dark_bg_full)
                    if pure_black
                    else self._dark_bg_full.copy()
                ),
                coverage=0.0,
                camera_ok=camera_ok,
                error_msg=error_msg,
                core_pos=core_pos,
                tracking_source=tracking_source,
                core_trail=core_trail,
                hands=hands,
                limb_segments=limb_segments,
                limb_joints=limb_joints,
                hands_joined=hands_joined,
                grab_pos=grab_pos,
                hands_norm_dist=hands_norm_dist,
                capture_fps=cap_fps,
            )

        if frame_cache_hit and self._cached_frame_data is not None:
            binary_mask_full, canvas = self._cached_frame_data
            return TrackingFrame(
                binary_mask=binary_mask_full,
                stylized_rgb=canvas,
                coverage=raw_coverage,
                camera_ok=camera_ok,
                error_msg=error_msg,
                core_pos=core_pos,
                tracking_source=tracking_source,
                core_trail=core_trail,
                hands=hands,
                limb_segments=limb_segments,
                limb_joints=limb_joints,
                hands_joined=hands_joined,
                grab_pos=grab_pos,
                hands_norm_dist=hands_norm_dist,
                capture_fps=cap_fps,
            )

        palette = _TINT_PALETTES.get(tint_mode, _TINT_PALETTES["normal"])

        if mask_cache_hit and self._cached_mask_data is not None:
            binary_mask_full, fg, glow_rgb_full, edge_fg = self._cached_mask_data
        else:
            assert mask_small is not None and glow_small is not None and edge_small is not None
            mask_up = cv2.resize(
                mask_small, (self._disp_w, self._disp_h), interpolation=cv2.INTER_LINEAR
            )
            fg = mask_up > 127
            binary_mask_full = np.ascontiguousarray(fg.astype(np.uint8) * 255)

            glow_rgb_small = np.clip(
                glow_small[:, :, None].astype(np.float32) * palette["glow"], 0, 255
            ).astype(np.uint8)
            glow_rgb_full = cv2.resize(
                glow_rgb_small,
                (self._disp_w, self._disp_h),
                interpolation=cv2.INTER_LINEAR,
            )

            edge_up = cv2.resize(
                edge_small, (self._disp_w, self._disp_h), interpolation=cv2.INTER_LINEAR
            )
            edge_fg = edge_up > 85
            self._cached_mask_key = (mask_seq, tint_mode)
            self._cached_mask_data = (binary_mask_full, fg, glow_rgb_full, edge_fg)

        if show_camera_bg:
            assert frame_small is not None
            if self._scale < 0.999:
                bg_small = np.full((self._seg_h, self._seg_w, 3), COLOR_BG, dtype=np.uint8)
                zone = (
                    frame_small[
                        self._sy : self._sy + self._sh, self._sx : self._sx + self._sw
                    ]
                    >> 2
                ).astype(np.uint8)
                zone[:, :, 2] = np.minimum(
                    255, zone[:, :, 2].astype(np.uint16) + 18
                ).astype(np.uint8)
                bg_small[
                    self._sy : self._sy + self._sh, self._sx : self._sx + self._sw
                ] = zone
            else:
                bg_small = (frame_small >> 2).astype(np.uint8)
                bg_small[:, :, 2] = np.minimum(
                    255, bg_small[:, :, 2].astype(np.uint16) + 18
                ).astype(np.uint8)
            canvas = cv2.resize(
                bg_small, (self._disp_w, self._disp_h), interpolation=cv2.INTER_LINEAR
            )
        elif pure_black:
            canvas = np.zeros_like(self._dark_bg_full)
        else:
            canvas = self._dark_bg_full.copy()

        if np.any(fg):
            fill_rgb = palette["fill"]
            if show_camera_bg:
                canvas[fg] = (canvas[fg] >> 1) + (fill_rgb >> 1)
            else:
                canvas[fg] = fill_rgb

        cv2.add(canvas, glow_rgb_full, dst=canvas)

        if np.any(edge_fg):
            canvas[edge_fg] = palette["edge"]

        canvas = np.ascontiguousarray(canvas)
        self._cached_frame_key = (mask_seq, eff_bg_seq, show_camera_bg, tint_mode, pure_black)
        self._cached_frame_data = (binary_mask_full, canvas)

        return TrackingFrame(
            binary_mask=binary_mask_full,
            stylized_rgb=canvas,
            coverage=raw_coverage,
            camera_ok=camera_ok,
            error_msg=error_msg,
            core_pos=core_pos,
            tracking_source=tracking_source,
            core_trail=core_trail,
            hands=hands,
            limb_segments=limb_segments,
            limb_joints=limb_joints,
            hands_joined=hands_joined,
            grab_pos=grab_pos,
            hands_norm_dist=hands_norm_dist,
            capture_fps=cap_fps,
        )

    def get_latest(
        self,
        show_camera_bg: bool = True,
        tint_mode: str = "normal",
    ) -> tuple[np.ndarray, np.ndarray, float, bool, str]:
        """Legacy tuple accessor wrapping get_tracking_frame()."""
        tf = self.get_tracking_frame(
            show_camera_bg=show_camera_bg, tint_mode=tint_mode
        )
        return (
            tf.binary_mask,
            tf.stylized_rgb,
            tf.coverage,
            tf.camera_ok,
            tf.error_msg,
        )

    def close(self) -> None:
        """Stop capture thread and release webcam and MediaPipe resources."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None

        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

        with self._seg_lock:
            for attr in (
                "_task_segmenter",
                "_solution_segmenter",
                "_pose_landmarker",
                "_solution_pose",
            ):
                obj = getattr(self, attr, None)
                if obj is not None:
                    try:
                        obj.close()
                    except Exception:
                        pass
                    setattr(self, attr, None)
