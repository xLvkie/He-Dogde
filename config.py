"""Centralized configuration, difficulty presets, and constants for 'Esquiva la Silueta'."""

from dataclasses import dataclass
from pathlib import Path

# Virtual 16:9 HD arena & display settings
VIRTUAL_W = 1280
VIRTUAL_H = 720
WINDOW_WIDTH = VIRTUAL_W
WINDOW_HEIGHT = VIRTUAL_H
WINDOW_TITLE = "Esquiva la Silueta"
TARGET_FPS = 60
DEFAULT_FULLSCREEN = True

# Webcam and segmentation settings (16:9 ratio matching 1280x720)
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_FPS = 30
SEG_WIDTH = 256
SEG_HEIGHT = 144
POSE_WIDTH = 320
POSE_HEIGHT = 180
SEG_FRAME_STRIDE = 2
MASK_THRESHOLD = 0.48
MASK_TEMPORAL_ALPHA = 0.75
SILHOUETTE_SCALE = 1.0

# Vital Core (adaptive Lerp), Pose limbs, and Two-Hands-Joined gesture settings
CORE_RADIUS = 22
CORE_ORB_RADIUS = 38
CORE_LERP_MIN = 0.30
CORE_LERP_MAX = 0.85
CORE_LERP_SLOW_DIST = 6.0
CORE_LERP_FAST_DIST = 45.0
CORE_LERP_ALPHA = CORE_LERP_MIN
POSE_MIN_VISIBILITY = 0.50
POSE_MIN_TRACKING_CONF = 0.45
LIMB_MIN_VISIBILITY = 0.45
LIMB_LERP_ALPHA = 0.55
CHEST_DROP_RATIO = 0.15
MASK_CENTROID_MIN_PIXELS = 40

HAND_POSE_MIN_VISIBILITY = 0.40
HAND_LERP_ALPHA = 0.72
HAND_LOST_GRACE_FRAMES = 6
HANDS_JOIN_DIST_NORM = 0.11
HANDS_RELEASE_DIST_NORM = 0.155
HANDS_JOIN_ENTER_FRAMES = 2
HANDS_JOIN_EXIT_FRAMES = 3
HAND_MAGNET_RADIUS = 150.0
ORB_ABSORB_RADIUS = 46.0
CORE_GRAB_RADIUS = 105.0
CORE_MAX_TORSO_RADIUS = 240.0
CORE_MAX_ARM_RADIUS = 650.0

# Legacy pixel-mask collision thresholds (retained for compatibility)
COLLISION_PIXEL_THRESHOLD = 180
ORB_COLLISION_PIXEL_THRESHOLD = 110

# Core gameplay rules (5-minute arcade run)
GAME_DURATION_SECONDS = 300.0
MAX_LIVES = 5
INVULNERABILITY_DURATION = 1.5
LASER_WARNING_DURATION = 1.5

# Scoring
SURVIVAL_POINTS_PER_SECOND = 15.0
WALL_DODGE_BONUS = 300
ORB_GOLD_POINTS = 250
ORB_HEAL_FULL_BONUS = 400

# Enhanced / Challenge difficulty mechanics parameters
METEOR_EXPLOSIVE_CHANCE = 0.45
METEOR_PHASE_SPEED = (1.05, 1.15, 1.25, 1.35)
METEOR_DOUBLE_CHANCE = (0.0, 0.10, 0.18, 0.28)
METEOR_CHALLENGE_RATE_MULT = 1.35
RAINBOW_ORB_CHANCE = 0.035
SHIELD_ORB_CHANCE = 0.25
SHIELD_DURATION = 7.0
SIDE_BOLT_WARNING = 1.1
SIDE_BOLT_THICKNESS = 34
SIDE_BOLT_LENGTH = 430
SIDE_BOLT_SPEED = (0.0, 900.0, 1050.0, 1200.0)
SIDE_BOLT_INTERVAL = (0.0, 7.5, 6.0, 4.8)
SIDE_BOLT_DOUBLE_CHANCE = (0.0, 0.0, 0.12, 0.25)

# Adjustable step options in the Settings panel
METEOR_SPEED_OPTIONS = (0.75, 1.0, 1.15, 1.30, 1.50)
METEOR_RATE_OPTIONS = (0.75, 1.0, 1.20, 1.35, 1.50)

# Paths and assets
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
MUSIC_DIR = BASE_DIR / "music"
MODEL_PATH = MODEL_DIR / "selfie_segmenter_landscape.tflite"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
    "selfie_segmenter_landscape/float16/latest/selfie_segmenter_landscape.tflite"
)
POSE_MODEL_PATH = MODEL_DIR / "pose_landmarker_lite.task"
POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)

# Audio defaults
MUSIC_ENABLED = True
MUSIC_VOLUME = 0.35
SFX_VOLUME = 0.80

# Futuristic neon palette (RGB)
COLOR_BG = (7, 11, 22)
COLOR_GRID = (17, 29, 56)
COLOR_PANEL_BG = (10, 16, 32)
COLOR_PANEL_BORDER = (36, 92, 140)
COLOR_SILHOUETTE_CYAN = (0, 240, 255)
COLOR_EDGE_BRIGHT = (145, 255, 255)
COLOR_DANGER = (255, 42, 95)
COLOR_LASER = (255, 59, 48)
COLOR_LASER_WARN = (255, 175, 64)
COLOR_SAFE = (0, 255, 136)
COLOR_ORB_GOLD = (255, 215, 0)
COLOR_ORB_HEAL = (43, 255, 136)
COLOR_ORB_SHIELD = (70, 160, 255)
COLOR_ORB_RAINBOW = (255, 110, 220)
COLOR_TEXT = (234, 246, 255)
COLOR_MUTED = (148, 172, 198)
COLOR_PHASE_BANNER = (0, 212, 255)
COLOR_HEART = (255, 58, 122)
COLOR_HEART_EMPTY = (42, 54, 78)
COLOR_HAND_OPEN = (0, 235, 255)
COLOR_HAND_FIST = (255, 195, 45)
COLOR_HAND_FIST_CORE = (255, 55, 195)
COLOR_LIMB_GLOW = (50, 235, 255)

# Phase definitions covering the 5-minute (300s) progression curve.
# Fractions scale automatically if --duration is overridden for quick testing.
PHASES = [
    {
        "number": 1,
        "start_frac": 0.00,
        "end_frac": 0.20,  # 0:00 - 1:00 of 5:00
        "name": "FASE 1 · CALENTAMIENTO",
        "subtitle": "Esquiva los meteoritos que caen desde arriba",
        "color": (0, 230, 255),
    },
    {
        "number": 2,
        "start_frac": 0.20,
        "end_frac": 0.50,  # 1:00 - 2:30 of 5:00
        "name": "FASE 2 · LÁSERES",
        "subtitle": "Atento a las líneas de advertencia (1.5s)",
        "color": (255, 175, 55),
    },
    {
        "number": 3,
        "start_frac": 0.50,
        "end_frac": 0.80,  # 2:30 - 4:00 of 5:00
        "name": "FASE 3 · HOLE IN THE WALL",
        "subtitle": "Muévete hacia la zona segura verde antes del cierre",
        "color": (0, 255, 136),
    },
    {
        "number": 4,
        "start_frac": 0.80,
        "end_frac": 1.01,  # 4:00 - 5:00 of 5:00
        "name": "FASE 4 · CLÍMAX FINAL",
        "subtitle": "¡Sobrevive a la tormenta final hasta 05:00!",
        "color": (255, 65, 130),
    },
]


@dataclass
class GameSettings:
    """User-configurable difficulty presets, phase mechanics, and audio settings."""

    preset: str = "classic"  # "classic", "challenge", or "custom"
    explosive_meteors: bool = False
    double_meteors: bool = False
    side_bolts: bool = False
    special_orbs: bool = False
    meteor_speed_mult: float = 1.0
    meteor_rate_mult: float = 1.0
    phase_speed_ramp: bool = False
    clamp_core_to_silhouette: bool = True
    music_enabled: bool = MUSIC_ENABLED
    music_volume: float = MUSIC_VOLUME
    sfx_volume: float = SFX_VOLUME
    black_mode: bool = False

    def apply_preset(self, preset_name: str) -> None:
        """Apply 'classic' or 'challenge' difficulty preset without overwriting audio/bg."""
        name = preset_name.lower().strip()
        if name == "classic":
            self.preset = "classic"
            self.explosive_meteors = False
            self.double_meteors = False
            self.side_bolts = False
            self.special_orbs = False
            self.meteor_speed_mult = 1.0
            self.meteor_rate_mult = 1.0
            self.phase_speed_ramp = False
            self.clamp_core_to_silhouette = True
        elif name == "challenge":
            self.preset = "challenge"
            self.explosive_meteors = True
            self.double_meteors = True
            self.side_bolts = True
            self.special_orbs = True
            self.meteor_speed_mult = 1.0
            self.meteor_rate_mult = METEOR_CHALLENGE_RATE_MULT
            self.phase_speed_ramp = True
            self.clamp_core_to_silhouette = False
        else:
            raise ValueError(f"Unknown difficulty preset: {preset_name}")

    def sync_preset_tag(self) -> None:
        """Set `preset` to 'classic', 'challenge', or 'custom' matching current flags."""
        is_classic = (
            not self.explosive_meteors
            and not self.double_meteors
            and not self.side_bolts
            and not self.special_orbs
            and abs(self.meteor_speed_mult - 1.0) < 1e-4
            and abs(self.meteor_rate_mult - 1.0) < 1e-4
            and not self.phase_speed_ramp
            and self.clamp_core_to_silhouette
        )
        is_challenge = (
            self.explosive_meteors
            and self.double_meteors
            and self.side_bolts
            and self.special_orbs
            and abs(self.meteor_speed_mult - 1.0) < 1e-4
            and abs(self.meteor_rate_mult - METEOR_CHALLENGE_RATE_MULT) < 1e-4
            and self.phase_speed_ramp
            and not self.clamp_core_to_silhouette
        )
        if is_classic:
            self.preset = "classic"
        elif is_challenge:
            self.preset = "challenge"
        else:
            self.preset = "custom"

    def preset_label(self) -> str:
        """Human-readable Spanish label for the current difficulty profile."""
        if self.preset == "classic":
            return "CLÁSICO / NORMAL"
        if self.preset == "challenge":
            return "DESAFÍO / MEJORADO"
        return "PERSONALIZADO"
