"""Procedural retro arcade SFX + background music manager."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pygame

from config import MUSIC_DIR, MUSIC_ENABLED, MUSIC_VOLUME, SFX_VOLUME

# A minor chord progression (Am - F - C - G): (root MIDI, triad MIDI)
_CHORDS = (
    (45, (57, 60, 64)),
    (41, (53, 57, 60)),
    (48, (60, 64, 67)),
    (43, (55, 59, 62)),
)
_PHASE_BPM = (100, 112, 124, 138)


def _midi(note: int) -> float:
    return 440.0 * 2.0 ** ((note - 69) / 12.0)


class SoundFX:
    """Synthesizes arcade SFX and manages background music tracks or fallback loops."""

    def __init__(
        self,
        sample_rate: int = 22050,
        music_enabled: bool = MUSIC_ENABLED,
        music_volume: float = MUSIC_VOLUME,
        sfx_volume: float = SFX_VOLUME,
    ) -> None:
        self.sample_rate = sample_rate
        self.muted = False
        self.available = False
        self.music_enabled = bool(music_enabled)
        self.music_volume = float(np.clip(music_volume, 0.0, 1.0))
        self.sfx_volume = float(np.clip(sfx_volume, 0.0, 1.0))

        self._channels = 2
        self._sounds: dict[str, pygame.mixer.Sound] = {}
        self._music: dict[int, pygame.mixer.Sound] = {}
        self._music_channel: Optional[pygame.mixer.Channel] = None
        self._music_file: Optional[str] = None
        self.music_track_name: str = "Sintetizada"
        self._music_phase = 0
        self._music_paused = False

        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(
                    frequency=sample_rate, size=-16, channels=2, buffer=512
                )
            init_info = pygame.mixer.get_init()
            if init_info is not None:
                self.sample_rate = int(init_info[0])
                self._channels = int(init_info[2])
                self.available = True
                self._build_bank()
                self._init_music()
                self._apply_volumes()
        except Exception:
            self.available = False
            self._sounds = {}

    def _to_sound(self, mono: np.ndarray, volume: float = 0.35) -> pygame.mixer.Sound:
        """Convert float32 mono waveform [-1, 1] to a pygame Sound matching mixer channels."""
        clipped = np.clip(mono * volume, -1.0, 1.0)
        pcm = (clipped * 32767.0).astype(np.int16)
        if self._channels >= 2:
            stereo = np.column_stack([pcm] * self._channels)
            return pygame.sndarray.make_sound(np.ascontiguousarray(stereo))
        return pygame.sndarray.make_sound(np.ascontiguousarray(pcm))

    def _tone(
        self,
        freq_start: float,
        freq_end: float,
        duration: float,
        wave: str = "sine",
    ) -> np.ndarray:
        """Generate a swept mono waveform with smooth attack/decay envelope."""
        n = max(1, int(self.sample_rate * duration))
        freqs = np.linspace(freq_start, freq_end, n, dtype=np.float32)
        phase = 2.0 * np.pi * np.cumsum(freqs) / self.sample_rate

        if wave == "square":
            sig = np.sign(np.sin(phase)).astype(np.float32) * 0.65
        elif wave == "saw":
            sig = (2.0 * ((phase / (2.0 * np.pi)) % 1.0) - 1.0).astype(np.float32) * 0.75
        else:
            sig = np.sin(phase).astype(np.float32)

        attack = min(n, max(1, int(self.sample_rate * 0.008)))
        env = np.linspace(1.0, 0.0, n, dtype=np.float32) ** 1.4
        env[:attack] *= np.linspace(0.0, 1.0, attack, dtype=np.float32)
        return sig * env

    def _sequence(
        self, notes: list[tuple[float, float]], wave: str = "sine"
    ) -> np.ndarray:
        """Concatenate short notes [(freq, dur), ...]."""
        parts = [self._tone(freq, freq, dur, wave=wave) for freq, dur in notes]
        return np.concatenate(parts) if parts else np.zeros(1, dtype=np.float32)

    def _build_bank(self) -> None:
        rng = np.random.default_rng(42)

        n_hit = int(self.sample_rate * 0.22)
        noise = rng.uniform(-0.45, 0.45, n_hit).astype(np.float32)
        noise *= np.linspace(1.0, 0.0, n_hit, dtype=np.float32) ** 2.0
        hit_wave = self._tone(190.0, 52.0, 0.22, wave="saw") + noise * 0.6
        self._sounds["hit"] = self._to_sound(hit_wave, volume=0.45)

        self._sounds["laser_warn"] = self._to_sound(
            self._tone(880.0, 960.0, 0.07, wave="sine"), volume=0.20
        )
        self._sounds["laser_fire"] = self._to_sound(
            self._tone(540.0, 170.0, 0.20, wave="saw"), volume=0.32
        )

        self._sounds["wall_warn"] = self._to_sound(
            self._sequence([(440.0, 0.07), (587.0, 0.09)], wave="square"), volume=0.22
        )
        self._sounds["wall_impact"] = self._to_sound(
            self._tone(140.0, 48.0, 0.24, wave="square"), volume=0.34
        )

        self._sounds["orb_gold"] = self._to_sound(
            self._sequence([(660.0, 0.06), (880.0, 0.07), (1174.0, 0.10)], wave="sine"),
            volume=0.32,
        )
        self._sounds["orb_heal"] = self._to_sound(
            self._sequence([(523.25, 0.07), (659.25, 0.07), (783.99, 0.13)], wave="sine"),
            volume=0.34,
        )

        self._sounds["grab"] = self._to_sound(
            self._tone(360.0, 720.0, 0.08, wave="sine"), volume=0.22
        )
        self._sounds["release"] = self._to_sound(
            self._tone(540.0, 280.0, 0.08, wave="sine"), volume=0.18
        )

        self._sounds["phase_up"] = self._to_sound(
            self._sequence([(440.0, 0.08), (554.37, 0.08), (659.25, 0.14)], wave="sine"),
            volume=0.32,
        )
        self._sounds["victory"] = self._to_sound(
            self._sequence(
                [(523.25, 0.09), (659.25, 0.09), (783.99, 0.09), (1046.5, 0.25)],
                wave="sine",
            ),
            volume=0.38,
        )
        self._sounds["game_over"] = self._to_sound(
            self._sequence(
                [(392.0, 0.12), (349.23, 0.12), (311.13, 0.14), (246.94, 0.28)],
                wave="saw",
            ),
            volume=0.30,
        )

    # ------------------------------------------------------------------
    # Background music (file in music/ or synthesized 4-phase fallback)
    # ------------------------------------------------------------------
    def _init_music(self) -> None:
        """Reserve channel 0 for fallback loop and locate custom track in music/."""
        try:
            pygame.mixer.set_num_channels(16)
            pygame.mixer.set_reserved(1)
            self._music_channel = pygame.mixer.Channel(0)
        except Exception:
            self._music_channel = None

        music_dir = Path(MUSIC_DIR)
        if music_dir.is_dir():
            for ext in ("*.ogg", "*.mp3", "*.wav"):
                files = sorted(music_dir.glob(ext))
                if files:
                    self._music_file = str(files[0])
                    self.music_track_name = files[0].name
                    break

    def _add(self, buf: np.ndarray, start: int, sig: np.ndarray, gain: float = 1.0) -> None:
        """Mix `sig` into `buf` at `start` with seamless loop wrap-around."""
        n = len(buf)
        start %= n
        end = start + len(sig)
        if end <= n:
            buf[start:end] += sig * gain
        else:
            first = n - start
            buf[start:] += sig[:first] * gain
            rest = min(len(sig) - first, n)
            buf[:rest] += sig[first : first + rest] * gain

    def _make_loop(self, phase: int) -> np.ndarray:
        """Synthesize a 4-bar intensity-scaled background loop for fallback."""
        sr = self.sample_rate
        bpm = _PHASE_BPM[phase - 1]
        beat = 60.0 / bpm
        bar = int(sr * beat * 4)
        total = bar * len(_CHORDS)
        buf = np.zeros(total, dtype=np.float32)
        rng = np.random.default_rng(7 + phase)
        step8 = int(sr * beat / 2)
        step16 = int(sr * beat / 4)
        beat_n = int(sr * beat)

        for bi, (root, triad) in enumerate(_CHORDS):
            t0 = bi * bar

            for note in triad:
                pad = self._tone(_midi(note), _midi(note), beat * 4.0, wave="sine")
                pad = np.sqrt(np.abs(pad)) * np.sign(pad)
                self._add(buf, t0, pad.astype(np.float32), 0.10)

            for k in range(8):
                f = _midi(root)
                note = self._tone(f, f, beat * 0.5, wave="square")
                self._add(buf, t0 + k * step8, note, 0.22 if k % 2 == 0 else 0.14)

            if phase >= 2:
                for k in range(16):
                    f = _midi(triad[k % 3] + 12)
                    note = self._tone(f, f, beat * 0.22, wave="square")
                    self._add(buf, t0 + k * step16, note, 0.07)

            for k in range(4):
                if phase == 1 and k % 2 == 1:
                    continue
                kick = self._tone(140.0, 42.0, 0.16, wave="sine")
                self._add(buf, t0 + k * beat_n, kick, 0.55)

            if phase >= 3:
                hat_steps = range(16) if phase == 4 else range(1, 16, 2)
                for k in hat_steps:
                    n_h = int(sr * 0.04)
                    hat = rng.uniform(-1.0, 1.0, n_h).astype(np.float32)
                    hat *= np.linspace(1.0, 0.0, n_h, dtype=np.float32) ** 2.0
                    self._add(buf, t0 + k * step16, hat, 0.09)

            if phase == 4:
                for k in range(0, 8, 2):
                    f = _midi(triad[(k // 2) % 3] + 24)
                    lead = self._tone(f, f, beat * 0.9, wave="saw")
                    self._add(buf, t0 + k * step8, lead, 0.05)

        peak = float(np.max(np.abs(buf))) or 1.0
        return (buf / peak * 0.9).astype(np.float32)

    def _apply_volumes(self) -> None:
        """Apply current SFX and music volumes respecting mute state."""
        if not self.available:
            return
        sfx_vol = 0.0 if self.muted else self.sfx_volume
        for snd in self._sounds.values():
            try:
                snd.set_volume(sfx_vol)
            except Exception:
                pass

        mus_vol = 0.0 if (self.muted or not self.music_enabled) else self.music_volume
        try:
            if self._music_file:
                pygame.mixer.music.set_volume(mus_vol)
            elif self._music_channel is not None:
                self._music_channel.set_volume(mus_vol)
        except Exception:
            pass

    def music_play(self, phase: int = 1) -> None:
        """Start or adapt background music to the active phase (1..4)."""
        phase = int(min(4, max(1, phase)))
        if not self.available or not self.music_enabled:
            return
        self._music_paused = False
        try:
            if self._music_file:
                if self._music_phase == 0 or not pygame.mixer.music.get_busy():
                    pygame.mixer.music.load(self._music_file)
                    pygame.mixer.music.set_volume(0.0 if self.muted else self.music_volume)
                    pygame.mixer.music.play(-1, fade_ms=800)
                self._music_phase = phase
                return

            if self._music_channel is None:
                return
            if phase not in self._music:
                self._music[phase] = self._to_sound(self._make_loop(phase), volume=0.75)
            self._music_channel.unpause()
            self._music_channel.set_volume(0.0 if self.muted else self.music_volume)
            self._music_channel.play(self._music[phase], loops=-1, fade_ms=600)
            self._music_phase = phase
        except Exception:
            pass

    def music_stop(self, fade_ms: int = 500) -> None:
        if not self.available:
            return
        try:
            if self._music_file:
                pygame.mixer.music.fadeout(fade_ms)
            elif self._music_channel is not None:
                self._music_channel.fadeout(fade_ms)
        except Exception:
            pass
        self._music_phase = 0
        self._music_paused = False

    def music_pause(self) -> None:
        if not self.available or self._music_paused:
            return
        try:
            if self._music_file:
                pygame.mixer.music.pause()
            elif self._music_channel is not None:
                self._music_channel.pause()
            self._music_paused = True
        except Exception:
            pass

    def music_resume(self) -> None:
        if not self.available or not self._music_paused:
            return
        if not self.music_enabled:
            self._music_paused = False
            return
        try:
            if self._music_file:
                pygame.mixer.music.unpause()
            elif self._music_channel is not None:
                self._music_channel.unpause()
        except Exception:
            pass
        self._music_paused = False

    def set_music_enabled(self, enabled: bool) -> None:
        """Enable or disable background music live."""
        self.music_enabled = bool(enabled)
        if not self.music_enabled:
            self.music_stop(250)
        self._apply_volumes()

    def set_music_volume(self, volume: float) -> None:
        """Set background music volume in [0.0, 1.0]."""
        self.music_volume = float(np.clip(volume, 0.0, 1.0))
        self._apply_volumes()

    def set_sfx_volume(self, volume: float) -> None:
        """Set sound effects volume in [0.0, 1.0]."""
        self.sfx_volume = float(np.clip(volume, 0.0, 1.0))
        self._apply_volumes()

    def play(self, name: str) -> None:
        """Play a sound effect by key if mixer is available and not muted."""
        if self.muted or not self.available or self.sfx_volume <= 0.0:
            return
        snd = self._sounds.get(name)
        if snd is not None:
            try:
                snd.set_volume(self.sfx_volume)
                snd.play()
            except Exception:
                pass

    def toggle_mute(self) -> bool:
        """Toggle mute state and return the new muted status."""
        self.muted = not self.muted
        self._apply_volumes()
        return self.muted
