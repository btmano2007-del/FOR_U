"""Love Heart - a looping animation adapted from the supplied diamondart.dev script.

Windows PowerShell, in the folder containing this file:
    py -3.13 -m pip install numpy pygame
    py -3.13 love_heart_animated.py

Move the mouse over the window to turn and tilt the heart. Automatic rotation
returns after 2.5 seconds without motion, or immediately with a right-click.
Left-click to scatter and reassemble the words. Space pauses or resumes the
background animation, R restarts it, and Esc exits. Use --stats for the caption.
Optional export: install imageio-ffmpeg, then run with --video.
"""
from __future__ import annotations

import argparse
import time
import math
import os
from pathlib import Path

import numpy as np
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame


WIDTH, HEIGHT = 1080, 1920
DURATION, FPS = 15, 30
IDLE_SECONDS = 2.5
RETURN_SECONDS = 0.65
SCATTER_OUT, SCATTER_IN = 0.58, 1.22
BACKGROUND = (0, 0, 0)
SEED = 14

AMBIENT_STARS = 70
GLITTER_STARS = 180
GLITTER_SHARPNESS = 10

HEART_WIDTH = 0.855
CENTER_Y = 0.496
THICKNESS = 0.24
SOFTNESS = 0.106
EDGE_SOFT = 0.26
EDGE_DIM = 0.75
CAMERA_DISTANCE = 4.5
DEPTH_DIM = 0.8
BACK_DIM = 0.06
BACK_FADE = (-0.35, 0.2)
MIN_SQUASH = 0.44
TOP_LIGHT = 0.0

PHRASE_SIZE = 31
LINE_SPACING = 0.89
PHRASE_GAP = 0.07
ROW_MARGIN = -0.008
TEXT_LAYERS = 2
LAYER_SINK = 0.05
LAYER_LIGHT = 0.16
RIM_SPACING = 0.075
RIM_INSET = 0.02
RIM_SIZE = 0.8
RIM_LIGHT = 0.9
PHRASES = (
    ("I love you", "latin"),
    ("Te amo", "latin"),
    ("Je t'aime", "latin"),
    ("Ti amo", "latin"),
    ("Ich liebe dich", "latin"),
    ("Eu te amo", "latin"),
    ("Amo te", "latin"),
    ("Σ' αγαπώ", "latin"),
    ("Я тебя люблю", "latin"),
    ("愛してる", "japanese"),
    ("사랑해요", "korean"),
    ("我爱你", "chinese"),
    ("ﻚﺒﺣﺃ", "latin"),
    ("ךתוא בהוא ינא", "latin"),
    ("मैं तुमसे प्यार करता हूँ", "devanagari"),
    ("ฉันรักคุณ", "thai"),
    ("Ik hou van jou", "latin"),
    ("Jag älskar dig", "latin"),
    ("Kocham cię", "latin"),
    ("Səni sevirəm", "latin"),
    ("Nakupenda", "latin"),
    ("Rakastan sinua", "latin"),
    ("Te iubesc", "latin"),
    ("Szeretlek", "latin"),
    ("Ég elska þig", "latin"),
    ("Is breá liom thú", "latin"),
    ("Я тебе кохаю", "latin"),
    ("Anh yêu em", "latin"),
)
FONTS = {
    "latin": ("segoeui.ttf", "segoeui,arial,dejavusans,helvetica"),
    "japanese": ("YuGothM.ttc", "yugothicmedium,meiryo,msgothic,notosanscjkjp,hiraginosans"),
    "korean": ("malgun.ttf", "malgungothic,applegothic,notosanscjkkr"),
    "chinese": ("msyh.ttc", "microsoftyahei,simhei,notosanscjksc,pingfangsc"),
    "devanagari": ("Nirmala.ttf", "nirmalaui,mangal,notosansdevanagari,kohinoordevanagari"),
    "thai": ("leelawui.ttf", "leelawadeeui,tahoma,notosansthai,thonburi"),
}
SHAPING = {"devanagari": "Deva", "thai": "Thai", "japanese": "Jpan", "korean": "Kore", "chinese": "Hans"}
SPARKLE_SIZE = 84
SPARKLE_BRIGHTNESS = 1.7
SPARKLE_RAY = 0.085
SPARKLE_LEVELS = 6

PALETTE = ((0.00, (0, 0, 0)), (1.00, (255, 170, 225)))
NEON_GLOW = (255, 120, 200)
STAR_COLOR = (255, 236, 248)
COLOR_JITTER = 0.0
BRIGHTNESS = 1.25
GLOW = 0.71
GLOW_WIDE = 0.35

USERNAME = "diamondart.dev"
HUD_SIZE = 25
HUD_MARGIN = 56
HUD_COLOR = (190, 190, 190)
HUD_DIM = (130, 130, 130)
HUD_FONT = "consolas,jetbrainsmono,couriernew,dejavusansmono,menlo,monospace"

TAU = math.tau
MIN_FONT_PX = 6
SIZE_STEP = 1.06
SQUASH_LEVELS = 8
COLOR_LEVELS = 48
CACHE_LIMIT = 20000


def smoothstep(lo, hi, x):
    x = np.clip((np.asarray(x, dtype=np.float64) - lo) / (hi - lo), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def palette_color(light: float) -> tuple[int, int, int]:
    stops = [s for s, _ in PALETTE]
    colors = np.array([c for _, c in PALETTE], np.float64)
    rgb = [np.interp(light, stops, colors[:, k]) for k in range(3)]
    return tuple(int(round(v)) for v in rgb)


def heart_outline(samples: int = 2400) -> np.ndarray:
    t = np.linspace(0, TAU, samples, endpoint=False)
    x = np.sin(t) ** 3
    y = (13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)) / 16
    step = np.hypot(np.diff(x, append=x[0]), np.diff(y, append=y[0]))
    length = np.concatenate([[0.0], np.cumsum(step)])
    even = np.linspace(0, length[-1], samples, endpoint=False)
    x = np.interp(even, length, np.append(x, x[0]))
    y = np.interp(even, length, np.append(y, y[0]))
    width = SOFTNESS / length[-1] * samples
    blur = np.exp(-0.5 * (np.fft.fftfreq(samples) * samples * TAU / samples * width) ** 2)
    x = np.real(np.fft.ifft(np.fft.fft(x) * blur))
    y = np.real(np.fft.ifft(np.fft.fft(y) * blur))
    scale = 1.0 / np.abs(x).max()
    y = (y - 0.5 * (y.max() + y.min())) * scale
    return np.stack([x * scale, y], axis=1)


def row_segments(outline: np.ndarray, y: float, margin: float) -> list[tuple[float, float]]:
    a, b = outline, np.roll(outline, -1, axis=0)
    cross = (a[:, 1] - y) * (b[:, 1] - y) < 0
    share = (y - a[cross, 1]) / (b[cross, 1] - a[cross, 1])
    xs = np.sort(a[cross, 0] + share * (b[cross, 0] - a[cross, 0]))
    pairs = [(xs[k] + margin, xs[k + 1] - margin) for k in range(0, len(xs) - 1, 2)]
    return [(lo, hi) for lo, hi in pairs if hi > lo]


def edge_distance(outline: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    points = np.stack([np.ravel(x), np.ravel(y)], axis=1)
    return np.min(np.linalg.norm(points[:, None, :] - outline[None, ::4, :], axis=2), axis=1).reshape(np.shape(x))


def heart_depth(outline: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return THICKNESS * np.sqrt(np.clip(edge_distance(outline, x, y) / 0.55, 0.0, 1.0))


def surface_normal(outline: np.ndarray, x: np.ndarray, y: np.ndarray, side: float) -> np.ndarray:
    step = 0.02
    dx = (heart_depth(outline, x + step, y) - heart_depth(outline, x - step, y)) / (2 * step)
    dy = (heart_depth(outline, x, y + step) - heart_depth(outline, x, y - step)) / (2 * step)
    normal = np.stack([-side * dx, -side * dy, np.full_like(dx, side)], axis=1)
    return normal / np.linalg.norm(normal, axis=1, keepdims=True)


class Layout:
    def __init__(self, widths: np.ndarray, rng):
        self.widths = widths
        self.rng = rng
        self.items: list[tuple[float, float, int, float]] = []

    def pick(self, room: float, size: float, previous: int) -> int:
        fits = np.flatnonzero((self.widths * size <= room) & (np.arange(len(self.widths)) != previous))
        if len(fits) == 0:
            return -1
        return int(self.rng.choice(fits))

    def fill(self, lo: float, hi: float, y: float, size: float, swell: float) -> None:
        room_size = size * swell
        gap = PHRASE_GAP * room_size
        chosen, used, previous = [], 0.0, -1
        while True:
            phrase = self.pick(hi - lo - used - gap * (len(chosen) + 1), room_size, previous)
            if phrase < 0:
                break
            chosen.append(phrase)
            used += self.widths[phrase] * room_size
            previous = phrase
        if not chosen:
            return
        spare = (hi - lo - used) / (len(chosen) + 1)
        x = lo + spare
        for phrase in chosen:
            width = self.widths[phrase] * room_size
            self.items.append((x + width / 2, y, phrase, size))
            x += width + spare


def layout_rows(outline: np.ndarray, widths: np.ndarray, rng, size: float, offset: float):
    layout = Layout(widths, rng)
    top, bottom = outline[:, 1].max(), outline[:, 1].min()
    y = top - size * LINE_SPACING * (0.75 + offset)
    while y > bottom + size * LINE_SPACING * 0.5:
        swell = CAMERA_DISTANCE / (CAMERA_DISTANCE - float(heart_depth(outline, np.array([0.0]), np.array([y]))[0]))
        for lo, hi in row_segments(outline, y, ROW_MARGIN):
            layout.fill(lo, hi, y, size, swell)
        y -= size * LINE_SPACING * swell
    return layout.items


class Heart:
    def __init__(self, unit_px: float, measure):
        rng = np.random.default_rng(SEED)
        self.outline = heart_outline()
        widths = np.array([measure(text, group) for text, group in PHRASES]) / 100.0
        face = np.array([(x, y, phrase, 0.98 - LAYER_SINK * layer, LAYER_LIGHT ** layer)
                         for layer in range(TEXT_LAYERS)
                         for x, y, phrase, size in
                         layout_rows(self.outline, widths, rng, PHRASE_SIZE / unit_px, layer / TEXT_LAYERS)], np.float64)
        rim_x, rim_y, rim_nx, rim_ny = self.rim()
        self.front = len(face)
        rims = len(rim_x)
        phrase = np.concatenate([face[:, 2], rng.integers(0, len(PHRASES), rims)]).astype(int)
        jitter = rng.uniform(-COLOR_JITTER, COLOR_JITTER, self.front + rims)
        x = np.concatenate([face[:, 0], -face[:, 0], rim_x, -rim_x])
        y = np.concatenate([face[:, 1], face[:, 1], rim_y, rim_y])
        count = len(x)
        self.phrase = np.concatenate([phrase[:self.front], phrase[:self.front], phrase[self.front:], phrase[self.front:]])
        on_rim = np.arange(count) >= 2 * self.front
        self.size = np.where(on_rim, RIM_SIZE, 1.0) * PHRASE_SIZE
        self.light = np.concatenate([face[:, 4], face[:, 4], np.full(2 * rims, RIM_LIGHT)])
        top, bottom = self.outline[:, 1].max(), self.outline[:, 1].min()
        self.bias = np.concatenate([jitter[:self.front], jitter[:self.front], jitter[self.front:], jitter[self.front:]])
        self.bias = self.bias - TOP_LIGHT * (top - y) / (top - bottom)
        depth = heart_depth(self.outline, face[:, 0], face[:, 1]) * face[:, 3]
        self.anchor = np.stack([x, y, np.concatenate([depth, -depth, np.zeros(2 * rims)])], axis=1)
        self.normal = np.concatenate([surface_normal(self.outline, face[:, 0], face[:, 1], 1.0),
                                      surface_normal(self.outline, -face[:, 0], face[:, 1], -1.0),
                                      np.stack([rim_nx, rim_ny, np.zeros(rims)], axis=1),
                                      np.stack([-rim_nx, rim_ny, np.zeros(rims)], axis=1)])
        self.soft = EDGE_DIM + (1.0 - EDGE_DIM) * smoothstep(0.0, EDGE_SOFT, edge_distance(self.outline, x, y))
        self.stars = Stars(self, rng)

    def rim(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        outline = self.outline
        tangent = np.roll(outline, -1, axis=0) - np.roll(outline, 1, axis=0)
        normal = np.stack([tangent[:, 1], -tangent[:, 0]], axis=1)
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        if np.sum(normal * outline) < 0:
            normal = -normal
        length = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(outline, axis=0), axis=1))])
        picks = np.searchsorted(length, np.arange(0.0, length[-1], RIM_SPACING))
        picks = picks[outline[picks, 0] > RIM_SPACING / 2]
        spot = outline[picks] - normal[picks] * RIM_INSET
        return spot[:, 0], spot[:, 1], normal[picks, 0], normal[picks, 1]


class Stars:
    def __init__(self, heart: Heart, rng):
        outline = heart.outline
        half = AMBIENT_STARS // 2
        pick = rng.integers(0, len(outline), half)
        spread = rng.uniform(1.06, 1.32, half)
        ambient = mirrored(np.stack([outline[pick, 0] * spread, outline[pick, 1] * spread,
                                     rng.uniform(-0.7, 0.7, half)], axis=1))
        ambient_light = 0.8 * np.tile(glints(rng, half, 4), 2)
        half = GLITTER_STARS // 2
        chosen = rng.integers(0, heart.front, half)
        glitter = heart.anchor[chosen] + heart.normal[chosen] * 0.03
        glitter[:, 0] += rng.uniform(-0.07, 0.07, half)
        glitter_light = np.tile(glints(rng, half, GLITTER_SHARPNESS), 2)
        self.points = np.concatenate([ambient, mirrored(glitter)])
        self.light = np.concatenate([ambient_light, glitter_light])


def glints(rng, count: int, sharpness: float) -> np.ndarray:
    return np.sin(np.pi * rng.uniform(0, 1, count)) ** (2 * sharpness)


def mirrored(points: np.ndarray) -> np.ndarray:
    return np.concatenate([points, points * np.array([-1.0, 1.0, -1.0])])


def sparkle_shape(size: int) -> np.ndarray:
    axis = np.linspace(-1.0, 1.0, size)
    x, y = np.meshgrid(axis, axis, indexing="ij")
    ray = lambda along, across: np.clip(1.0 - np.abs(along), 0.0, 1.0) ** 2.2 * np.exp(-(across / SPARKLE_RAY) ** 2)
    core = np.exp(-(x * x + y * y) / 0.012)
    return np.clip(np.maximum(ray(x, y), ray(y, x)) + core, 0.0, 1.0)


def find_font(group: str, size: int) -> pygame.font.Font:
    file, names = FONTS[group]
    path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / file
    font = pygame.font.Font(str(path) if path.is_file() else pygame.font.match_font(names), size)
    if group in SHAPING:
        try:
            font.set_script(SHAPING[group])
        except (AttributeError, pygame.error, NotImplementedError):
            pass
    return font


class Sprites:
    def __init__(self):
        self.fonts: dict[tuple[str, int], pygame.font.Font] = {}
        self.white: dict[tuple, pygame.Surface] = {}
        self.tinted: dict[tuple, pygame.Surface] = {}
        self.colors = [palette_color(k / (COLOR_LEVELS - 1)) for k in range(COLOR_LEVELS)]
        self.texts = list(PHRASES)
        self.sparkles: dict[tuple[int, int], pygame.Surface] = {}

    def font(self, group: str, size: int) -> pygame.font.Font:
        key = (group, size)
        if key not in self.fonts:
            self.fonts[key] = find_font(group, size)
        return self.fonts[key]

    def measure(self, text: str, group: str) -> float:
        return self.font(group, 100).size(text)[0]

    def sparkle(self, size: int, light: int) -> pygame.Surface:
        key = (size, light)
        sprite = self.sparkles.get(key)
        if sprite is None:
            color = np.array(STAR_COLOR, np.float64) * light / (COLOR_LEVELS - 1)
            pixels = sparkle_shape(size)[:, :, None] * color
            sprite = pygame.surfarray.make_surface(np.round(pixels).astype(np.uint8))
            self.sparkles[key] = sprite
        return sprite

    def get(self, text_id: int, size: int, squash: int, light: int) -> pygame.Surface:
        key = (text_id, size, squash, light)
        sprite = self.tinted.get(key)
        if sprite is not None:
            return sprite
        base = self.white.get((text_id, size, squash))
        if base is None:
            plain = self.white.get((text_id, size, SQUASH_LEVELS))
            if plain is None:
                text, group = self.texts[text_id]
                plain = self.font(group, size).render(text, True, (255, 255, 255))
                self.white[(text_id, size, SQUASH_LEVELS)] = plain
            if squash == SQUASH_LEVELS:
                base = plain
            else:
                fold = MIN_SQUASH + (1.0 - MIN_SQUASH) * squash / SQUASH_LEVELS
                base = pygame.transform.smoothscale(plain, (max(1, round(plain.get_width() * fold)), plain.get_height()))
                self.white[(text_id, size, squash)] = base
        if len(self.tinted) > CACHE_LIMIT:
            self.tinted.clear()
        sprite = base.copy()
        sprite.fill((*self.colors[light], 255), special_flags=pygame.BLEND_RGBA_MULT)
        self.tinted[key] = sprite
        return sprite


def auto_view(seconds: float) -> tuple[float, float]:
    # Spend longer facing the viewer, and turn faster through the narrow side.
    a = TAU * (seconds % DURATION) / DURATION
    return a - 0.38 * math.sin(2 * a), 0.085 * math.sin(2 * a + 0.27)


def ease(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


class Interaction:
    """Mouse input has its own clock, so it also works during pause."""

    def __init__(self, size):
        self.width, self.height = size
        self.pose = (*auto_view(0), 0.0, 0.0)
        self.cursor = self.target = self.return_offset = None
        self.last_move = self.click_time = -math.inf
        self.click_level = 0.0

    def handle(self, event, now):
        if event.type == pygame.MOUSEMOTION:
            if event.pos == self.cursor or event.rel == (0, 0):
                return
            self.cursor = event.pos
            x = max(-1.0, min(1.0, 2 * event.pos[0] / self.width - 1))
            y = max(-1.0, min(1.0, 2 * event.pos[1] / self.height - 1))
            # One full turn across the window. Choose the closest equivalent
            # angle on entry, then track the pointer continuously.
            if self.target is None:
                self.base = TAU * round((self.pose[0] - math.pi * x) / TAU)
            self.target = (self.base + math.pi * x, 1.05 * y, 0.035 * x, 0.065 * y)
            self.last_move = now
            self.return_offset = None
        elif event.type == pygame.WINDOWLEAVE:
            self.cursor = None
        elif event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:
                # Another click mid-flight launches from the current positions.
                self.click_level = self.scatter(now)
                self.click_time = now
            elif event.button == 3:
                self.last_move = now - IDLE_SECONDS

    def scatter(self, now):
        age = now - self.click_time
        if age < SCATTER_OUT:
            return self.click_level + (1 - self.click_level) * ease(age / SCATTER_OUT)
        return 1 - ease((age - SCATTER_OUT) / SCATTER_IN)

    def view(self, seconds, now, dt):
        automatic = (*auto_view(seconds), 0.0, 0.0)
        idle = now - self.last_move
        if self.target is not None and idle < IDLE_SECONDS:
            # Frame-rate independent damping keeps fast changes of direction soft.
            step = 1 - math.exp(-dt / 0.085)
            self.pose = tuple(a + (b - a) * step for a, b in zip(self.pose, self.target))
        else:
            if self.target is not None:
                self.target = None
                # Choose the short way back only once, even at the loop boundary.
                self.return_offset = tuple(math.remainder(a - b, TAU)
                                           for a, b in zip(self.pose, automatic))
            self.pose = automatic
            if self.return_offset is not None:
                remaining = 1 - ease((idle - IDLE_SECONDS) / RETURN_SECONDS)
                self.pose = tuple(a + d * remaining for a, d in zip(automatic, self.return_offset))
                if remaining == 0:
                    self.return_offset = None
        return self.pose


class Painter:
    def __init__(self, width: int, height: int):
        self.k = width / WIDTH
        self.size = (width, height)
        self.canvas = pygame.Surface(self.size, 0, 32)
        self.hud_font = pygame.font.Font(pygame.font.match_font(HUD_FONT), max(11, round(HUD_SIZE * self.k)))
        self.sprites = Sprites()
        self.unit = HEART_WIDTH * width / 2
        self.focal = self.unit * CAMERA_DISTANCE
        self.center = (width / 2, CENTER_Y * height)
        self.heart = Heart(HEART_WIDTH * WIDTH / 2, self.sprites.measure)
        # Animation parameters are deterministic so the exported and live loops agree.
        rng = np.random.default_rng(SEED + 17)
        count = len(self.heart.anchor)
        self.phase = rng.uniform(0, TAU, count)
        self.drift = rng.uniform(0.17, 0.70, (count, 1))
        self.stagger = rng.uniform(0, 0.50, count)
        self.frequencies = rng.integers(2, 5, count)
        count = len(self.heart.stars.points)
        self.star_phase = rng.uniform(0, TAU, count)
        self.star_speed = rng.integers(3, 8, count)
        self.star_sharpness = np.where(np.arange(count) < AMBIENT_STARS, 4, GLITTER_SHARPNESS)
        self.trail = np.linspace(0, 0.079, 55)
        self.dust = rng.uniform(0, 1, (150, 5))
        # Each word and glint has its own curved path through the burst.
        count = len(self.heart.anchor) + len(self.heart.stars.points)
        self.azimuth = rng.uniform(0, TAU, count)
        self.radius = np.sqrt(rng.uniform(0.065, 1.0, count))
        self.depth = rng.uniform(-1.15, 1.15, count)
        self.delay = rng.uniform(0, 0.18, count)
        self.labels = False

    def draw(self, seconds: float = 0.0, view=None, shift=(0, 0), scatter=0.0, live=False) -> pygame.Surface:
        self.seconds = t = seconds % DURATION
        self.phase_angle = a = TAU * t / DURATION
        self.yaw, self.pitch = auto_view(t) if view is None else view
        # Assemble once in the interactive window. Keep both ends of the video loop identical.
        self.assembly_age = seconds if live else min(t, (DURATION - t) * 1.20)
        self.scatter = scatter
        # Two quick contractions followed by a longer rest.
        beat = 12 * a
        self.pulse = (0.5 + 0.5 * math.cos(beat - 1.0)) ** 10
        self.pulse += 0.57 * (0.5 + 0.5 * math.cos(beat - 2.54)) ** 16
        self.focal = self.unit * CAMERA_DISTANCE * (1 + 0.033 * self.pulse)
        self.center = (self.size[0] * (0.5 + shift[0]),
                       self.size[1] * (CENTER_Y + shift[1] + 0.007 * math.sin(2 * a)))
        self.key = np.array([0.53 * math.sin(2*a - 1.1), 0.49, 0.78])
        self.key /= np.linalg.norm(self.key)
        self.canvas.fill(BACKGROUND)
        self._draw_dust()
        words = self._draw_words()
        self._draw_sparkles()
        self._rim_light()
        self._trace()
        self._glow()
        if self.labels:
            self._draw_hud(words)
        return self.canvas

    def _draw_dust(self):
        w, h = self.size
        a = self.phase_angle
        x, y, speed, phase, bright = self.dust.T
        px = (w * (x + 0.015 * np.sin(2*a + TAU * phase))).astype(int)
        py = (h * ((y - (1 + (speed > 0.8).astype(int))*a/TAU) % 1)).astype(int)
        glow = (0.5 + 0.5 * np.sin(3*a + TAU*phase))**2
        level = np.rint((0.18 + 0.82*glow) * bright * 135).astype(int)
        for x0, y0, v in zip(px.tolist(), py.tolist(), level.tolist()):
            if v > 7:
                pygame.draw.circle(self.canvas, (v, v * 5 // 9, v * 4 // 5), (x0, y0), 1)

    def _rim_light(self):
        # Tiny pinpoints pick out the silhouette as the words come into focus.
        xy = self.heart.outline[::6]
        amplitude = min(1.0, max(0.0, self.assembly_age - 0.48)) * (1 - self.scatter)**3
        if amplitude <= 0.0:
            return
        x, y, z, zoom = self._project(np.column_stack((xy * 1.017, np.zeros(len(xy)))))
        p = TAU * np.arange(len(xy)) / len(xy)
        glow = (0.5 + 0.5 * np.cos(6*p - self.phase_angle*8))**3
        shimmer = 0.52 + 0.48 * np.sin(71*p + self.phase_angle*5)**2
        value = (0.34 + 0.52 * glow) * amplitude * shimmer * (0.83 + 0.17*z)
        values = np.rint(value * (COLOR_LEVELS - 1)).astype(int)
        points = []
        for i in range(len(xy)):
            size = 2 * round((4.5 if i % 7 else 7.5) * self.k) + 1
            sprite = self.sprites.sparkle(size, int(values[i]))
            pos = sprite.get_rect(center=(round(x[i]), round(y[i])))
            points.append((sprite, pos, None, pygame.BLEND_RGB_ADD))
        self.canvas.blits(points, doreturn=False)

    def _trace(self):
        # A pair of luminous tips follows the actual rim in 3D.
        path = self.heart.outline
        location = (self.seconds / 3.75) % 1.0
        fade = math.sin(math.pi * location) ** 0.65 * (1 - self.scatter)**3
        distance = 0.5 * (location - 0.09 * math.sin(TAU * location))
        draws = []
        for sign in (-1, 1):
            idx = (np.round((0.5 + sign * np.maximum(0, distance - self.trail)) * len(path)).astype(int)) % len(path)
            points = np.column_stack((path[idx] * 1.018, np.zeros(len(idx))))
            sx, sy, z, zoom = self._project(points)
            for j in range(len(idx) - 1, -1, -1):
                if self.trail[j] > distance:
                    continue
                intensity = fade * (1 - j / len(idx))**2 * (0.7 + 0.30 * math.tanh(2*z[j]+0.8))
                if j == 0:
                    intensity = min(1.0, 2.0 * intensity)
                if intensity < 0.03:
                    continue
                span = (103 if j == 0 else 12) * self.k * zoom[j]
                sprite = self.sprites.sparkle(max(5, round(span / 2) * 2 + 1), round(intensity * (COLOR_LEVELS-1)))
                draws.append((sprite, sprite.get_rect(center=(round(sx[j]), round(sy[j]))), None, pygame.BLEND_RGB_ADD))
        if draws:
            self.canvas.blits(draws, doreturn=False)

    def _project(self, points: np.ndarray):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        x = points[:, 0] * c + points[:, 2] * s
        z = -points[:, 0] * s + points[:, 2] * c
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        y, z = points[:, 1] * cp - z * sp, z * cp + points[:, 1] * sp
        depth = np.maximum(CAMERA_DISTANCE - z, 0.6)
        zoom = self.focal / depth
        return self.center[0] + x * zoom, self.center[1] - y * zoom, z, CAMERA_DISTANCE / depth

    def _disperse(self, start, sx, sy, z):
        # Follow rotating anchors on the way home, even when the cursor moves.
        ids = slice(start, start + len(z))
        delay = self.delay[ids]
        u = smoothstep(delay, 0.82 + delay, self.scatter)
        theta = (self.azimuth[ids] + 0.88 * u + 0.47 * np.sin(
            self.phase_angle * 3 + self.azimuth[ids] + self.depth[ids]))
        radius = self.radius[ids]
        w, h = self.size
        dx = w * (0.5 + 0.434 * radius * np.cos(theta)) - sx
        dy = h * (0.5 + 0.425 * radius * np.sin(theta)) - sy
        bend = 0.49 * u * (1 - u)
        x = sx + u * dx - bend * dy
        y = sy + u * dy + bend * dx
        z = z + u * (self.depth[ids] - z)
        return x, y, z, CAMERA_DISTANCE / (CAMERA_DISTANCE - z)

    def _draw_words(self) -> int:
        heart = self.heart
        a, age = self.phase_angle, self.assembly_age
        arrival = smoothstep(self.stagger, 1.35 + self.stagger, age)
        points = heart.anchor
        if age < 1.86:
            loose = 1 - arrival
            turn = self.phase + a * 3.0 + loose * 1.2
            offset = np.column_stack([np.cos(turn), 1.62*np.sin(turn), 0.7*np.cos(turn + self.phase)])
            points = points + offset * self.drift * loose[:, None]
        sx, sy, z, zoom = self._project(points)
        if self.scatter:
            sx, sy, z, zoom = self._disperse(0, sx, sy, z)
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        n = heart.normal
        facing = -n[:, 0] * s + n[:, 2] * c
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        ny, facing = cp * n[:, 1] - sp * facing, cp * facing + sp * n[:, 1]
        turned = np.stack([n[:, 0] * c + n[:, 2] * s, ny, facing], axis=1)
        front = np.clip((z + 1.0) / 2.0, 0.0, 1.0)
        shade = (DEPTH_DIM + (1.0 - DEPTH_DIM) * front ** 1.3) * (0.72 + 0.28 * np.maximum(turned @ self.key, 0.0))
        shade *= BACK_DIM + (1.0 - BACK_DIM) * smoothstep(*BACK_FADE, facing)
        soft = 1.0 + (heart.soft - 1.0) * c * c
        value = np.clip((shade * heart.light * BRIGHTNESS + heart.bias) * soft, 0.0, 1.0)
        sheen = (0.5 + 0.5 * np.cos(a*self.frequencies + self.phase)) ** 8
        value *= (0.64 + 0.36 * arrival) * (0.96 + 0.25 * sheen + 0.065 * self.pulse)
        if self.scatter:
            # Free-floating letters turn towards the viewer as they separate.
            floating = (0.25 + 0.56 * front + 0.18 * sheen) * heart.light
            value += (floating - value) * self.scatter
            facing = np.abs(facing) + (1 - np.abs(facing)) * self.scatter
        value = np.minimum(value, 1.0)
        squash = MIN_SQUASH + (1.0 - MIN_SQUASH) * np.abs(facing)
        px = heart.size * self.k * zoom * (0.66 + 0.34*arrival) * (1 - 0.21 * self.scatter)
        size_level = np.round(np.log(np.maximum(px, MIN_FONT_PX) / MIN_FONT_PX) / math.log(SIZE_STEP))
        sizes = np.round(MIN_FONT_PX * SIZE_STEP ** size_level).astype(int)
        folds = np.round((squash - MIN_SQUASH) / (1.0 - MIN_SQUASH) * SQUASH_LEVELS).clip(0, SQUASH_LEVELS).astype(int)
        levels = np.round(value * (COLOR_LEVELS - 1)).astype(int)
        shown = np.flatnonzero(levels > 1)
        order = shown[np.argsort(z[shown])]
        blits = []
        for i in order:
            sprite = self.sprites.get(int(heart.phrase[i]), int(sizes[i]), int(folds[i]), int(levels[i]))
            w, h = sprite.get_size()
            blits.append((sprite, (round(sx[i] - w / 2), round(sy[i] - h / 2))))
        self.canvas.blits(blits, doreturn=False)
        return len(order)

    def _draw_sparkles(self) -> None:
        stars = self.heart.stars
        light = (0.5 + 0.5*np.cos(self.star_phase + self.phase_angle * self.star_speed)) ** self.star_sharpness
        light *= 0.73 + 0.27 * stars.light
        sx, sy, z, zoom = self._project(stars.points)
        if self.scatter:
            sx, sy, z, zoom = self._disperse(len(self.heart.anchor), sx, sy, z)
        front = np.clip((z + 1.3) / 2.6, 0.0, 1.0)
        value = np.clip(SPARKLE_BRIGHTNESS * light * (0.35 + 0.65 * front), 0, 1)
        levels = np.round(value * (COLOR_LEVELS - 1)).astype(int)
        grow = np.ceil(value * SPARKLE_LEVELS) / SPARKLE_LEVELS
        size = (np.round(SPARKLE_SIZE * self.k * zoom * grow / 2) * 2 + 1).astype(int).clip(5, None)
        blits = []
        for i in np.flatnonzero(levels > 1):
            sprite = self.sprites.sparkle(int(size[i]), int(levels[i]))
            w, h = sprite.get_size()
            blits.append((sprite, (round(sx[i] - w / 2), round(sy[i] - h / 2)), None, pygame.BLEND_RGB_ADD))
        self.canvas.blits(blits, doreturn=False)

    def _glow(self) -> None:
        w, h = self.size
        for shrink, gain in ((6, GLOW), (20, GLOW * GLOW_WIDE)):
            small = pygame.transform.smoothscale(self.canvas, (max(1, w // shrink), max(1, h // shrink)))
            pixels = pygame.surfarray.array3d(small).astype(np.float32).max(axis=2, keepdims=True)
            neon = pixels * (1.3 * gain / 255.0) * np.array(NEON_GLOW, np.float32)
            pygame.surfarray.blit_array(small, np.clip(neon, 0, 255).astype(np.uint8))
            halo = pygame.transform.smoothscale(small, self.size)
            self.canvas.blit(halo, (0, 0), special_flags=pygame.BLEND_RGB_MAX)

    def _draw_hud(self, words: int) -> None:
        font, margin = self.hud_font, round(HUD_MARGIN * self.k)
        line = round(font.get_linesize() * 1.25)
        lines = ((USERNAME, HUD_COLOR),
                 (f"rotation {math.degrees(self.yaw):06.2f}°   glow {GLOW:4.0%}", HUD_DIM),
                 (f"languages {len(PHRASES)}   words {words:,}", HUD_DIM))
        top = self.size[1] - margin - line * len(lines)
        for i, (s, color) in enumerate(lines):
            self.canvas.blit(font.render(s, True, color), (margin, top + i * line))



def play(stats=False):
    pygame.display.init()
    desk_w, desk_h = pygame.display.get_desktop_sizes()[0]
    width = min(630, round(desk_w * 0.92), round(desk_h * 0.88 * WIDTH / HEIGHT))
    size = (width, round(width * HEIGHT / WIDTH))
    screen = pygame.display.set_mode(size)
    pygame.display.set_caption("Love Heart  |  Preparing the lettering")
    pygame.display.flip()
    # Supersample small displays to keep strokes and accents sharp.
    render_width = min(720, max(540, round(width * 1.25)))
    painter = Painter(render_width, round(render_width * HEIGHT / WIDTH))
    painter.labels = stats
    pygame.display.set_caption("Heart  |  Move to rotate   Click to scatter   Space: pause   R: replay   Esc: exit")
    controls = Interaction(size)
    last_frame = None
    clock = pygame.time.Clock()
    elapsed, last, paused = 0.0, time.perf_counter(), False
    while True:
        now = time.perf_counter()
        dt = now - last
        if not paused:
            elapsed += dt
        last = now
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return
                if event.key == pygame.K_SPACE:
                    paused = not paused
                if event.key == pygame.K_r:
                    elapsed, paused = 0.0, False
                    controls = Interaction(size)
            controls.handle(event, now)
        # While paused, update the view without advancing the animation.
        pose = controls.view(elapsed, now, dt)
        scatter = controls.scatter(now)
        if (elapsed, pose, scatter) != last_frame:
            frame = painter.draw(elapsed, pose[:2], pose[2:], scatter, live=True)
            screen.blit(pygame.transform.smoothscale(frame, size), (0, 0))
            pygame.display.flip()
            last_frame = (elapsed, pose, scatter)
        clock.tick(60)


def export_video(stats=False):
    try:
        import imageio_ffmpeg
    except ImportError:
        raise SystemExit("For MP4 export, run py -3.13 -m pip install imageio-ffmpeg")
    path = Path(__file__).with_suffix(".mp4")
    for i in range(1, 10000):
        if not path.exists():
            break
        path = Path(__file__).with_name(f"{Path(__file__).stem}_{i}.mp4")
    else:
        raise SystemExit("Choose a folder with a free output filename.")
    painter = Painter(WIDTH, HEIGHT)
    painter.labels = stats
    video = imageio_ffmpeg.write_frames(
        str(path), painter.size, fps=FPS, codec="libx264", quality=8, macro_block_size=8,
        pix_fmt_in="rgb24", pix_fmt_out="yuv420p", output_params=["-movflags", "+faststart"]
    )
    try:
        video.send(None)
        for index in range(round(DURATION * FPS)):
            frame = painter.draw(index / FPS)
            video.send(pygame.image.tobytes(frame, "RGB"))
            if index % FPS == 0:
                print(f"Rendering second {1 + index // FPS} of {DURATION}", flush=True)
    finally:
        video.close()
    if path.is_file() and path.stat().st_size:
        print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser(description="A looping heart made of messages in 28 languages.")
    parser.add_argument("--video", action="store_true", help="Save a 15-second MP4 beside this script.")
    parser.add_argument("--stats", action="store_true", help="Include the original caption and rendering statistics.")
    args = parser.parse_args()
    os.environ.setdefault("SDL_WINDOWS_DPI_AWARENESS", "permonitorv2")
    pygame.font.init()
    try:
        if args.video:
            export_video(args.stats)
        else:
            play(args.stats)
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
