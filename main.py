"""
README
======
1. Install dependencies: pip install opencv-python mediapipe pygame
2. Launch the game: python main.py
3. First launch downloads the MediaPipe hand model (~6 MB) automatically.
4. Gestures:
   - One finger raised (index) => jump
   - Two fingers raised (index + middle) => duck
   - No hand in view => default running
   - Open palm (4+ fingers) after Game Over => restart
Make sure a webcam is connected before running the program.
"""

from __future__ import annotations

import math
import random
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
from mediapipe import Image, ImageFormat
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision
import pygame


MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
HAND_CONNECTIONS = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (17, 18),
    (18, 19),
    (19, 20),
    (0, 17),
]

EMOJI_FONT_CANDIDATES = [
    "Segoe UI Emoji",
    "Segoe UI Symbol",
    "Noto Color Emoji",
    "Arial Unicode MS",
    "Apple Color Emoji",
]
_EMOJI_FONT_CACHE: Dict[int, pygame.font.Font] = {}
_EMOJI_SURFACE_CACHE: Dict[Tuple[str, int], pygame.Surface] = {}


def _get_emoji_font(size: int) -> pygame.font.Font:
    if size not in _EMOJI_FONT_CACHE:
        for name in EMOJI_FONT_CANDIDATES:
            font = pygame.font.SysFont(name, size)
            if font is not None:
                _EMOJI_FONT_CACHE[size] = font
                break
        else:
            _EMOJI_FONT_CACHE[size] = pygame.font.SysFont(None, size)
    return _EMOJI_FONT_CACHE[size]


def render_emoji_surface(char: str, size: int) -> pygame.Surface:
    key = (char, size)
    if key not in _EMOJI_SURFACE_CACHE:
        font = _get_emoji_font(size)
        surface = font.render(char, True, (0, 0, 0)).convert_alpha()
        _EMOJI_SURFACE_CACHE[key] = surface
    return _EMOJI_SURFACE_CACHE[key]


# Mario Runner Sprite (R=Red, B=Blue, S=Skin, X=Brown/Hair, Y=Yellow/Button)
MARIO_ASCII_RUN = [
    "      RRRRR      ",
    "    RRRRRRRRR    ",
    "    XXSXXSXXXX   ",
    "    XSXSSXSXXX   ",
    "    XSSSSXXXX    ",
    "    XXSSSSSXX    ",
    "      RRRRR      ",
    "   BBBRRBRRBBB   ",
    "  BBBBBRRRBBBBB  ",
    " BBBBBBRRRBBBBBB ",
    " YYBBBBBRBBBBBYY ",
    "    SSS   SSS    ",
    "   XX       XX   ",
    "  XXXX     XXXX  ",
]

MARIO_ASCII_DUCK = [
    "      RRRRR      ",
    "    RRRRRRRRR    ",
    "    XXSXXSXXXX   ",
    "    XSXSSXSXXX   ",
    "    XSSSSXXXX    ",
    "    XXSSSSSXX    ",
    "      RRRRR      ",
    "     BRRBRRB     ",
    "    BBRRRRRBB    ",
    "    BBBRRRBBB    ",
    "    YYBBBBBYY    ",
    "      SS SS      ",
    "     XX   XX     ",
    "    XXXX XXXX    ",
]

# Goomba (Brown/Skin/Black)
GOOMBA_ASCII = [
    "      BBBBB      ",
    "    BBBBBBBBB    ",
    "   BBBBBBBBBBB   ",
    "   BBWWBBBWBB    ",
    "  BBBWWBWBBWBBB  ",
    "  BBBBBBBBBBBBB  ",
    "   BBBBBBBBBBB   ",
    "    SSSSSSSSS    ",
    "   SSSSSSSSSSS   ",
    "   SSSSSSSSSSS   ",
    "    XX     XX    ",
    "   XXXX   XXXX   ",
]

# Green Shell (Green/White/Black)
SHELL_ASCII = [
    "      GGGGG      ",
    "    GGGGGGGGG    ",
    "   GGGGGGGGGGG   ",
    "  GGGGGGGGGGGGG  ",
    "  GGGGGGGGGGGGG  ",
    "  GGGGWWGWGGGGG  ",
    "  WWGGGGGGGGGWW  ",
    " WWWGGGGGGGGGWWW ",
    " WWWGGGGGGGGGWWW ",
    "   TTTTTTTTTTT   ",
    "  TTTTTTTTTTTTT  ",
]

# Piranha Plant (Green/Red/White)
PIRANHA_ASCII = [
    "      RRRRR      ",
    "    RRRWRRWRR    ",
    "   RRRWRRWRRRR   ",
    "   RRRRRRRRRRR   ",
    "   RRRRWWWRRRR   ",
    "    RRRWWWRRR    ",
    "      GGGGG      ",
    "      GGGGG      ",
    "      GGGGG      ",
    "      GGGGG      ",
    "      GGGGG      ",
    "     GGGGGGG     ",
]

# UFO (Grey/Green/Lights)
UFO_ASCII = [
    "      XXXX      ",
    "   XXXXXXXXXX   ",
    "  XXGGGGGGGGXX  ",
    "  XXXXXXXXXXXX  ",
    "   XX XX XX XX   "
]


def render_ascii_sprite(lines: List[str], palette: Dict[str, Tuple[int, int, int]], pixel_size: int = 6) -> pygame.Surface:
    height = len(lines)
    width = max(len(line) for line in lines)
    surface = pygame.Surface((width * pixel_size, height * pixel_size), pygame.SRCALPHA)
    for y, line in enumerate(lines):
        for x, char in enumerate(line):
            if char in palette:
                color = palette[char]
                rect = pygame.Rect(x * pixel_size, y * pixel_size, pixel_size, pixel_size)
                surface.fill(color, rect)
    return surface


class GestureDetector:
    """Handles webcam capture and MediaPipe-based gesture classification."""

    def __init__(self, camera_index: int = 0, width: int = 640, height: int = 480):
        self.cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            raise RuntimeError("Unable to access webcam. Ensure it is connected and free.")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.model_path = self._ensure_model_file()
        base_options = mp_tasks.BaseOptions(model_asset_path=self.model_path)
        options = mp_vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=1,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            running_mode=mp_vision.RunningMode.VIDEO,
        )
        self.landmarker = mp_vision.HandLandmarker.create_from_options(options)
        self.frame_size = (width, height)
        self.timestamp_ms = 0

    def process_frame(self):
        """Returns (pygame_surface, action, finger_count, hand_present)."""
        action = "run"
        finger_count = 0
        hand_present = False
        ret, frame = self.cap.read()
        if not ret:
            blank_surface = pygame.Surface(self.frame_size)
            blank_surface.fill((30, 30, 30))
            return blank_surface, action, finger_count, hand_present

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = Image(image_format=ImageFormat.SRGB, data=rgb)
        self.timestamp_ms += 33
        result = self.landmarker.detect_for_video(mp_image, self.timestamp_ms)

        if result and result.hand_landmarks:
            hand_present = True
            hand_landmarks = result.hand_landmarks[0]
            finger_count = self._count_fingers(hand_landmarks)
            self._draw_hand(frame, hand_landmarks)
            if finger_count == 1:
                action = "jump"
            elif finger_count == 2:
                action = "duck"


        # Move bottom hints to main UI draw, not burned into camera frame
        # OR keep it but make it smaller/cleaner.
        # Actually, let's remove the "1 finger=Jump..." from the camera feed 
        # because we are drawing it on the main screen now.

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        surface = pygame.image.frombuffer(
            frame_rgb.tobytes(), self.frame_size, "RGB"
        ).copy()
        return surface, action, finger_count, hand_present

    def _count_fingers(self, hand_landmarks):
        """Counts extended fingers based on landmark positions."""
        tips = [8, 12, 16, 20]  # Index, middle, ring, pinky
        pips = [6, 10, 14, 18]
        finger_states = [0, 0, 0, 0]
        for i, (tip, pip) in enumerate(zip(tips, pips)):
            if hand_landmarks[tip].y < hand_landmarks[pip].y:
                finger_states[i] = 1
        return sum(finger_states)

    def release(self):
        self.cap.release()
        if hasattr(self, "landmarker"):
            self.landmarker.close()

    def _draw_hand(self, frame, landmarks):
        h, w, _ = frame.shape
        points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
        for start, end in HAND_CONNECTIONS:
            if start < len(points) and end < len(points):
                cv2.line(frame, points[start], points[end], (0, 255, 0), 2)
        for point in points:
            cv2.circle(frame, point, 4, (255, 0, 0), -1)

    def _ensure_model_file(self) -> str:
        if getattr(sys, 'frozen', False):
            # Running as compiled executable
            base_path = Path(sys._MEIPASS)
        else:
            base_path = Path(__file__).parent
            
        models_dir = base_path / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        model_path = models_dir / "hand_landmarker.task"
        
        # If running as source or if not bundled effectively, download it
        # Note: In frozen mode, we expect the model to be bundled via PyInstaller datas
        if not model_path.exists():
            # If frozen and missing, we might try to download to a temp location or fail
            # For now, attempt download (will go to temp dir in frozen mode, persisting only for runtime)
            print(f"Downloading model to {model_path}...")
            urllib.request.urlretrieve(MODEL_URL, model_path)
            
        return str(model_path)


@dataclass
class Obstacle:
    rect: pygame.Rect
    color: Tuple[int, int, int]
    kind: str
    speed: float
    oscillation_speed: float = 0.0
    oscillation_height: float = 0.0
    base_y: int = 0
    sprite: pygame.Surface | None = None

    def update(self, dt: float):
        self.rect.x -= int(self.speed * dt)
        if self.kind == "bird" and self.oscillation_speed > 0:
            # Simple vertical bobbing for birds to add motion variety.
            ticks = pygame.time.get_ticks()
            offset = self.oscillation_height * math.sin(ticks / self.oscillation_speed)
            self.rect.centery = self.base_y + int(offset)

    def draw(self, surface: pygame.Surface):
        if self.sprite:
            surface.blit(self.sprite, self.rect)
            return

        if self.kind == "bird":
            pygame.draw.ellipse(surface, self.color, self.rect)
            wing_mid = (self.rect.centerx, self.rect.centery)
            pygame.draw.line(
                surface,
                (250, 250, 250),
                (wing_mid[0] - 12, wing_mid[1]),
                (wing_mid[0], wing_mid[1] - 8),
                3,
            )
            pygame.draw.line(
                surface,
                (250, 250, 250),
                (wing_mid[0] + 12, wing_mid[1]),
                (wing_mid[0], wing_mid[1] - 8),
                3,
            )
        else:
            pygame.draw.rect(surface, self.color, self.rect, border_radius=6)


@dataclass
class Cloud:
    x: float
    y: float
    speed: float
    width: int
    height: int
    
    def update(self, dt: float):
        self.x -= self.speed * dt

    def draw(self, surface: pygame.Surface):
        # Draw a simple fluffy cloud using 3 overlapping circles/ellipses
        pygame.draw.ellipse(surface, (255, 255, 255), (int(self.x), int(self.y), self.width, self.height))
        pygame.draw.ellipse(surface, (255, 255, 255), (int(self.x) + self.width//3, int(self.y) - self.height//4, self.width, self.height))
        pygame.draw.ellipse(surface, (255, 255, 255), (int(self.x) + self.width//1.5, int(self.y) + self.height//5, self.width, self.height))


@dataclass
class UFO:
    x: float
    y: float
    speed: float
    sprite: pygame.Surface
    bomb_timer: float = 0.0

    def update(self, dt: float):
        self.x -= self.speed * dt
        self.bomb_timer += dt

    def draw(self, surface: pygame.Surface):
        surface.blit(self.sprite, (int(self.x), int(self.y)))


@dataclass
class Particle:
    x: float
    y: float
    vx: float
    vy: float
    life: float
    color: Tuple[int, int, int]
    size: float

    def update(self, dt: float):
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.life -= dt
        self.size = max(0, self.size - 10 * dt)

    def draw(self, surface: pygame.Surface):
        if self.life > 0 and self.size > 0:
            pygame.draw.rect(surface, self.color, (int(self.x), int(self.y), int(self.size), int(self.size)))


class Dinosaur:
    """Minimalistic emoji-based Dino sprite with jump and duck states."""

    def __init__(self, ground_y: int, run_sprite: pygame.Surface, duck_sprite: pygame.Surface):
        self.ground_y = ground_y
        self.width = 60
        self.height = 70
        self.duck_height = 40
        self.rect = pygame.Rect(80, ground_y - self.height, self.width, self.height)
        self.velocity_y = 0.0
        self.gravity = 2100.0
        self.jump_force = 950.0
        self.state = "run"
        self.animation_timer = 0.0
        self.animation_index = 0
        self.run_sprite = run_sprite
        self.duck_sprite = duck_sprite

    def on_ground(self):
        return self.rect.bottom >= self.ground_y - 1

    def update(self, action: str, dt: float) -> bool:
        jumped = False
        if action == "jump" and self.on_ground():
            self.velocity_y = -self.jump_force
            self.state = "jump"
            jumped = True
        elif action == "duck" and self.on_ground():
            self.state = "duck"
        elif self.on_ground():
            self.state = "run"

        self.velocity_y += self.gravity * dt
        self.rect.y += int(self.velocity_y * dt)
        if self.rect.bottom >= self.ground_y:
            self.rect.bottom = self.ground_y
            self.velocity_y = 0

        target_height = self.duck_height if self.state == "duck" and self.on_ground() else self.height
        if self.rect.height != target_height:
            bottom = self.rect.bottom
            self.rect.height = target_height
            self.rect.bottom = bottom

        self.animation_timer += dt
        if self.animation_timer >= 0.15:
            self.animation_timer = 0
            self.animation_index = (self.animation_index + 1) % 2
            
        return jumped

    def draw(self, surface: pygame.Surface):
        sprite = self.duck_sprite if self.state == "duck" and self.on_ground() else self.run_sprite
        sprite_rect = sprite.get_rect()
        sprite_rect.midbottom = self.rect.midbottom
        surface.blit(sprite, sprite_rect)


class DinoGame:
    def __init__(self, width: int = 960, height: int = 540):
        pygame.init()
        pygame.display.set_caption("Gesture Mario")
        self.width = width
        self.height = height
        self.screen = pygame.display.set_mode((self.width, self.height))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("Consolas", 28)
        self.large_font = pygame.font.SysFont("Consolas", 48)
        self.colors = {
            "bg": (107, 140, 255),  # NES Sky Blue
            "ground": (200, 76, 12), # Bricky Ground Color
            "score": (255, 255, 255),
            "obstacle": (34, 177, 76),
            "bird": (200, 0, 0),
        }
        self.ground_y = int(self.height * 0.8)
        
        # Mario Palette
        mario_palette = {
            "R": (255, 0, 0),    # Red Hat/Shirt
            "B": (0, 0, 255),    # Blue Overalls
            "S": (255, 206, 180), # Skin
            "X": (70, 50, 20),    # Brown Hair/Boots
            "Y": (255, 255, 0),   # Yellow Buttons
            "W": (255, 255, 255), # White eyes/Shell rim
            "T": (240, 200, 150), # Shell skin (tan)
            "G": (0, 180, 0),     # Green Shell
            "0": (0, 0, 0),       # Black
        }
        
        run_sprite = render_ascii_sprite(MARIO_ASCII_RUN, mario_palette, pixel_size=5)
        duck_sprite = render_ascii_sprite(MARIO_ASCII_DUCK, mario_palette, pixel_size=5)
        # Mario usually faces Right, we might need to flip if he runs Left, 
        # but in this runner he runs Right (stays on left screen).
        # The original DINO logic flipped it because the ascii WAS facing right but dino needs to face right? 
        # Wait, original DINO code:
        # self.dino_run_sprite = pygame.transform.flip(run_sprite, True, False)
        # It flipped it. Let's see. If our Mario drawing faces Front/Right, we don't need to flip if he stays on the left.
        # Our ascii faces Front. Let's not flip for now.
        self.dino_run_sprite = run_sprite
        self.dino_duck_sprite = duck_sprite
        
        self.dino = Dinosaur(self.ground_y, self.dino_run_sprite, self.dino_duck_sprite)
        self.obstacles: List[Obstacle] = []
        self.spawn_timer = 0.0
        self.spawn_delay = 2.3
        self.base_speed = 360.0
        self.speed_multiplier = 1.0
        self.score = 0.0
        self.game_over = False
        self.restart_hint_shown = False
        self.cactus_unlock_score = 600.0
        self.bird_unlock_score = 1600.0

        # Enhanced Visuals
        self.clouds: List[Cloud] = []
        self.ufos: List[UFO] = []
        self.particles: List[Particle] = []
        self.cloud_timer = 0.0
        self.high_score = 0
        
        # Load high score if exists (simple file io)
        try:
            if Path("highscore.txt").exists():
                with open("highscore.txt", "r") as f:
                    self.high_score = int(f.read().strip())
        except:
            pass

    def reset(self):
        self.obstacles.clear()
        self.dino = Dinosaur(self.ground_y, self.dino_run_sprite, self.dino_duck_sprite)
        self.spawn_timer = 0.0
        self.spawn_delay = 2.3
        self.base_speed = 360.0
        self.speed_multiplier = 1.0
        self.score = 0.0
        self.game_over = False
        self.restart_hint_shown = False
        self.cactus_unlock_score = 600.0
        self.bird_unlock_score = 1600.0
        # Reset visuals
        self.clouds.clear()
        self.ufos.clear()
        self.particles.clear()
        self.cloud_timer = 0.0
        self.cactus_unlock_score = 600.0
        self.bird_unlock_score = 1600.0

    def update(self, action: str, dt: float):
        if self.score > self.high_score:
            self.high_score = int(self.score)
        
        self.score += dt * 90
        # Slowly increase speed
        self.speed_multiplier = 1.0 + (self.score // 200) * 0.05
        
        # Update Dino & Particles
        jumped = self.dino.update(action, dt)
        if jumped:
            self.spawn_jump_particles()
            
        self._update_clouds(dt)
        self._update_ufos(dt)
        self._update_particles(dt)
        self._update_obstacles(dt)
        self._check_collisions()

    def spawn_jump_particles(self):
        # Spawn dust at feet
        for _ in range(5):
            self.particles.append(Particle(
                x=self.dino.rect.centerx + random.uniform(-10, 10),
                y=self.dino.rect.bottom - 5,
                vx=random.uniform(-100, -200), # Move left with ground implicitly
                vy=random.uniform(-50, -150),
                life=0.5,
                color=(200, 200, 200),
                size=random.uniform(4, 8)
            ))

    def _update_particles(self, dt: float):
        for p in list(self.particles):
            p.update(dt)
            # Check for bomb ground impact (visual only)
            if p.vy > 0 and p.y >= self.ground_y: # It's a falling bomb
                p.life = 0
                self.spawn_bomb_impact(p.x, self.ground_y)
                
            if p.life <= 0:
                self.particles.remove(p)

    def _update_clouds(self, dt: float):
        self.cloud_timer += dt
        if self.cloud_timer > 1.5: # Spawn cloud every 1.5s approx
            self.cloud_timer = 0
            if random.random() < 0.6:
                y = random.randint(50, 200)
                # Clouds move slower than ground (parallax)
                speed = self.base_speed * 0.3 
                self.clouds.append(Cloud(
                    x=self.width + 100,
                    y=y,
                    speed=speed,
                    width=random.randint(60, 100),
                    height=random.randint(30, 50)
                ))
        
        for c in list(self.clouds):
            c.update(dt)
            if c.x < -150:
                self.clouds.remove(c)

    def _update_ufos(self, dt: float):
        # Spawn logic: After 300 score, rarely spawn a UFO
        if self.score > 300 and random.random() < 0.002: # Low chance per frame
            # Ensure not too many ufos
            if len(self.ufos) < 1:
                ufo_palette = {
                    "X": (180, 180, 180), # Silver
                    "G": (0, 255, 0),     # Alien Green
                    "R": (255, 0, 0),
                }
                sprite = render_ascii_sprite(UFO_ASCII, ufo_palette, pixel_size=4)
                self.ufos.append(UFO(
                    x=self.width + 50,
                    y=random.randint(30, 100),
                    speed=self.base_speed * 1.5,
                    sprite=sprite
                ))
        
        for ufo in list(self.ufos):
            ufo.update(dt)
            # Bomb logic
            if ufo.bomb_timer > 0.5:
                ufo.bomb_timer = 0
                if random.random() < 0.4:
                    # Drop visual bomb (yellow particle)
                    self.particles.append(Particle(
                        x=ufo.x + 20,
                        y=ufo.y + 20,
                        vx=0,
                        vy=300, # Fall down
                        life=1.5,
                        color=(255, 255, 0),
                        size=6
                    ))
            
            # Remove if off screen
            if ufo.x < -100:
                self.ufos.remove(ufo)
                
    def spawn_bomb_impact(self, x, y):
        # Explosion aesthetics when bomb hits ground
        for _ in range(8):
             self.particles.append(Particle(
                x=x,
                y=y,
                vx=random.uniform(-100, 100),
                vy=random.uniform(-100, -50),
                life=0.4,
                color=(255, 100, 0), # Orange/Red fire
                size=random.uniform(4, 8)
            ))

    def _max_active_obstacles(self) -> int:
        if self.score < 1000:
            return 1
        elif self.score < 2000:
            return 2
        elif self.score < 3000:
            return 2
        return 3 # Phase 4 allow 3 obstacles

    def _update_obstacles(self, dt: float):
        self.spawn_timer += dt
        
        # Balance Spawn Rate based on score (Difficulty)
        # Starting delay 2.3s -> Reduces as score increases but capped at 1.2s for easier late game
        base_delay = max(1.2, 2.3 - (self.score / 2000.0))
        
        # Difficulty Phase Tweaks
        if self.score > 3000:
            # "Chaos" mode but kept manageable as requested
            base_delay = max(1.1, base_delay - 0.1) 
        
        current_delay = base_delay
        can_spawn = len(self.obstacles) < self._max_active_obstacles()
        if self.spawn_timer >= current_delay and can_spawn:
            if self._spawn_obstacle():
                self.spawn_timer = 0
        for obstacle in list(self.obstacles):
            obstacle.update(dt)
            if obstacle.rect.right < 0:
                self.obstacles.remove(obstacle)

    def _spawn_obstacle(self):
        # Difficulty Phases
        available_types = []
        
        # Phase 1: 0 - 1000 (Goombas only)
        available_types.append("goomba")
        
        # Phase 2: 1000 - 2000 (Goombas + Shells)
        if self.score >= 1000:
            available_types.append("shell")
            
        # Phase 3: 2000 - 3000 (Goombas + Shells + Plants)
        if self.score >= 2000:
            available_types.append("plant") 
            
        # Phase 4: > 3000 (Chaos Mode: All types + higher frequency handled in _update_obstacles)
        
        # Random choice with weights? For now simple uniform choice from available
        obstacle_type = random.choice(available_types)
        speed = self.base_speed * self.speed_multiplier

        if obstacle_type == "goomba":
            # Spawn Goomba (Ground Enemy)
            # Use 'B' (Blue) in global dict but let's override slightly or just map it. 
            # Wait, our palette is shared. Goomba is Brown (X?)
            # Let's add specific colors to palette passed to render_ascii.
            
            # Goomba Palette
            g_pal = self.colors.copy() # not used directly
            # We need to pass the dict to render_ascii_sprite.
            # Local Palette extension for Goomba/Shell
            enemy_palette = {
                "B": (150, 75, 0),   # Dark Brown for Goomba Head
                "S": (245, 220, 180),# Light Skin for Goomba Face
                "W": (255, 255, 255),# White Eyes
                "X": (0, 0, 0),      # Black Feet
                "G": (34, 177, 76),  # Green
                "T": (255, 201, 14), # Tan
            }
            
            sprite = render_ascii_sprite(GOOMBA_ASCII, enemy_palette, pixel_size=5)
            rect = sprite.get_rect()
            rect.left = self.width + 200
            rect.bottom = self.ground_y
            self.obstacles.append(
                Obstacle(
                    rect=rect.copy(),
                    color=self.colors["obstacle"],
                    kind="cactus",
                    speed=speed,
                    sprite=sprite,
                )
            )
        elif obstacle_type == "shell":  # Green Shell (Flying/Hopping)
            enemy_palette = {
                 "G": (0, 200, 0),    # Green
                 "W": (255, 255, 255),# White
                 "T": (240, 220, 180),# Tan Skin
                 "0": (0, 0, 0)
            }
            flight_levels = [self.ground_y - 120, self.ground_y - 170]
            y = random.choice(flight_levels)
            
            sprite = render_ascii_sprite(SHELL_ASCII, enemy_palette, pixel_size=5)
            rect = sprite.get_rect()
            rect.left = self.width + 260
            rect.centery = y
            self.obstacles.append(
                Obstacle(
                    rect=rect.copy(),
                    color=self.colors["bird"],
                    kind="bird", # Keep kind as 'bird' for oscillation logic update
                    speed=speed * 1.2,
                    oscillation_speed=random.uniform(220, 280),
                    oscillation_height=random.uniform(6, 16),
                    base_y=rect.centery,
                    sprite=sprite,
                )
            )
        elif obstacle_type == "plant": # Piranha Plant
             enemy_palette = {
                "R": (220, 0, 0),     # Red Head
                "W": (255, 255, 255), # White Spots/Teeth
                "G": (0, 180, 0),     # Green Stem/Leaves
             }
             sprite = render_ascii_sprite(PIRANHA_ASCII, enemy_palette, pixel_size=5)
             rect = sprite.get_rect()
             rect.left = self.width + 200
             rect.bottom = self.ground_y
             self.obstacles.append(
                Obstacle(
                    rect=rect.copy(),
                    color=(0, 200, 0),
                    kind="plant",
                    speed=speed,
                    sprite=sprite,
                )
            )

        return True

    def _check_collisions(self):
        for obstacle in self.obstacles:
            if self.dino.rect.colliderect(obstacle.rect):
                self.game_over = True
                # Save high score
                try:
                    with open("highscore.txt", "w") as f:
                        f.write(str(self.high_score))
                except:
                    pass
                break

    def draw_ui_box(self, rect: pygame.Rect, color=(0,0,0), alpha=100):
        s = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
        s.fill((*color, alpha))
        self.screen.blit(s, (rect.x, rect.y))
        pygame.draw.rect(self.screen, (255, 255, 255), rect, 2, border_radius=8)

    def draw(self, camera_surface: pygame.Surface, finger_count: int, hand_present: bool):
        self.screen.fill(self.colors["bg"])
        
        # 1. Draw Clouds (Background)
        for c in self.clouds:
            c.draw(self.screen)
            
        # 1.5 Draw UFOs
        for u in self.ufos:
            u.draw(self.screen)

        pygame.draw.line(
            self.screen,
            self.colors["ground"],
            (0, self.ground_y),
            (self.width, self.ground_y),
            6,
        )

        self.dino.draw(self.screen)
        self.dino.draw(self.screen)
        
        # 2. Draw Obstacles
        for obstacle in self.obstacles:
            obstacle.draw(self.screen)

        # 3. Draw Particles (Foreground)
        for p in self.particles:
            p.draw(self.screen)

        # --- UI OVERLAY ---
        # Score Box
        # Score Box
        score_box = pygame.Rect(20, 20, 280, 90)
        self.draw_ui_box(score_box, (0, 0, 100), 160) # Increased opacity slightly
        
        score_val = self.font.render(f"SCORE: {int(self.score):05d}", True, self.colors["score"])
        high_val = self.font.render(f"HIGH : {self.high_score:05d}", True, (255, 215, 0)) # Gold color
        
        self.screen.blit(score_val, (35, 35))
        self.screen.blit(high_val, (35, 70))

        if camera_surface:
            preview_width = 180
            preview_height = int(preview_width * camera_surface.get_height() / camera_surface.get_width())
            preview = pygame.transform.smoothscale(camera_surface, (preview_width, preview_height))
            
            # Top-Right Corner (Padding 10px from edge)
            x_pos = self.width - preview_width - 10
            y_pos = 10
            
            pygame.draw.rect(
                self.screen,
                (0, 0, 0),
                pygame.Rect(x_pos - 4, y_pos - 4, preview_width + 8, preview_height + 8),
                border_radius=8,
                width=2,
            )
            self.screen.blit(preview, (x_pos, y_pos))

        # Hint Bar at Bottom
        hint_text = self.font.render(
            "☝️ Jump  |  ✌️ Duck  |  🖐️ Restart", True, (255, 255, 255)
        )
        hint_rect = hint_text.get_rect()
        hint_rect.bottomleft = (30, self.height - 20)
        
        # Draw a small pill background for hints
        bg_rect = hint_rect.inflate(20, 10)
        self.draw_ui_box(bg_rect, (0, 0, 0), 150)
        self.screen.blit(hint_text, hint_rect)

        if self.game_over:
            overlay = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
            overlay.fill((0, 0, 0, 140))
            self.screen.blit(overlay, (0, 0))
            game_over_text = self.large_font.render("🛑 GAME OVER 🛑", True, (255, 255, 255))
            restart_text = self.font.render(
                "Show 🖐️ (4+ fingers) to Restart", True, (255, 255, 255)
            )
            self.screen.blit(
                game_over_text,
                game_over_text.get_rect(center=(self.width // 2, self.height // 2 - 30)),
            )
            self.screen.blit(
                restart_text,
                restart_text.get_rect(center=(self.width // 2, self.height // 2 + 20)),
            )
            if hand_present and finger_count >= 4:
                flashing = self.font.render("Restarting...", True, (255, 230, 0))
                self.screen.blit(
                    flashing,
                    flashing.get_rect(center=(self.width // 2, self.height // 2 + 70)),
                )

        pygame.display.flip()


def main():
    game = DinoGame()
    try:
        detector = GestureDetector()
    except RuntimeError as exc:
        print(exc)
        pygame.quit()
        sys.exit(1)
    running = True

    try:
        while running:
            dt = game.clock.tick(60) / 1000.0
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

            camera_surface, action, finger_count, hand_present = detector.process_frame()

            if not game.game_over:
                game.update(action if hand_present else "run", dt)
            else:
                if hand_present and finger_count >= 4:
                    game.reset()

            game.draw(camera_surface, finger_count, hand_present)
    finally:
        detector.release()
        pygame.quit()


if __name__ == "__main__":
    main()
