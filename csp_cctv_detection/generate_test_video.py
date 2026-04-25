"""
Generate a realistic CSP plant simulation video with distinct incident phases.
Each phase simulates a different type of hazard so the detection pipeline
can demonstrate all its capabilities.
"""
import cv2
import numpy as np
import math


def draw_sky_gradient(frame, w, h):
    """Draw a desert sky gradient background."""
    for y in range(h):
        ratio = y / h
        b = int(200 * (1 - ratio) + 40 * ratio)
        g = int(170 * (1 - ratio) + 35 * ratio)
        r = int(120 * (1 - ratio) + 30 * ratio)
        frame[y, :] = (b, g, r)


def draw_ground(frame, w, h, horizon_y):
    """Draw sandy desert ground."""
    for y in range(horizon_y, h):
        ratio = (y - horizon_y) / max(h - horizon_y, 1)
        b = int(80 + 30 * ratio)
        g = int(140 + 40 * ratio)
        r = int(180 + 30 * ratio)
        frame[y, :] = (b, g, r)


def draw_solar_tower(frame, cx, base_y, tower_h):
    """Draw a simplified CSP tower structure."""
    tw = 20
    cv2.rectangle(frame, (cx - tw//2, base_y - tower_h), (cx + tw//2, base_y), (120, 120, 130), -1)
    cv2.rectangle(frame, (cx - tw//2, base_y - tower_h), (cx + tw//2, base_y), (90, 90, 100), 2)
    # Receiver at top
    cv2.rectangle(frame, (cx - 30, base_y - tower_h - 20), (cx + 30, base_y - tower_h + 5), (60, 60, 70), -1)
    cv2.rectangle(frame, (cx - 30, base_y - tower_h - 20), (cx + 30, base_y - tower_h + 5), (40, 40, 50), 2)


def draw_solar_mirrors(frame, base_y, w, t):
    """Draw rows of parabolic trough mirrors."""
    for row in range(3):
        y_base = base_y + 30 + row * 45
        for col in range(8):
            x = 60 + col * 90
            # Mirror surface (reflective)
            shimmer = int(10 * math.sin(t * 2 + col + row))
            color = (200 + shimmer, 210 + shimmer, 220 + shimmer)
            pts = np.array([
                [x - 30, y_base + 10],
                [x - 20, y_base - 8],
                [x + 20, y_base - 8],
                [x + 30, y_base + 10],
            ], np.int32)
            cv2.fillPoly(frame, [pts], color)
            cv2.polylines(frame, [pts], True, (150, 150, 160), 1)
            # Support
            cv2.line(frame, (x, y_base + 10), (x, y_base + 22), (100, 100, 110), 2)


def draw_htf_pipes(frame, base_y, w):
    """Draw HTF piping along the bottom."""
    pipe_y = base_y + 160
    cv2.line(frame, (30, pipe_y), (w - 30, pipe_y), (60, 80, 100), 6)
    cv2.line(frame, (30, pipe_y + 14), (w - 30, pipe_y + 14), (50, 70, 90), 5)
    # Joints
    for x in range(80, w - 30, 120):
        cv2.circle(frame, (x, pipe_y + 7), 8, (70, 90, 110), -1)
        cv2.circle(frame, (x, pipe_y + 7), 8, (50, 60, 80), 1)


def add_fire(frame, cx, cy, t, intensity=1.0):
    """Draw animated flickering fire."""
    for i in range(8):
        angle = t * 5 + i * 0.8
        dx = int(math.sin(angle) * 12 * intensity)
        dy = int(math.cos(angle * 0.7) * 8 * intensity)
        radius = int((15 + np.random.randint(-3, 8)) * intensity)
        r = min(255, int(200 + np.random.randint(0, 55)))
        g = min(255, int(80 + np.random.randint(0, 80)))
        b = int(10 + np.random.randint(0, 30))
        cv2.circle(frame, (cx + dx, cy + dy - i * 4), radius, (b, g, r), -1)
    # Bright core
    cv2.circle(frame, (cx, cy), int(8 * intensity), (50, 200, 255), -1)


def add_smoke(frame, cx, cy, t, smoke_type="black"):
    """Draw rising smoke plume."""
    colors = {
        "black": [(30, 30, 30), (50, 50, 50), (40, 40, 45)],
        "gray": [(100, 100, 105), (130, 130, 135), (115, 115, 120)],
        "white": [(200, 200, 205), (220, 220, 225), (210, 215, 215)],
    }
    palette = colors.get(smoke_type, colors["gray"])
    for i in range(12):
        progress = i / 12.0
        rise = int(progress * 150)
        spread = int(20 + progress * 60)
        dx = int(math.sin(t * 1.5 + i * 0.5) * spread * 0.4)
        radius = int(15 + progress * 40)
        alpha = max(0.1, 1.0 - progress * 0.7)
        color = palette[i % len(palette)]
        overlay = frame.copy()
        cv2.circle(overlay, (cx + dx, cy - rise), radius, color, -1)
        cv2.addWeighted(overlay, alpha * 0.6, frame, 1 - alpha * 0.6, 0, frame)


def add_vapor_leak(frame, cx, cy, t):
    """Draw HTF vapor leak — white/cyan horizontal dispersion."""
    for i in range(10):
        progress = i / 10.0
        dx = int(progress * 120 + math.sin(t * 2 + i) * 15)
        dy = int(math.sin(t * 1.2 + i * 0.3) * 8 - progress * 10)
        radius = int(8 + progress * 18)
        alpha = max(0.1, 0.7 - progress * 0.5)
        color = (240, 230 + int(np.random.randint(0, 20)), 220 + int(np.random.randint(0, 25)))
        overlay = frame.copy()
        cv2.circle(overlay, (cx + dx, cy + dy), radius, color, -1)
        cv2.addWeighted(overlay, alpha * 0.5, frame, 1 - alpha * 0.5, 0, frame)


def add_phase_label(frame, text, w):
    """Add a phase indicator label at bottom."""
    cv2.rectangle(frame, (0, frame.shape[0] - 36), (w, frame.shape[0]), (15, 15, 20), -1)
    cv2.putText(frame, text, (12, frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (180, 200, 220), 1, cv2.LINE_AA)


def create_csp_test_video(filename="test_simulation.mp4", duration_sec=30, fps=24):
    """Generate a 30-second CSP plant simulation with phased incidents."""
    width, height = 800, 600
    horizon_y = int(height * 0.42)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(filename, fourcc, fps, (width, height))

    total_frames = duration_sec * fps
    tower_cx = 650
    tower_base = horizon_y
    tower_h = 140

    # Phase durations (in seconds)
    # 0-5: Normal operation
    # 5-12: Fire at pipe junction
    # 12-18: Black smoke rising
    # 18-24: HTF Vapor leak
    # 24-30: Multiple incidents

    for idx in range(total_frames):
        t = idx / fps  # time in seconds
        frame = np.zeros((height, width, 3), dtype=np.uint8)

        # Background
        draw_sky_gradient(frame, width, height)
        draw_ground(frame, width, height, horizon_y)
        draw_solar_tower(frame, tower_cx, tower_base, tower_h)
        draw_solar_mirrors(frame, horizon_y, width, t)
        draw_htf_pipes(frame, horizon_y, width)

        # Phase logic
        if t < 5:
            # Normal — no incidents
            add_phase_label(frame, f"PHASE 1: Normal Operation  ({t:.1f}s)", width)

        elif t < 12:
            # Fire at pipe junction
            fire_intensity = min(1.0, (t - 5) / 2.0)
            add_fire(frame, 320, horizon_y + 167, t, intensity=fire_intensity)
            if t > 7:
                add_smoke(frame, 320, horizon_y + 140, t, "gray")
            add_phase_label(frame, f"PHASE 2: Fire at HTF Junction  ({t:.1f}s)", width)

        elif t < 18:
            # Heavy black smoke
            add_smoke(frame, 200, horizon_y + 100, t, "black")
            add_smoke(frame, 240, horizon_y + 80, t, "black")
            # Residual embers
            if t < 15:
                add_fire(frame, 320, horizon_y + 167, t, intensity=max(0, 1.0 - (t - 12) / 3))
            add_phase_label(frame, f"PHASE 3: Black Smoke Plume  ({t:.1f}s)", width)

        elif t < 24:
            # HTF Vapor leak from pipe
            add_vapor_leak(frame, 440, horizon_y + 164, t)
            if t > 21:
                add_vapor_leak(frame, 200, horizon_y + 164, t)
            add_phase_label(frame, f"PHASE 4: HTF Vapor Leak  ({t:.1f}s)", width)

        else:
            # Multiple simultaneous incidents
            add_fire(frame, 150, horizon_y + 167, t, intensity=0.8)
            add_smoke(frame, 150, horizon_y + 130, t, "gray")
            add_vapor_leak(frame, 440, horizon_y + 164, t)
            add_phase_label(frame, f"PHASE 5: Multi-Incident  ({t:.1f}s)", width)

        # Camera noise
        noise = np.random.randint(0, 6, frame.shape, dtype=np.uint8)
        frame = cv2.add(frame, noise)

        out.write(frame)

    out.release()
    print(f"Video generated: {filename} ({duration_sec}s, {fps}fps, {total_frames} frames)")


if __name__ == "__main__":
    create_csp_test_video()
