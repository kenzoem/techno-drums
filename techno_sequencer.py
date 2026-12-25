import io
import math
import os
import struct
import sys
import time
import numpy as np
import pygame

WIDTH, HEIGHT = 640, 960
FPS = 60
SAMPLE_RATE = 44100

BG_COLOR = (9, 11, 16)
PANEL_COLOR = (18, 22, 32)
TEXT_COLOR = (232, 238, 248)
MUTED_COLOR = (110, 120, 140)

TRACK_NAMES = ["KICK", "OPEN HAT", "RIM", "HAT"]
TRACK_COLORS = [
    (56, 163, 255),   # KICK: blue
    (204, 120, 255),  # OPEN HAT: violet
    (56, 214, 198),   # RIM: teal
    (245, 185, 66),   # HAT: amber
]

STEP_LABELS = [
    "1.1", ".2", ".3", ".4",
    "1.2", ".2", ".3", ".4",
    "1.3", ".2", ".3", ".4",
    "1.4", ".2", ".3", ".4",
]

CIRCLE_LABELS = [
    "1.1", "1.1.2", "1.1.3", "1.1.4",
    "1.2", "1.2.2", "1.2.3", "1.2.4",
    "1.3", "1.3.2", "1.3.3", "1.3.4",
    "1.4", "1.4.2", "1.4.3", "1.4.4",
]

PRESETS = {
    "1 KICK": [
        [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
        [0] * 16,
        [0] * 16,
        [0] * 16,
    ],
    "2 OPEN HAT": [
        [0] * 16,
        [0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0],
        [0] * 16,
        [0] * 16,
    ],
    "3 RIM": [
        [0] * 16,
        [0] * 16,
        [1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1],
        [0] * 16,
    ],
    "4 HAT": [
        [0] * 16,
        [0] * 16,
        [0] * 16,
        [1] * 16,
    ],
    "5 STACK": [
        [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
        [0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0],
        [1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1],
        [1] * 16,
    ],
}

VOICE_BANK = {
    "KICK": ["909_punch", "sub_deep", "hard_click"],
    "OPEN HAT": ["open_909", "bright_wash", "short_air"],
    "RIM": ["wood_rim", "zap_click", "metallic"],
    "HAT": ["closed_16th", "tight_tick", "noisy_hat"],
}


def to_stereo_sound(samples: np.ndarray) -> pygame.mixer.Sound:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    stereo = np.column_stack((pcm, pcm))
    pcm_bytes = stereo.tobytes()

    num_channels = 2
    bits_per_sample = 16
    byte_rate = SAMPLE_RATE * num_channels * (bits_per_sample // 8)
    block_align = num_channels * (bits_per_sample // 8)
    data_size = len(pcm_bytes)

    buf = io.BytesIO()
    buf.write(b"RIFF")
    buf.write(struct.pack("<I", 36 + data_size))
    buf.write(b"WAVEfmt ")
    buf.write(struct.pack("<IHHIIHH", 16, 1, num_channels, SAMPLE_RATE, byte_rate, block_align, bits_per_sample))
    buf.write(b"data")
    buf.write(struct.pack("<I", data_size))
    buf.write(pcm_bytes)
    buf.seek(0)

    return pygame.mixer.Sound(file=buf)

def synth_sound(track_idx: int, voice_name: str) -> pygame.mixer.Sound:
    rng = np.random.default_rng(hash((track_idx, voice_name)) & 0xFFFFFFFF)
    if track_idx == 0:  # KICK
        dur = 0.28
        t = np.linspace(0, dur, int(SAMPLE_RATE * dur), endpoint=False)
        f0 = 155.0 if voice_name == "hard_click" else 135.0
        f1 = 42.0 if voice_name == "sub_deep" else 52.0
        decay = 11.0 if voice_name == "sub_deep" else 15.0
        freq = f1 + (f0 - f1) * np.exp(-t * 36.0)
        phase = 2.0 * np.pi * np.cumsum(freq) / SAMPLE_RATE
        body = np.sin(phase) * np.exp(-t * decay)
        click = np.exp(-t * 180.0) * (0.8 if voice_name == "hard_click" else 0.35)
        return to_stereo_sound((body + click) * 0.95)

    if track_idx == 1:  # OPEN HAT
        dur = 0.32 if voice_name == "bright_wash" else 0.22
        t = np.linspace(0, dur, int(SAMPLE_RATE * dur), endpoint=False)
        noise = rng.normal(0, 1, len(t))
        # 簡易ハイパス（差分）
        hp = np.diff(noise, prepend=noise[0])
        env = np.exp(-t * (8.5 if voice_name == "bright_wash" else 14.0))
        env[:120] *= np.linspace(0, 1, 120)
        return to_stereo_sound(hp * env * 1.4)

    if track_idx == 2:  # RIM
        dur = 0.11
        t = np.linspace(0, dur, int(SAMPLE_RATE * dur), endpoint=False)
        if voice_name == "zap_click":
            freq = 1400.0 * np.exp(-t * 28.0) + 320.0
            tone = np.sin(2.0 * np.pi * np.cumsum(freq) / SAMPLE_RATE)
        elif voice_name == "metallic":
            tone = 0.6 * np.sin(2 * np.pi * 920 * t) + 0.4 * np.sin(2 * np.pi * 1480 * t)
        else:
            tone = 0.7 * np.sin(2 * np.pi * 540 * t) + 0.3 * np.sin(2 * np.pi * 1190 * t)
        noise = rng.normal(0, 1, len(t)) * 0.35
        env = np.exp(-t * 55.0)
        return to_stereo_sound((tone + noise) * env * 0.75)

    # HAT
    dur = 0.075 if voice_name == "noisy_hat" else 0.045
    t = np.linspace(0, dur, int(SAMPLE_RATE * dur), endpoint=False)
    noise = rng.normal(0, 1, len(t))
    hp = np.diff(noise, prepend=noise[0])
    env = np.exp(-t * (55.0 if voice_name == "noisy_hat" else 95.0))
    return to_stereo_sound(hp * env * 0.9)


def load_sounds_with_wav_override(base_dir: str):
    """samples/<track_slug>/<voice>.wav があれば優先読込、なければ内蔵シンセ"""
    sounds = {}
    slugs = ["kick", "open_hat", "rim", "hat"]
    for ti, tname in enumerate(TRACK_NAMES):
        for vname in VOICE_BANK[tname]:
            wav_path = os.path.join(base_dir, "samples", slugs[ti], f"{vname}.wav")
            if os.path.isfile(wav_path):
                sounds[(ti, vname)] = pygame.mixer.Sound(wav_path)
            else:
                sounds[(ti, vname)] = synth_sound(ti, vname)
    return sounds


def draw_glow_line(surface, color, p1, p2, width=2, glow_alpha=45):
    rect = pygame.Rect(
        min(p1[0], p2[0]) - 24,
        min(p1[1], p2[1]) - 24,
        abs(p1[0] - p2[0]) + 48,
        abs(p1[1] - p2[1]) + 48,
    )
    if rect.width <= 0 or rect.height <= 0:
        return
    layer = pygame.Surface(rect.size, pygame.SRCALPHA)
    ox, oy = rect.left, rect.top
    lp1 = (p1[0] - ox, p1[1] - oy)
    lp2 = (p2[0] - ox, p2[1] - oy)
    pygame.draw.line(layer, (*color, glow_alpha), lp1, lp2, width * 5)
    pygame.draw.line(layer, (*color, min(255, glow_alpha * 2)), lp1, lp2, width * 2)
    surface.blit(layer, rect.topleft, special_flags=pygame.BLEND_RGBA_ADD)
    pygame.draw.line(surface, color, p1, p2, width)


def draw_glow_circle(surface, color, center, radius, glow_alpha=70):
    r = radius * 3
    layer = pygame.Surface((r * 2, r * 2), pygame.SRCALPHA)
    pygame.draw.circle(layer, (*color, glow_alpha), (r, r), r)
    pygame.draw.circle(layer, (*color, min(255, glow_alpha * 2)), (r, r), int(radius * 1.5))
    surface.blit(layer, (center[0] - r, center[1] - r), special_flags=pygame.BLEND_RGBA_ADD)
    pygame.draw.circle(surface, color, center, radius)


def main():
    pygame.mixer.pre_init(SAMPLE_RATE, -16, 2, 256)
    pygame.init()
    pygame.mixer.set_num_channels(16)

    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("TECHNO DRUMS - 16-Step Realtime Sequencer")
    clock = pygame.time.Clock()

    font_title = pygame.font.SysFont("arial", 46, bold=True)
    font_bpm = pygame.font.SysFont("arial", 22, bold=True)
    font_ui = pygame.font.SysFont("arial", 13, bold=True)
    font_small = pygame.font.SysFont("arial", 11)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    sounds = load_sounds_with_wav_override(base_dir)

    bpm = 135.0
    playing = True
    active_preset = "5 STACK"
    grid = [row[:] for row in PRESETS[active_preset]]
    track_enabled = [True, True, True, True]
    voice_idx = [0, 0, 0, 0]
    step_flash = [0.0] * 4

    # タイミング管理（時計基準）
    step_pos_float = 0.0
    last_step_fired = -1
    last_time = time.perf_counter()

    # レイアウト矩形
    tab_rects = []
    tab_names = list(PRESETS.keys())
    tab_w = (WIDTH - 48) // len(tab_names)
    for i, name in enumerate(tab_names):
        tab_rects.append((pygame.Rect(24 + i * tab_w, 108, tab_w - 4, 30), name))

    bpm_minus_rect = pygame.Rect(230, 68, 34, 28)
    bpm_plus_rect = pygame.Rect(376, 68, 34, 28)
    play_rect = pygame.Rect(450, 68, 166, 28)

    circle_center = (WIDTH // 2, 420)
    circle_radius = 178

    grid_left = 112
    grid_top = 675
    cell_w = 30
    cell_h = 28
    cell_gap = 2

    mute_rects = []
    voice_rects = []
    for ti in range(4):
        y = grid_top + ti * (cell_h + 6)
        mute_rects.append(pygame.Rect(16, y, 52, cell_h))
        voice_rects.append(pygame.Rect(72, y, 36, cell_h))

    running = True
    while running:
        now = time.perf_counter()
        dt = min(now - last_time, 0.05)
        last_time = now

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    playing = not playing
                elif event.key == pygame.K_UP:
                    bpm = min(220.0, bpm + 1.0)
                elif event.key == pygame.K_DOWN:
                    bpm = max(60.0, bpm - 1.0)
                elif event.key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4, pygame.K_5):
                    idx = event.key - pygame.K_1
                    active_preset = tab_names[idx]
                    grid = [row[:] for row in PRESETS[active_preset]]
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                mx, my = event.pos
                if bpm_minus_rect.collidepoint(mx, my):
                    bpm = max(60.0, bpm - 1.0)
                elif bpm_plus_rect.collidepoint(mx, my):
                    bpm = min(220.0, bpm + 1.0)
                elif play_rect.collidepoint(mx, my):
                    playing = not playing
                else:
                    for rect, name in tab_rects:
                        if rect.collidepoint(mx, my):
                            active_preset = name
                            grid = [row[:] for row in PRESETS[name]]
                            break
                    for ti, rect in enumerate(mute_rects):
                        if rect.collidepoint(mx, my):
                            track_enabled[ti] = not track_enabled[ti]
                    for ti, rect in enumerate(voice_rects):
                        if rect.collidepoint(mx, my):
                            voice_idx[ti] = (voice_idx[ti] + 1) % len(VOICE_BANK[TRACK_NAMES[ti]])
                    for ti in range(4):
                        y = grid_top + ti * (cell_h + 6)
                        for si in range(16):
                            x = grid_left + si * (cell_w + cell_gap)
                            if pygame.Rect(x, y, cell_w, cell_h).collidepoint(mx, my):
                                grid[ti][si] = 0 if grid[ti][si] else 1

        # ステップ進行＆リアルタイム再生
        if playing:
            steps_per_sec = (bpm / 60.0) * 4.0
            step_pos_float = (step_pos_float + dt * steps_per_sec) % 16.0
            cur_step = int(step_pos_float) % 16
            if cur_step != last_step_fired:
                last_step_fired = cur_step
                for ti in range(4):
                    if track_enabled[ti] and grid[ti][cur_step]:
                        vname = VOICE_BANK[TRACK_NAMES[ti]][voice_idx[ti]]
                        ch = pygame.mixer.find_channel(True)
                        if ch:
                            ch.set_volume(0.85 if ti == 0 else 0.72)
                            ch.play(sounds[(ti, vname)])
                        step_flash[ti] = 1.0
        else:
            last_step_fired = -1

        for ti in range(4):
            step_flash[ti] = max(0.0, step_flash[ti] - dt * 5.0)

        # --- 描画 ---
        screen.fill(BG_COLOR)

        title_surf = font_title.render("TECHNO DRUMS", True, TEXT_COLOR)
        screen.blit(title_surf, (WIDTH // 2 - title_surf.get_width() // 2, 14))

        pygame.draw.rect(screen, PANEL_COLOR, bpm_minus_rect, border_radius=6)
        pygame.draw.rect(screen, PANEL_COLOR, bpm_plus_rect, border_radius=6)
        screen.blit(font_bpm.render("-", True, TEXT_COLOR), (bpm_minus_rect.x + 12, bpm_minus_rect.y + 1))
        screen.blit(font_bpm.render("+", True, TEXT_COLOR), (bpm_plus_rect.x + 10, bpm_plus_rect.y + 1))

        bpm_surf = font_bpm.render(f"{bpm:.0f} BPM", True, (180, 195, 220))
        screen.blit(bpm_surf, (320 - bpm_surf.get_width() // 2, 70))

        play_col = (46, 130, 95) if playing else (85, 55, 65)
        pygame.draw.rect(screen, play_col, play_rect, border_radius=6)
        p_txt = font_ui.render("PLAYING (SPACE)" if playing else "PAUSED (SPACE)", True, TEXT_COLOR)
        screen.blit(p_txt, (play_rect.centerx - p_txt.get_width() // 2, play_rect.centery - p_txt.get_height() // 2))

        for rect, name in tab_rects:
            is_act = name == active_preset
            pygame.draw.rect(screen, (36, 46, 68) if is_act else PANEL_COLOR, rect, border_radius=5)
            if is_act:
                pygame.draw.rect(screen, (110, 175, 255), rect, width=1, border_radius=5)
            t_surf = font_ui.render(name, True, TEXT_COLOR if is_act else MUTED_COLOR)
            screen.blit(t_surf, (rect.centerx - t_surf.get_width() // 2, rect.centery - t_surf.get_height() // 2))

        # 円形ポリゴン
        cx, cy = circle_center
        pts = []
        for si in range(16):
            ang = -math.pi / 2.0 + (2.0 * math.pi * si / 16.0)
            px = int(cx + math.cos(ang) * circle_radius)
            py = int(cy + math.sin(ang) * circle_radius)
            pts.append((px, py))

            lx = int(cx + math.cos(ang) * (circle_radius + 24))
            ly = int(cy + math.sin(ang) * (circle_radius + 24))
            lbl = font_small.render(CIRCLE_LABELS[si], True, MUTED_COLOR)
            screen.blit(lbl, (lx - lbl.get_width() // 2, ly - lbl.get_height() // 2))

        pygame.draw.circle(screen, (28, 34, 48), (cx, cy), circle_radius, 1)

        cur_step = int(step_pos_float) % 16
        for ti in range(4):
            if not track_enabled[ti]:
                continue
            active_pts = [pts[si] for si in range(16) if grid[ti][si]]
            col = TRACK_COLORS[ti]
            if len(active_pts) >= 2:
                for i in range(len(active_pts)):
                    p1 = active_pts[i]
                    p2 = active_pts[(i + 1) % len(active_pts)]
                    draw_glow_line(screen, col, p1, p2, width=2, glow_alpha=36)
            for si in range(16):
                if grid[ti][si]:
                    r = 9 if si == cur_step else 6
                    draw_glow_circle(screen, col, pts[si], r, glow_alpha=85 if si == cur_step else 40)

        # 回転針
        needle_ang = -math.pi / 2.0 + (2.0 * math.pi * (step_pos_float / 16.0))
        nx = int(cx + math.cos(needle_ang) * (circle_radius - 6))
        ny = int(cy + math.sin(needle_ang) * (circle_radius - 6))
        draw_glow_line(screen, (240, 245, 255), (cx, cy), (nx, ny), width=2, glow_alpha=50)
        pygame.draw.circle(screen, (220, 230, 245), (cx, cy), 5)

        # ステップラベル
        for si in range(16):
            x = grid_left + si * (cell_w + cell_gap)
            lbl = font_small.render(STEP_LABELS[si], True, TEXT_COLOR if si == cur_step else MUTED_COLOR)
            screen.blit(lbl, (x + cell_w // 2 - lbl.get_width() // 2, grid_top - 22))

        # 縦ハイライトバー
        bar_x = grid_left + cur_step * (cell_w + cell_gap)
        bar_h = 4 * (cell_h + 6) - 6
        bar_surf = pygame.Surface((cell_w, bar_h), pygame.SRCALPHA)
        bar_surf.fill((255, 255, 255, 34))
        screen.blit(bar_surf, (bar_x, grid_top))

        # 4トラックグリッド＆MUTE/音色ボタン
        for ti in range(4):
            y = grid_top + ti * (cell_h + 6)
            col = TRACK_COLORS[ti]
            en = track_enabled[ti]

            m_rect = mute_rects[ti]
            pygame.draw.rect(screen, col if en else (35, 40, 52), m_rect, border_radius=4)
            m_txt = font_small.render("ON" if en else "MUTE", True, BG_COLOR if en else MUTED_COLOR)
            screen.blit(m_txt, (m_rect.centerx - m_txt.get_width() // 2, m_rect.centery - m_txt.get_height() // 2))

            v_rect = voice_rects[ti]
            pygame.draw.rect(screen, PANEL_COLOR, v_rect, border_radius=4)
            pygame.draw.rect(screen, (75, 88, 112), v_rect, width=1, border_radius=4)
            v_txt = font_small.render(f"V{voice_idx[ti] + 1}", True, TEXT_COLOR)
            screen.blit(v_txt, (v_rect.centerx - v_txt.get_width() // 2, v_rect.centery - v_txt.get_height() // 2))

            for si in range(16):
                x = grid_left + si * (cell_w + cell_gap)
                rect = pygame.Rect(x, y, cell_w, cell_h)
                on = bool(grid[ti][si])
                if on and en:
                    fill = col if si != cur_step else (255, 255, 255)
                elif on:
                    fill = (55, 62, 76)
                else:
                    fill = (20, 25, 35)
                pygame.draw.rect(screen, fill, rect, border_radius=4)
                pygame.draw.rect(screen, (48, 56, 72), rect, width=1, border_radius=4)

        footer = font_small.render(
            "Click grid: toggle step | ON/MUTE: track toggle | V1-V3: voice (or samples/<track>/<voice>.wav) | Up/Down: BPM",
            True,
            MUTED_COLOR,
        )
        screen.blit(footer, (WIDTH // 2 - footer.get_width() // 2, HEIGHT - 34))

        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()
    sys.exit(0)


if __name__ == "__main__":
    main()
