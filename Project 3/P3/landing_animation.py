"""Render simulated flights at fixed Sarsa training checkpoints."""

from pathlib import Path
from statistics import mean

from PIL import Image, ImageDraw, ImageFont

from sarsa import GENTLE_SPEED, Replay
from vertical_sim import CEILING


SIZE = (1040, 676)
BACKGROUND = "#101a29"
PANEL = "#19283c"
GRID = "#34475e"
WHITE = "#f4f7fc"
MUTED = "#bdcce0"
COLORS = ("#75c8f2", "#ffae75")
NAMES = ("Small penalty", "Large penalty")
GREEN = "#92e4b3"
RED = "#ffafba"


def font(size: int, *, bold: bool = False):
    for name in ("segoeuib.ttf" if bold else "segoeui.ttf", "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def flight_panel(draw, left: int, name: str, weight: float, color: str,
                 replay: Replay, frame: int, fonts) -> None:
    small, normal, heading, number, _ = fonts
    draw.rounded_rectangle((left, 132, left + 484, 444), radius=13, fill=PANEL)
    draw.text((left + 19, 146), f"{name}  {weight:g}", fill=color, font=heading)

    top, ground = 204, 412
    for altitude in (0, 2, 4, 6, 8, 10):
        y = round(ground - altitude * (ground - top) / CEILING)
        draw.line((left + 58, y, left + 214, y), fill=GRID)
        draw.text((left + 49, y), f"{altitude} m", fill=MUTED, font=small, anchor="rm")
    draw.line((left + 58, ground, left + 214, ground), fill=MUTED, width=2)
    draw.rectangle((left + 108, ground, left + 164, ground + 4), fill=color)
    draw.text((left + 136, ground + 8), "LANDING PAD", fill=MUTED, font=small, anchor="mt")

    sample = replay.samples[min(frame, len(replay.samples) - 1)]
    finished = frame >= len(replay.samples) - 1
    skid_y = round(ground - sample.height * (ground - top) / CEILING)
    x = left + 136
    draw.line((x - 20, skid_y - 15, x + 20, skid_y - 15), fill=color, width=3)
    for propeller_x in (x - 20, x + 20):
        draw.ellipse((propeller_x - 8, skid_y - 21, propeller_x + 8, skid_y - 17), fill=color)
    draw.rounded_rectangle((x - 13, skid_y - 18, x + 13, skid_y - 7), radius=4, fill=color)
    draw.line((x - 6, skid_y - 7, x - 9, skid_y), fill=color, width=2)
    draw.line((x + 6, skid_y - 7, x + 9, skid_y), fill=color, width=2)
    draw.line((x - 12, skid_y, x + 12, skid_y), fill=color, width=2)

    info = left + 239
    status, status_color = "In flight", color
    label, displayed_speed = "Vertical velocity", f"{sample.velocity:+.2f} m/s"
    if finished and replay.trial.speed is not None:
        gentle = replay.trial.speed <= GENTLE_SPEED
        status = "Gentle touchdown" if gentle else "Hard touchdown"
        status_color = GREEN if gentle else RED
        label, displayed_speed = "Touchdown speed", f"{replay.trial.speed:.2f} m/s"
    elif finished:
        status = "Ceiling contact" if replay.trial.outcome == "ceiling" else "Time limit reached"
        status_color = RED
    draw.rounded_rectangle((info, 193, left + 460, 229), radius=7, fill=BACKGROUND)
    draw.text((info + 12, 201), status, fill=status_color, font=normal)
    draw.text((info, 246), "Altitude", fill=MUTED, font=small)
    draw.text((info, 263), f"{sample.height:.2f} m", fill=WHITE, font=number)
    draw.text((info, 305), label, fill=MUTED, font=small)
    draw.text((info, 322), displayed_speed, fill=WHITE, font=number)
    draw.text((info, 363), "Time since release", fill=MUTED, font=small)
    draw.text((info, 380), f"{sample.seconds:.2f} s", fill=WHITE, font=number)


def learning_panel(draw, episode: int, final_episode: int, rates, fonts) -> None:
    small, normal, heading, _, _ = fonts
    draw.rounded_rectangle((30, 457, 1010, 650), radius=13, fill=PANEL)
    draw.text((49, 467), "Gentle landings during training", fill=WHITE, font=heading)
    draw.text((49, 495), f"Mean across training seeds  |  Touchdown at {GENTLE_SPEED:g} m/s or less",
              fill=MUTED, font=small)
    left, top, right, bottom = 102, 525, 770, 613

    def point(checkpoint: int, rate: float) -> tuple[int, int]:
        return (round(left + (right - left) * checkpoint / final_episode),
                round(bottom - (bottom - top) * rate))

    for percentage in (0, 50, 100):
        _, y = point(0, percentage / 100)
        draw.line((left, y, right, y), fill=GRID)
        draw.text((left - 10, y), f"{percentage}%", fill=MUTED, font=small, anchor="rm")
    ticks = [(0, "lt"), (final_episode, "rt")]
    if final_episode > 1:
        ticks.insert(1, (final_episode // 2, "mt"))
    for value, anchor in ticks:
        x, _ = point(value, 0)
        label = f"{value:,}" + (" episodes" if value == final_episode else "")
        draw.text((x, bottom + 8), label, fill=MUTED, font=small, anchor=anchor)

    checkpoint_x, _ = point(episode, 0)
    draw.line((checkpoint_x, top, checkpoint_x, bottom), fill=MUTED)
    for i, (condition, color, name) in enumerate(zip(rates, COLORS, NAMES)):
        points = [point(n, rate) for n, rate in condition.items() if n <= episode]
        if len(points) > 1:
            draw.line(points, fill=color, width=3)
        x, y = points[-1]
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color, outline=PANEL)
        label_y = 548 + i * 31
        draw.line((805, label_y + 10, 826, label_y + 10), fill=color, width=3)
        draw.text((836, label_y), f"{name}  {condition[episode]:.1%}", fill=color, font=normal)


def render_frame(episode, final_episode, flights, weights, frame, rates, start, seed, fonts):
    _, normal, _, _, title = fonts
    image = Image.new("RGB", SIZE, BACKGROUND)
    draw = ImageDraw.Draw(image)
    draw.text((30, 18), "Learning to land gently", fill=WHITE, font=title)
    draw.text((30, 70), f"Greedy replay  |  Same {start[0]:g} m start at every checkpoint  |  Seed {seed}",
              fill=MUTED, font=normal)
    draw.text((1010, 71), f"{episode:,} / {final_episode:,} episodes", fill=WHITE, font=normal, anchor="ra")
    draw.rounded_rectangle((30, 108, 1010, 115), radius=3, fill=GRID)
    if episode:
        draw.rounded_rectangle((30, 108, 30 + round(980 * episode / final_episode), 115), radius=3, fill=GREEN)
    for left, name, weight, color in zip((30, 526), NAMES, weights, COLORS):
        flight_panel(draw, left, name, weight, color, flights[weight], frame, fonts)
    learning_panel(draw, episode, final_episode, rates, fonts)
    return image


def save_animation(output: Path, replays, checkpoints, weights, start, seed) -> None:
    episodes = sorted({row["episodes"] for row in checkpoints})
    rates = [
        {episode: mean(row["gentle_rate"] for row in checkpoints
                       if row["penalty"] == weight and row["episodes"] == episode)
         for episode in episodes}
        for weight in weights
    ]
    fonts = (font(13), font(17), font(21, bold=True), font(25, bold=True), font(36, bold=True))
    frames, durations = [], []
    for episode, flights in sorted(replays.items()):
        length = max(len(replay.samples) for replay in flights.values())
        for frame in range(length):
            image = render_frame(episode, episodes[-1], flights, weights, frame, rates, start, seed, fonts)
            frames.append(image.convert("P", palette=Image.Palette.ADAPTIVE, colors=96))
            durations.append(1400 if frame == length - 1 else 460 if frame == 0 else 90)
    image.save(output / "landing_replay_final.png")
    frames[0].save(output / "landing_training.gif", save_all=True, append_images=frames[1:],
                   duration=durations, loop=0, disposal=2, optimize=False)
