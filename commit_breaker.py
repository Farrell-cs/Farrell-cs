from __future__ import annotations

import argparse
from datetime import date, timedelta
from html.parser import HTMLParser
import math
import sys
from urllib.request import Request, urlopen

WIDTH, HEIGHT = 776, 192
PLAY_X, PLAY_Y, PLAY_W, PLAY_H = 12, 12, 752, 168
GRID_X, GRID_Y = PLAY_X + 6, PLAY_Y + 8
CELL, GAP = 11, 3
PITCH = CELL + GAP
PADDLE_W, PADDLE_H, PADDLE_Y = 72, 8, 164
BALL_R = 4
BALL_SPEED = 320.0
PADDLE_SPEED = 580.0

LEVEL_COLORS = {
    0: "#161b22",
    1: "#0e4429",
    2: "#006d32",
    3: "#26a641",
    4: "#39d353",
}


class ContributionParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.days: list[tuple[date, int]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "td":
            return
        attr_map = dict(attrs)
        day_str = attr_map.get("data-date")
        level_str = attr_map.get("data-level")
        if day_str and level_str is not None and level_str.isdigit():
            self.days.append((date.fromisoformat(day_str), int(level_str)))


def fetch_contributions(username: str) -> list[tuple[date, int]]:
    # shortcut: scrapes GitHub's public contributions HTML fragment; switch to GraphQL with GITHUB_TOKEN if markup changes.
    url = f"https://github.com/users/{username}/contributions"
    req = Request(url, headers={"User-Agent": "commit-breaker/1.0"})
    with urlopen(req, timeout=15) as resp:
        html = resp.read().decode("utf-8", errors="replace")
    parser = ContributionParser()
    parser.feed(html)
    if not parser.days:
        raise RuntimeError(f"No contribution cells found for user '{username}'.")
    return sorted(parser.days, key=lambda item: item[0])


def build_grid(days: list[tuple[date, int]]) -> tuple[int, dict[tuple[int, int], int]]:
    if not days:
        return 53, {}
    first = days[0][0]
    sunday = first - timedelta(days=(first.weekday() + 1) % 7)
    grid: dict[tuple[int, int], int] = {}
    max_col = 0
    for day, level in days:
        col = (day - sunday).days // 7
        row = (day.weekday() + 1) % 7
        grid[(col, row)] = max(0, min(4, level))
        if col > max_col:
            max_col = col
    if max_col >= 53:
        shift = max_col - 52
        grid = {(c - shift, r): lvl for (c, r), lvl in grid.items() if c >= shift}
        max_col = 52
    return max_col + 1, grid


def brick_rect(col: int, row: int) -> tuple[float, float, float, float]:
    x = GRID_X + col * PITCH
    y = GRID_Y + row * PITCH
    return x, y, x + CELL, y + CELL


def predict_landing_x(bx: float, by: float, vx: float, vy: float) -> float:
    if vy <= 1e-6:
        return bx
    time_to_paddle = (PADDLE_Y - BALL_R - by) / vy
    if time_to_paddle <= 0:
        return bx
    min_x = PLAY_X + BALL_R
    max_x = PLAY_X + PLAY_W - BALL_R
    span = max_x - min_x
    raw = (bx - min_x) + vx * time_to_paddle
    cycle = raw % (2 * span)
    return min_x + (cycle if cycle <= span else 2 * span - cycle)


def pick_target_x(bricks: set[tuple[int, int]], land_x: float) -> float:
    if not bricks:
        return PLAY_X + PLAY_W / 2
    target = min(
        bricks,
        key=lambda c: (-c[1], abs((GRID_X + c[0] * PITCH + CELL / 2) - land_x)),
    )
    return GRID_X + target[0] * PITCH + CELL / 2


def simulate_game(
    grid: dict[tuple[int, int], int],
    max_duration: float = 35.0,
) -> tuple[float, list[tuple[float, float, float]], list[tuple[float, float]], dict[tuple[int, int], float]]:
    bricks = {pos for pos, level in grid.items() if level > 0}
    dt = 0.01
    t = 0.0

    px = PLAY_X + (PLAY_W - PADDLE_W) / 2
    bx = px + PADDLE_W / 2
    by = PADDLE_Y - BALL_R - 1.0
    angle = -math.radians(60)
    vx = BALL_SPEED * math.cos(angle)
    vy = BALL_SPEED * math.sin(angle)

    ball_frames: list[tuple[float, float, float]] = [(0.0, bx, by)]
    paddle_frames: list[tuple[float, float]] = [(0.0, px)]
    hit_times: dict[tuple[int, int], float] = {}
    last_paddle_sample = 0.0

    min_x, max_x = PLAY_X + BALL_R, PLAY_X + PLAY_W - BALL_R
    min_y = PLAY_Y + BALL_R
    p_min_x, p_max_x = PLAY_X + 4, PLAY_X + PLAY_W - PADDLE_W - 4
    demo_limit = min(max_duration, 10.0) if not bricks else max_duration

    while t < demo_limit and (bricks or not grid or t < 10.0):
        if not bricks and any(level > 0 for level in grid.values()):
            break

        if vy > 0:
            land_x = predict_landing_x(bx, by, vx, vy)
            target_x = pick_target_x(bricks, land_x)
            aim_offset = max(-1.0, min(1.0, (target_x - land_x) / 200.0)) * (PADDLE_W * 0.34)
            desired_px = land_x - PADDLE_W / 2 - aim_offset
        else:
            desired_px = bx - PADDLE_W / 2
        desired_px = max(p_min_x, min(p_max_x, desired_px))

        delta_p = desired_px - px
        max_step = PADDLE_SPEED * dt
        if abs(delta_p) > max_step:
            px += math.copysign(max_step, delta_p)
        else:
            px = desired_px

        bx += vx * dt
        by += vy * dt
        t += dt
        bounced = False

        if bx <= min_x:
            bx, vx, bounced = min_x, abs(vx), True
        elif bx >= max_x:
            bx, vx, bounced = max_x, -abs(vx), True

        if by <= min_y:
            by, vy, bounced = min_y, abs(vy), True

        if vy > 0 and by >= PADDLE_Y - BALL_R:
            by = PADDLE_Y - BALL_R
            offset = (bx - (px + PADDLE_W / 2)) / (PADDLE_W / 2)
            offset = max(-0.85, min(0.85, offset))
            bounce_angle = math.radians(offset * 58)
            vx = BALL_SPEED * math.sin(bounce_angle)
            vy = -BALL_SPEED * math.cos(bounce_angle)
            bounced = True

        for pos in tuple(bricks):
            x0, y0, x1, y1 = brick_rect(*pos)
            if bx + BALL_R >= x0 and bx - BALL_R <= x1 and by + BALL_R >= y0 and by - BALL_R <= y1:
                overlap_x = min(bx + BALL_R - x0, x1 - (bx - BALL_R))
                overlap_y = min(by + BALL_R - y0, y1 - (by - BALL_R))
                if overlap_x < overlap_y:
                    vx = -vx
                else:
                    vy = -vy
                bricks.remove(pos)
                hit_times[pos] = t
                bounced = True
                break

        if bounced:
            ball_frames.append((t, bx, by))
            paddle_frames.append((t, px))
            last_paddle_sample = t
        elif t - last_paddle_sample >= 0.25:
            paddle_frames.append((t, px))
            last_paddle_sample = t

    ball_frames.append((t, bx, by))
    paddle_frames.append((t, px))
    total_duration = round(t + 1.5, 2)
    return total_duration, ball_frames, paddle_frames, hit_times


def pct(t: float, total: float) -> str:
    return f"{min(100.0, max(0.0, (t / total) * 100.0)):.2f}%"


def render_svg(
    username: str,
    cols: int,
    grid: dict[tuple[int, int], int],
    duration: float,
    ball_frames: list[tuple[float, float, float]],
    paddle_frames: list[tuple[float, float]],
    hit_times: dict[tuple[int, int], float],
) -> str:
    ball_stops = [
        f"{pct(t, duration)}{{transform:translate({x - BALL_R:.1f}px,{y - BALL_R:.1f}px)}}"
        for t, x, y in ball_frames
    ]
    last_bx, last_by = ball_frames[-1][1], ball_frames[-1][2]
    ball_stops.append(f"100%{{transform:translate({last_bx - BALL_R:.1f}px,{last_by - BALL_R:.1f}px)}}")

    paddle_stops = [
        f"{pct(t, duration)}{{transform:translate({x:.1f}px,0px)}}"
        for t, x in paddle_frames
    ]
    paddle_stops.append(f"100%{{transform:translate({paddle_frames[-1][1]:.1f}px,0px)}}")

    css_lines = [
        f".ball{{animation:ball {duration:.2f}s linear infinite}}",
        f".t1{{animation:ball {duration:.2f}s linear 0.03s infinite backwards;opacity:.45}}",
        f".t2{{animation:ball {duration:.2f}s linear 0.06s infinite backwards;opacity:.24}}",
        f".t3{{animation:ball {duration:.2f}s linear 0.09s infinite backwards;opacity:.12}}",
        f".paddle{{animation:paddle {duration:.2f}s linear infinite}}",
        f"@keyframes ball{{{''.join(ball_stops)}}}",
        f"@keyframes paddle{{{''.join(paddle_stops)}}}",
    ]

    slots_svg: list[str] = []
    bricks_svg: list[str] = []
    reset_pct = pct(max(0.0, duration - 0.5), duration)

    for col in range(min(cols, 53)):
        for row in range(7):
            x, y, _, _ = brick_rect(col, row)
            slots_svg.append(
                f'<rect x="{x}" y="{y}" width="{CELL}" height="{CELL}" rx="2" '
                f'fill="{LEVEL_COLORS[0]}" stroke="#21262d" stroke-width="0.8"/>'
            )
            level = grid.get((col, row), 0)
            if level <= 0:
                continue
            color = LEVEL_COLORS[level]
            hit_t = hit_times.get((col, row))
            if hit_t is not None:
                cls = f"b{col}_{row}"
                p_hit = pct(hit_t, duration)
                p_flash = pct(min(duration - 0.55, hit_t + 0.10), duration)
                p_gone = pct(min(duration - 0.52, hit_t + 0.18), duration)
                css_lines.append(
                    f".{cls}{{animation:{cls} {duration:.2f}s linear infinite}}"
                    f"@keyframes {cls}{{0%,{p_hit}{{opacity:1;fill:{color}}}"
                    f"{p_flash}{{opacity:1;fill:#ffffff}}"
                    f"{p_gone},{reset_pct}{{opacity:0}}"
                    f"100%{{opacity:1;fill:{color}}}}}"
                )
                bricks_svg.append(
                    f'<rect class="{cls}" x="{x}" y="{y}" width="{CELL}" height="{CELL}" rx="2" '
                    f'fill="{color}" stroke="#ffffff" stroke-opacity="0.14" stroke-width="0.8"/>'
                )
            else:
                bricks_svg.append(
                    f'<rect x="{x}" y="{y}" width="{CELL}" height="{CELL}" rx="2" '
                    f'fill="{color}" stroke="#ffffff" stroke-opacity="0.14" stroke-width="0.8"/>'
                )

    safe_user = username.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    style_block = "\n".join(css_lines)
    rail_y = PADDLE_Y + PADDLE_H // 2

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" width="{WIDTH}" height="{HEIGHT}" role="img" aria-label="Commit Breaker heatmap game for {safe_user}">
<style><![CDATA[
{style_block}
]]></style>
<defs>
  <pattern id="scanlines" width="4" height="4" patternUnits="userSpaceOnUse">
    <rect width="4" height="2" fill="#000000" fill-opacity="0.10"/>
  </pattern>
</defs>
<rect width="{WIDTH}" height="{HEIGHT}" rx="10" fill="#0d1117" stroke="#30363d" stroke-width="1.5"/>
<rect x="{PLAY_X}" y="{PLAY_Y}" width="{PLAY_W}" height="{PLAY_H}" rx="6" fill="#090d13" stroke="#21262d"/>
<line x1="{PLAY_X + 10}" y1="{rail_y}" x2="{PLAY_X + PLAY_W - 10}" y2="{rail_y}" stroke="#1f2732" stroke-width="1.5" stroke-dasharray="4 6"/>
<g>{''.join(slots_svg)}</g>
<g>{''.join(bricks_svg)}</g>
<g transform="translate(0,{PADDLE_Y})">
  <g class="paddle">
    <rect x="-4" y="3" width="{PADDLE_W + 8}" height="7" rx="4" fill="#58a6ff" fill-opacity="0.22"/>
    <rect x="0" y="0" width="{PADDLE_W}" height="{PADDLE_H}" rx="4" fill="#58a6ff"/>
    <rect x="4" y="1.5" width="{PADDLE_W - 8}" height="2.5" rx="1.2" fill="#a5d6ff"/>
  </g>
</g>
<rect class="t3" x="1" y="1" width="6" height="6" rx="1.5" fill="#ff7b72"/>
<rect class="t2" x="1" y="1" width="6" height="6" rx="1.5" fill="#ff7b72"/>
<rect class="t1" x="0.5" y="0.5" width="7" height="7" rx="1.8" fill="#ff7b72"/>
<g class="ball">
  <rect x="0" y="0" width="{BALL_R * 2}" height="{BALL_R * 2}" rx="2" fill="#ff7b72"/>
  <rect x="1.5" y="1.5" width="3" height="3" rx="0.8" fill="#ffdcd7"/>
</g>
<rect x="{PLAY_X}" y="{PLAY_Y}" width="{PLAY_W}" height="{PLAY_H}" rx="6" fill="url(#scanlines)" pointer-events="none"/>
</svg>
"""


def run_self_check() -> None:
    sample_html = "".join(
        f'<td data-date="{(date(2026, 1, 4) + timedelta(days=i)).isoformat()}" '
        f'data-level="{(i % 5) if i % 3 == 0 else 0}"></td>'
        for i in range(53 * 7)
    )
    parser = ContributionParser()
    parser.feed(sample_html)
    assert len(parser.days) == 371
    cols, grid = build_grid(parser.days)
    assert cols == 53 and len(grid) == 371
    duration, ball_frames, paddle_frames, hit_times = simulate_game(grid, max_duration=20.0)
    assert duration > 1.5 and len(ball_frames) > 5 and len(paddle_frames) > 5
    assert len(hit_times) > 10
    svg = render_svg("Farrell-cs", cols, grid, duration, ball_frames, paddle_frames, hit_times)
    assert svg.startswith("<svg ") and "COMMIT BREAKER" not in svg and "@keyframes ball" in svg

    cols_54, grid_54 = build_grid(
        [(date(2025, 1, 1) + timedelta(days=i), 1) for i in range(375)]
    )
    assert cols_54 == 53 and all(0 <= c < 53 for c, _ in grid_54)

    empty_duration, empty_ball, _, empty_hits = simulate_game({}, max_duration=5.0)
    assert empty_duration > 1.5 and len(empty_ball) >= 2 and not empty_hits


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate a retro Breakout SVG from a GitHub heatmap.")
    ap.add_argument("--user", default="Farrell-cs", help="GitHub username")
    ap.add_argument("--out", default="commit-breaker.svg", help="Output SVG path")
    ap.add_argument("--duration", type=float, default=35.0, help="Max game loop duration in seconds")
    ap.add_argument("--test", action="store_true", help="Run built-in self-check and exit")
    args = ap.parse_args()

    if args.test:
        run_self_check()
        print("Self-check passed.")
        return 0

    days = fetch_contributions(args.user)
    cols, grid = build_grid(days)
    duration, ball_frames, paddle_frames, hit_times = simulate_game(grid, max_duration=args.duration)
    svg = render_svg(args.user, cols, grid, duration, ball_frames, paddle_frames, hit_times)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(svg)
    print(f"Wrote {args.out} ({len(hit_times)}/{sum(v > 0 for v in grid.values())} bricks cleared in {duration:.1f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
