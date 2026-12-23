"""Levels: a terrain and a goal, both fixed by one integer seed.

Each terrain is a function of (x, y), so the same shape gives the physics grid and,
in scenery.py, the landscape drawn beyond it. The physics grid is (N, N) heights in
metres, row = y and column = x, centred on the start.
"""
import numpy as np

HALF, CELL = 3.0, 0.025           # arena half-width and grid spacing, metres
N = round(2 * HALF / CELL) + 1
TEST_START = 1_000_000            # test seeds live above this, training seeds below


BIOMES = ("dunes", "basalt", "craters", "terraces")


def split(n_train=8, n_test=100):
    """Training and test seeds. Training sets are nested: split(4) is inside split(8)."""
    if n_train > TEST_START:
        raise ValueError(f"n_train must be at most {TEST_START}")
    return list(range(n_train)), list(range(TEST_START, TEST_START + n_test))


def biome(seed):
    """Biomes take turns, so every training set of four or more has all of them."""
    return BIOMES[seed % len(BIOMES)]


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def make_noise(rng, size=64):
    """Smooth random function of (x, y) in 0..1, with features about 1 unit wide."""
    table = rng.random((size, size))

    def noise(x, y):
        i, j = np.floor(x).astype(int), np.floor(y).astype(int)
        u, v = smoothstep(0, 1, x - i), smoothstep(0, 1, y - j)
        at = lambda di, dj: table[(j + dj) % size, (i + di) % size]
        return (at(0, 0) * (1 - u) + at(1, 0) * u) * (1 - v) + (at(0, 1) * (1 - u) + at(1, 1) * u) * v
    return noise


def _dunes(rng, noise, swell):
    """Wind-blown ridges with sharp, wandering crests."""
    angle, spacing, height = rng.uniform(0, np.pi), rng.uniform(0.9, 1.3), rng.uniform(0.07, 0.13)

    def f(x, y):
        along = np.cos(angle) * x + np.sin(angle) * y + 0.9 * noise(x * 0.8, y * 0.8)
        crest = 1 - np.abs(np.sin(np.pi * along / spacing))
        return swell(x, y) + height * crest ** 1.4 * (0.45 + 0.55 * noise(x * 0.6 + 20, y * 0.6))
    return f


def hex_cell(x, y, width):
    """Centre of the hexagon holding each point, distance to its nearest edge, and the
    centre of the hexagon across that edge."""
    row = width * np.sqrt(3) / 2
    best = None
    for shift in (0, 1):  # a hexagonal grid is two interleaved rectangular ones
        cy = (2 * np.round((y / row - shift) / 2) + shift) * row
        cx = (np.round(x / width - shift / 2) + shift / 2) * width
        d = np.hypot(x - cx, y - cy)
        if best is None:
            best = cx, cy, d
        else:
            near = d < best[2]
            best = np.where(near, cx, best[0]), np.where(near, cy, best[1]), np.minimum(d, best[2])
    cx, cy, _ = best
    # The nearest edge faces the neighbour in one of six directions.
    turn = np.round(np.arctan2(y - cy, x - cx) / (np.pi / 3)) * (np.pi / 3)
    nx, ny = np.cos(turn), np.sin(turn)
    edge = width / 2 - (x - cx) * nx - (y - cy) * ny
    return cx, cy, edge, cx + width * nx, cy + width * ny


def _basalt(rng, noise, swell):
    """Hexagonal stone columns, each cut off at its own height."""
    width, height = rng.uniform(0.30, 0.42), rng.uniform(0.04, 0.08)

    def f(x, y):
        cx, cy, edge, ox, oy = hex_cell(x, y, width)
        top = lambda a, b: swell(a, b) + height * noise(a * 7.3 + 0.5, b * 7.3 + 0.5)
        own = 0.5 + 0.5 * smoothstep(0, 0.03, edge)  # worn edges: a 6 cm ramp between tops
        return own * top(cx, cy) + (1 - own) * top(ox, oy)
    f.hex_width = width
    return f


def _craters(rng, noise, swell):
    """Overlapping bowls with raised rims."""
    depth = rng.uniform(0.07, 0.11)
    scales = []
    for cell in (1.6, 0.75):
        scales.append((cell, rng.random((32, 32, 3))))

    def f(x, y):
        h = swell(x, y) + 0.015 * noise(x * 5, y * 5)
        for cell, table in scales:
            i, j = np.floor(x / cell).astype(int), np.floor(y / cell).astype(int)
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    jx, jy, size = np.moveaxis(table[(j + dj) % 32, (i + di) % 32], -1, 0)
                    radius = cell * (0.2 + 0.25 * size)
                    r = np.hypot(x - (i + di + jx) * cell, y - (j + dj + jy) * cell) / radius
                    bowl = np.where(r < 1, r * r - 0.75, 0.25 * np.exp(-((r - 1) / 0.25) ** 2))
                    h = h + depth * (cell / 1.6) ** 0.8 * bowl * ((r < 2) & (size > 0.3))
        return h
    return f


def _terraces(rng, noise, swell):
    """Smooth hills cut into flat ledges that follow the contours."""
    ledge, relief = rng.uniform(0.035, 0.06), rng.uniform(0.22, 0.34)

    def f(x, y):
        level = (swell(x, y) + relief * noise(x * 0.55 + 9, y * 0.55)) / ledge
        base = np.floor(level)
        return ledge * (base + smoothstep(0.80, 1.0, level - base))
    return f


SHAPES = {"dunes": _dunes, "basalt": _basalt, "craters": _craters, "terraces": _terraces}


def make_shape(seed):
    """Return (height function, goal direction as an angle)."""
    rng = np.random.default_rng(seed)
    noise = make_noise(rng)
    lift = rng.uniform(0.10, 0.22)
    swell = lambda x, y: lift * noise(x * 0.4 + 31, y * 0.4 + 7)  # broad, gentle rise and fall
    raw = SHAPES[biome(seed)](rng, noise, swell)
    start = raw(np.zeros(1), np.zeros(1))[0]

    def flat_start(x, y):
        return start + (raw(x, y) - start) * smoothstep(0.42, 0.85, np.hypot(x, y))
    axis = np.linspace(-HALF, HALF, N)
    lowest = flat_start(*np.meshgrid(axis, axis)).min()

    def height(x, y):
        return flat_start(x, y) - lowest
    height.hex_width = getattr(raw, "hex_width", None)  # lets scenery.py draw the joints
    return height, rng.uniform(0, 2 * np.pi)


def make_level(seed, goal_dist=1.5):
    """Return (heights, goal_xy)."""
    height, angle = make_shape(seed)
    axis = np.linspace(-HALF, HALF, N)
    return height(*np.meshgrid(axis, axis)), goal_dist * np.array([np.cos(angle), np.sin(angle)])


def ground_height(heights, x, y, level=()):
    """Height at the nearest grid point. Points outside the arena read its edge.
    With a stack of terrains, `level` picks one for each point."""
    col = np.clip(np.rint((np.asarray(x) + HALF) / CELL), 0, N - 1).astype(int)
    row = np.clip(np.rint((np.asarray(y) + HALF) / CELL), 0, N - 1).astype(int)
    return heights[(*level, row, col)]
