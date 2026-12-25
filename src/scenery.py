"""Dress a level for the camera: painted ground, sky, sun, horizon, grass and rocks.

Only drawing happens here. Nothing added collides with anything, so a dressed level
moves exactly like the plain one used in training (tests/test_scenery.py checks this).
"""
import mujoco
import numpy as np
from mujoco import mjrf
from mujoco.rendering.filament.model_scene import ModelScene
from mujoco.rendering.filament.renderer import Renderer, View

from terrain import CELL, HALF, biome, hex_cell, make_noise, smoothstep

rgb = lambda text: np.array([int(text[i:i + 2], 16) for i in (0, 2, 4)]) / 255

# ground: colours from low to high. steep: colour of slopes. sun: direction it shines from.
LOOKS = {
    "dunes": dict(ground=("8a3f2b", "c96f3f", "eba765", "f8d9a0"), steep="a34e30",
                  zenith="2f4a78", horizon="ffb988", sun=(-0.75, -0.6, 0.42), sunlight="ffd2a0",
                  fill="7f8fc0", mountains=5.0, rocks="9a5238", ripples=True),
    "basalt": dict(ground=("2b3a42", "46606a", "6d8f8c", "a9c2ae"), steep="202a31",
                   zenith="5f8fa6", horizon="c9dfdc", sun=(0.5, -0.75, 0.6), sunlight="fff0d6",
                   fill="9cc0cc", mountains=7.0, rocks="33434a"),
    "craters": dict(ground=("4d4a63", "7d7893", "aea8bd", "e4dfe6"), steep="6b6580",
                    zenith="05060f", horizon="2a2950", sun=(-0.85, -0.35, 0.36), sunlight="fff4e4",
                    fill="5a62a0", mountains=6.0, rocks="8a849c", stars=True),
    "terraces": dict(ground=("3f7a4a", "65a054", "9cc463", "d9dc83"), steep="8a5f3c",
                     zenith="4f93c9", horizon="cbe2f3", sun=(0.85, -0.15, 0.5), sunlight="ffe9b8",
                     fill="a9cdea", mountains=6.0, rocks="8d7f6c"),
}


def _paint(look, height, x, y, cell, noise, span):
    """Colour each ground point by height, slope and hollows, fading into the horizon."""
    h = height(x, y)
    gy, gx = np.gradient(h, cell)
    slope = np.hypot(gx, gy)
    stops = np.array([rgb(c) for c in look["ground"]])
    mottled = h / span + 0.16 * (noise(x * 2.1, y * 2.1) - 0.5) + 0.08 * (noise(x * 9, y * 9) - 0.5)
    t = np.clip(mottled, 0, 1) * (len(stops) - 1)
    colour = np.stack([np.interp(t, range(len(stops)), stops[:, c]) for c in range(3)], -1)
    colour += (rgb(look["steep"]) - colour) * smoothstep(0.35, 1.1, slope)[..., None]
    if height.hex_width:  # dark joints between the basalt columns
        edge = hex_cell(x, y, height.hex_width)[2]
        colour *= (0.45 + 0.55 * smoothstep(0.0, 0.012, edge))[..., None]
    if look.get("ripples"):
        colour *= (1 + 0.07 * np.sin(95 * (0.5 * x + y) + 9 * noise(x * 3, y * 3)))[..., None]
    grain = 0.90 + 0.20 * noise(x * 60, y * 60) * (0.5 + noise(x * 23, y * 23))
    colour *= grain[..., None]
    haze = smoothstep(6, 75, np.hypot(x, y))[..., None] * 0.92
    return colour * (1 - haze) + rgb(look["horizon"]) * 0.62 * haze


def _add_mesh(spec, name, vertices, normals, faces, material, uv=None):
    mesh = spec.add_mesh(name=name, uservert=vertices.ravel(), usernormal=normals.ravel(),
                         userface=faces.ravel())
    if uv is not None:
        mesh.usertexcoord = uv.ravel()
    mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL  # open surfaces have no volume
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, material=material,
                            contype=0, conaffinity=0)


def _grid(half, cell):
    axis = np.linspace(-half, half, round(2 * half / cell) + 1)
    return np.meshgrid(axis, axis)


def _add_ground(spec, name, half, cell, inner, height, colour):
    """A smooth-shaded sheet of ground with a square hole of half-width `inner`."""
    x, y = _grid(half, cell)
    n, h = len(x), height(x, y)
    e = cell / 2
    normal = np.stack([height(x - e, y) - height(x + e, y), height(x, y - e) - height(x, y + e),
                       np.full_like(x, cell)], -1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    a = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).ravel()
    mid = np.maximum(np.abs(x + e), np.abs(y + e))[:-1, :-1].ravel()
    a = a[mid > inner]
    faces = np.concatenate([np.stack([a, a + 1, a + n + 1], -1), np.stack([a, a + n + 1, a + n], -1)])

    texture = spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D,
                               width=colour.shape[1], height=colour.shape[0], nchannel=3)
    texture.data = np.uint8(np.clip(colour, 0, 1) * 255).tobytes()
    material = spec.add_material(name=name, roughness=0.95, metallic=0.0, specular=0.2)
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = name
    uv = np.stack([x / (2 * half) + 0.5, y / (2 * half) + 0.5], -1)
    _add_mesh(spec, name, np.stack([x, y, h], -1), normal, faces, name, uv)


def _add_grass(spec, height, rng):
    """Tufts of thin blades on the flat ledges."""
    clumps = make_noise(rng)
    for shade, colour in enumerate(("5f9a45", "86b552", "c2d06c")):
        x, y = rng.normal(0, 3.2, (2, 60000))
        d = 0.03
        flat = np.abs(height(x + d, y) - height(x - d, y)) + np.abs(height(x, y + d) - height(x, y - d)) < 0.02
        keep = flat & (clumps(x * 1.7 + 40, y * 1.7 + 40) > rng.uniform(0.4, 0.8, len(x)))
        x, y = x[keep], y[keep]
        a, tall = rng.uniform(0, 2 * np.pi, len(x)), rng.uniform(0.025, 0.07, len(x))
        lean = rng.normal(0, 0.016, (2, len(x)))
        z, w = height(x, y), 0.004
        # Each blade is a three-sided spike: flat blades go black when seen from behind.
        corners = [np.stack([x + w * np.cos(a + t), y + w * np.sin(a + t), z - 0.004], -1)
                   for t in (0, 2 * np.pi / 3, 4 * np.pi / 3)]
        tip = np.stack([x + lean[0], y + lean[1], z + tall], -1)
        points = np.stack([*corners, tip], 1).reshape(-1, 3)
        i = np.arange(len(x)) * 4
        faces = np.concatenate([np.stack([i + j, i + (j + 1) % 3, i + 3], -1) for j in range(3)])
        # Normals point up, so blades catch the light like the ground they grow from.
        spec.add_material(name=f"grass{shade}", rgba=[*rgb(colour), 1], roughness=0.9, metallic=0.0, specular=0.2)
        _add_mesh(spec, f"grass{shade}", points, np.tile([0.0, 0, 1], (len(points), 1)), faces, f"grass{shade}")


def _add_rocks(spec, height, rng, look):
    """Boulders, only outside the arena, so nothing solid-looking can be walked through."""
    golden = np.arange(60) * np.pi * (3 - 5 ** 0.5)
    up = 1 - 2 * (np.arange(60) + 0.5) / 60
    ball = np.stack([np.sqrt(1 - up ** 2) * np.cos(golden), np.sqrt(1 - up ** 2) * np.sin(golden), up], -1)
    for k in range(26):
        while True:
            x, y = rng.uniform(-11, 11, 2)
            if max(abs(x), abs(y)) > HALF + 0.6:
                break
        size = rng.uniform(0.08, 0.2) * (1 + 1.6 * (rng.random() < 0.2))
        points = ball * size * (0.75 + 0.5 * rng.random((60, 1))) * rng.uniform(0.7, 1.2, 3)
        points += [x, y, height(np.array([x]), np.array([y]))[0] + size * 0.15]
        mesh = spec.add_mesh(name=f"rock{k}", uservert=points.ravel())  # drawn as its convex hull
        mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_CONVEX
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"rock{k}", material="rock",
                                contype=0, conaffinity=0)


def _add_sky(spec, look, rng):
    for texture in list(spec.textures):
        if texture.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
            spec.delete(texture)
    # Six square faces stacked top to bottom: right, left, up, down, front, back.
    n = 1024
    across, down = np.meshgrid(*[(np.arange(n) + 0.5) / n * 2 - 1] * 2)
    height = -down / np.sqrt(1 + across ** 2 + down ** 2)  # sine of the angle above the horizon
    fade = smoothstep(0, 1, np.clip(height, 0, 1) ** 0.55 * 1.25)[..., None]
    zenith, horizon = rgb(look["zenith"]), rgb(look["horizon"])
    side = horizon + (zenith - horizon) * fade
    overhead = 1 / np.sqrt(1 + across ** 2 + down ** 2)
    up = horizon + (zenith - horizon) * smoothstep(0, 1, overhead ** 0.55 * 1.25)[..., None]
    faces = np.concatenate([side, side, up, np.broadcast_to(horizon, side.shape), side, side])
    if look.get("stars"):
        row, col = rng.integers(0, [[6 * n - 2], [n - 2]], (2, 2600))
        glow = rng.uniform(0.25, 1, 2600)[:, None]
        for dr, dc in ((0, 0), (0, 1), (1, 0), (1, 1)):
            faces[row + dr, col + dc] = np.maximum(faces[row + dr, col + dc], glow)
    sky = spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                           width=n, height=6 * n, nchannel=3)
    sky.data = np.uint8(np.clip(faces * 1.3, 0, 1) * 255).tobytes()
    for light in list(spec.lights):
        spec.delete(light)
    toward = -np.array(look["sun"]) / np.linalg.norm(look["sun"])
    spec.worldbody.add_light(name="sun", type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=True,
                             pos=-toward * 12, dir=toward, diffuse=rgb(look["sunlight"]) * 2.0, specular=[0.3] * 3)
    spec.worldbody.add_light(name="fill", type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=False,
                             pos=[0, 0, 12], dir=[0.1, 0.1, -1], diffuse=rgb(look["fill"]) * 0.7, specular=[0] * 3)
    spec.visual.headlight.ambient = rgb(look["fill"]) * 0.3
    spec.visual.headlight.diffuse = [0, 0, 0]
    spec.visual.headlight.specular = [0, 0, 0]


def dress(spec, seed, height, heights, goal, goal_radius):
    """Add the scenery for this level to its MjSpec."""
    look, rng = LOOKS[biome(seed)], np.random.default_rng([seed, 1])
    noise = make_noise(rng)
    span = np.ptp(heights)

    def world(x, y):
        """The level's own shape, rising into mountains well outside the arena."""
        far = np.hypot(x, y)
        ridge = 1 - np.abs(2 * noise(x * 0.055 + 11, y * 0.055 + 3) - 1)
        ridge = ridge ** 2 + 0.25 * noise(x * 0.21, y * 0.21)
        return height(x, y) + look["mountains"] * smoothstep(9, 70, far) * ridge
    world.hex_width = height.hex_width

    _add_sky(spec, look, rng)
    # Three sheets, coarser with distance. The first has the same points as the physics
    # grid, so what is drawn is what the creature stands on.
    for name, half, cell, inner, paint_cell in (("arena", HALF, CELL, 0, HALF / 1024),
                                                ("near", 12, 0.05, HALF, 0.012),
                                                ("far", 96, 0.75, 12, 0.1)):
        x, y = _grid(half, paint_cell)
        colour = _paint(look, world, x, y, paint_cell, noise, span)
        if name == "arena":
            ring = np.abs(np.hypot(x - goal[0], y - goal[1]) - goal_radius)
            colour += (rgb("ffffff") - colour) * (1 - smoothstep(0.008, 0.013, ring))[..., None]
        _add_ground(spec, name, half, cell, inner, world, colour)
    spec.geom("floor").group = 5  # hidden: the arena sheet is drawn in its place

    spec.add_material(name="glow", rgba=[0.75, 1, 0.85, 1], emission=1.0)
    spec.site("goal").material = "glow"
    spec.worldbody.add_site(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.045, 0, 0], material="glow",
                            pos=spec.site("goal").pos + [0, 0, 0.3])

    spec.add_material(name="rock", rgba=[*rgb(look["rocks"]), 1], roughness=0.95, metallic=0.0, specular=0.2)
    _add_rocks(spec, world, rng, look)
    if biome(seed) == "terraces":
        _add_grass(spec, world, rng)
    spec.visual.global_.fovy = 32
    spec.visual.map.zfar = 400
    spec.visual.map.haze = 0
    spec.stat.extent = 1.0


class Film:
    """Renders one model with MuJoCo's physically based renderer."""
    _context = None  # one per process: creating it is slow

    def __init__(self, model, height=540, width=960):
        Film._context = Film._context or mjrf.Context(mjrf.ContextConfig())
        self.model = model
        self.renderer = Renderer(Film._context)
        self.scene = ModelScene(Film._context, model, self.renderer.scene("level"))
        self.buffer = np.zeros((height, width, 3), np.uint8)
        self.renderer.target("frame", self.buffer)
        self.camera_scene = mujoco.MjvScene(model, 2000)

    def shoot(self, data, camera):
        mujoco.mjv_updateScene(self.model, data, mujoco.MjvOption(), None, camera,
                               mujoco.mjtCatBit.mjCAT_ALL, self.camera_scene)
        self.scene.update(data)
        eye = mujoco.mjv_averageCamera(*self.camera_scene.camera)
        self.renderer.render([View("level", "frame", camera=eye)])
        return self.buffer.copy()


def grid(strips):
    """Four videos in one, two by two."""
    return [np.vstack([np.hstack(f[:2]), np.hstack(f[2:])]) for f in zip(*strips, strict=True)]
