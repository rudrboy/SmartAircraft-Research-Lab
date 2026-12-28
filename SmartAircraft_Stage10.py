"""
Smart Aircraft - KILOMETRE WORLD · STAGE 9.0 WAYPOINT AUTONAV + ENGINEERING LAB
=================================
Maps are 16 - 40 km wide, aircraft fly at real speeds, and the scenery streams in around you.

WHAT'S IN IT
  * 6 large maps (press 1 to open the map list): Metropolis, Alpine valley, Archipelago, Red canyon, Glacier valley, Grand Alps
  * 12 REAL places (keys 7 / 8): Everest, Grand Canyon, Matterhorn, Fuji, Hawaii, Yosemite, Iceland, Dolomites,
    Santorini, Kilimanjaro, Rio, Milford Sound - real elevation data downloaded once (needs internet the first time);
    add coordinate-based places in places.json
  * LOCAL TERRAIN IMPORT (L): GeoTIFF DEM, ASC, HGT, NPY, Terrarium PNG, or image heightmap
  * INTERACTIVE MAP PICKER (M): click any location; terrain includes mapped lakes, reservoirs, ponds and rivers
  * AIR ENCOUNTERS (B): compact jet-only HUD, forward-sector game radar, arcade rockets, module damage and visual warning effects
  * STAGE 6 AIRFRAME SYSTEMS: per-aircraft component integrity, handling/engine penalties, damage diagnostics, runway landing and airbase repair
  * STAGES 7 + 8: engineering estimates, flight-data recorder, CSV export and experiment analysis
  * STAGE 9: terrain-aware waypoint circuit navigation, route extension and autopilot pause/resume
  * STAGE 10: optional advanced force/moment flight dynamics (NUM 6 toggles CLASSIC / ADVANCED)
  * 13 aircraft in the HANGAR (H): trainer, biplane, jet fighter, airliner, flying wing, warbird, aerobatic plane,
    twin-turboprop, business jet, supersonic airliner, glider, helicopter, hot-air balloon - 4 paints each
  * SMART CITIES (M): search/select cities worldwide; real Overture building footprints, available heights/floors, roads and real elevation; Delhi preset on key 9
  * Weather (G): clear, cloudy, overcast, rain, thunderstorm, snow, fog - with wind and turbulence
  * Animated ocean and OSM-mapped inland water; resilient water queries split into smaller areas with endpoint failover
  * X-ray telemetry is stored in the per-user app-data folder to avoid Downloads/OneDrive write-lock errors
  * Stage 3: higher-detail streamed terrain + Search & Rescue disaster missions (N / X / Space)
  * Fast: numpy generation + a disk cache (cache/ folder, NUM 4 clears it). Without numpy it still runs, just slower.

CONTROLS
  W/S nose up/down    A/D bank left/right    E/Q throttle      V camera      H hangar     G weather
  P autopilot         I waypoint circuit   O add waypoint   R restart              1 map menu (choose a map)          7/8 real places   L local import   M map picker
  N Search & Rescue   X sensor scan   B encounters   K target   F arcade rocket   J visual flares   U radar
  NUM 1 airframe diagnostics   Enter repair when parked at a base   Backspace wheel brakes while on runway   NUM 4 cache   Esc quit
  Helicopter: W/S forward/back, A/D turn, E/Q climb/descend (it can land).  Balloon: E/Q burner, A/D turn view.
  ESP32 plane: tilt the model to fly   Z set level   T switch ESP32 / keyboard
  Engineering Lab: NUM 2 panel   NUM 3 start/stop experiment   NUM 5 export CSV   NUM 6 flight model
Optional: dashboard.html next to this file for the X-ray browser dashboard. Recommended: pip install numpy; GeoTIFF support: pip install rasterio
"""
import gc, io, math, random, os, sys, shutil, hashlib, json, csv, datetime, urllib.request, urllib.parse, threading, http.server, socketserver, webbrowser, socket, struct, base64, wave, subprocess, sysconfig
import gc
from flight_dynamics import FlightDynamics, AircraftParameters
try:
    import numpy as np          # optional: makes map generation many times faster
except ImportError:
    np = None
from ursina import *
from panda3d.core import Filename, AudioSound, TransparencyAttrib, Fog, ColorBlendAttrib, TextureStage
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from time import monotonic, perf_counter, sleep as _sleep

# =====================================================================
#  SCALE: the world is measured in metres. Maps are now 16 - 40 km wide.
# =====================================================================
UNIT_KM = 1000.0

# ---------------- general settings ----------------
DEADZONE, EXPO = 0.06, 0.35                  # stick shaping
KEY_PITCH_RATE, KEY_ROLL_RATE = 0.9, 1.6
PITCH_RETURN_SECONDS, ROLL_RETURN_SECONDS = 8.0, 4.0
THROTTLE_RATE = 0.35
STALL_AUTO_SECONDS, STALL_SINK = 5.0, 14.0
LOW_ALTITUDE, PULL_UP_ALTITUDE, TERRAIN_ALTITUDE = 180.0, 80.0, 320.0
CRASH_ALTITUDE, RESPAWN_SECONDS = 2.0, 2.5
BASE_FOV = 80
CAMERA_BANK_LEAN = 0.05
PITCH_SIGN, ROLL_SIGN = 1, 1                 # flip to -1 if the model tilts the wrong way

# rendering: True = no shaders, so distance haze (fog) works. If the world ever looks wrong or black on your
# computer, set this to False (you lose the haze, nothing else).
FIXED_FUNCTION = True

# disk cache (height maps, mini-maps, built tiles). Delete the 'cache' folder any time, or press F9 in game.
CACHE_ENABLED = True
CACHE_MAX_MB = 1500

# streaming terrain
LEAF_N = 24            # denser terrain mesh: 24 cells per streamed tile side
MIN_LEAF = 450         # smaller near-field tiles for finer terrain geometry
SPLIT_K = 1.35         # bigger = more detail further away (and more tiles)
STREAM_BUDGET = 0.006  # seconds per frame spent building tiles
# Retarget less often while moving quickly; stale tiles are cleaned incrementally.
TERRAIN_RETARGET_DISTANCE = 110.0
TERRAIN_RETARGET_ALTITUDE = 75.0
MAX_STREAMED_TERRAIN_LEAVES = 280
HAZE_BY_SIZE = {500: 0.0, 1000: 0.05, 2000: 0.12, 4000: 0.22, 8000: 0.32, 16000: 0.42, 32000: 0.5, 64000: 0.55}

# ---------------- maths helpers ----------------
def _isarr(v):
    return np is not None and isinstance(v, np.ndarray)


def smooth01(a, b, x):
    """Smooth 0..1 ramp. Works on single numbers and on numpy arrays."""
    if _isarr(x):
        t = np.clip((x - a) / (b - a), 0.0, 1.0)
    else:
        t = (x - a) / (b - a)
        t = 0.0 if t < 0 else 1.0 if t > 1 else t
    return t * t * (3 - 2 * t)


# math that accepts numbers or arrays, so ONE height function serves the slow and the fast path
def vsin(a):
    return np.sin(a) if _isarr(a) else math.sin(a)


def vexp(a):
    return np.exp(a) if _isarr(a) else math.exp(a)


def vhypot(a, b):
    return np.hypot(a, b) if (_isarr(a) or _isarr(b)) else math.hypot(a, b)


def vmax(a, b):
    return np.maximum(a, b) if (_isarr(a) or _isarr(b)) else (a if a > b else b)


def vmin(a, b):
    return np.minimum(a, b) if (_isarr(a) or _isarr(b)) else (a if a < b else b)


def vfloor(a):
    return np.floor(a) if _isarr(a) else math.floor(a)


def vwhere(c, a, b):
    return np.where(c, a, b) if _isarr(c) else (a if c else b)


def vclamp(a, lo, hi):
    if _isarr(a):
        return np.clip(a, lo, hi)
    return lo if a < lo else hi if a > hi else a


def mix(c1, c2, t):
    """Blend two colours. t may be a number or an array (then every channel becomes an array)."""
    if _isarr(t):
        t = np.clip(t, 0.0, 1.0)
    else:
        t = 0.0 if t < 0 else 1.0 if t > 1 else t
    return tuple(a + (b - a) * t for a, b in zip(c1, c2))


def cwhere(cond, ca, cb):
    return tuple(vwhere(cond, a, b) for a, b in zip(ca, cb))


def cpal(palette, i):
    """Palette lookup by (array of) index."""
    if _isarr(i):
        a = np.array(palette)
        k = i.astype(np.int64) % len(palette)
        return (a[k, 0], a[k, 1], a[k, 2])
    return palette[int(i) % len(palette)]


def mulc(c, f):
    return (c[0] * f, c[1] * f, c[2] * f)


def move_toward(v, target, step):
    return min(v + step, target) if v < target else max(v - step, target)


def shape(x):
    if abs(x) < DEADZONE:
        return 0.0
    s = (abs(x) - DEADZONE) / (1 - DEADZONE)
    s = (1 - EXPO) * s + EXPO * s ** 3
    return s if x > 0 else -s


def _hash(ix, iz, seed):
    n = (ix * 374761393 + iz * 668265263 + seed * 1442695041) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFF) / 65535.0


def hrand(ix, iz, seed):
    return _hash(ix, iz, seed)


_GR = [(math.cos(i * math.pi / 128.0), math.sin(i * math.pi / 128.0)) for i in range(256)]


if np is not None:
    _GRX = np.array([g[0] for g in _GR])
    _GRZ = np.array([g[1] for g in _GR])


def _hash_np(ix, iz, seed):
    n = (ix * 374761393 + iz * 668265263 + seed * 1442695041) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFF) / 65535.0


def _value_noise_np(x, z, seed):
    x = np.asarray(x, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    fx0, fz0 = np.floor(x), np.floor(z)
    fx, fz = x - fx0, z - fz0
    ix, iz = fx0.astype(np.int64), fz0.astype(np.int64)
    u = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)
    v = fz * fz * fz * (fz * (fz * 6.0 - 15.0) + 10.0)
    g = (_hash_np(ix, iz, seed) * 255.99).astype(np.int64)
    n00 = _GRX[g] * fx + _GRZ[g] * fz
    g = (_hash_np(ix + 1, iz, seed) * 255.99).astype(np.int64)
    n10 = _GRX[g] * (fx - 1.0) + _GRZ[g] * fz
    g = (_hash_np(ix, iz + 1, seed) * 255.99).astype(np.int64)
    n01 = _GRX[g] * fx + _GRZ[g] * (fz - 1.0)
    g = (_hash_np(ix + 1, iz + 1, seed) * 255.99).astype(np.int64)
    n11 = _GRX[g] * (fx - 1.0) + _GRZ[g] * (fz - 1.0)
    a = n00 + (n10 - n00) * u
    b = n01 + (n11 - n01) * u
    return np.clip(0.5 + 0.8 * (a + (b - a) * v), 0.0, 1.0)


def value_noise(x, z, seed):
    """Smooth gradient noise, 0..1 (named value_noise for historical reasons). Numbers or numpy arrays."""
    if np is not None and (isinstance(x, np.ndarray) or isinstance(z, np.ndarray)):
        return _value_noise_np(x, z, seed)
    ix, iz = math.floor(x), math.floor(z)
    fx, fz = x - ix, z - iz
    u = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)
    v = fz * fz * fz * (fz * (fz * 6.0 - 15.0) + 10.0)
    g = _GR[int(_hash(ix, iz, seed) * 255.99)]
    n00 = g[0] * fx + g[1] * fz
    g = _GR[int(_hash(ix + 1, iz, seed) * 255.99)]
    n10 = g[0] * (fx - 1.0) + g[1] * fz
    g = _GR[int(_hash(ix, iz + 1, seed) * 255.99)]
    n01 = g[0] * fx + g[1] * (fz - 1.0)
    g = _GR[int(_hash(ix + 1, iz + 1, seed) * 255.99)]
    n11 = g[0] * (fx - 1.0) + g[1] * (fz - 1.0)
    a = n00 + (n10 - n00) * u
    b = n01 + (n11 - n01) * u
    r = 0.5 + 0.8 * (a + (b - a) * v)
    return 0.0 if r < 0 else 1.0 if r > 1 else r


def fbm(x, z, seed, octaves=4):
    """Layered noise: big shapes plus finer detail. Each layer is rotated so no grid shows."""
    total, amp, norm = 0.0, 1.0, 0.0
    for o in range(octaves):
        total += amp * value_noise(x, z, seed + o * 17)
        norm += amp
        amp *= 0.5
        x, z = (0.8 * x - 0.6 * z) * 2.0 + 17.3, (0.6 * x + 0.8 * z) * 2.0 + 9.1
    return total / norm


def ridged(x, z, seed, octaves=4):
    """Sharp mountain crests (0..1)."""
    total, amp, norm = 0.0, 1.0, 0.0
    for o in range(octaves):
        n = 1.0 - abs(2.0 * value_noise(x, z, seed + o * 17) - 1.0)
        total += amp * n * n
        norm += amp
        amp *= 0.5
        x, z = (0.8 * x - 0.6 * z) * 2.0 + 17.3, (0.6 * x + 0.8 * z) * 2.0 + 9.1
    return total / norm


# ---------------- lighting shared by every baked mesh ----------------
SUN = (0.5, 0.7, 0.5)
SUN_TINT = (1.0, 0.96, 0.88)
SHADE_TINT = (0.80, 0.88, 1.0)


def set_lighting(az_deg, el_deg, sun_tint, shade_tint):
    global SUN, SUN_TINT, SHADE_TINT
    a, e = math.radians(az_deg), math.radians(el_deg)
    SUN = (math.cos(e) * math.sin(a), math.sin(e), math.cos(e) * math.cos(a))
    SUN_TINT, SHADE_TINT = sun_tint, shade_tint


def light_factor(nx, ny, nz, sun=None):
    s = sun or SUN
    d = nx * s[0] + ny * s[1] + nz * s[2]
    f = 0.34 + 0.12 * ny + 0.66 * (d if d > 0 else 0.0)
    return 0.22 if f < 0.22 else 1.08 if f > 1.08 else f


def lit(rgb, f, sun_tint=None, shade_tint=None):
    st, ht = sun_tint or SUN_TINT, shade_tint or SHADE_TINT
    t = clamp((f - 0.3) / 0.7, 0.0, 1.0)
    return (min(1.0, rgb[0] * f * (ht[0] + (st[0] - ht[0]) * t)),
            min(1.0, rgb[1] * f * (ht[1] + (st[1] - ht[1]) * t)),
            min(1.0, rgb[2] * f * (ht[2] + (st[2] - ht[2]) * t)))


# ---------------- entities without shaders (so fog works) ----------------
def make_entity(parent, mesh, texture=None, transparent=False, **flags):
    kw = dict(model=mesh, double_sided=True)
    if parent is not None:
        kw['parent'] = parent
    e = Entity(**kw)
    if FIXED_FUNCTION:
        try:
            e.shader = None
        except Exception:
            pass
    if texture is not None:
        e.texture = texture
    if transparent:
        e.setTransparency(TransparencyAttrib.MAlpha)
    if flags.get('nofog'):
        e.setFogOff()
    if flags.get('unlit'):
        e.setLightOff()
    return e


def to_color(c):
    return Color(c[0], c[1], c[2], c[3] if len(c) > 3 else 1.0)


# ---------------- many shapes in one mesh, lit by the sun ----------------
class MeshBuilder:
    """Collects buildings, trees, props... into ONE mesh. Light and shade are baked into the vertex colours."""

    def __init__(self, sun=None, tints=None):
        self.v, self.c, self.t = [], [], []
        self.sun = sun            # None = the world sun; a vector = fixed local light (aircraft)
        self.tints = tints

    def _lit(self, rgb, n):
        f = light_factor(n[0], n[1], n[2], self.sun)
        return lit(rgb, f, *(self.tints or (None, None)))

    def face(self, pts, rgb, center=None, mult=None, alpha=1.0, n=None):
        """One triangle or quad. The normal is flipped to point away from `center` (so winding never matters)."""
        if n is None:
            a, b, c = pts[0], pts[1], pts[2]
            ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
            vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
            nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
            ln = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
            nx, ny, nz = nx / ln, ny / ln, nz / ln
            if center is not None:
                fx = sum(p[0] for p in pts) / len(pts) - center[0]
                fy = sum(p[1] for p in pts) / len(pts) - center[1]
                fz = sum(p[2] for p in pts) / len(pts) - center[2]
                if nx * fx + ny * fy + nz * fz < 0:
                    nx, ny, nz = -nx, -ny, -nz
            n = (nx, ny, nz)
        base = self._lit(rgb, n)
        k = len(self.v)
        self.v.extend(pts)
        if mult is None:
            self.c.extend([(base[0], base[1], base[2], alpha)] * len(pts))
        else:
            self.c.extend([(base[0] * m, base[1] * m, base[2] * m, alpha) for m in mult])
        self.t.append((k, k + 1, k + 2))
        if len(pts) == 4:
            self.t.append((k, k + 2, k + 3))

    def raw(self, pts, cols, tris):
        k = len(self.v)
        self.v.extend(pts)
        self.c.extend(cols)
        self.t.extend((k + a, k + b, k + c) for a, b, c in tris)

    # ---- flat things on the ground (roads, runways, fields) ----
    def flat(self, pts, rgb, alpha=1.0):
        n = (0.0, 1.0, 0.0)
        self.face(pts, rgb, n=n, alpha=alpha)

    # ---- solids ----
    def box(self, x, z, w, d, y0, y1, rgb, roof=None, bands=None, band_rgb=None, grad=0.78):
        x0, x1, z0, z1 = x - w / 2, x + w / 2, z - d / 2, z + d / 2
        ctr = (x, (y0 + y1) / 2, z)
        gm = (grad, grad, 1.0, 1.0)
        self.face([(x0, y1, z0), (x0, y1, z1), (x1, y1, z1), (x1, y1, z0)], roof or rgb, n=(0, 1, 0))
        self.face([(x1, y0, z0), (x1, y0, z1), (x1, y1, z1), (x1, y1, z0)], rgb, n=(1, 0, 0), mult=gm)
        self.face([(x0, y0, z1), (x0, y0, z0), (x0, y1, z0), (x0, y1, z1)], rgb, n=(-1, 0, 0), mult=gm)
        self.face([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], rgb, n=(0, 0, 1), mult=gm)
        self.face([(x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0)], rgb, n=(0, 0, -1), mult=gm)
        if bands:                       # horizontal window bands (dark glass) wrapped around the walls
            e = 0.25
            for yb in bands:
                yt = yb + band_rgb[1]
                if yt > y1 - 1.0:
                    break
                br = band_rgb[0]
                self.face([(x1 + e, yb, z0), (x1 + e, yb, z1), (x1 + e, yt, z1), (x1 + e, yt, z0)], br, n=(1, 0, 0))
                self.face([(x0 - e, yb, z1), (x0 - e, yb, z0), (x0 - e, yt, z0), (x0 - e, yt, z1)], br, n=(-1, 0, 0))
                self.face([(x0, yb, z1 + e), (x1, yb, z1 + e), (x1, yt, z1 + e), (x0, yt, z1 + e)], br, n=(0, 0, 1))
                self.face([(x1, yb, z0 - e), (x0, yb, z0 - e), (x0, yt, z0 - e), (x1, yt, z0 - e)], br, n=(0, 0, -1))

    def pyramid(self, x, z, w, d, y0, y1, rgb):
        x0, x1, z0, z1 = x - w / 2, x + w / 2, z - d / 2, z + d / 2
        ap = (x, y1, z)
        cs = [(x0, y0, z0), (x0, y0, z1), (x1, y0, z1), (x1, y0, z0)]
        for k in range(4):
            self.face([cs[k], cs[(k + 1) % 4], ap], rgb, center=(x, y0, z))

    def gable(self, x, z, w, d, y0, wall_h, roof_h, wall, roof, along_x=True, overhang=0.6):
        """A house: box walls + a two-sided roof."""
        self.box(x, z, w, d, y0, y0 + wall_h, wall, roof=wall)
        yb, yt = y0 + wall_h, y0 + wall_h + roof_h
        if along_x:
            x0, x1, za, zb = x - w / 2 - overhang, x + w / 2 + overhang, z - d / 2 - overhang, z + d / 2 + overhang
            c = (x, yb, z)
            self.face([(x0, yb, za), (x1, yb, za), (x1, yt, z), (x0, yt, z)], roof, center=c)
            self.face([(x0, yb, zb), (x1, yb, zb), (x1, yt, z), (x0, yt, z)], roof, center=c)
            self.face([(x1, yb, za), (x1, yb, zb), (x1, yt, z)], wall, center=c)
            self.face([(x0, yb, za), (x0, yb, zb), (x0, yt, z)], wall, center=c)
        else:
            z0, z1, xa, xb = z - d / 2 - overhang, z + d / 2 + overhang, x - w / 2 - overhang, x + w / 2 + overhang
            c = (x, yb, z)
            self.face([(xa, yb, z0), (xa, yb, z1), (x, yt, z1), (x, yt, z0)], roof, center=c)
            self.face([(xb, yb, z0), (xb, yb, z1), (x, yt, z1), (x, yt, z0)], roof, center=c)
            self.face([(xa, yb, z1), (xb, yb, z1), (x, yt, z1)], wall, center=c)
            self.face([(xa, yb, z0), (xb, yb, z0), (x, yt, z0)], wall, center=c)

    def cone(self, x, z, r, y0, y1, rgb, sides=6, tip=1.18, base=0.72):
        """Smooth-shaded cone: one apex + a ring (cheap: sides + 1 vertices)."""
        k = len(self.v)
        self.v.append((x, y1, z))
        self.c.append((min(1, rgb[0] * tip), min(1, rgb[1] * tip), min(1, rgb[2] * tip), 1.0))
        for i in range(sides):
            a = 2 * math.pi * i / sides
            ca, sa = math.cos(a), math.sin(a)
            col = self._lit(rgb, (ca * 0.8, 0.55, sa * 0.8))
            self.v.append((x + r * ca, y0, z + r * sa))
            self.c.append((col[0] * base, col[1] * base, col[2] * base, 1.0))
        for i in range(sides):
            self.t.append((k, k + 1 + i, k + 1 + (i + 1) % sides))

    def cyl(self, x, z, r0, y0, y1, rgb, r1=None, sides=8, cap=True, cap_rgb=None, along=None):
        """Upright (tapered) cylinder with smooth side shading."""
        r1 = r0 if r1 is None else r1
        k = len(self.v)
        for i in range(sides):
            a = 2 * math.pi * i / sides
            ca, sa = math.cos(a), math.sin(a)
            col = self._lit(rgb, (ca, 0.1, sa))
            self.v.append((x + r0 * ca, y0, z + r0 * sa))
            self.c.append((col[0] * 0.8, col[1] * 0.8, col[2] * 0.8, 1.0))
            self.v.append((x + r1 * ca, y1, z + r1 * sa))
            self.c.append((col[0], col[1], col[2], 1.0))
        for i in range(sides):
            a0, a1 = k + 2 * i, k + 2 * ((i + 1) % sides)
            self.t.append((a0, a0 + 1, a1 + 1))
            self.t.append((a0, a1 + 1, a1))
        if cap and r1 > 0:
            top = self._lit(cap_rgb or rgb, (0, 1, 0))
            kc = len(self.v)
            self.v.append((x, y1, z))
            self.c.append((top[0], top[1], top[2], 1.0))
            for i in range(sides):
                a = 2 * math.pi * i / sides
                self.v.append((x + r1 * math.cos(a), y1, z + r1 * math.sin(a)))
                self.c.append((top[0], top[1], top[2], 1.0))
            for i in range(sides):
                self.t.append((kc, kc + 1 + i, kc + 1 + (i + 1) % sides))

    def blob(self, x, y, z, rx, ry, rz, rgb, jitter=0.0, seed=0):
        """Low-poly rounded shape (icosahedron) with smooth shading: leaves, bushes, clouds."""
        k = len(self.v)
        for i, (ux, uy, uz) in enumerate(ICO_V):
            j = 1.0 + jitter * (hrand(i, seed, 77) - 0.5)
            col = self._lit(rgb, (ux, uy, uz))
            self.v.append((x + ux * rx * j, y + uy * ry * j, z + uz * rz * j))
            self.c.append((col[0], col[1], col[2], 1.0))
        self.t.extend((k + a, k + b, k + c) for a, b, c in ICO_F)

    # ---- trees ----
    def tree(self, kind, x, y, z, h, r, rgb, seed=0):
        trunk = (0.32, 0.23, 0.15)
        if kind == 'pine':
            self.cyl(x, z, r * 0.12, y - 0.5, y + h * 0.3, trunk, sides=4, cap=False)
            for i in range(3):
                yb = y + h * (0.16 + 0.25 * i)
                self.cone(x, z, r * (1.0 - 0.24 * i), yb, yb + h * 0.42, rgb, sides=6)
        elif kind == 'spruce':
            self.cyl(x, z, r * 0.1, y - 0.5, y + h * 0.25, trunk, sides=4, cap=False)
            self.cone(x, z, r * 0.85, y + h * 0.12, y + h, rgb, sides=7, base=0.6)
            self.cone(x, z, r * 0.55, y + h * 0.45, y + h * 1.02, rgb, sides=6, base=0.7)
        elif kind == 'broad':
            self.cyl(x, z, r * 0.13, y - 0.5, y + h * 0.55, trunk, sides=4, cap=False)
            self.blob(x, y + h * 0.68, z, r, h * 0.38, r, rgb, 0.25, seed)
            self.blob(x + r * 0.35, y + h * 0.55, z - r * 0.25, r * 0.7, h * 0.28, r * 0.7, mulc(rgb, 0.9), 0.25, seed + 1)
        elif kind == 'palm':
            lean = (hrand(seed, 3, 5) - 0.5) * 2.2
            self.cyl(x, z, r * 0.1, y - 0.3, y + h * 0.95, (0.50, 0.38, 0.24), r1=r * 0.06, sides=5, cap=False)
            tx, ty = x + lean, y + h
            for i in range(7):
                a = 2 * math.pi * i / 7 + seed
                dx, dz = math.cos(a), math.sin(a)
                tz = z
                p0 = (tx, ty, tz)
                tip = (tx + dx * r * 2.6, ty - h * 0.28, tz + dz * r * 2.6)
                w = r * 0.45
                self.face([p0, (tx + dx * r * 1.3 - dz * w, ty + h * 0.04, tz + dz * r * 1.3 + dx * w), tip,
                           (tx + dx * r * 1.3 + dz * w, ty + h * 0.04, tz + dz * r * 1.3 - dx * w)], rgb, n=(0, 1, 0))
        elif kind == 'dead':
            self.cyl(x, z, r * 0.14, y - 0.3, y + h * 0.9, (0.38, 0.32, 0.28), r1=r * 0.04, sides=4, cap=False)
            self.cyl(x + r * 0.5, z, r * 0.05, y + h * 0.5, y + h * 0.85, (0.38, 0.32, 0.28), sides=3, cap=False)
        elif kind == 'cactus':
            self.cyl(x, z, r * 0.3, y - 0.2, y + h, rgb, sides=6)
            self.cyl(x + r * 0.7, z, r * 0.18, y + h * 0.4, y + h * 0.75, rgb, sides=5)
            self.cyl(x - r * 0.6, z, r * 0.18, y + h * 0.3, y + h * 0.6, rgb, sides=5)
        elif kind == 'bush':
            self.blob(x, y + h * 0.4, z, r, h * 0.45, r, rgb, 0.3, seed)

    def build(self, parent, transparent=False, texture=None, **flags):
        if not self.v:
            return None
        mesh = Mesh(vertices=[Vec3(*p) for p in self.v], triangles=self.t, colors=[to_color(c) for c in self.c])
        return make_entity(parent, mesh, texture=texture, transparent=transparent, **flags)


def _icosphere():
    t = (1 + 5 ** 0.5) / 2
    raw = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
           (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    verts = [tuple(c / math.sqrt(x * x + y * y + z * z) for c in (x, y, z)) for x, y, z in raw]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
             (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
             (8, 6, 7), (9, 8, 1)]
    return verts, faces


ICO_V, ICO_F = _icosphere()


class Lattice:
    """Deterministic scattering: one jittered item per cell, decided by hashing the cell index.
    The same function builds the picture AND answers collision questions, so nothing has to be stored."""

    def __init__(self, cell, make):
        self.cell, self.make, self.memo = cell, make, {}

    def get(self, ix, iz):
        k = (ix, iz)
        try:
            return self.memo[k]
        except KeyError:
            if len(self.memo) > 60000:
                self.memo.clear()
            v = self.memo[k] = self.make(ix, iz, self.cell)
            return v

    def rect(self, x0, z0, x1, z1, pad=0.0):
        c = self.cell
        for ix in range(int(math.floor((x0 - pad) / c)), int(math.floor((x1 + pad) / c)) + 1):
            for iz in range(int(math.floor((z0 - pad) / c)), int(math.floor((z1 + pad) / c)) + 1):
                it = self.get(ix, iz)
                if it is not None:
                    yield it

    def near(self, x, z, reach):
        return self.rect(x - reach, z - reach, x + reach, z + reach)


# =====================================================================
#  WORLD BASE CLASS + STREAMING TERRAIN
# =====================================================================
class World:
    """One map. Subclasses supply height(), color(), objects() and hit()."""
    key, title = 'world', 'World'
    half = 8000.0            # map half-size (m)
    hm_step = 100.0          # spacing of the stored height map (m)
    sea = None               # water level, or None
    seed = 1
    sun_az, sun_el = 135.0, 40.0
    sun_tint, shade_tint = (1.0, 0.96, 0.88), (0.80, 0.88, 1.0)
    sky_zenith, sky_horizon = (0.20, 0.42, 0.78), (0.72, 0.84, 0.95)
    haze = (0.72, 0.82, 0.92)
    fog_density = 0.00004
    cloud_alt, cloud_cover = 2200.0, 0.45
    detail_amp, detail_ref = 0.0, 600.0
    start = (0.0, 0.0, 0.0, 300.0)       # x, z, heading, height above ground
    ceiling = 5000.0
    aurora = False
    water_surface = True           # animated translucent water over a visible sea floor (False = frozen / flat)

    def __init__(self):
        self.pads, self.hm, self.n, self.step = [], None, 0, 1.0
        self.hm2d = None
        self.struct = {}
        self.trees = None
        self.bases = []

    # ----- to override -----
    @property
    def cache_key(self):
        return self.key

    def height(self, x, z):
        return 0.0

    def color(self, x, z, h, slope, hr):
        return (0.4, 0.5, 0.3)

    def objects(self, mb, x0, z0, size, detail):
        return
        yield

    def hit(self, x, y, z, r):
        return self.struct_hit(x, y, z, r)

    def tree_params(self, x, z, h, slope):
        return None

    # ----- terrain flattening for airfields, villages -----
    def add_pad(self, x, z, radius, falloff=300.0):
        self.pads.append((x, z, radius, falloff, self.height(x, z)))

    def height_full(self, x, z):
        h = self.height(x, z)
        for px, pz, r, f, lvl in self.pads:
            t = 1.0 - smooth01(r, r + f, vhypot(x - px, z - pz))
            h = h + (lvl - h) * t
        return h

    # ----- height map (built once, step by step so the window stays alive) -----
    def prepare(self):
        n = int(round(2 * self.half / self.hm_step))
        self.n, self.step = n, 2 * self.half / n
        w = n + 1
        cf = cache_file(self.cache_key, 'heights.npy') if (np is not None and CACHE_ENABLED) else None
        if cf and os.path.exists(cf):
            try:
                arr = np.load(cf)
                if arr.shape == (w, w):
                    self.hm2d, self.hm = arr, arr.ravel().tolist()
                    self.after_prepare()
                    yield 1.0
                    return
            except Exception:
                pass
        if np is not None:                                   # fast path: whole blocks of rows at once
            xs = -self.half + np.arange(w) * self.step
            rows, block = [], max(1, w // 12)
            for i0 in range(0, w, block):
                X = xs[i0:i0 + block][:, None] * np.ones((1, w))
                Z = np.ones((X.shape[0], 1)) * xs[None, :]
                rows.append(self.height_full(X, Z))
                yield min(1.0, (i0 + block) / w)
            self.hm2d = np.concatenate(rows, axis=0)
            self.hm = self.hm2d.ravel().tolist()
            if cf:
                try:
                    np.save(cf, self.hm2d)
                except Exception as err:
                    print('Cache write failed:', err)
        else:                                                # slow path: one point at a time
            hm = [0.0] * (w * w)
            for i in range(w):
                x = -self.half + i * self.step
                base = i * w
                for j in range(w):
                    hm[base + j] = self.height_full(x, -self.half + j * self.step)
                if i % 4 == 3:
                    yield i / w
            self.hm = hm
        self.after_prepare()

    def after_prepare(self):
        pass

    def bilin(self, x, z):
        n, s = self.n, self.step
        fx, fz = (x + self.half) / s, (z + self.half) / s
        top = n - 1e-6
        fx = 0.0 if fx < 0 else top if fx > top else fx
        fz = 0.0 if fz < 0 else top if fz > top else fz
        i, j = int(fx), int(fz)
        tx, tz = fx - i, fz - j
        w = n + 1
        k = i * w + j
        hm = self.hm
        return ((hm[k] * (1 - tx) + hm[k + w] * tx) * (1 - tz) + (hm[k + 1] * (1 - tx) + hm[k + w + 1] * tx) * tz)

    def ground_true(self, x, z):
        h = self.bilin(x, z)
        if self.detail_amp:
            a = self.detail_amp * smooth01(0.0, self.detail_ref, h)
            if a > 0.01:
                h += a * ((value_noise(x * 0.017, z * 0.017, 91) - 0.5) * 2 + 0.45 * (value_noise(x * 0.061, z * 0.061, 92) - 0.5) * 2)
        return h

    # ----- the same maths on whole arrays (used by the fast tile builder) -----
    def bilin_np(self, X, Z):
        n, s = self.n, self.step
        top = n - 1e-6
        fx, fz = np.clip((X + self.half) / s, 0.0, top), np.clip((Z + self.half) / s, 0.0, top)
        i, j = fx.astype(np.int64), fz.astype(np.int64)
        tx, tz = fx - i, fz - j
        H = self.hm2d
        return (H[i, j] * (1 - tx) + H[i + 1, j] * tx) * (1 - tz) + (H[i, j + 1] * (1 - tx) + H[i + 1, j + 1] * tx) * tz

    def ground_true_np(self, X, Z):
        h = self.bilin_np(X, Z)
        if self.detail_amp:
            a = self.detail_amp * smooth01(0.0, self.detail_ref, h)
            noise = (value_noise(X * 0.017, Z * 0.017, 91) - 0.5) * 2 + 0.45 * (value_noise(X * 0.061, Z * 0.061, 92) - 0.5) * 2
            h = h + np.where(a > 0.01, a * noise, 0.0)
        return h

    def shadow_np(self, X, Z, H):
        sx, sz = SUN[0], SUN[2]
        hl = math.hypot(sx, sz)
        if hl < 1e-4:
            return np.zeros_like(H)
        tan_el, dx, dz = SUN[1] / hl, sx / hl, sz / hl
        occ, d = np.zeros_like(H), 60.0
        for _ in range(8):
            hh = self.bilin_np(X + dx * d, Z + dz * d)
            if self.sea is not None:
                hh = np.maximum(hh, self.sea)
            occ = np.maximum(occ, np.clip((hh - (H + d * tan_el)) / (25.0 + d * 0.04), 0.0, 1.0))
            d *= 1.75
        return occ

    def ground(self, x, z):
        h = self.ground_true(x, z)
        return h if self.sea is None or h > self.sea else self.sea

    def ground_info(self, x, z):
        n, s = self.n, self.step
        fx, fz = (x + self.half) / s, (z + self.half) / s
        top = n - 1e-6
        fx = 0.0 if fx < 0 else top if fx > top else fx
        fz = 0.0 if fz < 0 else top if fz > top else fz
        i, j = int(fx), int(fz)
        tx, tz = fx - i, fz - j
        w = n + 1
        k = i * w + j
        hm = self.hm
        h00, h01, h10, h11 = hm[k], hm[k + 1], hm[k + w], hm[k + w + 1]
        h = (h00 * (1 - tx) + h10 * tx) * (1 - tz) + (h01 * (1 - tx) + h11 * tx) * tz
        gx = ((h10 - h00) * (1 - tz) + (h11 - h01) * tz) / s
        gz = ((h01 - h00) * (1 - tx) + (h11 - h10) * tx) / s
        return h, math.hypot(gx, gz)

    def surface(self, x, z):
        return 'the water' if self.sea is not None and self.ground_true(x, z) <= self.sea else 'the ground'

    def shadow(self, x, z, h):
        """How much the sun is blocked by higher ground (0..1), marching along the sun direction."""
        sx, sz = SUN[0], SUN[2]
        hl = math.hypot(sx, sz)
        if hl < 1e-4:
            return 0.0
        tan_el, dx, dz = SUN[1] / hl, sx / hl, sz / hl
        occ, d, sea = 0.0, 60.0, self.sea
        for _ in range(8):
            hh = self.bilin(x + dx * d, z + dz * d)
            if sea is not None and hh < sea:
                hh = sea
            over = hh - (h + d * tan_el)
            if over > 0:
                s = over / (25.0 + d * 0.04)
                if s > occ:
                    occ = s if s < 1.0 else 1.0
            d *= 1.75
        return occ

    # ----- fixed structures that can be crashed into (bases, towers...) -----
    def add_struct(self, kind, x, z, a, b, top, label, y0=-50.0):
        item = (kind, x, z, a, b, top, label, y0)
        reach = max(a, b) + 8
        for cx in range(int((x - reach) // 100), int((x + reach) // 100) + 1):
            for cz in range(int((z - reach) // 100), int((z + reach) // 100) + 1):
                self.struct.setdefault((cx, cz), []).append(item)

    def struct_hit(self, px, py, pz, r):
        for kind, x, z, a, b, top, label, y0 in self.struct.get((int(px // 100), int(pz // 100)), ()):
            if py >= top + r or py < y0:
                continue
            if kind == 'box':
                if abs(px - x) < a + r and abs(pz - z) < b + r:
                    return label
            elif math.hypot(px - x, pz - z) < a + r:
                return label
        return None

    def struct_near(self, px, pz, radius, limit=400):
        out, seen = [], set()
        for cx in range(int((px - radius) // 100), int((px + radius) // 100) + 1):
            for cz in range(int((pz - radius) // 100), int((pz + radius) // 100) + 1):
                for it in self.struct.get((cx, cz), ()):
                    if id(it) not in seen:
                        seen.add(id(it))
                        out.append(it)
        out.sort(key=lambda it: (it[1] - px) ** 2 + (it[2] - pz) ** 2)
        return out[:limit]

    # ----- trees: one jittered tree per cell, decided by a hash -----
    def init_trees(self, cell=30.0):
        self.trees = Lattice(cell, self._make_tree)

    def _make_tree(self, ix, iz, cell):
        s = self.seed * 131
        x = (ix + 0.12 + 0.76 * hrand(ix, iz, s + 1)) * cell
        z = (iz + 0.12 + 0.76 * hrand(ix, iz, s + 2)) * cell
        if abs(x) > self.half or abs(z) > self.half:
            return None
        h, slope = self.ground_info(x, z)
        p = self.tree_params(x, z, h, slope)
        if p is None or hrand(ix, iz, s + 3) > p[0]:
            return None
        kind, hmin, hmax, rmin, rmax, rgb = p[1][int(hrand(ix, iz, s + 6) * len(p[1])) % len(p[1])]
        u = hrand(ix, iz, s + 4)
        j = 0.86 + 0.28 * hrand(ix, iz, s + 5)
        return (x, z, self.ground(x, z), kind, hmin + (hmax - hmin) * u, rmin + (rmax - rmin) * u, mulc(rgb, j), ix * 7919 + iz)

    def tree_hit(self, x, y, z, r):
        if self.trees is None or y - self.ground(x, z) > 80:
            return None
        for tx, tz, ty, kind, h, rad, _c, _s in self.trees.near(x, z, 12 + r):
            if y < ty + h + r and math.hypot(x - tx, z - tz) < rad * 0.5 + r:
                return 'a tree'
        return None

    def scatter_trees(self, mb, x0, z0, x1, z1):
        k = 0
        for tx, tz, ty, kind, h, rad, col, sd in self.trees.rect(x0, z0, x1, z1):
            if x0 <= tx < x1 and z0 <= tz < z1:
                mb.tree(kind, tx, ty, tz, h, rad, col, sd)
                k += 1
                if k % 60 == 0:
                    yield

    def map_color(self, x, z, h, shade):
        hr = h if self.sea is None or h > self.sea else self.sea
        c = self.color(x, z, h, 0.25, hr)
        return mulc(c, shade)

    def dash_obstacles(self, px, pz):
        return [(k, x, z, a, b, top, label) for k, x, z, a, b, top, label, y0 in self.struct_near(px, pz, 3500, 250)]


class VillageMixin:
    """Small villages on flat low ground: houses placed by hashing grid cells (nothing stored)."""
    village_spacing, village_prob, village_radius = 3200.0, 0.7, 300.0
    village_min_h, village_max_h = 25.0, 1100.0

    def init_villages(self, cell=38.0):
        self.houses = Lattice(cell, self._make_house)
        self._vc = {}

    def village_at(self, x, z):
        sp = self.village_spacing
        cx, cz = int(math.floor(x / sp)), int(math.floor(z / sp))
        v = self._vc.get((cx, cz))
        if v is None:
            vx = (cx + 0.2 + 0.6 * hrand(cx, cz, 801)) * sp
            vz = (cz + 0.2 + 0.6 * hrand(cx, cz, 802)) * sp
            h, sl = self.ground_info(vx, vz)
            lo = (self.sea if self.sea is not None else 0.0) + self.village_min_h
            ok = abs(vx) < self.half - 800 and abs(vz) < self.half - 800 and lo < h < self.village_max_h and sl < 0.18 and hrand(cx, cz, 803) < self.village_prob
            v = self._vc[(cx, cz)] = (vx, vz, ok)
        return v

    def _make_house(self, ix, iz, cell):
        x, z = (ix + 0.15 + 0.7 * hrand(ix, iz, 811)) * cell, (iz + 0.15 + 0.7 * hrand(ix, iz, 812)) * cell
        vx, vz, ok = self.village_at(x, z)
        if not ok:
            return None
        d = math.hypot(x - vx, z - vz)
        h, sl = self.ground_info(x, z)
        sea = self.sea if self.sea is not None else 0.0
        if d > self.village_radius or hrand(ix, iz, 813) > 0.60 * (1 - smooth01(60, self.village_radius, d)) or h < sea + 3 or sl > 0.3:
            return None
        w, dd = 9 + 5 * hrand(ix, iz, 814), 8 + 4 * hrand(ix, iz, 815)
        return (x, z, w, dd, 4.5 + 2 * hrand(ix, iz, 816), 3.5 + 2 * hrand(ix, iz, 817), hrand(ix, iz, 818) < 0.5,
                mix((0.55, 0.38, 0.25), (0.90, 0.86, 0.76), hrand(ix, iz, 819)), (0.45, 0.30, 0.22), self.ground(x, z) - 0.8)

    def village_objects(self, mb, x0, z0, x1, z1):
        for hx, hz, w, d, wh, rh, ax, wall, roof, y0 in self.houses.rect(x0, z0, x1, z1):
            if x0 <= hx < x1 and z0 <= hz < z1:
                mb.gable(hx, hz, w, d, y0, wh, rh, wall, roof, ax)

    def house_hit(self, x, y, z, r):
        for hx, hz, w, d, wh, rh, ax, wall, roof, y0 in self.houses.near(x, z, 18 + r):
            if abs(x - hx) < w / 2 + r and abs(z - hz) < d / 2 + r and y < y0 + wh + rh + r:
                return 'a chalet'
        return None


# ---------------- disk cache ----------------
def _code_hash():
    try:
        with open(__file__, 'rb') as f:
            return hashlib.md5(f.read()).hexdigest()[:10]
    except Exception:
        return 'dev'


CODE_HASH = _code_hash()


def cache_root():
    base = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
    return os.path.join(base, 'cache')


def cache_file(world_key, name):
    """Return a cache path with a Windows-safe world directory name.

    Local map IDs are intentionally namespaced as ``local:<sha1>``. A colon is
    valid in a POSIX filename but invalid in a Windows directory component, so
    using the raw ID here caused the game to fail as soon as an imported DEM
    started preparing its height cache.
    """
    raw_key = str(world_key)
    safe_key = ''.join(ch if (ch.isalnum() or ch in '._-') else '_' for ch in raw_key)
    safe_key = safe_key.strip(' .') or 'world'
    reserved = {'CON', 'PRN', 'AUX', 'NUL'} | {f'COM{i}' for i in range(1, 10)} | {f'LPT{i}' for i in range(1, 10)}
    if safe_key.split('.')[0].upper() in reserved:
        safe_key = '_' + safe_key
    # Preserve uniqueness when sanitizing changes the original cache key.
    if safe_key != raw_key:
        digest = hashlib.sha1(raw_key.encode('utf-8', errors='replace')).hexdigest()[:8]
        safe_key = safe_key[:72] + '_' + digest
    d = os.path.join(cache_root(), CODE_HASH, safe_key)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, name)


def cache_trim():
    """Delete caches made by other versions of the game, then the oldest files above the size cap."""
    try:
        root = cache_root()
        if not os.path.isdir(root):
            return
        for d in os.listdir(root):
            if d != CODE_HASH:
                shutil.rmtree(os.path.join(root, d), ignore_errors=True)
        files = [(os.path.getmtime(p), os.path.getsize(p), p) for dp, _, fs in os.walk(root) for p in (os.path.join(dp, f) for f in fs)]
        total = sum(f[1] for f in files)
        if total > CACHE_MAX_MB * 1048576:
            for _, size, p in sorted(files):
                os.remove(p)
                total -= size
                if total < CACHE_MAX_MB * 1048576 * 0.8:
                    break
    except OSError as err:
        print('Cache cleanup skipped:', err)


def cache_clear():
    shutil.rmtree(cache_root(), ignore_errors=True)


def cache_save_npz(path, **arrays):
    try:
        tmp = path + '.tmp'
        with open(tmp, 'wb') as f:
            np.savez(f, **arrays)
        os.replace(tmp, path)
    except Exception as err:
        print('Cache write failed:', err)


def pack_mesh(mb):
    if not mb.v:
        return {}
    return dict(ov=np.array(mb.v, dtype=np.float32),
                oc=np.array([c if len(c) == 4 else (c[0], c[1], c[2], 1.0) for c in mb.c], dtype=np.float32),
                ot=np.array(mb.t, dtype=np.int32))


# ---------------- a seamless noise texture: grain that makes the ground look detailed up close ----------------
def make_detail_texture(size=128):
    def pv(ix, iz, seed, p):
        return _hash(ix % p, iz % p, seed)

    def pn(x, z, seed, p):
        ix, iz = math.floor(x), math.floor(z)
        fx, fz = x - ix, z - iz
        fx, fz = fx * fx * (3 - 2 * fx), fz * fz * (3 - 2 * fz)
        a, b, c, d = pv(ix, iz, seed, p), pv(ix + 1, iz, seed, p), pv(ix, iz + 1, seed, p), pv(ix + 1, iz + 1, seed, p)
        return a + (b - a) * fx + (c - a) * fz + (a - b - c + d) * fx * fz

    img = Image.new('RGB', (size, size))
    px = img.load()
    for i in range(size):
        for j in range(size):
            v = 0.5 * pn(i / size * 8, j / size * 8, 3, 8) + 0.3 * pn(i / size * 16, j / size * 16, 5, 16) + 0.2 * pn(i / size * 32, j / size * 32, 9, 32)
            g = int(255 * (0.80 + 0.30 * v))
            px[i, j] = (min(255, g), min(255, int(g * 0.99)), min(255, int(g * 0.97)))
    tex = Texture(img)
    try:
        tex.filtering = 'mipmap'
    except Exception:
        pass
    return tex


def make_water_textures():
    """Two seamless textures: soft ripples, and sparse sparkles (drawn additively over the sea)."""
    def pn(x, z, seed, p):
        ix, iz = math.floor(x), math.floor(z)
        fx, fz = x - ix, z - iz        fx, fz = fx * fx * (3 - 2 * fx), fz * fz * (3 - 2 * fz)
        h = lambda a, b: _hash(a % p, b % p, seed)
        a, b, c, d = h(ix, iz), h(ix + 1, iz), h(ix, iz + 1), h(ix + 1, iz + 1)
        return a + (b - a) * fx + (c - a) * fz + (a - b - c + d) * fx * fz
    size = 128
    rip, spk = Image.new('RGB', (size, size)), Image.new('RGBA', (size, size))
    rp, sp = rip.load(), spk.load()
    for i in range(size):
        for j in range(size):
            v = 0.6 * pn(i / size * 8, j / size * 8, 41, 8) + 0.4 * pn(i / size * 16, j / size * 16, 43, 16)
            g = int(255 * (0.78 + 0.22 * (1.0 - abs(2 * v - 1.0))))
            rp[i, j] = (g, g, g)
            q = pn(i / size * 32, j / size * 32, 47, 32) * 0.7 + pn(i / size * 64, j / size * 64, 49, 64) * 0.3
            a = int(255 * clamp((q - 0.66) / 0.20, 0.0, 1.0) ** 1.5)
            sp[i, j] = (255, 255, 255, a)
    out = []
    for img in (rip, spk):
        t = Texture(img)
        try:
            t.filtering = 'mipmap'
        except Exception:
            pass
        out.append(t)
    return out


# ---------------- the streaming terrain: a quadtree of tiles, fine near the plane, coarse far away ----------------
class Terrain:
    def __init__(self, world, tex):
        self.w, self.tex = world, tex
        self.root = Entity()
        self.water_root, self.glint_root, self.wtex = Entity(parent=self.root), Entity(parent=self.root), None
        S = MIN_LEAF
        while S < 2 * world.half:
            S *= 2
        self.S = S
        self.leaves, self.needed, self.pending = {}, {}, []
        self.gen, self.gen_key = None, None
        self.last = None
        self.last_y = None
        self.dirty = False
        self.timer = 0.0

    # --- which tiles are wanted around the player ---
    def select(self, px, py, pz):
        out, w = {}, self.w
        lim = w.half + 700
        stack = [(-self.S // 2, -self.S // 2, self.S)]
        while stack:
            x0, z0, s = stack.pop()
            if x0 > lim or x0 + s < -lim or z0 > lim or z0 + s < -lim:
                continue
            cx, cz = x0 + s / 2, z0 + s / 2
            ddx, ddz = max(0.0, abs(px - cx) - s / 2), max(0.0, abs(pz - cz) - s / 2)
            dy = max(0.0, py - w.bilin(cx, cz)) * 0.55
            if s > MIN_LEAF and math.sqrt(ddx * ddx + ddz * ddz + dy * dy) < s * SPLIT_K:
                h = s // 2
                stack += [(x0, z0, h), (x0 + h, z0, h), (x0, z0 + h, h), (x0 + h, z0 + h, h)]
            else:
                out[(x0, z0, s)] = (cx, cz)
        return out

    def animate(self, t):
        """Slide the ripple and sparkle layers over the sea."""
        try:
            ts = TextureStage.getDefault()
            self.water_root.setTexOffset(ts, t * 0.011, t * 0.007)
            self.glint_root.setTexOffset(ts, -t * 0.021, t * 0.015)
            self.glint_root.setTexScale(ts, 1.7, 1.7)
        except Exception:
            pass

    def make_water(self, wv, wc, wu, gv=None, gc=None, gu=None, triangles=None):
        """Build animated water; optional custom triangles allow lakes and narrow river strips."""
        if self.wtex is None:
            self.wtex = make_water_textures()
        out = []
        tris = list(_leaf_grid_tris(LEAF_N)) if triangles is None else triangles
        for V, C, U, tex, root, add in ((wv, wc, wu, self.wtex[0], self.water_root, False), (gv, gc, gu, self.wtex[1], self.glint_root, True)):
            if V is None:
                continue
            e = make_entity(root, Mesh(vertices=[Vec3(a, b, c) for a, b, c in V.tolist()], triangles=tris,
                                       colors=[Color(a, b, c, d) for a, b, c, d in C.tolist()], uvs=[Vec2(a, b) for a, b in U.tolist()]),
                            texture=tex, transparent=True)
            e.setDepthWrite(False)
            if add:
                try:
                    e.setAttrib(ColorBlendAttrib.make(ColorBlendAttrib.MAdd, ColorBlendAttrib.OIncomingAlpha, ColorBlendAttrib.OOne))
                except Exception:
                    pass
            out.append(e)
        return out

    def retarget(self, px, py, pz):
        self.last = (px, pz)
        self.last_y = py
        self.needed = self.select(px, py, pz)
        self.pending = sorted(
            (k for k in self.needed if k not in self.leaves and k != self.gen_key),
            key=lambda k: (self.needed[k][0] - px) ** 2 + (self.needed[k][1] - pz) ** 2,
        )
        self.dirty = True

    def update(self, px, py, pz, dt, budget=STREAM_BUDGET):
        self.timer -= dt
        moved = math.inf if self.last is None else math.hypot(px - self.last[0], pz - self.last[1])
        climbed = math.inf if self.last_y is None else abs(py - self.last_y)
        if self.last is None or (self.timer <= 0 and
                                 (moved >= TERRAIN_RETARGET_DISTANCE or climbed >= TERRAIN_RETARGET_ALTITUDE)):
            self.timer = 0.25
            self.retarget(px, py, pz)
        self.step(budget)

    def step(self, budget):
        t_end = perf_counter() + budget
        while perf_counter() < t_end:
            if self.gen is None:
                key = None
                while self.pending and key is None:
                    k = self.pending.pop(0)
                    if k not in self.leaves and k in self.needed:
                        key = k
                if key is None:
                    break
                self.gen, self.gen_key = self.build_leaf(key), key
            try:
                next(self.gen)
            except StopIteration as e:
                self.leaves[self.gen_key] = e.value
                self.gen, self.gen_key, self.dirty = None, None, True

        # Important: cleanup must not wait for the active tile generator to finish.
        # Dense city tiles can take many frames; without this, obsolete meshes accumulate.
        if self.dirty:
            self.cleanup()

    def cleanup(self):
        """Incrementally retire obsolete tiles once their replacement coverage exists."""
        self.dirty = False
        missing = [k for k in self.needed if k not in self.leaves]
        obsolete = [k for k in self.leaves if k not in self.needed]

        for k in obsolete:
            ax0, az0, size = k
            overlaps_unbuilt = False
            for n in missing:
                bx0, bz0, other_size = n
                if (bx0 < ax0 + size and ax0 < bx0 + other_size and
                        bz0 < az0 + size and az0 < bz0 + other_size):
                    overlaps_unbuilt = True
                    break
            if not overlaps_unbuilt:
                entities = self.leaves.pop(k, ())
                for entity in entities:
                    if entity is not None:
                        destroy(entity)

        # Safety valve for sustained fast flight or a slow renderer. Keep all wanted
        # tiles, but never retain an unbounded chain of obsolete transition tiles.
        excess = len(self.leaves) - MAX_STREAMED_TERRAIN_LEAVES
        if excess > 0:
            px, pz = self.last if self.last is not None else (0.0, 0.0)
            stale = [k for k in self.leaves if k not in self.needed]
            stale.sort(key=lambda k: (k[0] + k[2] * 0.5 - px) ** 2 +
                                     (k[1] + k[2] * 0.5 - pz) ** 2, reverse=True)
            for k in stale[:excess]:
                for entity in self.leaves.pop(k, ()):
                    if entity is not None:
                        destroy(entity)

    def build_all(self, px, py, pz):
        """Blocking-style build for loading screens (a generator that yields progress)."""
        self.retarget(px, py, pz)
        total = max(1, len(self.pending))
        while self.pending or self.gen is not None:
            if self.gen is None:
                k = self.pending.pop(0)
                if k in self.leaves:
                    continue
                self.gen, self.gen_key = self.build_leaf(k), k
            try:
                next(self.gen)
            except StopIteration as e:
                self.leaves[self.gen_key] = e.value
                self.gen, self.gen_key = None, None
            yield 1.0 - len(self.pending) / total
        self.cleanup()

    def finish_near(self, px, py, pz, radius):
        """Make sure every tile within `radius` exists right now (used at respawn)."""
        self.retarget(px, py, pz)
        for k in list(self.pending):
            cx, cz = self.needed[k]
            if (cx - px) ** 2 + (cz - pz) ** 2 < (radius + k[2]) ** 2:
                if self.gen_key == k:
                    continue
                g = self.build_leaf(k)
                try:
                    while True:
                        next(g)
                except StopIteration as e:
                    self.leaves[k] = e.value
                self.pending.remove(k)
        self.cleanup()

    # --- one tile: heights, baked light, texture coordinates, skirts, and the scenery on it ---
    def build_leaf(self, key):
        if np is not None and self.w.hm2d is not None:
            return self.build_leaf_np(key)
        return self.build_leaf_scalar(key)

    def build_leaf_scalar(self, key):
        x0, z0, s = key
        w, N = self.w, LEAF_N
        cs, n3, sea = s / N, N + 3, w.sea
        ht = []
        for i in range(n3):
            x = x0 + (i - 1) * cs
            ht.append([w.ground_true(x, z0 + (j - 1) * cs) for j in range(n3)])
            if i % 6 == 5:
                yield
        hr = [[v if v > sea else sea for v in row] for row in ht] if sea is not None else ht
        haze_amt, haze = HAZE_BY_SIZE.get(s, 0.5), w.haze
        tl = max(32.0, cs * 4)
        sun = SUN
        shadows = sun[1] < 0.85
        verts, cols, uvs = [], [], []
        for i in range(N + 1):
            x = x0 + i * cs
            ci = i + 1
            for j in range(N + 1):
                z = z0 + j * cs
                cj = j + 1
                h, t = hr[ci][cj], ht[ci][cj]
                hL, hR, hD, hU = hr[ci - 1][cj], hr[ci + 1][cj], hr[ci][cj - 1], hr[ci][cj + 1]
                dhx, dhz = (hR - hL) / (2 * cs), (hU - hD) / (2 * cs)
                ln = math.sqrt(dhx * dhx + 1 + dhz * dhz)
                nx, ny, nz = -dhx / ln, 1 / ln, -dhz / ln
                base = w.color(x, z, t, math.sqrt(dhx * dhx + dhz * dhz), h)
                d = nx * sun[0] + ny * sun[1] + nz * sun[2]
                d = d if d > 0 else 0.0
                sh = w.shadow(x, z, h) if (shadows and d > 0.02) else 0.0
                conc = ((hL + hR + hD + hU) * 0.25 - h) / cs
                ao = 1.0 - clamp(conc * 0.9, -0.15, 0.5) * 0.55
                f = (0.36 + 0.12 * ny + 0.64 * d * (1.0 - 0.72 * sh)) * ao
                col = lit(base, 0.2 if f < 0.2 else 1.1 if f > 1.1 else f, w.sun_tint, w.shade_tint)
                if haze_amt:
                    col = mix(col, haze, haze_amt)
                verts.append(Vec3(x, h, z))
                cols.append(Color(min(1.0, col[0] * 1.08), min(1.0, col[1] * 1.08), min(1.0, col[2] * 1.08), 1.0))
                uvs.append(Vec2(x / tl, z / tl))
            if i % 3 == 2:
                yield
        tris = []
        N1 = N + 1
        for i in range(N):
            for j in range(N):
                a = i * N1 + j
                tris.append((a, a + 1, a + N1 + 1))
                tris.append((a, a + N1 + 1, a + N1))
        # skirts hide the cracks between tiles of different detail
        depth = cs * 0.7 + 6.0
        edges = ([i * N1 for i in range(N1)], [i * N1 + N for i in range(N1)], list(range(N1)), [N * N1 + j for j in range(N1)])
        for edge in edges:
            base_i = len(verts)
            for idx in edge:
                v = verts[idx]
                verts.append(Vec3(v.x, v.y - depth, v.z))
                cols.append(cols[idx])
                uvs.append(uvs[idx])
            for k in range(len(edge) - 1):
                tris.append((edge[k], edge[k + 1], base_i + k + 1))
                tris.append((edge[k], base_i + k + 1, base_i + k))
        ents = [make_entity(self.root, Mesh(vertices=verts, triangles=tris, colors=cols, uvs=uvs), texture=self.tex)]
        yield
        detail = 3 if s <= 500 else 2 if s <= 1000 else 1 if s <= 2000 else 0
        mb = MeshBuilder()
        yield from w.objects(mb, x0, z0, s, detail)
        e = mb.build(self.root)
        if e is not None:
            ents.append(e)
        return ents

    # --- the fast version: a whole tile at once with numpy ---
    def build_leaf_np(self, key):
        x0, z0, s = key
        w, N = self.w, LEAF_N
        cf = cache_file(w.cache_key, 'tile_%d_%d_%d.npz' % key) if CACHE_ENABLED else None
        if cf and os.path.exists(cf):
            try:
                z = np.load(cf)
                tris = list(_leaf_grid_tris(N)) + [tuple(t) for t in z['tt'].tolist()]
                ents = [make_entity(self.root, Mesh(vertices=[Vec3(a, b, c) for a, b, c in z['tv'].tolist()], triangles=tris,
                                                    colors=[Color(a, b, c, 1.0) for a, b, c in z['tc'].tolist()],
                                                    uvs=[Vec2(a, b) for a, b in z['tu'].tolist()]), texture=self.tex)]
                yield
                if 'wv' in z.files:
                    g = ('gv' in z.files)
                    ents += self.make_water(z['wv'], z['wc'], z['wu'], z['gv'] if g else None, z['gc'] if g else None, z['gu'] if g else None)
                if 'iwv' in z.files and 'iwt' in z.files:
                    itris = [tuple(t) for t in z['iwt'].tolist()]
                    ents += self.make_water(z['iwv'], z['iwc'], z['iwu'], triangles=itris)
                if 'ov' in z.files:
                    ents.append(make_entity(self.root, Mesh(vertices=[Vec3(a, b, c) for a, b, c in z['ov'].tolist()],
                                                            triangles=[tuple(t) for t in z['ot'].tolist()],
                                                            colors=[Color(a, b, c, d) for a, b, c, d in z['oc'].tolist()])))
                return ents
            except Exception as err:
                print('Cache read failed, rebuilding tile:', err)
        cs, N1 = s / N, LEAF_N + 1
        idx = np.arange(-1, N + 2, dtype=np.float64)
        Xg = (x0 + idx * cs)[:, None] + np.zeros((1, N + 3))
        Zg = np.zeros((N + 3, 1)) + (z0 + idx * cs)[None, :]
        HT = w.ground_true_np(Xg, Zg)
        sea = w.sea
        sea_eps = float(getattr(w, 'sea_surface_epsilon', 0.0))
        # Inland water is a separate geographic layer. Sink the terrain bed slightly
        # beneath its mapped water surface so the water mesh cannot z-fight with land.
        inland_vertex_mask, inland_vertex_level = (w.water_sample_np(Xg, Zg)
                                                    if hasattr(w, 'water_sample_np') else
                                                    (np.zeros_like(HT, dtype=bool), np.zeros_like(HT)))
        inland_cells, inland_cell_levels = (w.water_cell_sample_np(x0, z0, cs, N)
                                              if hasattr(w, 'water_cell_sample_np') else
                                              (np.zeros((N, N), dtype=bool), np.zeros((N, N), dtype=np.float32)))
        if sea is not None:
            inland_cells &= inland_cell_levels > sea + 0.5
        terrain_ht = np.where(inland_vertex_mask,
                              np.minimum(HT, inland_vertex_level - 1.25), HT)
        if inland_cells.any():
            # Ensure water quads remain visible even in far, coarse terrain LODs:
            # lower the four terrain vertices under every cell containing water.
            cell_levels = np.where(inland_cells, inland_cell_levels, 0.0)
            cell_counts = inland_cells.astype(np.float32)
            vertex_sum = np.zeros((N + 1, N + 1), dtype=np.float32)
            vertex_count = np.zeros((N + 1, N + 1), dtype=np.float32)
            vertex_sum[:-1, :-1] += cell_levels
            vertex_sum[:-1, 1:] += cell_levels
            vertex_sum[1:, 1:] += cell_levels
            vertex_sum[1:, :-1] += cell_levels
            vertex_count[:-1, :-1] += cell_counts
            vertex_count[:-1, 1:] += cell_counts
            vertex_count[1:, 1:] += cell_counts
            vertex_count[1:, :-1] += cell_counts
            vertex_mask = vertex_count > 0
            vertex_level = vertex_sum / np.maximum(vertex_count, 1.0)
            inner = terrain_ht[1:-1, 1:-1]
            terrain_ht[1:-1, 1:-1] = np.where(vertex_mask,
                                                 np.minimum(inner, vertex_level - 1.25), inner)
        sea_wet = (HT[1:-1, 1:-1] <= sea + sea_eps) if sea is not None else None
        under_any = sea is not None and w.water_surface and bool(sea_wet.any())
        HR = terrain_ht if (under_any or sea is None) else np.maximum(terrain_ht, sea)
        yield
        h, t, X, Z = HR[1:-1, 1:-1], HT[1:-1, 1:-1], Xg[1:-1, 1:-1], Zg[1:-1, 1:-1]
        hL, hR, hD, hU = HR[:-2, 1:-1], HR[2:, 1:-1], HR[1:-1, :-2], HR[1:-1, 2:]
        dhx, dhz = (hR - hL) / (2 * cs), (hU - hD) / (2 * cs)
        ln = np.sqrt(dhx * dhx + 1 + dhz * dhz)
        nx, ny, nz = -dhx / ln, 1 / ln, -dhz / ln
        base = [np.asarray(c, dtype=np.float64) * np.ones_like(h) for c in w.color(X, Z, t, np.sqrt(dhx * dhx + dhz * dhz), h if not under_any else np.maximum(h, sea))]
        surf = base
        if under_any:                                   # the sea floor: sand fading to dark blue with depth
            depth = np.maximum(sea - t, 0.0)
            shore = w.color(X, Z, np.maximum(t, sea + 0.02), np.sqrt(dhx * dhx + dhz * dhz), np.maximum(t, sea))
            a = smooth01(0.0, 45.0, depth) * 0.85
            bed = [np.asarray(shore[k], dtype=np.float64) * (1 - a) + (0.04, 0.10, 0.20)[k] * a for k in range(3)]
            base = [np.where(t < sea, bed[k], base[k]) for k in range(3)]
        d = np.maximum(nx * SUN[0] + ny * SUN[1] + nz * SUN[2], 0.0)
        sh = w.shadow_np(X, Z, np.maximum(h, sea) if sea is not None else h) * (d > 0.02) if SUN[1] < 0.85 else 0.0
        conc = ((hL + hR + hD + hU) * 0.25 - h) / cs
        ao = 1.0 - np.clip(conc * 0.9, -0.15, 0.5) * 0.55
        f = np.clip((0.36 + 0.12 * ny + 0.64 * d * (1.0 - 0.72 * sh)) * ao, 0.2, 1.1)
        tt = np.clip((f - 0.3) / 0.7, 0.0, 1.0)
        st, ht, hz, ha = w.sun_tint, w.shade_tint, w.haze, HAZE_BY_SIZE.get(s, 0.5)
        col = np.stack([np.minimum(1.0, base[k] * f * (ht[k] + (st[k] - ht[k]) * tt)) * (1 - ha) + hz[k] * ha for k in range(3)], axis=-1)
        col = np.minimum(1.0, col * 1.08)
        yield
        tl = max(32.0, cs * 4)
        V = np.stack([X, h, Z], axis=-1).reshape(-1, 3)
        C = col.reshape(-1, 3)
        U = np.stack([X / tl, Z / tl], axis=-1).reshape(-1, 2)
        edges = ([i * N1 for i in range(N1)], [i * N1 + N for i in range(N1)], list(range(N1)), [N * N1 + j for j in range(N1)])
        depth_sk = cs * 0.7 + 6.0
        tris = list(_leaf_grid_tris(N))
        sk_idx = []
        base_i = N1 * N1
        for edge in edges:
            sk_idx.extend(edge)
            for k in range(len(edge) - 1):
                tris.append((edge[k], edge[k + 1], base_i + k + 1))
                tris.append((edge[k], base_i + k + 1, base_i + k))
            base_i += len(edge)
        sk = np.array(sk_idx)
        Vs = V[sk].copy()
        Vs[:, 1] -= depth_sk
        Vall, Call, Uall = np.concatenate([V, Vs]), np.concatenate([C, C[sk]]), np.concatenate([U, U[sk]])
        verts = [Vec3(a, b, c) for a, b, c in Vall.tolist()]
        cols = [Color(a, b, c, 1.0) for a, b, c in Call.tolist()]
        uvs = [Vec2(a, b) for a, b in Uall.tolist()]
        ents = [make_entity(self.root, Mesh(vertices=verts, triangles=tris, colors=cols, uvs=uvs), texture=self.tex)]
        water = {}
        if under_any:                                   # translucent sea surface: depth-tinted, foam at the shore
            depth = np.maximum(sea - t, 0.0)
            fw = float(np.clip(0.50 + 0.5 * SUN[1], 0.4, 1.0))
            tw = float(np.clip((fw - 0.3) / 0.7, 0.0, 1.0))
            foam = np.clip(1.0 - np.abs(t - sea) / 1.4, 0.0, 1.0) * (t <= sea + sea_eps)
            sc = np.stack([np.minimum(1.0, surf[k] * fw * (ht[k] + (st[k] - ht[k]) * tw)) * (1 - ha) + hz[k] * ha for k in range(3)], axis=-1)
            sc = sc * (1 - 0.85 * foam[..., None]) + 0.85 * foam[..., None]
            al = np.where(t <= sea + sea_eps, np.maximum(0.38 + 0.5 * smooth01(0.0, 40.0, depth), 0.9 * foam), 0.0)
            sea_surface_y = sea + sea_eps + (0.08 if sea_eps else 0.0)
            WV = np.stack([X, np.full_like(X, sea_surface_y), Z], axis=-1).reshape(-1, 3)
            wt = max(70.0, cs * 5)
            water = dict(wv=WV.astype(np.float32), wc=np.concatenate([sc.reshape(-1, 3), al.reshape(-1, 1)], axis=1).astype(np.float32),
                         wu=np.stack([X / wt, Z / wt], axis=-1).reshape(-1, 2).astype(np.float32))
            if s <= 1000:
                gal = np.where(t <= sea + sea_eps, 0.55 * (1.0 - foam), 0.0)
                GV = WV.copy()
                GV[:, 1] += 0.25
                water.update(gv=GV.astype(np.float32), gc=np.concatenate([np.ones((len(GV), 3)), gal.reshape(-1, 1)], axis=1).astype(np.float32),
                             gu=np.stack([X / 23.0, Z / 23.0], axis=-1).reshape(-1, 2).astype(np.float32))
            ents += self.make_water(water['wv'], water['wc'], water['wu'], water.get('gv'), water.get('gc'), water.get('gu'))

        # Lakes, reservoirs, ponds and waterways from OpenStreetMap. One independent
        # quad per selected terrain cell preserves narrow river paths at close range.
        inland_water = {}
        if hasattr(w, 'water_cell_sample_np') and getattr(w, 'water_mask2d', None) is not None:
            wi, wj = np.nonzero(inland_cells)
            if len(wi):
                count = len(wi)
                xa = x0 + wi.astype(np.float64) * cs
                xb = xa + cs
                za = z0 + wj.astype(np.float64) * cs
                zb = za + cs
                wy = np.asarray(inland_cell_levels[wi, wj], dtype=np.float64) + 0.35
                iwv = np.empty((count * 4, 3), dtype=np.float32)
                iwv[0::4] = np.stack([xa, wy, za], axis=1)
                iwv[1::4] = np.stack([xa, wy, zb], axis=1)
                iwv[2::4] = np.stack([xb, wy, zb], axis=1)
                iwv[3::4] = np.stack([xb, wy, za], axis=1)
                # Water uses the same animated ripple texture as the ocean, but with
                # a more opaque blue-green tint so small inland features stay visible.
                iwc = np.tile(np.array([[0.10, 0.40, 0.54, 0.88]], dtype=np.float32), (count * 4, 1))
                wt = max(35.0, cs * 0.24)
                iwu = np.empty((count * 4, 2), dtype=np.float32)
                iwu[0::4] = np.stack([xa / wt, za / wt], axis=1)
                iwu[1::4] = np.stack([xa / wt, zb / wt], axis=1)
                iwu[2::4] = np.stack([xb / wt, zb / wt], axis=1)
                iwu[3::4] = np.stack([xb / wt, za / wt], axis=1)
                base_ids = np.arange(count, dtype=np.int32) * 4
                iwt = np.empty((count * 2, 3), dtype=np.int32)
                iwt[0::2] = np.stack([base_ids, base_ids + 1, base_ids + 2], axis=1)
                iwt[1::2] = np.stack([base_ids, base_ids + 2, base_ids + 3], axis=1)
                inland_water = dict(iwv=iwv, iwc=iwc, iwu=iwu, iwt=iwt)
                ents += self.make_water(iwv, iwc, iwu, triangles=[tuple(t) for t in iwt.tolist()])
        yield
        detail = 3 if s <= 500 else 2 if s <= 1000 else 1 if s <= 2000 else 0
        mb = MeshBuilder()
        yield from w.objects(mb, x0, z0, s, detail)
        e = mb.build(self.root)
        if e is not None:
            ents.append(e)
        if cf:
            cache_save_npz(cf, tv=Vall.astype(np.float32), tc=Call.astype(np.float32), tu=Uall.astype(np.float32),
                           tt=np.array(tris[len(_leaf_grid_tris(N)):], dtype=np.int32), **water, **inland_water, **pack_mesh(mb))
        return ents


_GRID_TRIS = {}


def _leaf_grid_tris(N):
    t = _GRID_TRIS.get(N)
    if t is None:
        N1 = N + 1
        t = []
        for i in range(N):
            for j in range(N):
                a = i * N1 + j
                t.append((a, a + 1, a + N1 + 1))
                t.append((a, a + N1 + 1, a + N1))
        _GRID_TRIS[N] = t
    return t


# =====================================================================
#  MAP 2: ALPINE VALLEY VILLAGE  (24 km)
# =====================================================================
def mt_valley_x(z):
    return 520.0 * vsin(z / 2300.0) + 240.0 * vsin(z / 890.0 + 1.2)


class Mountains(World):
    key, title = 'mountains', 'Alpine valley'
    half, hm_step, sea, seed = 12000.0, 100.0, 6.0, 5
    sun_az, sun_el = 112.0, 26.0
    sun_tint, shade_tint = (1.0, 0.91, 0.76), (0.72, 0.82, 1.0)
    sky_zenith, sky_horizon = (0.15, 0.33, 0.70), (0.84, 0.85, 0.86)
    haze, fog_density = (0.78, 0.82, 0.88), 0.000042
    cloud_alt, cloud_cover = 3000.0, 0.34
    detail_amp, detail_ref = 40.0, 900.0
    start = (mt_valley_x(-7000.0), -7000.0, 0.0, 450.0)
    ceiling = 5200.0
    VILLAGES = [(-200.0, 520.0, 0.70, 'village'), (4750.0, 300.0, 0.55, 'hamlet'),
                (-5200.0, 280.0, 0.50, 'hamlet'), (7300.0, 260.0, 0.50, 'hamlet')]

    def __init__(self):
        super().__init__()
        self.vcenters = []
        for z, r, dens, kind in self.VILLAGES:
            cx = mt_valley_x(z) + (260 if kind == 'village' else 230)
            self.vcenters.append((cx, z, r, dens, kind))
        cx, cz = self.vcenters[0][:2]
        self.add_pad(cx, cz, 330.0, 260.0)
        self.init_trees(30.0)
        self.houses = Lattice(36.0, self._make_house)

    def after_prepare(self):
        cx, cz = self.vcenters[0][:2]
        y0 = self.ground(cx, cz) - 1.0
        self.add_struct('box', cx, cz + 4, 7, 12, y0 + 14, 'the church')
        self.add_struct('box', cx, cz - 9, 4.5, 4.5, y0 + 40, 'the church tower')

    def height(self, x, z):
        vx = mt_valley_x(z)
        dx = abs(x - vx)
        wall = smooth01(380.0, 2300.0, dx) ** 1.15
        wx = x + 1500.0 * (fbm(x * 0.00012, z * 0.00012, 61, 3) - 0.5)       # warp the domain: no straight ridges
        wz = z + 1500.0 * (fbm(x * 0.00012 + 5, z * 0.00012, 62, 3) - 0.5)
        m = fbm(wx * 0.00018, wz * 0.00018, 7, 4)
        rg = ridged(wx * 0.00036, wz * 0.00036, 11, 5)
        cut = smooth01(0.58, 0.78, fbm(wx * 0.00045 + 10, wz * 0.00045, 15, 3))
        peaks = (250.0 + 2100.0 * (0.25 * m + 0.75 * rg)) * (1 - 0.5 * cut * smooth01(900.0, 1800.0, dx))
        floor = 12.0 + 14.0 * fbm(x * 0.0015, z * 0.0015, 3, 3)
        edge = smooth01(0.70 * self.half, self.half, vmax(abs(x), abs(z)))
        rx = vx + 170.0 * vsin(z / 760.0)
        river = 24.0 * vexp(-((x - rx) / 55.0) ** 2)
        lake = 46.0 * vexp(-(vhypot(x - (mt_valley_x(3700.0) + 60), (z - 3700.0) * 0.75) / 650.0) ** 2)
        return floor + wall * peaks + edge * 1700.0 - river - lake

    def color(self, x, z, h, slope, hr):
        sea = self.sea
        water = mix((0.20, 0.46, 0.50), (0.04, 0.15, 0.30), vclamp((sea - h) / 24.0, 0, 1))
        dx = abs(x - mt_valley_x(z))
        n1 = value_noise(x * 0.004, z * 0.004, 21)
        n2 = value_noise(x * 0.0013, z * 0.0013, 22)
        n3 = value_noise(x * 0.012, z * 0.012, 23)
        # valley floor: patchwork of fields, gravel by the water
        fld = value_noise(x * 0.0065, z * 0.0065, 31)
        floor_c = mix((0.40, 0.58, 0.22), (0.62, 0.62, 0.30), smooth01(0.4, 0.7, fld))
        floor_c = mix(floor_c, (0.46, 0.37, 0.25), smooth01(0.72, 0.82, fld))
        c = mix(floor_c, (0.40, 0.52, 0.27), smooth01(60.0, 400.0, h))       # alpine meadow
        treeline = 1350.0 + 260.0 * (n2 - 0.5)
        forest = smooth01(30.0, 140.0, h) * (1.0 - smooth01(treeline - 220.0, treeline + 40.0, h))
        forest = forest * (1.0 - 0.9 * (1.0 - smooth01(380.0, 620.0, dx))) * smooth01(0.22, 0.38, n1)
        c = mix(c, mix((0.10, 0.25, 0.12), (0.17, 0.33, 0.14), n3), forest * (1.0 - smooth01(1.15, 1.7, slope)))
        rock = smooth01(0.95, 1.6, slope) + smooth01(treeline + 50.0, treeline + 500.0, h) * 0.7
        c = mix(c, mix((0.50, 0.47, 0.43), (0.38, 0.36, 0.35), n3), vclamp(rock, 0, 1))
        snow_line = 2050.0 + 250.0 * (n2 - 0.5)
        snow = smooth01(snow_line - 60.0, snow_line + 120.0, h) * (1.0 - 0.75 * smooth01(0.9, 1.7, slope))
        c = mix(c, (0.95, 0.96, 0.99), snow)
        c = mix(c, (0.58, 0.55, 0.47), 1.0 - smooth01(sea, sea + 3.5, h))     # shoreline
        c = mix(c, (0.87, 0.89, 0.93), 0.30 * (1.0 - smooth01(60.0, 220.0, h)))  # morning mist in the valley
        return cwhere(h <= sea, water, c)
    def tree_params(self, x, z, h, slope):
        if h < self.sea + 2 or slope > 1.3 or h > 1700:
            return None
        vx = mt_valley_x(z)
        dx = abs(x - vx)
        n = value_noise(x * 0.0035, z * 0.0035, 41)
        treeline = 1350.0 + 260.0 * (value_noise(x * 0.0013, z * 0.0013, 22) - 0.5)
        dens = (1.0 - smooth01(treeline - 250.0, treeline, h)) * smooth01(0.30, 0.50, n)
        if dx < 420:
            rx = vx + 170.0 * vsin(z / 760.0)
            near_river = 1.0 - smooth01(40.0, 160.0, abs(x - rx))
            dens = max(dens * 0.10, 0.5 * near_river)
            if near_river > 0.3:
                return (0.6 * dens, [('broad', 9, 17, 4.0, 6.5, (0.28, 0.45, 0.17))])
        if dens < 0.03:
            return None
        opts = [('pine', 14, 27, 3.2, 5.2, (0.11, 0.29, 0.14)), ('spruce', 16, 31, 3.0, 4.6, (0.08, 0.23, 0.13))]
        if h < 650:
            opts.append(('broad', 10, 19, 4.0, 6.0, (0.27, 0.43, 0.17)))
        return (0.80 * dens, opts)

    # ----- houses, farms, church -----
    def _make_house(self, ix, iz, cell):
        x = (ix + 0.15 + 0.7 * hrand(ix, iz, 501)) * cell
        z = (iz + 0.15 + 0.7 * hrand(ix, iz, 502)) * cell
        if abs(x) > self.half - 200 or abs(z) > self.half - 200:
            return None
        p = 0.0
        for cx, cz, r, dens, kind in self.vcenters:
            d = vhypot(x - cx, z - cz)
            if d < r:
                p = max(p, dens * (1.0 - smooth01(r * 0.25, r, d)))
        h, slope = self.ground_info(x, z)
        if p == 0.0 and abs(x - mt_valley_x(z)) < 700 and h < 120 and slope < 0.12:
            p = 0.0016                                    # lonely farms in the valley
        if h < self.sea + 3 or slope > 0.2 or hrand(ix, iz, 503) > p:
            return None
        if vhypot(x - self.vcenters[0][0], z - self.vcenters[0][1]) < 38:
            return None                                   # keep the church square free
        big = hrand(ix, iz, 504) < 0.12
        w, d = (14 + 6 * hrand(ix, iz, 505), 10 + 4 * hrand(ix, iz, 506)) if big else (8 + 5 * hrand(ix, iz, 505), 7 + 4 * hrand(ix, iz, 506))
        wall_h, roof_h = (6.0, 5.5) if big else (4.5 + 2.5 * hrand(ix, iz, 507), 3.2 + 2.2 * hrand(ix, iz, 508))
        wall = (0.52, 0.30, 0.20) if big else mix((0.90, 0.85, 0.74), (0.80, 0.70, 0.55), hrand(ix, iz, 509))
        roof = mix((0.66, 0.24, 0.16), (0.45, 0.30, 0.22), hrand(ix, iz, 510))
        return (x, z, w, d, wall_h, roof_h, hrand(ix, iz, 511) < 0.5, wall, roof, self.ground(x, z) - 0.8)

    def objects(self, mb, x0, z0, size, detail):
        x1, z1 = x0 + size, z0 + size
        if detail >= 1:
            cx, cz = self.vcenters[0][:2]
            if x0 <= cx < x1 and z0 <= cz < z1:
                self._church(mb, cx, cz)
        if detail < 3:
            return
        yield from self.scatter_trees(mb, x0, z0, x1, z1)
        for hx, hz, w, d, wh, rh, ax, wall, roof, y0 in self.houses.rect(x0, z0, x1, z1):
            if x0 <= hx < x1 and z0 <= hz < z1:
                mb.gable(hx, hz, w, d, y0, wh, rh, wall, roof, ax)
                mb.box(hx + w * 0.25, hz, 1.2, 1.2, y0 + wh + rh * 0.4, y0 + wh + rh + 1.6, (0.55, 0.5, 0.45))   # chimney
        yield
        self._road(mb, x0, z0, x1, z1)

    def _church(self, mb, cx, cz):
        y0 = self.ground(cx, cz) - 1.0
        mb.gable(cx, cz + 4, 12, 22, y0, 8, 6, (0.92, 0.91, 0.86), (0.50, 0.20, 0.15), along_x=False)
        mb.box(cx, cz - 9, 7, 7, y0, y0 + 27, (0.90, 0.89, 0.84))
        mb.pyramid(cx, cz - 9, 8.5, 8.5, y0 + 27, y0 + 40, (0.35, 0.40, 0.42))

    def _road(self, mb, x0, z0, x1, z1):
        zs = max(-self.half, z0 - 25.0)
        z = math.floor(zs / 25.0) * 25.0
        while z < min(z1 + 25.0, self.half):
            xa = mt_valley_x(z) + 330 + 40 * vsin(z / 400.0)
            xb = mt_valley_x(z + 25) + 330 + 40 * vsin((z + 25) / 400.0)
            if x0 - 20 < xa < x1 + 20:
                ya, yb = self.ground(xa, z), self.ground(xb, z + 25)
                if ya > self.sea + 1.5 and yb > self.sea + 1.5:
                    mb.flat([(xa - 4.5, ya + 0.5, z), (xa + 4.5, ya + 0.5, z), (xb + 4.5, yb + 0.5, z + 25), (xb - 4.5, yb + 0.5, z + 25)], (0.60, 0.54, 0.44))
            z += 25.0

    def hit(self, x, y, z, r):
        s = self.struct_hit(x, y, z, r)
        if s:
            return s
        if y - self.ground(x, z) < 90:
            for hx, hz, w, d, wh, rh, ax, wall, roof, y0 in self.houses.near(x, z, 18 + r):
                if abs(x - hx) < w / 2 + r and abs(z - hz) < d / 2 + r and y < y0 + wh + rh + r:
                    return 'a house'
            return self.tree_hit(x, y, z, r)
        return None


WORLD_CLASSES = {'mountains': Mountains}


# =====================================================================
#  AIRBASES: runway, hangars, tower, radar, tanks, tents, parked aircraft (shared by several maps)
# =====================================================================
class Airbase:
    """A flat compound. Boxes are axis-aligned, so the runway runs along x (rot 0) or along z (rot 90)."""

    def __init__(self, world, cx, cz, rot=0, civil=False, length=1900.0, label='the airbase'):
        self.w, self.cx, self.cz, self.rot90 = world, cx, cz, rot == 90
        self.civil, self.length, self.label = civil, length, label
        self.level = world.height(cx, cz)
        world.add_pad(cx, cz, length * 0.58, 420.0)
        world.bases.append(self)
        self.layout()

    def P(self, u, v):
        return (self.cx + v, self.cz + u) if self.rot90 else (self.cx + u, self.cz + v)

    def dims(self, wu, wv):
        return (wv, wu) if self.rot90 else (wu, wv)

    def layout(self):
        w, items = self.w, []
        L = self.length
        # (kind, u, v, wu, wv, height, colour)
        items.append(('rwy', 0, 0, L, 48, 0, (0.15, 0.15, 0.17)))
        items.append(('rwy', 0, 130, L * 0.92, 22, 0, (0.18, 0.18, 0.20)))            # taxiway
        for k in (-0.4, 0.0, 0.4):
            items.append(('rwy', L * k, 65, 22, 130, 0, (0.18, 0.18, 0.20)))          # connectors
        items.append(('rwy', 0, 255, L * 0.5, 190, 0, (0.40, 0.40, 0.42)))             # apron
        if self.civil:
            items.append(('term', -120, 380, 360, 55, 22, (0.78, 0.80, 0.84)))
            items.append(('term', 110, 380, 140, 55, 30, (0.70, 0.74, 0.80)))
            items.append(('tower', -330, 380, 9, 9, 52, (0.82, 0.82, 0.84)))
            for i in range(5):
                items.append(('jet', -300 + i * 135, 255, 38, 36, 12, [(0.92, 0.92, 0.94), (0.85, 0.30, 0.25), (0.25, 0.45, 0.80), (0.95, 0.80, 0.2), (0.4, 0.7, 0.45)][i]))
            for i in range(3):
                items.append(('hangar', 520 + i * 90, 330, 60, 48, 22, (0.55, 0.58, 0.62)))
            items.append(('tank', 700, 520, 0, 0, 12, (0.88, 0.88, 0.88)))
        else:
            for i in range(4):
                items.append(('hangar', -330 + i * 120, 400, 64, 48, 17, (0.36, 0.42, 0.33)))
            items.append(('tower', 200, 380, 9, 9, 34, (0.55, 0.57, 0.52)))
            items.append(('radar', 320, 470, 0, 0, 30, (0.75, 0.75, 0.78)))
            for i in range(3):
                items.append(('tank', -150 + i * 60, 560, 0, 0, 13, (0.62, 0.64, 0.60)))
            for i in range(8):
                items.append(('tent', -380 + (i % 4) * 36, 620 + (i // 4) * 30, 14, 9, 5, (0.33, 0.38, 0.27)))
            for i in range(6):
                items.append(('truck', -250 + i * 40, 500, 8, 3.2, 3.4, (0.30, 0.36, 0.26)))
            for i in range(3):
                items.append(('jet', -220 + i * 130, 255, 16, 12, 5, (0.42, 0.46, 0.52)))
            items.append(('sam', 440, 640, 0, 0, 8, (0.30, 0.35, 0.28)))
            items.append(('sam', -460, 660, 0, 0, 8, (0.30, 0.35, 0.28)))
        self.items = items
        for kind, u, v, wu, wv, h, col in items:
            x, z = self.P(u, v)
            wx, wz = self.dims(wu, wv)
            if kind in ('hangar', 'term'):
                w.add_struct('box', x, z, wx / 2, wz / 2, self.level + h + 8, self.label + ' building')
            elif kind == 'tower':
                w.add_struct('box', x, z, wx / 2, wz / 2, self.level + h + 8, 'the control tower')
            elif kind in ('tank', 'radar'):
                w.add_struct('cyl', x, z, 14, 14, self.level + h + 6, self.label + ' structure')

    def emit(self, mb, x0, z0, x1, z1, detail):
        w = self.w
        for kind, u, v, wu, wv, h, col in self.items:
            x, z = self.P(u, v)
            wx, wz = self.dims(wu, wv)
            if kind == 'rwy':
                if detail < 2 or x + wx / 2 < x0 or x - wx / 2 > x1 or z + wz / 2 < z0 or z - wz / 2 > z1:
                    continue
                n = max(1, int(max(wx, wz) / 200))
                for k in range(n):
                    if self.rot90:
                        za, zb, xa, xb = z - wz / 2 + wz * k / n, z - wz / 2 + wz * (k + 1) / n, x - wx / 2, x + wx / 2
                    else:
                        xa, xb, za, zb = x - wx / 2 + wx * k / n, x - wx / 2 + wx * (k + 1) / n, z - wz / 2, z + wz / 2
                    if xb < x0 or xa > x1 or zb < z0 or za > z1:
                        continue
                    y = w.ground(xa, za) + 0.9
                    mb.flat([(xa, y, za), (xb, y, za), (xb, y, zb), (xa, y, zb)], col)
                if detail >= 3 and wu == self.length:        # centre-line dashes on the main runway
                    for k in range(int(wu / 60)):
                        d0 = -wu / 2 + 30 + k * 60
                        px, pz = self.P(d0, 0)
                        if x0 <= px < x1 and z0 <= pz < z1:
                            ax, az = self.dims(30, 1.2)
                            y = w.ground(px, pz) + 1.3
                            mb.flat([(px - ax / 2, y, pz - az / 2), (px + ax / 2, y, pz - az / 2), (px + ax / 2, y, pz + az / 2), (px - ax / 2, y, pz + az / 2)], (0.92, 0.92, 0.92))
                continue
            if not (x0 <= x < x1 and z0 <= z < z1):
                continue
            y0 = w.ground(x, z) - 0.3
            big = kind in ('hangar', 'term', 'tower', 'tank', 'radar')
            if detail < (2 if big else 3):
                continue
            if kind == 'hangar':
                mb.box(x, z, wx, wz, y0, y0 + h * 0.7, col)
                mb.gable(x, z, wx - 2, wz - 2, y0 + h * 0.7, 0.01, h * 0.45, col, mulc(col, 0.8), along_x=not self.rot90, overhang=0.5)
            elif kind == 'term':
                mb.box(x, z, wx, wz, y0, y0 + h, col, bands=[y0 + 4, y0 + 11] if detail >= 3 else None, band_rgb=((0.15, 0.22, 0.30), 5.0))
            elif kind == 'tower':
                mb.cyl(x, z, 3.6, y0, y0 + h, col, r1=2.6, sides=8)
                mb.box(x, z, 11, 11, y0 + h, y0 + h + 7, (0.25, 0.35, 0.45), roof=(0.8, 0.8, 0.82))
            elif kind == 'tank':
                mb.cyl(x, z, 13, y0, y0 + h, col, sides=10, cap_rgb=mulc(col, 0.8))
            elif kind == 'radar':
                mb.cyl(x, z, 2.2, y0, y0 + h, col, sides=6)
                mb.blob(x, y0 + h + 4, z, 12, 5, 12, (0.9, 0.9, 0.92))
            elif kind == 'tent':
                mb.gable(x, z, wx, wz, y0, 2.6, 2.6, col, mulc(col, 0.85), along_x=not self.rot90, overhang=0.2)
            elif kind == 'truck':
                mb.box(x, z, wx, wz, y0 + 0.4, y0 + h, col)
                mb.box(x + (wx * 0.38 if not self.rot90 else 0), z + (wx * 0.38 if self.rot90 else 0), 2.2, 2.8, y0 + 0.4, y0 + h * 0.8, mulc(col, 1.2))
            elif kind == 'sam':
                mb.cyl(x, z, 4, y0, y0 + 2, (0.3, 0.32, 0.28), sides=6)
                for s in (-1, 1):
                    mb.box(x + s * 2, z, 1.2, 9, y0 + 2.2, y0 + 3.4, (0.62, 0.62, 0.6))
            elif kind == 'jet':
                lx, lz = self.dims(wu, wv)
                mb.box(x, z, lx, lz * 0.14, y0 + 1.0, y0 + 3.6, col)                              # fuselage
                span = lz * 0.9 if not self.rot90 else lx * 0.9
                mb.box(x, z, (lx * 0.32 if not self.rot90 else span), (span if not self.rot90 else lz * 0.32), y0 + 1.3, y0 + 1.9, mulc(col, 0.9))  # wings
                tx, tz = (x - lx * 0.42, z) if not self.rot90 else (x, z - lz * 0.42)
                mb.box(tx, tz, 1.2 if not self.rot90 else 0.5, 0.5 if not self.rot90 else 1.2, y0 + 1.0, y0 + 6.0, mulc(col, 0.8))  # fin


def base_hit(world, x, y, z, r):
    return world.struct_hit(x, y, z, r)


# =====================================================================
#  MAP 1: METROPOLIS  (16 km)
# =====================================================================
BLOCK, STREET, AVENUE = 100.0, 28.0, 46.0


def street_w(k):
    return AVENUE if k % 6 == 0 else STREET


class City(World):
    key, title = 'city', 'Metropolis'
    half, hm_step, sea, seed = 8000.0, 100.0, -1.0, 11
    sun_az, sun_el = 150.0, 40.0
    sun_tint, shade_tint = (1.0, 0.96, 0.88), (0.78, 0.86, 1.0)
    sky_zenith, sky_horizon = (0.16, 0.37, 0.78), (0.76, 0.86, 0.95)
    haze, fog_density = (0.76, 0.84, 0.92), 0.000048
    cloud_alt, cloud_cover = 2400.0, 0.36
    detail_amp, detail_ref = 16.0, 400.0
    start = (0.0, -7300.0, 0.0, 380.0)
    ceiling = 4500.0
    AP = (-4300.0, 3300.0)

    def __init__(self):
        super().__init__()
        self._blocks = {}
        self.init_trees(34.0)
        Airbase(self, self.AP[0], self.AP[1], 0, civil=True, length=2600.0, label='the airport')

    def after_prepare(self):
        self.add_struct('cyl', 380.0, -300.0, 30, 30, self.ground(380.0, -300.0) + 240, 'the needle tower')
        self.add_struct('cyl', 2700.0, 900.0, 125, 125, self.ground(2700.0, 900.0) + 32, 'the stadium')

    def river_z(self, x):
        return -1300.0 + 1500.0 * vsin(x / 2600.0 + 0.6) + 800.0 * vsin(x / 1100.0 + 2.0)

    def height(self, x, z):
        r = vhypot(x, z)
        d = abs(z - self.river_z(x))
        river = 12.0 * (1.0 - smooth01(110.0, 270.0, d))
        hills = smooth01(5200.0, 7400.0, r) * (60.0 + 190.0 * fbm(x * 0.0007, z * 0.0007, 9, 4))
        edge = smooth01(0.78 * self.half, self.half, vmax(abs(x), abs(z)))
        ridge = edge * 1100.0 * (0.35 + fbm(x * 0.0005, z * 0.0005, 13, 3))
        return 3.0 * fbm(x * 0.002, z * 0.002, 4, 3) + hills + ridge - river

    def color(self, x, z, h, slope, hr):
        water = mix((0.22, 0.42, 0.50), (0.06, 0.19, 0.33), vclamp((self.sea - h) / 11.0, 0, 1))
        r = vhypot(x, z)
        urban = 1.0 - smooth01(5200.0, 6600.0, r)
        n = value_noise(x * 0.003, z * 0.003, 31)
        c = mix((0.36, 0.50, 0.24), (0.29, 0.42, 0.20), n)
        forest = smooth01(60.0, 160.0, h) * (1 - smooth01(700.0, 1000.0, h)) * smooth01(0.28, 0.48, value_noise(x * 0.004, z * 0.004, 32))
        c = mix(c, (0.13, 0.28, 0.14), forest)
        c = mix(c, (0.50, 0.48, 0.45), vclamp(smooth01(0.8, 1.5, slope) + smooth01(900.0, 1300.0, h) * 0.8, 0, 1))
        c = mix(c, (0.94, 0.95, 0.98), smooth01(1250.0, 1550.0, h))
        c = mix(c, (0.46, 0.46, 0.47), urban * 0.85)
        ap = vhypot(x - self.AP[0], z - self.AP[1])
        c = mix(c, (0.40, 0.46, 0.34), 0.7 * (1 - smooth01(1400.0, 2000.0, ap)))
        return cwhere(h <= self.sea, water, mix(c, (0.76, 0.70, 0.52), 1.0 - smooth01(self.sea, self.sea + 3.0, h)))
    def tree_params(self, x, z, h, slope):
        r = vhypot(x, z)
        if h < 4 or slope > 1.2 or h > 900 or r < 5600:
            return None
        n = value_noise(x * 0.004, z * 0.004, 32)
        dens = smooth01(0.30, 0.50, n) * (smooth01(5600, 6800, r)) * (1 - smooth01(500, 900, h))
        if dens < 0.03:
            return None
        return (0.6 * dens, [('broad', 9, 17, 4.0, 6.5, (0.26, 0.42, 0.17)), ('pine', 13, 24, 3.2, 5.0, (0.12, 0.30, 0.15))])

    # ----- one city block: its buildings (deterministic, cached) -----
    def block_data(self, bi, bj):
        key = (bi, bj)
        b = self._blocks.get(key)
        if b is not None:
            return b
        if len(self._blocks) > 40000:
            self._blocks.clear()
        s = 7000
        cx, cz = (bi + 0.5) * BLOCK, (bj + 0.5) * BLOCK
        r = vhypot(cx, cz)
        bld, park = [], False
        g, slope = self.ground_info(cx, cz)
        if (r < 6800 and g > 0.9 and slope < 0.12 and abs(cx) < self.half - 200 and abs(cz) < self.half - 200
                and vhypot(cx - self.AP[0], cz - self.AP[1]) > 1750):
            wl = BLOCK - (street_w(bi) + street_w(bi + 1)) / 2 - 4
            dl = BLOCK - (street_w(bj) + street_w(bj + 1)) / 2 - 4
            u = hrand(bi, bj, s)
            y0 = g - 0.3
            if r > 1500 and u < 0.09:
                park = True
            elif r < 5600 or hrand(bi, bj, s + 1) < 0.30:
                if r < 3500:
                    parts = (1, 1, 2, 4, 4)[int(hrand(bi, bj, s + 2) * 5) % 5]
                    if parts == 1:
                        lots = [(0, 0, wl, dl)]
                    elif parts == 2:
                        lots = [(-wl / 4, 0, wl / 2 - 3, dl), (wl / 4, 0, wl / 2 - 3, dl)]
                    else:
                        qx, qz = wl / 4, dl / 4
                        lots = [(-qx, -qz, wl / 2 - 3, dl / 2 - 3), (qx, -qz, wl / 2 - 3, dl / 2 - 3), (-qx, qz, wl / 2 - 3, dl / 2 - 3), (qx, qz, wl / 2 - 3, dl / 2 - 3)]
                    for k, (ox, oz, w, d) in enumerate(lots):
                        v = hrand(bi, bj, s + 10 + k)
                        if r < 1500:
                            h = 60 + 340 * (1 - r / 1500.0) ** 1.2 * v ** 0.7 + 30 * hrand(bi, bj, s + 20 + k)
                            col = [(0.34, 0.46, 0.60), (0.28, 0.38, 0.50), (0.56, 0.61, 0.67), (0.20, 0.28, 0.38), (0.63, 0.53, 0.40)][int(hrand(bi, bj, s + 30 + k) * 5) % 5]
                            style = 'glass'
                        else:
                            h = 22 + 85 * (1 - (r - 1500) / 2000.0) * v + 8 * hrand(bi, bj, s + 20 + k)
                            col = [(0.77, 0.73, 0.65), (0.63, 0.41, 0.33), (0.83, 0.81, 0.77), (0.55, 0.58, 0.62)][int(hrand(bi, bj, s + 30 + k) * 4) % 4]
                            style = 'office' if v > 0.4 else 'plain'
                        bld.append((cx + ox, cz + oz, w, d, h, col, style, y0))
                else:                                     # residential: rows of houses with gardens
                    for ix in range(3):
                        for iz in range(3):
                            if hrand(bi * 3 + ix, bj * 3 + iz, s + 40) < 0.82:
                                hx, hz = cx + (ix - 1) * wl / 3.1, cz + (iz - 1) * dl / 3.1
                                hw, hd = 12 + 5 * hrand(bi * 3 + ix, bj * 3 + iz, s + 41), 10 + 4 * hrand(bi * 3 + ix, bj * 3 + iz, s + 42)
                                col = [(0.88, 0.82, 0.70), (0.80, 0.55, 0.45), (0.72, 0.78, 0.82), (0.90, 0.88, 0.80)][int(hrand(bi * 3 + ix, bj * 3 + iz, s + 43) * 4) % 4]
                                bld.append((hx, hz, hw, hd, 6 + 3 * hrand(bi * 3 + ix, bj * 3 + iz, s + 44), col, 'house', y0))
        b = (park, bld, cx, cz, g)
        self._blocks[key] = b
        return b

    def objects(self, mb, x0, z0, size, detail):
        x1, z1 = x0 + size, z0 + size
        for base in self.bases:
            base.emit(mb, x0, z0, x1, z1, detail)
        if detail in (0, 1):
            yield from self._aggregate(mb, x0, z0, x1, z1, 3 if detail == 0 else 2)
        rl = {3: 99999.0, 2: 6800.0, 1: 4200.0, 0: 1700.0}[detail]
        minh = {3: 0, 2: 18.0, 1: 90.0, 0: 170.0}[detail]
        bi0, bi1 = int(math.floor(max(x0, -rl) / BLOCK)), int(math.floor(min(x1, rl) / BLOCK))
        bj0, bj1 = int(math.floor(max(z0, -rl) / BLOCK)), int(math.floor(min(z1, rl) / BLOCK))
        n = 0
        for bi in range(bi0, bi1 + 1):
            for bj in range(bj0, bj1 + 1):
                park, bld, cx, cz, g = self.block_data(bi, bj)
                if park and detail >= 3:
                    yy = g + 0.6
                    mb.flat([(cx - 36, yy, cz - 36), (cx + 36, yy, cz - 36), (cx + 36, yy, cz + 36), (cx - 36, yy, cz + 36)], (0.30, 0.52, 0.24))
                    for tx in (-20, 0, 20):
                        for tz in (-20, 0, 20):
                            if hrand(bi * 3 + tx, bj * 3 + tz, 77) < 0.7:
                                mb.tree('broad', cx + tx + 3 * hrand(tx, tz, bi), g, cz + tz, 11 + 5 * hrand(tx, tz, bj), 5.0, (0.24, 0.45, 0.18), bi + bj)
                for bx, bz, w, d, h, col, style, y0 in bld:
                    if h < minh and style != 'house':
                        continue
                    if style == 'house':
                        if detail >= 3:
                            mb.gable(bx, bz, w, d, y0, h, 3.5, col, (0.55, 0.28, 0.22), hrand(bi, bj, int(bx)) < 0.5)
                        continue
                    bands = None
                    if detail >= 3 and style != 'plain' and h >= 26:
                        step = 11.0 if style == 'glass' else 15.0
                        bands = [y0 + 6 + i * step for i in range(int((h - 8) / step))]
                    mb.box(bx, bz, w, d, y0, y0 + h, col, roof=mulc(col, 1.15), bands=bands, band_rgb=((0.10, 0.15, 0.22), 6.0 if style == 'glass' else 4.5))
                    if h > 110:
                        mb.box(bx, bz, w * 0.62, d * 0.62, y0 + h, y0 + h * 1.09, col)
                        if h > 190 and detail >= 2:
                            mb.cyl(bx, bz, 0.9, y0 + h * 1.09, y0 + h * 1.09 + 38, (0.7, 0.7, 0.72), sides=4, cap=False)
                n += 1
            if n % 30 == 0:
                yield
        if detail >= 3:
            yield from self._streets(mb, x0, z0, x1, z1)
            yield from self.scatter_trees(mb, x0, z0, x1, z1)
        if detail >= 1:
            self._landmarks(mb, x0, z0, x1, z1)

    def _aggregate(self, mb, x0, z0, x1, z1, g):
        """Far away the city is drawn as clumps of blocks (g x g blocks per box) so it still looks like a sprawl."""
        G = g * BLOCK
        gi0, gi1 = int(math.floor(max(x0, -6800) / G)), int(math.floor(min(x1, 6800) / G))
        gj0, gj1 = int(math.floor(max(z0, -6800) / G)), int(math.floor(min(z1, 6800) / G))
        for gi in range(gi0, gi1 + 1):
            for gj in range(gj0, gj1 + 1):
                tot = area = 0.0
                y0 = None
                for bi in range(gi * g, gi * g + g):
                    for bj in range(gj * g, gj * g + g):
                        park, bld, cx, cz, gr = self.block_data(bi, bj)
                        if y0 is None:
                            y0 = gr
                        for b in bld:
                            a = b[2] * b[3]
                            tot += b[4] * a
                            area += a
                if area < G * G * 0.08:
                    continue
                hm = tot / area
                if hm < 10:
                    continue
                cov = min(0.9, area / (G * G))
                v = hrand(gi, gj, 91)
                w = G * (0.70 + 0.22 * cov)
                col = mix((0.60, 0.58, 0.55), (0.50, 0.55, 0.62), v)
                mb.box((gi + 0.5) * G + (hrand(gi, gj, 92) - 0.5) * G * 0.12, (gj + 0.5) * G + (hrand(gi, gj, 93) - 0.5) * G * 0.12,
                       w, w * (0.8 + 0.2 * hrand(gi, gj, 94)), y0 - 0.3, y0 + hm * (0.75 + 0.55 * hrand(gi, gj, 95)), col, roof=mulc(col, 1.12))
            yield

    def _streets(self, mb, x0, z0, x1, z1):
        for axis in (0, 1):                                   # 0: streets running along z, 1: along x
            lo, hi = (x0, x1) if axis == 0 else (z0, z1)
            for k in range(int(math.floor(lo / BLOCK)), int(math.floor(hi / BLOCK)) + 2):
                c, wd = k * BLOCK, street_w(k)
                if not (lo - wd <= c <= hi + wd) or abs(c) > 6900:
                    continue
                a0, a1 = (z0, z1) if axis == 0 else (x0, x1)
                a = math.floor(max(a0, -6900) / 50.0) * 50.0
                while a < min(a1, 6900):
                    p0 = (c, a) if axis == 0 else (a, c)
                    p1 = (c, a + 50) if axis == 0 else (a + 50, c)                    g0, g1 = self.ground_true(*p0), self.ground_true(*p1)
                    if vhypot(*p0) < 6300:
                        wet = g0 < 0.9 or g1 < 0.9
                        y0v = max(g0, 4.2 if wet else 0) + 0.5
                        y1v = max(g1, 4.2 if wet else 0) + 0.5
                        hw = wd / 2

                        def quad(off0, off1, yo, col):
                            if axis == 0:
                                pts = [(c + off0, y0v + yo, a), (c + off1, y0v + yo, a), (c + off1, y1v + yo, a + 50), (c + off0, y1v + yo, a + 50)]
                            else:
                                pts = [(a, y0v + yo, c + off0), (a, y0v + yo, c + off1), (a + 50, y1v + yo, c + off1), (a + 50, y1v + yo, c + off0)]
                            mb.flat(pts, col)
                        quad(-hw, hw, 0.0, (0.15, 0.15, 0.17))
                        quad(-hw - 3.5, -hw, 0.25, (0.55, 0.55, 0.53))
                        quad(hw, hw + 3.5, 0.25, (0.55, 0.55, 0.53))
                        quad(-0.35, 0.35, 0.12, (0.92, 0.80, 0.25) if wd == AVENUE else (0.85, 0.85, 0.85))
                        if wet:                                    # bridge: piers and rails
                            mx, mz = ((c, a + 25) if axis == 0 else (a + 25, c))
                            for sgn in (-1, 1):
                                px, pz = (c + sgn * (hw - 3), mz) if axis == 0 else (mx, c + sgn * (hw - 3))
                                mb.box(px, pz, 3.5, 3.5, -8.0, 4.4, (0.52, 0.52, 0.50))
                                rx, rz = (c + sgn * hw, mz) if axis == 0 else (mx, c + sgn * hw)
                                mb.box(rx, rz, 0.7 if axis == 0 else 50, 50 if axis == 0 else 0.7, 4.6, 5.8, (0.65, 0.66, 0.68))
                    a += 50.0
                yield

    def _landmarks(self, mb, x0, z0, x1, z1):
        nx, nz = 380.0, -300.0                                    # the needle tower
        if x0 <= nx < x1 and z0 <= nz < z1:
            y0 = self.ground(nx, nz)
            mb.cyl(nx, nz, 9, y0, y0 + 190, (0.86, 0.86, 0.88), r1=4.5, sides=10)
            mb.cyl(nx, nz, 30, y0 + 175, y0 + 184, (0.80, 0.82, 0.86), sides=14, cap_rgb=(0.9, 0.9, 0.92))
            mb.cyl(nx, nz, 22, y0 + 184, y0 + 192, (0.30, 0.42, 0.55), sides=14)
            mb.cyl(nx, nz, 4.5, y0 + 192, y0 + 235, (0.75, 0.2, 0.2), r1=0.8, sides=6)
        sx, sz = 2700.0, 900.0                                    # the stadium
        if x0 <= sx < x1 and z0 <= sz < z1:
            y0 = self.ground(sx, sz)
            for k in range(16):
                a = 2 * math.pi * k / 16
                mb.cyl(sx + 95 * math.cos(a), sz + 120 * vsin(a), 22, y0, y0 + 30, (0.75, 0.75, 0.78), r1=17, sides=6)
            mb.flat([(sx - 70, y0 + 0.6, sz - 90), (sx + 70, y0 + 0.6, sz - 90), (sx + 70, y0 + 0.6, sz + 90), (sx - 70, y0 + 0.6, sz + 90)], (0.25, 0.55, 0.25))

    def hit(self, x, y, z, r):
        s = self.struct_hit(x, y, z, r)
        if s:
            return s
        if y > 400:
            return None
        park, bld, cx, cz, g = self.block_data(int(math.floor(x / BLOCK)), int(math.floor(z / BLOCK)))
        for bx, bz, w, d, h, col, style, y0 in bld:
            if abs(x - bx) < w / 2 + r and abs(z - bz) < d / 2 + r and y < y0 + h * (1.1 if h > 110 else 1.0) + (38 if h > 190 else 0) + r:
                return 'a building'
        return self.tree_hit(x, y, z, r) if y - g < 80 and not bld else None


WORLD_CLASSES['city'] = City


# =====================================================================
#  MAP 3: ARCHIPELAGO  (24 km): a coast, jungle islands, a volcano, reefs, boats, lighthouses
# =====================================================================
class Beach(World):
    key, title = 'beach', 'Archipelago'
    half, hm_step, sea, seed = 12000.0, 100.0, 0.0, 9
    sun_az, sun_el = 200.0, 52.0
    sun_tint, shade_tint = (1.0, 0.97, 0.88), (0.80, 0.90, 1.0)
    sky_zenith, sky_horizon = (0.12, 0.42, 0.85), (0.70, 0.88, 0.96)
    haze, fog_density = (0.72, 0.88, 0.95), 0.000040
    cloud_alt, cloud_cover = 1900.0, 0.50
    detail_amp, detail_ref = 18.0, 300.0
    start = (-9400.0, 0.0, 90.0, 320.0)
    ceiling = 4500.0
    VOLCANO = (3600.0, -2600.0)

    def __init__(self):
        super().__init__()
        self.init_trees(28.0)
        self.boats = Lattice(420.0, self._make_boat)
        Airbase(self, -9700.0, -3800.0, 90, civil=False, length=1500.0, label='the coast base')

    def after_prepare(self):
        for tx, tz in ((-4200.0, 5200.0), (6500.0, 3300.0)):
            self.add_struct('cyl', tx, tz, 8, 8, self.ground(tx, tz) + 58, 'the lighthouse')

    def height(self, x, z):
        n = fbm(x * 0.00055 + 3, z * 0.00055, 21, 5)
        isl = vwhere(n > 0.585, (n - 0.585) * 1300.0, (n - 0.585) * 140.0)
        cs = x + 8500.0 + 1300.0 * (fbm(x * 0.0004, z * 0.0004, 71, 3) - 0.5) * 2         # a winding coastline
        main = vwhere(cs < 0,
                      vmin(60.0, -cs * 0.06) + (30.0 + 160.0 * fbm(x * 0.0009, z * 0.0009, 5, 3)) * smooth01(0.0, 1800.0, -cs),
                      vmax(-45.0, -cs * 0.03))
        vx, vz = self.VOLCANO
        d = vhypot(x - vx, z - vz) * (0.8 + 0.4 * fbm(x * 0.0008, z * 0.0008, 73, 3))
        cone = 820.0 * (1.0 - smooth01(0.0, 1800.0, d)) ** 1.6
        crater = 150.0 * vexp(-(d / 230.0) ** 2)
        h = vmax(isl, main)
        return vwhere(d < 2400, vmax(h, cone - crater - 25.0), h)

    def color(self, x, z, h, slope, hr):
        d = -h
        w = mix((0.60, 0.93, 0.88), (0.10, 0.58, 0.82), smooth01(0.0, 7.0, d))                 # turquoise shallows
        w = mix(w, (0.04, 0.22, 0.52), smooth01(8.0, 60.0, d))                                  # deep blue
        reef = smooth01(0.58, 0.72, value_noise(x * 0.004, z * 0.004, 51)) * (1 - smooth01(3.0, 9.0, d))
        w = mix(w, (0.35, 0.58, 0.42), reef * 0.7)                                             # coral
        foam = (1 - smooth01(0.0, 1.6, d)) * (0.55 + 0.45 * vsin((x + z) * 0.11 + value_noise(x * 0.01, z * 0.01, 52) * 9))
        water = mix(w, (0.95, 0.99, 1.0), vclamp(foam, 0, 1) * 0.8)
        n = value_noise(x * 0.005, z * 0.005, 53)
        sand = 1.0 - smooth01(2.0, 7.0, h)
        c = mix((0.30, 0.48, 0.20), (0.18, 0.36, 0.16), n)                                     # jungle floor
        c = mix(c, (0.28, 0.40, 0.20), smooth01(120.0, 320.0, h))
        c = mix(c, (0.46, 0.43, 0.40), smooth01(0.85, 1.5, slope) + smooth01(380.0, 700.0, h) * 0.6)
        vx, vz = self.VOLCANO
        dv = vhypot(x - vx, z - vz)
        near = dv < 1700
        c = mix(c, (0.20, 0.18, 0.18), vwhere(near, smooth01(450.0, 760.0, h), 0.0))           # volcanic ash
        c = mix(c, (1.0, 0.45, 0.08), vwhere(near, vwhere(dv < 220, smooth01(120.0, 40.0, dv), 0.0), 0.0))   # lava
        return cwhere(h <= 0.0, water, mix(c, (0.94, 0.87, 0.66), sand))

    def tree_params(self, x, z, h, slope):
        if h < 2.0 or slope > 1.3 or h > 480:
            return None
        n = value_noise(x * 0.006, z * 0.006, 54)
        if h < 9.0:
            return (0.34 * smooth01(1.5, 3.0, h), [('palm', 10, 15, 3.0, 4.2, (0.28, 0.60, 0.22))])
        dens = smooth01(0.22, 0.42, n) * (1 - smooth01(300, 480, h))
        if dens < 0.03:
            return None
        return (0.75 * dens, [('broad', 12, 24, 5.0, 8.0, (0.14, 0.40, 0.14)), ('palm', 11, 17, 3.2, 4.5, (0.22, 0.55, 0.20)),
                              ('broad', 10, 20, 4.5, 7.0, (0.20, 0.45, 0.15))])

    def _make_boat(self, ix, iz, cell):
        x, z = (ix + 0.2 + 0.6 * hrand(ix, iz, 601)) * cell, (iz + 0.2 + 0.6 * hrand(ix, iz, 602)) * cell
        if abs(x) > self.half - 300 or abs(z) > self.half - 300:
            return None
        h = self.ground_true(x, z)
        if h > -3.0 or h < -45 or hrand(ix, iz, 603) > 0.30:
            return None
        return (x, z, hrand(ix, iz, 604) < 0.5, 8 + 22 * hrand(ix, iz, 605), (0.95, 0.95, 0.96) if hrand(ix, iz, 606) < 0.6 else (0.85, 0.25, 0.22))

    def objects(self, mb, x0, z0, size, detail):
        x1, z1 = x0 + size, z0 + size
        for base in self.bases:
            base.emit(mb, x0, z0, x1, z1, detail)
        lx, lz = 3000.0, 4700.0 if False else 4700.0                       # a lighthouse on the north cape
        for tx, tz in ((-4200.0, 5200.0), (6500.0, 3300.0)):
            if detail >= 1 and x0 <= tx < x1 and z0 <= tz < z1:
                y0 = self.ground(tx, tz)
                for k in range(6):
                    mb.cyl(tx, tz, 7.0 - k * 0.55, y0 + k * 8, y0 + (k + 1) * 8, (0.92, 0.92, 0.92) if k % 2 == 0 else (0.80, 0.18, 0.15), r1=6.45 - k * 0.55, sides=10, cap=False)
                mb.cyl(tx, tz, 4.5, y0 + 48, y0 + 54, (0.95, 0.85, 0.4), sides=8, cap_rgb=(0.7, 0.2, 0.2))
        if detail < 3:
            return
        yield from self.scatter_trees(mb, x0, z0, x1, z1)
        for bx, bz, big, ln, col in self.boats.rect(x0, z0, x1, z1):
            if x0 <= bx < x1 and z0 <= bz < z1:
                w, d = (ln, ln * 0.28) if big else (ln * 0.28, ln)
                mb.box(bx, bz, w, d, -1.0, 1.8, col)
                mb.box(bx, bz, w * 0.4 if big else w, d if big else d * 0.4, 1.8, 4.8, (0.9, 0.9, 0.92))
        yield
        n = 0
        for ix in range(int(x0 // 60), int(x1 // 60) + 1):
            for iz in range(int(z0 // 60), int(z1 // 60) + 1):
                hut = self.hut_at(ix, iz)
                if hut and x0 <= hut[0] < x1 and z0 <= hut[1] < z1:
                    mb.gable(hut[0], hut[1], 8, 7, hut[2] - 0.5, 3.5, 2.4, (0.92, 0.88, 0.78), (0.72, 0.55, 0.30), hrand(ix, iz, 621) < 0.5)
            n += 1
            if n % 5 == 0:
                yield

    def hut_at(self, ix, iz):
        """Beach huts on the sand (a pure function of the cell, so collisions never depend on what has been drawn)."""
        if hrand(ix, iz, 620) >= 0.10:
            return None
        x, z = (ix + 0.5) * 60, (iz + 0.5) * 60
        h, sl = self.ground_info(x, z)
        return (x, z, h) if 3.0 < h < 9.0 and sl < 0.12 else None

    def hit(self, x, y, z, r):
        s = self.struct_hit(x, y, z, r)
        if s:
            return s
        if y < 60:
            hut = self.hut_at(int(math.floor(x / 60)), int(math.floor(z / 60)))
            if hut and abs(x - hut[0]) < 4 + r and abs(z - hut[1]) < 3.5 + r and y < hut[2] + 6 + r:
                return 'a beach hut'
            return self.tree_hit(x, y, z, r)
        return None


WORLD_CLASSES['beach'] = Beach


# =====================================================================
#  MAP 4: RED CANYON AT SUNSET (24 km)
# =====================================================================
def cn_x(z):
    return 800.0 * vsin(z / 2100.0 + 0.4) + 350.0 * vsin(z / 830.0 + 2.0)


class Canyon(World):
    key, title = 'canyon', 'Red canyon'
    half, hm_step, sea, seed = 12000.0, 100.0, 14.0, 17
    sun_az, sun_el = 250.0, 13.0
    sun_tint, shade_tint = (1.0, 0.72, 0.46), (0.60, 0.66, 0.96)
    sky_zenith, sky_horizon = (0.16, 0.24, 0.52), (0.98, 0.66, 0.42)
    haze, fog_density = (0.90, 0.64, 0.48), 0.000050
    cloud_alt, cloud_cover = 2700.0, 0.30
    detail_amp, detail_ref = 45.0, 500.0
    start = (cn_x(-8600.0), -8600.0, 0.0, 420.0)
    ceiling = 4200.0

    def __init__(self):
        super().__init__()
        self.init_trees(30.0)
        Airbase(self, 5200.0, 3200.0, 0, civil=False, length=1700.0, label='the desert base')

    def height(self, x, z):
        c = cn_x(z)
        dx = abs(x - c)
        wx = x + 900.0 * (fbm(x * 0.0002, z * 0.0002, 81, 3) - 0.5)
        wz = z + 900.0 * (fbm(x * 0.0002 + 3, z * 0.0002, 82, 3) - 0.5)
        rim = 900.0 + 450.0 * fbm(wx * 0.0004, wz * 0.0004, 83, 4)
        q = rim / 170.0
        fq = vfloor(q)
        plate = 0.65 * (fq + smooth01(0.0, 0.35, q - fq)) * 170.0 + 0.35 * rim            # stepped mesas
        butte = smooth01(0.62, 0.72, fbm(wx * 0.0009, wz * 0.0009, 84, 3)) * 380.0
        wall = smooth01(150.0, 650.0, dx) ** 1.25
        c2, c3 = 4600.0 + 900.0 * vsin(z / 1700.0), -4800.0 + 700.0 * vsin(z / 1300.0 + 1.0)
        wall = vmin(vmin(wall, 0.35 + 0.65 * smooth01(120.0, 520.0, abs(x - c2))), 0.30 + 0.70 * smooth01(120.0, 480.0, abs(x - c3)))
        rg = ridged(wx * 0.0011, wz * 0.0011, 85, 3)
        floor = 28.0 + 16.0 * fbm(x * 0.002, z * 0.002, 86, 3)
        edge = smooth01(0.72 * self.half, self.half, vmax(abs(x), abs(z))) * 500.0
        rx = c + 110.0 * vsin(z / 520.0)
        river = 34.0 * vexp(-((x - rx) / 42.0) ** 2)
        return floor + wall * (plate + butte) * (0.88 + 0.24 * rg) + edge - river

    STRATA = [(0.72, 0.33, 0.20), (0.84, 0.50, 0.28), (0.88, 0.72, 0.46), (0.60, 0.26, 0.17), (0.80, 0.58, 0.38)]

    def color(self, x, z, h, slope, hr):
        water = mix((0.38, 0.46, 0.38), (0.15, 0.24, 0.22), vclamp((self.sea - h) / 30.0, 0, 1))
        band = (h * 0.032 + 2.2 * value_noise(x * 0.0015, z * 0.0015, 87)) % 1.0
        idx = band * 5.0
        i = vfloor(idx)
        rock = mix(cpal(self.STRATA, i), cpal(self.STRATA, i + 1), smooth01(0.55, 1.0, idx - i))
        rock = mulc(rock, 0.92 + 0.16 * value_noise(x * 0.01, z * 0.01, 88))
        flat = 1.0 - smooth01(0.18, 0.55, slope)
        desert = mix((0.80, 0.63, 0.43), (0.55, 0.56, 0.34), smooth01(0.55, 0.75, value_noise(x * 0.004, z * 0.004, 89)) * 0.8)
        c = mix(rock, desert, flat * 0.9)
        rx = cn_x(z) + 110.0 * vsin(z / 520.0)
        ripar = (1.0 - smooth01(60.0, 220.0, abs(x - rx))) * (1.0 - smooth01(self.sea + 6, self.sea + 40.0, h))
        c = mix(c, (0.30, 0.46, 0.22), ripar * 0.85)
        return cwhere(h <= self.sea, water, mix(c, (0.70, 0.66, 0.55), 1.0 - smooth01(self.sea, self.sea + 3.0, h)))
    def tree_params(self, x, z, h, slope):
        if h < self.sea + 1.5 or slope > 0.5:
            return None
        rx = cn_x(z) + 110.0 * vsin(z / 520.0)
        near = 1.0 - smooth01(70.0, 230.0, abs(x - rx))
        if near > 0.1 and h < self.sea + 45:
            return (0.55 * near, [('broad', 9, 16, 4.0, 6.0, (0.30, 0.48, 0.18)), ('bush', 2, 4, 2.0, 3.2, (0.40, 0.50, 0.25))])
        if slope < 0.35:
            n = value_noise(x * 0.005, z * 0.005, 90)
            return (0.16 * smooth01(0.3, 0.55, n), [('bush', 1.5, 3.2, 1.6, 3.0, (0.46, 0.50, 0.30)), ('cactus', 4, 9, 2.2, 3.0, (0.30, 0.52, 0.30)),
                                                    ('dead', 5, 9, 2.0, 3.0, (0.4, 0.34, 0.28))])
        return None

    def objects(self, mb, x0, z0, size, detail):
        for base in self.bases:
            base.emit(mb, x0, z0, x0 + size, z0 + size, detail)
        if detail >= 3:
            yield from self.scatter_trees(mb, x0, z0, x0 + size, z0 + size)

    def hit(self, x, y, z, r):
        s = self.struct_hit(x, y, z, r)
        return s or (self.tree_hit(x, y, z, r) if y < 70 else None)


# =====================================================================
#  MAP 5: GLACIER VALLEY UNDER THE AURORA (24 km)
# =====================================================================
def ic_x(z):
    return 700.0 * vsin(z / 2600.0) + 300.0 * vsin(z / 1000.0 + 0.7)


class Ice(World):
    key, title = 'ice', 'Glacier valley'
    half, hm_step, sea, seed = 12000.0, 100.0, 100.0, 23
    sun_az, sun_el = 300.0, 5.0
    sun_tint, shade_tint = (1.0, 0.72, 0.62), (0.55, 0.66, 1.0)
    sky_zenith, sky_horizon = (0.03, 0.07, 0.22), (0.62, 0.52, 0.66)
    haze, fog_density = (0.50, 0.56, 0.74), 0.000052
    cloud_alt, cloud_cover = 3000.0, 0.22
    detail_amp, detail_ref = 36.0, 800.0
    start = (ic_x(-8800.0), -8800.0, 0.0, 420.0)
    ceiling = 4600.0
    aurora = True
    water_surface = False         # the lakes are frozen
    LAKES = [(-2500.0, 620.0, 70.0), (3800.0, 520.0, 60.0), (-6200.0, 700.0, 75.0)]

    def __init__(self):
        super().__init__()
        self.init_trees(32.0)
        Airbase(self, ic_x(1500.0), 1500.0, 90, civil=False, length=1500.0, label='the polar base')
        self.cabins = Lattice(40.0, self._make_cabin)

    def after_prepare(self):
        sx, sz = ic_x(5600.0) + 120, 5600.0
        y0 = self.ground(sx, sz)
        self.add_struct('cyl', sx, sz, 17, 17, y0 + 20, 'the research station')
        self.add_struct('cyl', sx - 30, sz, 3, 3, y0 + 62, 'the radio mast')

    def height(self, x, z):
        g = ic_x(z)
        dx = abs(x - g)
        wx = x + 1400.0 * (fbm(x * 0.00012, z * 0.00012, 91, 3) - 0.5)
        wz = z + 1400.0 * (fbm(x * 0.00012 + 5, z * 0.00012, 92, 3) - 0.5)
        wall = smooth01(450.0, 2200.0, dx) ** 1.1
        pk = 260.0 + 2200.0 * (0.30 * fbm(wx * 0.0002, wz * 0.0002, 93, 4) + 0.70 * ridged(wx * 0.00038, wz * 0.00038, 94, 5))
        floor = 118.0 + 16.0 * fbm(x * 0.0016, z * 0.0016, 95, 3)
        lakes = sum(d * vexp(-(vhypot(x - (ic_x(lz) + 80), (z - lz) * 0.8) / r) ** 2) for lz, r, d in self.LAKES)
        edge = smooth01(0.72 * self.half, self.half, vmax(abs(x), abs(z))) * 1500.0
        return floor + wall * pk + edge - lakes

    def color(self, x, z, h, slope, hr):
        water = mix((0.68, 0.86, 0.96), (0.30, 0.55, 0.76), vclamp((self.sea - h) / 60.0, 0, 1))
        n = value_noise(x * 0.0016, z * 0.0016, 96)
        c = (0.93, 0.95, 0.99)
        glacier = (1.0 - smooth01(0.1, 0.35, slope)) * (1.0 - smooth01(200.0, 500.0, h))
        c = mix(c, (0.62, 0.82, 0.95), glacier * smooth01(0.45, 0.7, n))
        cr = 1.0 - abs(2.0 * value_noise(x * 0.011 + 1.3, z * 0.011, 97) - 1.0)
        c = mix(c, (0.10, 0.28, 0.48), smooth01(0.93, 0.985, cr) * glacier * smooth01(0.03, 0.12, slope + 0.05) * 0.9)
        rock = smooth01(0.9, 1.6, slope) * 0.9
        c = mix(c, mix((0.36, 0.35, 0.38), (0.26, 0.26, 0.30), value_noise(x * 0.01, z * 0.01, 98)), rock)
        forest = (1.0 - smooth01(240.0, 420.0, h)) * smooth01(0.45, 0.62, value_noise(x * 0.004, z * 0.004, 99)) * (1 - rock)
        c = mix(c, (0.40, 0.52, 0.50), forest * 0.8)
        return cwhere(h <= self.sea, water, mix(c, (0.75, 0.85, 0.92), 1.0 - smooth01(self.sea, self.sea + 3.0, h)))
    def tree_params(self, x, z, h, slope):
        if h < self.sea + 4 or slope > 0.9 or h > 520:
            return None
        dens = smooth01(0.45, 0.62, value_noise(x * 0.004, z * 0.004, 99)) * (1.0 - smooth01(240.0, 500.0, h))
        if dens < 0.04:
            return None
        return (0.55 * dens, [('spruce', 12, 22, 2.8, 4.2, (0.40, 0.52, 0.50)), ('pine', 11, 20, 2.8, 4.4, (0.30, 0.44, 0.42))])

    def _make_cabin(self, ix, iz, cell):
        x, z = (ix + 0.2 + 0.6 * hrand(ix, iz, 701)) * cell, (iz + 0.2 + 0.6 * hrand(ix, iz, 702)) * cell
        d = vhypot(x - ic_x(5600.0) - 120, z - 5600.0)
        if d > 330 or hrand(ix, iz, 703) > 0.55 * (1 - smooth01(60, 330, d)):
            return None
        return (x, z, 8 + 4 * hrand(ix, iz, 704), 7 + 3 * hrand(ix, iz, 705), self.ground(x, z) - 0.6, hrand(ix, iz, 706) < 0.5)

    def objects(self, mb, x0, z0, size, detail):
        x1, z1 = x0 + size, z0 + size
        for base in self.bases:
            base.emit(mb, x0, z0, x1, z1, detail)
        if detail < 3:
            return
        yield from self.scatter_trees(mb, x0, z0, x1, z1)
        for x, z, w, d, y0, ax in self.cabins.rect(x0, z0, x1, z1):
            if x0 <= x < x1 and z0 <= z < z1:
                mb.gable(x, z, w, d, y0, 3.8, 3.0, (0.55, 0.36, 0.24), (0.88, 0.90, 0.95), ax)
        sx, sz = ic_x(5600.0) + 120, 5600.0                      # the research station
        if x0 <= sx < x1 and z0 <= sz < z1:
            y0 = self.ground(sx, sz)
            mb.blob(sx, y0 + 6, sz, 16, 14, 16, (0.92, 0.45, 0.2))
            mb.blob(sx + 40, y0 + 5, sz + 10, 12, 10, 12, (0.9, 0.9, 0.95))
            mb.cyl(sx - 30, sz, 1.0, y0, y0 + 60, (0.8, 0.2, 0.2), sides=4, cap=False)

    def hit(self, x, y, z, r):
        s = self.struct_hit(x, y, z, r)
        if s:
            return s
        if y - self.ground(x, z) < 80:
            for cx, cz, w, d, y0, ax in self.cabins.near(x, z, 12 + r):
                if abs(x - cx) < w / 2 + r and abs(z - cz) < d / 2 + r and y < y0 + 8 + r:
                    return 'a cabin'
            return self.tree_hit(x, y, z, r)
        return None


# =====================================================================
#  MAP 6: THE GRAND ALPS (40 km)
# =====================================================================
class Alps(VillageMixin, World):
    key, title = 'alps', 'Grand Alps'
    half, hm_step, sea, seed = 20000.0, 150.0, 430.0, 31
    sun_az, sun_el = 95.0, 17.0
    sun_tint, shade_tint = (1.0, 0.86, 0.68), (0.68, 0.78, 1.0)
    sky_zenith, sky_horizon = (0.14, 0.31, 0.68), (0.88, 0.82, 0.78)
    haze, fog_density = (0.80, 0.80, 0.86), 0.000036
    cloud_alt, cloud_cover = 3600.0, 0.42
    detail_amp, detail_ref = 60.0, 1400.0
    start = (0.0, -17500.0, 0.0, 800.0)
    ceiling = 6500.0

    def __init__(self):
        super().__init__()
        self.init_trees(32.0)
        self.init_villages(38.0)

    def height(self, x, z):
        wx = x + 2500.0 * (fbm(x * 0.00008, z * 0.00008, 101, 3) - 0.5)           # warp the domain: no straight ridges
        wz = z + 2500.0 * (fbm(x * 0.00008 + 4, z * 0.00008, 102, 3) - 0.5)
        rg = ridged(wx * 0.00026, wz * 0.00026, 104, 6)
        mass = smooth01(0.26, 0.60, fbm(wx * 0.00005 + 5, wz * 0.00005, 105, 3))
        # valleys follow the 0.5 contour of a noise field: connected, winding, with flat glacial floors
        ch = abs(fbm(wx * 0.00011, wz * 0.00011, 109, 3) - 0.5)
        wall = smooth01(0.012, 0.085, ch) ** 1.2
        basin = smooth01(0.58, 0.74, fbm(wx * 0.00018, wz * 0.00018, 107, 3))
        floor = 480.0 + 110.0 * fbm(wx * 0.0005, wz * 0.0005, 108, 3) - 130.0 * basin   # some valley floors dip below the lake level
        mountain = (450.0 + 2500.0 * rg) * (0.25 + 0.75 * mass)
        edge = smooth01(0.76 * self.half, self.half, vmax(abs(x), abs(z))) * 1500.0
        return floor + mountain * wall + edge

    def after_prepare(self):
        """Choose a start in a valley with a clear run north."""
        best = None
        for xi in range(-9000, 9001, 400):
            top = max(self.bilin(xi, z) for z in range(-13500, -6000, 250))
            if best is None or top < best[0]:
                best = (top, xi)
        x = best[1]
        self.start = (x, -13500.0, 0.0, max(500.0, best[0] - self.bilin(x, -13500.0) + 220.0))

    def color(self, x, z, h, slope, hr):
        sea = self.sea
        water = mix((0.22, 0.58, 0.62), (0.05, 0.22, 0.38), vclamp((sea - h) / 40.0, 0, 1))
        n1 = value_noise(x * 0.004, z * 0.004, 111)
        n2 = value_noise(x * 0.0012, z * 0.0012, 112)
        n3 = value_noise(x * 0.012, z * 0.012, 113)
        fld = value_noise(x * 0.006, z * 0.006, 114)
        c = mix((0.40, 0.58, 0.22), (0.60, 0.60, 0.30), smooth01(0.4, 0.7, fld))
        c = mix(c, (0.40, 0.52, 0.27), smooth01(500.0, 1100.0, h))
        treeline = 1750.0 + 250.0 * (n2 - 0.5)
        forest = smooth01(450.0, 700.0, h) * (1.0 - smooth01(treeline - 250.0, treeline + 50.0, h)) * smooth01(0.22, 0.38, n1)
        c = mix(c, mix((0.10, 0.25, 0.12), (0.17, 0.33, 0.14), n3), forest * (1.0 - smooth01(1.15, 1.7, slope)))
        rock = smooth01(0.95, 1.6, slope) + smooth01(treeline + 50.0, treeline + 550.0, h) * 0.7
        c = mix(c, mix((0.52, 0.49, 0.45), (0.38, 0.36, 0.35), n3), vclamp(rock, 0, 1))
        snow_line = 2350.0 + 250.0 * (n2 - 0.5)
        snow = smooth01(snow_line - 80.0, snow_line + 160.0, h) * (1.0 - 0.7 * smooth01(1.0, 1.8, slope))
        c = mix(c, (0.95, 0.96, 0.99), snow)
        ice = smooth01(snow_line + 100.0, snow_line + 500.0, h) * (1.0 - smooth01(0.25, 0.7, slope)) * smooth01(0.5, 0.7, n1)
        c = mix(c, (0.66, 0.84, 0.96), ice * 0.7)
        c = mix(c, (0.62, 0.58, 0.50), 1.0 - smooth01(sea, sea + 4.0, h))
        return cwhere(h <= sea, water, mix(c, (0.88, 0.89, 0.93), 0.22 * (1.0 - smooth01(500.0, 800.0, h))))
    def tree_params(self, x, z, h, slope):
        if h < self.sea + 3 or slope > 1.3 or h > 2000:
            return None
        n = value_noise(x * 0.0035, z * 0.0035, 115)
        treeline = 1750.0 + 250.0 * (value_noise(x * 0.0012, z * 0.0012, 112) - 0.5)
        dens = (1.0 - smooth01(treeline - 300.0, treeline, h)) * smooth01(0.28, 0.46, n)
        if dens < 0.03:
            return None
        opts = [('pine', 14, 27, 3.2, 5.2, (0.11, 0.29, 0.14)), ('spruce', 16, 31, 3.0, 4.6, (0.08, 0.23, 0.13))]
        if h < 900:
            opts.append(('broad', 10, 19, 4.0, 6.0, (0.27, 0.43, 0.17)))
        return (0.80 * dens, opts)

    def objects(self, mb, x0, z0, size, detail):
        if detail < 3:
            return
        x1, z1 = x0 + size, z0 + size
        yield from self.scatter_trees(mb, x0, z0, x1, z1)
        self.village_objects(mb, x0, z0, x1, z1)

    def hit(self, x, y, z, r):
        s = self.struct_hit(x, y, z, r)
        if s:
            return s
        if y - self.ground(x, z) < 90:
            return self.house_hit(x, y, z, r) or self.tree_hit(x, y, z, r)
        return None


WORLD_CLASSES.update({'canyon': Canyon, 'ice': Ice, 'alps': Alps})
WORLD_ORDER = ['city', 'mountains', 'beach', 'canyon', 'ice', 'alps']


# =====================================================================
#  REAL-WORLD TERRAIN: real elevation data for famous places
#  Source: AWS "Terrain Tiles" (Terrarium PNG, free, no key). Tiles are downloaded once and kept in terrain_data/dem/.
# =====================================================================
TERRAIN_URL = 'https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png'


class RealWorldError(Exception):
    pass


def data_root():
    base = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
    return os.path.join(base, 'terrain_data')


def merc_tile(lon, lat, z):
    """Longitude/latitude (degrees, numbers or arrays) -> fractional Web-Mercator tile coordinates."""
    n = 2.0 ** z
    lat = np.clip(lat, -85.0511, 85.0511)
    return (lon + 180.0) / 360.0 * n, (1.0 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2.0 * n


def decode_terrarium(data):
    a = np.asarray(Image.open(io.BytesIO(data)).convert('RGB'), dtype=np.float64)
    if a.shape[0] != 256 or a.shape[1] != 256:
        raise RealWorldError('unexpected tile size %s' % (a.shape,))
    return a[..., 0] * 256.0 + a[..., 1] + a[..., 2] / 256.0 - 32768.0


class TileSource:
    """Gets elevation tiles from disk, or downloads them (3 tries) and keeps them on disk."""

    def __init__(self, fetch=None, folder=None):
        self.fetch = fetch or self._http
        self.folder = folder or os.path.join(data_root(), 'dem')

    @staticmethod
    def _http(z, x, y):
        req = urllib.request.Request(TERRAIN_URL.format(z=z, x=x, y=y), headers={'User-Agent': 'SmartAircraft/1.0'})
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.read()

    def get(self, z, x, y):
        os.makedirs(self.folder, exist_ok=True)
        path = os.path.join(self.folder, '%d_%d_%d.png' % (z, x, y))
        if os.path.exists(path):
            try:
                with open(path, 'rb') as f:
                    return decode_terrarium(f.read())
            except Exception:
                os.remove(path)
        last = None
        for attempt in range(3):
            try:
                data = self.fetch(z, x, y)
                arr = decode_terrarium(data)
                tmp = path + '.tmp'
                with open(tmp, 'wb') as f:
                    f.write(data)
                os.replace(tmp, path)
                return arr
            except Exception as err:
                last = err
                _sleep(0.5 * (attempt + 1))
        raise RealWorldError('could not get terrain tile %d/%d/%d (%s)' % (z, x, y, last))


# =====================================================================
#  OPENSTREETMAP HYDROGRAPHY: lakes, reservoirs, ponds, rivers and streams
#  DEM elevation alone cannot identify an elevated lake/river surface.
#  OSM supplies water geometry; its data is cached per selected map area.
# =====================================================================
OSM_WATER_ENDPOINTS = (
    # Global instances documented by the OpenStreetMap Overpass project.
    'https://maps.mail.ru/osm/tools/overpass/api/interpreter',
    'https://overpass.private.coffee/api/interpreter',
    'https://overpass-api.de/api/interpreter',
)
OSM_WATER_USER_AGENT = 'SmartAircraft-KilometreWorld/3.4 (desktop terrain water layer)'
OSM_WATER_MAX_BYTES = 18 * 1024 * 1024
WATER_GRID_FACTOR = 2


def _osm_number(value):
    """Read a numeric OSM tag value, including simple m/km suffixes."""
    if value is None:
        return None
    match = re.search(r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)', str(value).replace(',', '.'))
    if not match:
        return None
    try:
        number = float(match.group(0))
        unit = str(value).lower()
        if 'km' in unit:
            number *= 1000.0
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def _osm_coords(geometry):
    coords = []
    for point in geometry or ():
        try:
            lon, lat = float(point['lon']), float(point['lat'])
            if math.isfinite(lon) and math.isfinite(lat):
                coords.append((lon, lat))
        except (KeyError, TypeError, ValueError):
            continue
    return coords


def _osm_same_point(a, b):
    return abs(a[0] - b[0]) < 1e-7 and abs(a[1] - b[1]) < 1e-7


def _osm_stitch_rings(segments):
    """Join relation member ways into closed rings, preserving outer/inner roles."""
    pending = [list(seg) for seg in segments if len(seg) >= 2]
    rings = []
    while pending:
        ring = pending.pop(0)
        changed = True
        while changed and not _osm_same_point(ring[0], ring[-1]):
            changed = False
            for i, other in enumerate(pending):
                if _osm_same_point(ring[-1], other[0]):
                    ring.extend(other[1:])
                elif _osm_same_point(ring[-1], other[-1]):
                    ring.extend(reversed(other[:-1]))
                elif _osm_same_point(ring[0], other[-1]):
                    ring = other[:-1] + ring
                elif _osm_same_point(ring[0], other[0]):
                    ring = list(reversed(other[1:])) + ring
                else:
                    continue
                pending.pop(i)
                changed = True
                break
        if len(ring) >= 4 and _osm_same_point(ring[0], ring[-1]):
            rings.append(ring)
    return rings


def _parse_osm_water_elements(payload):
    """Return compact polygon/line records from an Overpass JSON response."""
    elements = payload.get('elements', [])
    features = []
    area_water_values = {
        'lake', 'pond', 'reservoir', 'basin', 'lagoon', 'oxbow', 'canal',
        'river', 'stream', 'wastewater', 'reflecting_pool', 'lock', 'sea',
        'tidal', 'saltwater'
    }
    point_water_values = {'lake', 'pond', 'reservoir', 'basin', 'lagoon', 'sea'}
    line_waterways = {'river', 'stream', 'canal', 'ditch', 'drain'}

    for element in elements:
        tags = element.get('tags') or {}
        natural = tags.get('natural', '')
        landuse = tags.get('landuse', '')
        water = tags.get('water', '')
        waterway = tags.get('waterway', '')
        is_area = (
            natural in ('water', 'bay') or
            landuse in ('reservoir', 'basin') or
            waterway == 'riverbank' or
            water in area_water_values
        )
        is_line = waterway in line_waterways

        if element.get('type') == 'node':
            # Some small ponds and water features are mapped as a single node
            # instead of a closed polygon. Give those a small visible footprint.
            try:
                lon, lat = float(element['lon']), float(element['lat'])
                if (natural == 'water' or water in point_water_values or
                        landuse in ('reservoir', 'basin')):
                    features.append({'kind': 'point', 'point': (lon, lat), 'tags': tags})
            except (KeyError, TypeError, ValueError):
                pass

        elif element.get('type') == 'way':
            coords = _osm_coords(element.get('geometry'))
            if len(coords) < 2:
                continue
            closed = len(coords) >= 4 and _osm_same_point(coords[0], coords[-1])
            if is_area and closed and tags.get('area') != 'no':
                features.append({'kind': 'area', 'rings': [coords], 'tags': tags})
            elif is_line or (is_area and not closed):
                # A few mappers tag an open river reach with water=* instead
                # of waterway=*. Keep that geometry as a flow line rather than
                # silently dropping it because it is not a closed area.
                features.append({'kind': 'line', 'lines': [coords], 'tags': tags})

        elif element.get('type') == 'relation' and is_area:
            outer_segments, inner_segments = [], []
            for member in element.get('members') or ():
                if member.get('type') != 'way':
                    continue
                coords = _osm_coords(member.get('geometry'))
                if len(coords) < 2:
                    continue
                if member.get('role') == 'inner':
                    inner_segments.append(coords)
                elif member.get('role') in ('outer', ''):
                    outer_segments.append(coords)
            outer = _osm_stitch_rings(outer_segments)
            inner = _osm_stitch_rings(inner_segments)
            if outer:
                features.append({'kind': 'area', 'rings': outer, 'holes': inner, 'tags': tags})

    # Keep the result bounded if an unusually dense region is selected.
    return features[:5000]


def _water_query_for_bbox(bbox):
    """Build a deliberately narrow Overpass query for one small bounding box."""
    return """[out:json][timeout:18];
(
 node[\"natural\"=\"water\"](%(bbox)s);
 node[\"water\"~\"^(lake|pond|reservoir|basin|lagoon|oxbow|canal|river|stream|sea)$\"](%(bbox)s);
 way[\"natural\"~\"^(water|bay)$\"](%(bbox)s);
 relation[\"natural\"~\"^(water|bay)$\"](%(bbox)s);
 way[\"water\"~\"^(lake|pond|reservoir|basin|lagoon|oxbow|canal|river|stream|sea)$\"](%(bbox)s);
 relation[\"water\"~\"^(lake|pond|reservoir|basin|lagoon|oxbow|canal|river|stream|sea)$\"](%(bbox)s);
 way[\"landuse\"~\"^(reservoir|basin)$\"](%(bbox)s);
 relation[\"landuse\"~\"^(reservoir|basin)$\"](%(bbox)s);
 way[\"waterway\"~\"^(river|stream|canal|ditch|drain|riverbank)$\"](%(bbox)s);
 relation[\"waterway\"=\"riverbank\"](%(bbox)s);
);
out geom;
""" % {'bbox': bbox}


def _water_bbox_grid(south, west, north, east):
    """Split an area into four smaller requests to reduce Overpass timeouts."""
    mid_lat = (south + north) * 0.5
    mid_lon = (west + east) * 0.5
    return (
        (south, west, mid_lat, mid_lon),
        (south, mid_lon, mid_lat, east),
        (mid_lat, west, north, mid_lon),
        (mid_lat, mid_lon, north, east),
    )


def _water_longitude_ranges(west, east):
    """Split a longitude interval at the international date line if needed."""
    if west >= -180.0 and east <= 180.0:
        return [(west, east)]
    if west < -180.0:
        return [(west + 360.0, 180.0), (-180.0, east)]
    if east > 180.0:
        return [(west, 180.0), (-180.0, east - 360.0)]
    return [(west, east)]


def _fetch_overpass_bbox(box, deadline):
    """Try each global endpoint for one bbox; reject HTML/error pages as non-data."""
    south, west, north, east = box
    bbox = '%.7f,%.7f,%.7f,%.7f' % (south, west, north, east)
    query = _water_query_for_bbox(bbox)
    body = urllib.parse.urlencode({'data': query}).encode('utf-8')
    errors = []
    for endpoint in OSM_WATER_ENDPOINTS:
        remaining = deadline - monotonic()
        if remaining <= 1.0:
            break
        try:
            req = urllib.request.Request(endpoint, data=body, headers={
                'User-Agent': OSM_WATER_USER_AGENT,
                'Accept': 'application/json',
                'Content-Type': 'application/x-www-form-urlencoded; charset=UTF-8',
            })
            with urllib.request.urlopen(req, timeout=min(22.0, remaining)) as response:
                raw = response.read(OSM_WATER_MAX_BYTES + 1)
            if len(raw) > OSM_WATER_MAX_BYTES:
                raise RealWorldError('response exceeded the per-area size limit')
            if not raw.strip():
                raise RealWorldError('server returned an empty response')
            try:
                payload = json.loads(raw.decode('utf-8-sig'))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                preview = raw[:100].decode('utf-8', errors='replace').replace('\n', ' ')
                raise RealWorldError('server did not return JSON (%s; %r)' % (exc, preview[:80]))
            if not isinstance(payload, dict) or not isinstance(payload.get('elements'), list):
                raise RealWorldError('response is not a valid Overpass elements object')
            if payload.get('remark'):
                raise RealWorldError('Overpass reported: %s' % str(payload['remark'])[:180])
            return payload['elements'], endpoint
        except Exception as exc:
            errors.append('%s: %s' % (endpoint.split('/')[2], str(exc)[:180]))
    return None, '; '.join(errors) if errors else 'request time budget exhausted'


def fetch_osm_water_features(place, half_m):
    """Fetch OSM water geometry in smaller tiles, retrying across independent public instances.

    A partial result is preferred to discarding all mapped water because one sub-area timed out.
    The total network budget is capped so map loading cannot wait indefinitely.
    """
    lat0, lon0 = float(place['lat']), float(place['lon'])
    dlat = float(half_m) / 111320.0
    cos_lat = max(0.02, abs(math.cos(math.radians(lat0))))
    dlon = float(half_m) / (111320.0 * cos_lat)
    south, north = max(-85.0, lat0 - dlat), min(85.0, lat0 + dlat)
    west_raw, east_raw = lon0 - dlon, lon0 + dlon

    boxes = []
    for west, east in _water_longitude_ranges(west_raw, east_raw):
        boxes.extend(_water_bbox_grid(south, west, north, east))

    # 100 s overall cap; successful smaller bboxes normally complete much sooner.
    deadline = monotonic() + 100.0
    collected = {}
    successes = 0
    failures = []
    for box in boxes:
        if monotonic() >= deadline:
            failures.append('overall water-data time limit reached')
            break
        elements, source_or_error = _fetch_overpass_bbox(box, deadline)
        if elements is None:
            failures.append(source_or_error)
            continue
        successes += 1
        # Ways/relations can intersect multiple sub-boxes. Deduplicate by OSM ID.
        for element in elements:
            key = (element.get('type'), element.get('id'))
            if key[1] is not None:
                collected[key] = element

    if successes == 0:
        summary = ' | '.join(failures[:4])
        raise RealWorldError('all OpenStreetMap water requests failed: %s' % summary)
    if failures:
        print('OpenStreetMap water data is partial: %d/%d sub-areas succeeded; %s' %
              (successes, len(boxes), ' | '.join(failures[:3])))
    features = _parse_osm_water_elements({'elements': list(collected.values())})
    print('OpenStreetMap water query completed: %d sub-areas, %d OSM elements, %d water features.' %
          (successes, len(collected), len(features)))
    return features


# biome palettes: low/mid ground, forest, rock, sand, water, snow line, tree line, tree mix
BIOMES = {
    'temperate': dict(low=(0.36, 0.52, 0.24), mid=(0.42, 0.50, 0.30), forest=(0.13, 0.30, 0.15), rock=(0.50, 0.47, 0.43), sand=(0.78, 0.72, 0.52),
                      shallow=(0.20, 0.50, 0.58), deep=(0.04, 0.17, 0.34), mid_h=900.0, forest_amt=1.0, snow=2800.0, tree=2100.0, tree_dens=0.7, villages=True,
                      trees=[('pine', 14, 26, 3.2, 5.0, (0.11, 0.29, 0.14)), ('broad', 10, 19, 4.0, 6.0, (0.27, 0.43, 0.17)), ('spruce', 16, 28, 3.0, 4.5, (0.08, 0.23, 0.13))]),
    'alpine': dict(low=(0.40, 0.56, 0.24), mid=(0.40, 0.52, 0.27), forest=(0.10, 0.26, 0.13), rock=(0.52, 0.49, 0.45), sand=(0.62, 0.58, 0.50),
                   shallow=(0.22, 0.58, 0.62), deep=(0.05, 0.22, 0.38), mid_h=1100.0, forest_amt=1.0, snow=2400.0, tree=1800.0, tree_dens=0.8, villages=True,
                   trees=[('pine', 14, 27, 3.2, 5.2, (0.11, 0.29, 0.14)), ('spruce', 16, 31, 3.0, 4.6, (0.08, 0.23, 0.13))]),
    'himalaya': dict(low=(0.42, 0.50, 0.30), mid=(0.50, 0.46, 0.38), forest=(0.12, 0.28, 0.14), rock=(0.48, 0.44, 0.40), sand=(0.70, 0.64, 0.50),
                     shallow=(0.22, 0.50, 0.55), deep=(0.05, 0.18, 0.32), mid_h=2500.0, forest_amt=0.8, snow=5200.0, tree=3600.0, tree_dens=0.5, villages=True,
                     trees=[('pine', 12, 22, 3.0, 4.6, (0.10, 0.27, 0.14)), ('spruce', 14, 26, 3.0, 4.4, (0.08, 0.22, 0.13))]),
    'desert': dict(low=(0.80, 0.63, 0.43), mid=(0.76, 0.52, 0.34), forest=(0.45, 0.50, 0.30), rock=(0.70, 0.36, 0.22), sand=(0.86, 0.74, 0.52),
                   shallow=(0.30, 0.50, 0.50), deep=(0.06, 0.20, 0.34), mid_h=1500.0, forest_amt=0.25, snow=4800.0, tree=3000.0, tree_dens=0.18, villages=False,
                   trees=[('bush', 1.5, 3.2, 1.6, 3.0, (0.46, 0.50, 0.30)), ('cactus', 4, 9, 2.2, 3.0, (0.30, 0.52, 0.30)), ('dead', 5, 9, 2.0, 3.0, (0.4, 0.34, 0.28))]),
    'tropical': dict(low=(0.26, 0.48, 0.20), mid=(0.20, 0.42, 0.18), forest=(0.10, 0.36, 0.13), rock=(0.42, 0.40, 0.36), sand=(0.94, 0.87, 0.66),
                     shallow=(0.45, 0.90, 0.86), deep=(0.04, 0.24, 0.56), mid_h=800.0, forest_amt=1.0, snow=9000.0, tree=3800.0, tree_dens=0.85, villages=True,
                     trees=[('broad', 12, 24, 5.0, 8.0, (0.14, 0.40, 0.14)), ('palm', 10, 16, 3.0, 4.4, (0.24, 0.56, 0.20))]),
    'arctic': dict(low=(0.74, 0.80, 0.82), mid=(0.80, 0.84, 0.88), forest=(0.30, 0.42, 0.36), rock=(0.34, 0.33, 0.36), sand=(0.60, 0.58, 0.52),
                   shallow=(0.40, 0.62, 0.72), deep=(0.05, 0.18, 0.34), mid_h=600.0, forest_amt=0.3, snow=900.0, tree=300.0, tree_dens=0.25, villages=False,
                   trees=[('spruce', 8, 16, 2.4, 3.6, (0.40, 0.52, 0.50))]),
    'volcanic': dict(low=(0.30, 0.46, 0.22), mid=(0.28, 0.26, 0.25), forest=(0.12, 0.32, 0.14), rock=(0.24, 0.22, 0.22), sand=(0.30, 0.28, 0.26),
                     shallow=(0.30, 0.65, 0.72), deep=(0.04, 0.20, 0.45), mid_h=1500.0, forest_amt=0.8, snow=3900.0, tree=1900.0, tree_dens=0.6, villages=True,
                     trees=[('pine', 12, 22, 3.0, 4.6, (0.10, 0.28, 0.14)), ('broad', 9, 16, 4.0, 5.5, (0.22, 0.42, 0.16))]),
    'mediterranean': dict(low=(0.62, 0.58, 0.38), mid=(0.58, 0.52, 0.36), forest=(0.24, 0.38, 0.16), rock=(0.62, 0.58, 0.50), sand=(0.92, 0.86, 0.68),
                          shallow=(0.30, 0.80, 0.82), deep=(0.04, 0.26, 0.58), mid_h=700.0, forest_amt=0.55, snow=3200.0, tree=1800.0, tree_dens=0.4, villages=True,
                          trees=[('broad', 7, 13, 3.0, 4.4, (0.26, 0.40, 0.16)), ('pine', 10, 18, 2.8, 4.0, (0.16, 0.34, 0.16))]),
    'savanna': dict(low=(0.70, 0.62, 0.34), mid=(0.62, 0.56, 0.32), forest=(0.28, 0.42, 0.18), rock=(0.52, 0.46, 0.40), sand=(0.84, 0.74, 0.54),
                    shallow=(0.30, 0.55, 0.55), deep=(0.05, 0.20, 0.36), mid_h=1200.0, forest_amt=0.5, snow=5000.0, tree=3500.0, tree_dens=0.3, villages=True,
                    trees=[('broad', 6, 11, 4.0, 6.5, (0.34, 0.48, 0.20)), ('bush', 1.5, 3.0, 1.6, 3.0, (0.50, 0.52, 0.30))]),
}
SKY_BY_BIOME = {'desert': ((0.20, 0.42, 0.80), (0.86, 0.80, 0.70)), 'arctic': ((0.30, 0.46, 0.74), (0.82, 0.86, 0.92)), 'tropical': ((0.14, 0.42, 0.84), (0.72, 0.88, 0.96))}

PLACES = [
    dict(name='Mount Everest, Nepal', lat=27.9881, lon=86.9250, half_km=22, biome='himalaya'),
    dict(name='Grand Canyon, USA', lat=36.1070, lon=-112.1130, half_km=24, biome='desert'),
    dict(name='Matterhorn, Swiss Alps', lat=45.9763, lon=7.6586, half_km=20, biome='alpine'),
    dict(name='Mount Fuji, Japan', lat=35.3606, lon=138.7274, half_km=20, biome='temperate', snow=3700),
    dict(name='Hawaii Big Island', lat=19.7, lon=-155.45, half_km=40, biome='volcanic', snow=4300),
    dict(name='Yosemite Valley, USA', lat=37.7456, lon=-119.5936, half_km=18, biome='temperate'),
    dict(name='Iceland: Vatnajokull', lat=64.40, lon=-16.80, half_km=28, biome='arctic'),
    dict(name='Dolomites, Italy', lat=46.41, lon=11.84, half_km=20, biome='alpine'),
    dict(name='Santorini and the Aegean', lat=36.40, lon=25.43, half_km=24, biome='mediterranean'),
    dict(name='Kilimanjaro, Tanzania', lat=-3.0674, lon=37.3556, half_km=30, biome='savanna', snow=5000),
    dict(name='Rio de Janeiro, Brazil', lat=-22.95, lon=-43.20, half_km=20, biome='tropical'),
    dict(name='New Zealand: Milford Sound', lat=-44.67, lon=167.93, half_km=24, biome='temperate', snow=1900),
]


def load_places():
    """PLACES plus anything you add in places.json:  [{"name": "...", "lat": 0, "lon": 0, "half_km": 20, "biome": "temperate"}]"""
    out = list(PLACES)
    try:
        with open(os.path.join(os.path.dirname(data_root()), 'places.json'), encoding='utf-8') as f:
            for p in json.load(f):
                if 'lat' in p and 'lon' in p:
                    out.append(dict(name=p.get('name', 'My place'), lat=float(p['lat']), lon=float(p['lon']), half_km=float(p.get('half_km', 20)),
                                    biome=p.get('biome', 'temperate'), snow=p.get('snow'), exag=float(p.get('exag', 1.0))))
    except (OSError, ValueError):
        pass
    return out


def real_key(place):
    return 'real_' + ''.join(c.lower() if c.isalnum() else '_' for c in place['name'])[:28]


class RealWorld(VillageMixin, World):
    """A real place. The height map comes from real elevation data; everything else (ground colour, trees, villages) is
    generated from altitude, slope and the biome of the place."""
    detail_amp, detail_ref = 22.0, 900.0
    sea = 0.0
    sea_surface_epsilon = 0.25  # some global DEM tiles encode open water as exactly 0 m
    cloud_alt, cloud_cover = 2600.0, 0.35

    def __init__(self, place, source=None):
        super().__init__()
        self.place, self.source = place, source or TileSource()
        self.key, self.title = real_key(place), place['name']
        self.half = float(place.get('half_km', 20)) * 1000.0
        self.hm_step = max(65.0, round(self.half * 2 / 500 / 10) * 10)
        self.exag = float(place.get('exag') or 1.0)
        self.bio = BIOMES[place.get('biome', 'temperate')]
        self.snowline = float(place.get('snow') or self.bio['snow'])
        self.treeline = min(float(place.get('tree') or self.bio['tree']), self.snowline - 200)
        zen, hor = SKY_BY_BIOME.get(place.get('biome'), ((0.16, 0.38, 0.78), (0.76, 0.85, 0.94)))
        self.sky_zenith, self.sky_horizon, self.haze = zen, hor, mix(hor, (0.7, 0.8, 0.9), 0.3)
        self.sun_az, self.sun_el = 135.0, 34.0
        self.village_min_h, self.village_max_h, self.village_spacing = 4.0, 1200.0, 2800.0
        self.village_prob = 0.8 if self.bio['villages'] else 0.0
        self.water_mask2d = None
        self.water_level2d = None
        self.water_grid_step = self.hm_step / WATER_GRID_FACTOR
        self.water_count_prefix = None
        self.water_level_prefix = None
        self.water_feature_count = 0
        self.water_pixel_count = 0
        self.water_error = None
        self.init_trees(30.0)
        self.init_villages(38.0)

    @property
    def cache_key(self):
        # Include geographic coordinates and biome so two clicked locations
        # with similar display names can never share the wrong elevation cache.
        return '%s_%d_%d_%g_%.5f_%.5f_%s' % (
            self.key, self.half, self.hm_step, self.exag,
            float(self.place.get('lat', 0.0)), float(self.place.get('lon', 0.0)),
            str(self.place.get('biome', 'temperate')))

    def zoom(self):
        mpp = 156543.03392 * math.cos(math.radians(self.place['lat']))
        return int(clamp(math.ceil(math.log2(mpp / (0.9 * self.hm_step))), 7, 12))

    def prepare(self):
        n = int(round(2 * self.half / self.hm_step))
        self.n, self.step = n, 2 * self.half / n
        w = n + 1
        cf = cache_file(self.cache_key, 'heights.npy') if CACHE_ENABLED else None
        if cf and os.path.exists(cf):
            try:
                arr = np.load(cf)
                if arr.shape == (w, w):
                    self.hm2d, self.hm = arr, arr.ravel().tolist()
                    self.after_prepare()
                    yield 0.82
                    yield from self.prepare_inland_water()
                    yield 1.0
                    return
            except Exception:
                pass
        if np is None:
            raise RealWorldError('real-world terrain needs numpy (pip install numpy)')
        lat0, lon0, z = self.place['lat'], self.place['lon'], self.zoom()
        xs = -self.half + np.arange(w) * self.step
        X, Z = xs[:, None] + np.zeros((1, w)), np.zeros((w, 1)) + xs[None, :]
        lat = lat0 + Z / 111320.0
        lon = lon0 + X / (111320.0 * np.cos(np.radians(lat)))
        tx, ty = merc_tile(lon, lat, z)
        tx0, tx1, ty0, ty1 = int(np.floor(tx.min())), int(np.floor(tx.max())), int(np.floor(ty.min())), int(np.floor(ty.max()))
        top = 2 ** z - 1
        need = [(x, y) for y in range(max(0, ty0), min(top, ty1) + 1)
                for x in range(max(0, tx0), min(top, tx1) + 1)]
        pool = ThreadPoolExecutor(max_workers=6)
        futs = {t: pool.submit(self.source.get, z, t[0], t[1]) for t in need}
        try:
            while not all(f.done() for f in futs.values()):
                yield 0.7 * sum(f.done() for f in futs.values()) / max(1, len(futs))
                _sleep(0.02)
            tiles = {t: f.result() for t, f in futs.items()}
        finally:
            pool.shutdown(wait=False)
        gx0, gy0 = max(0, tx0), max(0, ty0)
        M = np.zeros(((min(top, ty1) - gy0 + 1) * 256, (min(top, tx1) - gx0 + 1) * 256))
        for (x, y), arr in tiles.items():
            M[(y - gy0) * 256:(y - gy0 + 1) * 256, (x - gx0) * 256:(x - gx0 + 1) * 256] = arr
        yield 0.78
        px = np.clip((tx - gx0) * 256 - 0.5, 0, M.shape[1] - 1.001)
        py = np.clip((ty - gy0) * 256 - 0.5, 0, M.shape[0] - 1.001)
        i0, j0 = np.floor(py).astype(np.int64), np.floor(px).astype(np.int64)
        fy, fx = py - i0, px - j0
        H = (M[i0, j0] * (1 - fx) + M[i0, j0 + 1] * fx) * (1 - fy) + (M[i0 + 1, j0] * (1 - fx) + M[i0 + 1, j0 + 1] * fx) * fy
        self.hm2d = H * self.exag
        self.hm = self.hm2d.ravel().tolist()
        if cf:
            try:
                np.save(cf, self.hm2d)
            except Exception as err:
                print('Cache write failed:', err)
        self.after_prepare()
        yield 0.82
        yield from self.prepare_inland_water()
        yield 1.0

    def _local_water_coords(self, coords):
        lat0, lon0 = float(self.place['lat']), float(self.place['lon'])
        cos_lat = max(0.02, abs(math.cos(math.radians(lat0))))
        out = []        for lon, lat in coords:
            dlon = ((float(lon) - lon0 + 180.0) % 360.0) - 180.0
            out.append((dlon * 111320.0 * cos_lat, (float(lat) - lat0) * 111320.0))
        return np.asarray(out, dtype=np.float64)

    @staticmethod
    def _ring_inside_grid(XX, ZZ, ring):
        inside = np.zeros(XX.shape, dtype=bool)
        for k in range(len(ring) - 1):
            x1, z1 = ring[k]
            x2, z2 = ring[k + 1]
            if abs(z2 - z1) < 1e-12:
                continue
            cross = x1 + (ZZ - z1) * ((x2 - x1) / (z2 - z1))
            inside ^= ((z1 > ZZ) != (z2 > ZZ)) & (XX < cross)
        return inside

    def _feature_height(self, XX, ZZ, mask, tags, line=False):
        elevation = _osm_number(tags.get('ele'))
        if elevation is not None:
            return elevation + 0.35
        if not bool(mask.any()):
            return 0.0
        values = self.bilin_np(XX[mask], ZZ[mask])
        values = values[np.isfinite(values)]
        if not len(values):
            return 0.0
        # Water pixels in global DEMs can represent either the water surface or
        # the channel bed. A slightly upper percentile keeps the overlay above
        # the bed without lifting it onto the surrounding banks.
        return float(np.percentile(values, 68.0 if line else 62.0)) + (0.6 if line else 0.35)

    def _rasterize_inland_water(self, features):
        factor = WATER_GRID_FACTOR
        size = self.n * factor + 1
        gstep = self.step / factor
        gx = -self.half + np.arange(size, dtype=np.float64) * gstep
        gz = -self.half + np.arange(size, dtype=np.float64) * gstep
        water_mask = np.zeros((size, size), dtype=bool)
        water_levels = np.full((size, size), np.nan, dtype=np.float32)

        def bounds_for(points, pad=0.0):
            min_x = max(-self.half, float(np.min(points[:, 0])) - pad)
            max_x = min(self.half, float(np.max(points[:, 0])) + pad)
            min_z = max(-self.half, float(np.min(points[:, 1])) - pad)
            max_z = min(self.half, float(np.max(points[:, 1])) + pad)
            i0 = max(0, int(math.floor((min_x + self.half) / gstep)))
            i1 = min(size - 1, int(math.ceil((max_x + self.half) / gstep)))
            j0 = max(0, int(math.floor((min_z + self.half) / gstep)))
            j1 = min(size - 1, int(math.ceil((max_z + self.half) / gstep)))
            return i0, i1, j0, j1

        processed = 0
        for feature in features:
            tags = feature.get('tags') or {}
            if feature.get('kind') == 'area':
                rings = [self._local_water_coords(r) for r in feature.get('rings', [])]
                holes = [self._local_water_coords(r) for r in feature.get('holes', [])]
                rings = [r for r in rings if len(r) >= 4]
                holes = [r for r in holes if len(r) >= 4]
                if not rings:
                    continue
                all_points = np.concatenate(rings + holes, axis=0) if holes else np.concatenate(rings, axis=0)
                i0, i1, j0, j1 = bounds_for(all_points)
                if i1 < i0 or j1 < j0:
                    continue
                xx = gx[i0:i1 + 1, None]
                zz = gz[None, j0:j1 + 1]
                XX = np.broadcast_to(xx, (i1 - i0 + 1, j1 - j0 + 1))
                ZZ = np.broadcast_to(zz, XX.shape)
                feature_mask = np.zeros(XX.shape, dtype=bool)
                for ring in rings:
                    feature_mask |= self._ring_inside_grid(XX, ZZ, ring)
                for ring in holes:
                    feature_mask &= ~self._ring_inside_grid(XX, ZZ, ring)
                if feature_mask.any():
                    level = self._feature_height(XX, ZZ, feature_mask, tags, line=False)
                    submask = water_mask[i0:i1 + 1, j0:j1 + 1]
                    sublevels = water_levels[i0:i1 + 1, j0:j1 + 1]
                    submask |= feature_mask
                    # Separate mapped water bodies keep their own approximate surface level.
                    sublevels[feature_mask] = level
                    processed += 1

            elif feature.get('kind') == 'point':
                coords = self._local_water_coords([feature.get('point', ())])
                if len(coords) != 1:
                    continue
                centre = coords[0]
                # A node has no true shoreline geometry. Use a practical minimum
                # diameter so tiny mapped ponds remain visible at the DEM scale.
                radius = max(self.step * 0.62, gstep * 1.35,
                             _osm_number(tags.get('diameter')) * 0.5
                             if _osm_number(tags.get('diameter')) else 0.0)
                pts = np.asarray([centre], dtype=np.float64)
                i0, i1, j0, j1 = bounds_for(pts, radius)
                if i1 < i0 or j1 < j0:
                    continue
                xx = gx[i0:i1 + 1, None]
                zz = gz[None, j0:j1 + 1]
                XX = np.broadcast_to(xx, (i1 - i0 + 1, j1 - j0 + 1))
                ZZ = np.broadcast_to(zz, XX.shape)
                point_mask = (XX - centre[0]) ** 2 + (ZZ - centre[1]) ** 2 <= radius * radius
                if point_mask.any():
                    level = self._feature_height(XX, ZZ, point_mask, tags, line=False)
                    submask = water_mask[i0:i1 + 1, j0:j1 + 1]
                    sublevels = water_levels[i0:i1 + 1, j0:j1 + 1]
                    submask |= point_mask
                    sublevels[point_mask] = level
                    processed += 1

            elif feature.get('kind') == 'line':
                coords_lines = [self._local_water_coords(line_coords) for line_coords in feature.get('lines', [])]
                waterway = tags.get('waterway', 'river')
                default_width = {'river': 65.0, 'stream': 24.0, 'canal': 32.0,
                                 'ditch': 12.0, 'drain': 14.0}.get(waterway, 35.0)
                tagged_width = (_osm_number(tags.get('width')) or
                                _osm_number(tags.get('est_width')) or default_width)
                # The underlying elevation grid cannot resolve sub-cell widths.
                # Give narrow mapped streams a minimum footprint of roughly one DEM cell.
                half_width = max(float(tagged_width) * 0.5, self.step * 0.34, gstep * 0.82)
                for line_coords in coords_lines:
                    for k in range(len(line_coords) - 1):
                        p0, p1 = line_coords[k], line_coords[k + 1]
                        dx, dz = p1[0] - p0[0], p1[1] - p0[1]
                        length2 = dx * dx + dz * dz
                        if length2 < 0.01:
                            continue
                        pts = np.asarray([p0, p1], dtype=np.float64)
                        i0, i1, j0, j1 = bounds_for(pts, half_width)
                        if i1 < i0 or j1 < j0:
                            continue
                        xx = gx[i0:i1 + 1, None]
                        zz = gz[None, j0:j1 + 1]
                        XX = np.broadcast_to(xx, (i1 - i0 + 1, j1 - j0 + 1))
                        ZZ = np.broadcast_to(zz, XX.shape)
                        t = np.clip(((XX - p0[0]) * dx + (ZZ - p0[1]) * dz) / length2, 0.0, 1.0)
                        dist2 = (XX - (p0[0] + t * dx)) ** 2 + (ZZ - (p0[1] + t * dz)) ** 2
                        segment_mask = dist2 <= half_width * half_width
                        if segment_mask.any():
                            level = self._feature_height(XX, ZZ, segment_mask, tags, line=True)
                            submask = water_mask[i0:i1 + 1, j0:j1 + 1]
                            sublevels = water_levels[i0:i1 + 1, j0:j1 + 1]
                            submask |= segment_mask
                            existing = sublevels[segment_mask]
                            sublevels[segment_mask] = np.where(np.isfinite(existing),
                                                               (existing + level) * 0.5, level)
                processed += 1

        # Fill any mask cells that did not receive a level because of overlapping
        # or partially incomplete geometry, using the local DEM as a fallback.
        missing = water_mask & ~np.isfinite(water_levels)
        if missing.any():
            xx = gx[:, None] + np.zeros((1, size))
            zz = np.zeros((size, 1)) + gz[None, :]
            vals = self.bilin_np(xx[missing], zz[missing])
            water_levels[missing] = vals.astype(np.float32) + 0.35

        self.water_mask2d = water_mask
        self.water_level2d = water_levels
        self.water_grid_step = gstep
        self.water_feature_count = processed
        self.water_pixel_count = int(water_mask.sum())
        self._build_water_prefix()

    def _build_water_prefix(self):
        if self.water_mask2d is None or self.water_level2d is None:
            self.water_count_prefix = None
            self.water_level_prefix = None
            return
        wet = self.water_mask2d.astype(np.int32)
        levels = np.where(self.water_mask2d, self.water_level2d, 0.0).astype(np.float64)
        count_sum = wet.cumsum(axis=0, dtype=np.int64).cumsum(axis=1, dtype=np.int64)
        level_sum = levels.cumsum(axis=0).cumsum(axis=1)
        self.water_count_prefix = np.pad(count_sum, ((1, 0), (1, 0)), mode='constant')
        self.water_level_prefix = np.pad(level_sum, ((1, 0), (1, 0)), mode='constant')

    def prepare_inland_water(self):
        """Load cached OSM water geometry, or fetch/rasterize it without blocking the game loop."""
        self.water_mask2d = None
        self.water_level2d = None
        self.water_grid_step = self.step / WATER_GRID_FACTOR
        self.water_count_prefix = None
        self.water_level_prefix = None
        self.water_feature_count = 0
        self.water_pixel_count = 0
        self.water_error = None
        if np is None:
            yield 0.96
            return

        cache = cache_file(self.cache_key, 'osm_water.npz') if CACHE_ENABLED else None
        expected = self.n * WATER_GRID_FACTOR + 1
        if cache and os.path.exists(cache):
            try:
                with np.load(cache) as z:
                    mask = z['mask'].astype(bool)
                    levels = z['levels'].astype(np.float32)
                    if mask.shape == (expected, expected) and levels.shape == mask.shape:
                        self.water_mask2d, self.water_level2d = mask, levels
                        self.water_feature_count = int(z['feature_count']) if 'feature_count' in z.files else 0
                        self.water_pixel_count = int(mask.sum())
                        self._build_water_prefix()
                        yield 0.96
                        return
            except Exception as err:
                print('Water cache read skipped:', err)

        set_load_text('Mapping rivers, lakes, reservoirs and coast water...')
        pool = ThreadPoolExecutor(max_workers=1)
        future = pool.submit(fetch_osm_water_features, self.place, self.half)
        try:
            while not future.done():
                yield 0.88
                _sleep(0.06)
            features = future.result()
        except Exception as err:
            # Water enrichment must never make an otherwise valid elevation map fail.
            self.water_error = str(err)
            print('OpenStreetMap water layer unavailable:', err)
            self.water_mask2d = None
            self.water_level2d = None
            self.water_count_prefix = None
            self.water_level_prefix = None
            yield 0.96
            return
        finally:
            pool.shutdown(wait=False)

        set_load_text('Building mapped water surfaces...')
        self._rasterize_inland_water(features)
        if cache:
            try:
                tmp = cache + '.tmp'
                with open(tmp, 'wb') as f:
                    np.savez_compressed(f, mask=self.water_mask2d,
                                        levels=self.water_level2d,
                                        feature_count=np.asarray(self.water_feature_count, dtype=np.int32))
                os.replace(tmp, cache)
            except Exception as err:
                print('Water cache write failed:', err)
        print('Water features mapped: %d; raster cells: %d' %
              (self.water_feature_count, self.water_pixel_count))
        yield 0.96

    def water_sample_np(self, X, Z):
        """Nearest sample of the oversampled OSM water mask and its estimated surface elevation."""
        if self.water_mask2d is None or self.water_level2d is None:
            return np.zeros_like(X, dtype=bool), np.zeros_like(X, dtype=np.float32)
        top = self.water_mask2d.shape[0] - 1
        ix = np.clip(np.rint((X + self.half) / self.water_grid_step).astype(np.int64), 0, top)
        iz = np.clip(np.rint((Z + self.half) / self.water_grid_step).astype(np.int64), 0, top)
        return self.water_mask2d[ix, iz], self.water_level2d[ix, iz]

    def water_sample(self, x, z):
        mask, levels = self.water_sample_np(np.asarray(x), np.asarray(z))
        return bool(mask), float(levels) if bool(mask) and np.isfinite(levels) else 0.0

    def water_cell_sample_np(self, x0, z0, cell_size, cells):
        """Return whether each terrain cell overlaps any mapped water pixel and its mean level."""
        result_mask = np.zeros((cells, cells), dtype=bool)
        result_level = np.zeros((cells, cells), dtype=np.float32)
        if self.water_mask2d is None or self.water_count_prefix is None:
            return result_mask, result_level
        top = self.water_mask2d.shape[0] - 1
        left_x = x0 + np.arange(cells, dtype=np.float64) * cell_size
        right_x = left_x + cell_size
        left_z = z0 + np.arange(cells, dtype=np.float64) * cell_size
        right_z = left_z + cell_size
        ix0 = np.clip(np.floor((left_x + self.half) / self.water_grid_step).astype(np.int64), 0, top)
        ix1 = np.clip(np.ceil((right_x + self.half) / self.water_grid_step).astype(np.int64), 0, top)
        iz0 = np.clip(np.floor((left_z + self.half) / self.water_grid_step).astype(np.int64), 0, top)
        iz1 = np.clip(np.ceil((right_z + self.half) / self.water_grid_step).astype(np.int64), 0, top)
        P = self.water_count_prefix
        Q = self.water_level_prefix
        counts = (P[ix1[:, None] + 1, iz1[None, :] + 1]
                  - P[ix0[:, None], iz1[None, :] + 1]
                  - P[ix1[:, None] + 1, iz0[None, :]]
                  + P[ix0[:, None], iz0[None, :]])
        sums = (Q[ix1[:, None] + 1, iz1[None, :] + 1]
                - Q[ix0[:, None], iz1[None, :] + 1]
                - Q[ix1[:, None] + 1, iz0[None, :]]
                + Q[ix0[:, None], iz0[None, :]])
        result_mask = counts > 0
        result_level[result_mask] = (sums[result_mask] / counts[result_mask]).astype(np.float32)
        return result_mask, result_level

    def ground(self, x, z):
        h = super().ground(x, z)
        is_water, water_level = self.water_sample(x, z)
        return max(h, water_level) if is_water else h

    def surface(self, x, z):
        is_water, _water_level = self.water_sample(x, z)
        if is_water or self.ground_true(x, z) <= self.sea + self.sea_surface_epsilon:
            return 'the water'
        return 'the ground'

    def after_prepare(self):
        """Start south of the middle, looking north, high enough to clear everything on the way in."""
        zs = np.arange(-0.58 * self.half, -0.04 * self.half, 250.0)
        top = max(self.bilin(0.0, float(z)) for z in zs)
        sx, sz = 0.0, -0.58 * self.half
        self.start = (sx, sz, 0.0, max(500.0, top + 500.0 - max(self.bilin(sx, sz), 0.0)))
        self.ceiling = max(5000.0, float(self.hm2d.max()) + 2500.0)

    def color(self, x, z, h, slope, hr):
        b = self.bio
        water = mix(b['shallow'], b['deep'], smooth01(0.0, 45.0, -h))
        n1 = value_noise(x * 0.003, z * 0.003, 201)
        n2 = value_noise(x * 0.012, z * 0.012, 202)
        n3 = value_noise(x * 0.0007, z * 0.0007, 203)
        c = mix(b['low'], b['mid'], smooth01(0.0, b['mid_h'], h))
        c = mix(c, mulc(c, 0.78), n3 * 0.6)
        tl = self.treeline * (0.9 + 0.2 * n3)
        forest = b['forest_amt'] * smooth01(5.0, 120.0, h) * (1.0 - smooth01(tl - 250.0, tl + 40.0, h)) * smooth01(0.28, 0.50, n1)
        c = mix(c, mix(b['forest'], mulc(b['forest'], 1.25), n2), forest * (1.0 - smooth01(1.1, 1.7, slope)))
        rock = smooth01(0.8, 1.5, slope) + smooth01(tl, tl + 700.0, h) * 0.7
        c = mix(c, mix(b['rock'], mulc(b['rock'], 0.8), n2), vclamp(rock, 0, 1))
        snow = smooth01(self.snowline - 90.0, self.snowline + 120.0, h) * (1.0 - 0.7 * smooth01(1.0, 1.8, slope))
        c = mix(c, (0.95, 0.96, 0.99), snow)
        c = mix(c, b['sand'], 1.0 - smooth01(0.0, 5.0, h))
        inland_mask, _inland_level = self.water_sample_np(x, z)
        return cwhere((h <= self.sea + self.sea_surface_epsilon) | inland_mask, water, c)

    def tree_params(self, x, z, h, slope):
        b = self.bio
        inland_mask, _inland_level = self.water_sample(x, z)
        if inland_mask:
            return None
        if h < 2.0 or slope > 1.2 or h > self.treeline:
            return None
        n = value_noise(x * 0.0035, z * 0.0035, 204)
        dens = b['tree_dens'] * smooth01(0.30, 0.50, n) * (1.0 - smooth01(self.treeline - 300.0, self.treeline, h))
        return None if dens < 0.03 else (0.8 * dens, b['trees'])

    def objects(self, mb, x0, z0, size, detail):
        if detail < 3:
            return
        x1, z1 = x0 + size, z0 + size
        yield from self.scatter_trees(mb, x0, z0, x1, z1)
        self.village_objects(mb, x0, z0, x1, z1)

    def hit(self, x, y, z, r):
        s = self.struct_hit(x, y, z, r)
        if s:
            return s
        if y - self.ground(x, z) < 90:
            return self.house_hit(x, y, z, r) or self.tree_hit(x, y, z, r)
        return None


# =====================================================================
#  SKY DOME, SUN, STARS, AURORA, CLOUDS, FOG
# =====================================================================
def sky_color(w, elev, az):
    """Colour of the sky in a given direction (degrees)."""
    t = clamp(elev / 90.0, 0.0, 1.0)
    c = mix(w.sky_horizon, w.sky_zenith, t ** 0.5)
    if elev < 0:
        c = mix(w.sky_horizon, mulc(w.haze, 0.85), clamp(-elev / 15.0, 0, 1))
    a, b = math.radians(elev), math.radians(az)
    d = math.cos(a) * math.sin(b) * SUN[0] + math.sin(a) * SUN[1] + math.cos(a) * math.cos(b) * SUN[2]
    ang = math.acos(clamp(d, -1.0, 1.0))
    glow = math.exp(-(ang / 0.33) ** 2) * 0.5 + math.exp(-ang / 1.1) * 0.13
    tn = w.sun_tint
    return (min(1.0, c[0] + tn[0] * glow), min(1.0, c[1] + tn[1] * glow), min(1.0, c[2] + tn[2] * glow))


def build_sky(w):
    """Gradient dome + sun disc (+ stars on twilight maps). Returns the entity that must follow the camera."""
    R = 1000.0
    elevs = [-14, -5, 0, 2.5, 5, 8, 12, 17, 23, 30, 38, 47, 57, 68, 79, 90]
    segs = 48
    verts, cols, tris = [], [], []
    for e in elevs:
        for k in range(segs):
            az = 360.0 * k / segs
            a, b = math.radians(e), math.radians(az)
            verts.append(Vec3(R * math.cos(a) * math.sin(b), R * math.sin(a), R * math.cos(a) * math.cos(b)))
            cols.append(to_color(sky_color(w, e, az)))
    for r in range(len(elevs) - 1):
        for k in range(segs):
            a, b = r * segs + k, r * segs + (k + 1) % segs
            tris += [(a, b, b + segs), (a, b + segs, a + segs)]

    def fan(direction, ang_deg, rgb_c, a_c, a_e, rgb_e=None):
        dx, dy, dz = direction
        ux, uy, uz = dz, 0.0, -dx
        ul = math.sqrt(ux * ux + uz * uz) or 1.0
        ux, uz = ux / ul, uz / ul
        vx, vy, vz = dy * uz * -1 + 0.0, dz * ux - dx * uz, dy * ux * 0 + 0.0
        # second tangent = direction x u
        vx, vy, vz = dy * uz - dz * uy, dz * ux - dx * uz, dx * uy - dy * ux
        r = math.tan(math.radians(ang_deg)) * R * 0.97
        base = len(verts)
        c0 = (dx * R * 0.97, dy * R * 0.97, dz * R * 0.97)
        verts.append(Vec3(*c0))
        cols.append(Color(rgb_c[0], rgb_c[1], rgb_c[2], a_c))
        re = rgb_e or rgb_c
        for k in range(16):
            t = 2 * math.pi * k / 16
            verts.append(Vec3(c0[0] + (ux * math.cos(t) + vx * math.sin(t)) * r, c0[1] + (uy * math.cos(t) + vy * math.sin(t)) * r,
                              c0[2] + (uz * math.cos(t) + vz * math.sin(t)) * r))
            cols.append(Color(re[0], re[1], re[2], a_e))
        for k in range(16):
            tris.append((base, base + 1 + k, base + 1 + (k + 1) % 16))

    if w.aurora:                                           # stars on the twilight map
        for i in range(260):
            e, az = 8 + 80 * hrand(i, 1, 951) ** 0.8, 360 * hrand(i, 2, 952)
            a, b = math.radians(e), math.radians(az)
            d = (math.cos(a) * math.sin(b), math.sin(a), math.cos(a) * math.cos(b))
            br = 0.45 + 0.55 * hrand(i, 3, 953)
            fan(d, 0.07 + 0.08 * hrand(i, 4, 954), (br, br, br * 1.05), 1.0, 1.0)
    fan(SUN, 7.0, w.sun_tint, 0.38, 0.0)                    # halo
    fan(SUN, 1.6, (1.0, 0.98, 0.90), 1.0, 1.0)              # disc
    ent = make_entity(None, Mesh(vertices=verts, triangles=tris, colors=cols), transparent=True, nofog=True, unlit=True)
    ent.setDepthWrite(False)
    ent.setDepthTest(False)
    ent.setBin('background', 0)
    return ent


def build_aurora(w):
    """Curtains of green and violet light high in the sky (animated by colour scale)."""
    R = 900.0
    verts, cols, tris = [], [], []
    for cur in range(3):
        base_az, base_el = 215 + cur * 28, 17 + cur * 5
        n = 48
        for k in range(n + 1):
            az = base_az + 70.0 * k / n + 8 * math.sin(k * 0.55 + cur)
            lo = base_el + 4 * math.sin(k * 0.37 + cur * 2)
            hi = lo + 22 + 10 * math.sin(k * 0.23 + cur)
            fade = math.sin(math.pi * k / n)
            for el, col, al in ((lo, (0.15, 1.0, 0.55), 0.0), (lo + 3, (0.25, 1.0, 0.55), 0.62 * fade), (hi, (0.55, 0.30, 0.95), 0.0)):
                a, b = math.radians(el), math.radians(az)
                verts.append(Vec3(R * math.cos(a) * math.sin(b), R * math.sin(a), R * math.cos(a) * math.cos(b)))
                cols.append(Color(col[0], col[1], col[2], al))
        off = len(verts) - 3 * (n + 1)
        for k in range(n):
            for r in range(2):
                a, b = off + 3 * k + r, off + 3 * (k + 1) + r
                tris += [(a, b, b + 1), (a, b + 1, a + 1)]
    ent = make_entity(None, Mesh(vertices=verts, triangles=tris, colors=cols), transparent=True, nofog=True, unlit=True)
    ent.setDepthWrite(False)
    ent.setBin('background', 5)
    return ent


class Clouds:
    """Puffy cumulus drifting in cells around the player, so you see how far you travel."""
    CELL, RADIUS = 2600.0, 6

    def __init__(self, world):
        self.w, self.root, self.cells = world, Entity(), {}
        self.mult, self.drop = 1.0, 0.0

    def reset(self, mult, drop):
        """Weather changed: more / fewer / lower clouds."""
        for e in self.cells.values():
            if e is not None:
                destroy(e)
        self.cells.clear()
        self.mult, self.drop = mult, drop

    def make_cell(self, ci, cj):
        w = self.w
        if hrand(ci, cj, 900) > min(0.97, w.cloud_cover * 1.5 * self.mult):
            return False
        mb = MeshBuilder()
        for c in range(1 + int(hrand(ci, cj, 901) * 3 * min(self.mult, 2.2))):
            cx = (ci + hrand(ci, cj, 910 + c)) * self.CELL
            cz = (cj + hrand(ci, cj, 920 + c)) * self.CELL
            alt = w.cloud_alt - self.drop + 500 * (hrand(ci, cj, 930 + c) - 0.5)
            s = (0.8 + 0.9 * hrand(ci, cj, 940 + c)) * (1.0 + 0.25 * (self.mult - 1.0))
            for b in range(5 + int(hrand(ci, cj, 950 + c) * 4)):
                ox, oz = (hrand(ci, c * 20 + b, 960) - 0.5) * 1100 * s, (hrand(ci, c * 20 + b, 961) - 0.5) * 900 * s
                rx = (330 + 320 * hrand(cj, c * 20 + b, 962)) * s
                mb.blob(cx + ox, alt + (hrand(ci, c * 20 + b, 963)) * 120 * s, cz + oz, rx, rx * 0.42, rx * 0.85, (0.99, 0.99, 1.0), 0.28, b + c)
        ent = mb.build(self.root)
        self.cells[(ci, cj)] = ent
        return True

    def update(self, px, pz, budget=0.002):
        t_end = perf_counter() + budget
        ci0, cj0 = int(math.floor(px / self.CELL)), int(math.floor(pz / self.CELL))
        R = self.RADIUS
        for (ci, cj) in [k for k in self.cells if abs(k[0] - ci0) > R + 1 or abs(k[1] - cj0) > R + 1]:
            e = self.cells.pop((ci, cj))
            if e is not None:
                destroy(e)
        for r in range(R + 1):
            for di in range(-r, r + 1):
                for dj in range(-r, r + 1):
                    if max(abs(di), abs(dj)) != r:
                        continue
                    k = (ci0 + di, cj0 + dj)
                    if k not in self.cells:
                        if perf_counter() > t_end:
                            return
                        if not self.make_cell(*k):
                            self.cells[k] = None


def setup_atmosphere(w):
    """Distance haze (needs fixed-function rendering, which make_entity uses) and the window background."""
    window.color = Color(w.haze[0], w.haze[1], w.haze[2], 1)
    try:
        fog = Fog('haze')
        fog.setColor(w.haze[0], w.haze[1], w.haze[2])
        fog.setExpDensity(w.fog_density)
        scene.setFog(fog)
        return fog
    except Exception:
        return None


# =====================================================================
#  AIRCRAFT: five models, each with livery colours, engine sound and its own flight performance
# =====================================================================
CRAFT_LIGHT = (0.35, 0.85, -0.30)
CRAFT_TINTS = ((1.0, 1.0, 1.0), (0.82, 0.88, 1.0))


def craft_mb():
    return MeshBuilder(sun=CRAFT_LIGHT, tints=CRAFT_TINTS)


def loft(mb, stations, col_fn, sides=10):
    """Fuselage: rings (z, half-width, half-height, centre height) joined into a smooth tube."""
    rings = []
    for z, rx, ry, yc in stations:
        rings.append([(rx * math.cos(2 * math.pi * k / sides), yc + ry * math.sin(2 * math.pi * k / sides), z) for k in range(sides)])
    for i in range(len(stations) - 1):
        zc, yc = (stations[i][0] + stations[i + 1][0]) / 2, (stations[i][3] + stations[i + 1][3]) / 2
        for k in range(sides):
            k2 = (k + 1) % sides
            ang = 2 * math.pi * (k + 0.5) / sides
            mb.face([rings[i][k], rings[i][k2], rings[i + 1][k2], rings[i + 1][k]], col_fn(zc, math.sin(ang), math.cos(ang)), center=(0, yc, zc))


def slab(mb, rle, rte, tle, tte, t0, t1, rgb, rgb2=None, tdir=(0, 1, 0), mirror=True):
    """A wing / fin / stabiliser: a thin tapered slab. Mirrored across x unless mirror=False."""
    for s in ((1, -1) if mirror else (1,)):
        def P(p, t):
            return (p[0] * s + tdir[0] * t, p[1] + tdir[1] * t, p[2] + tdir[2] * t)
        top = [P(rle, t0 / 2), P(rte, t0 / 2), P(tte, t1 / 2), P(tle, t1 / 2)]
        bot = [P(rle, -t0 / 2), P(rte, -t0 / 2), P(tte, -t1 / 2), P(tle, -t1 / 2)]
        ctr = tuple(sum(p[i] for p in top + bot) / 8 for i in range(3))
        mb.face(top, rgb, center=ctr)
        mb.face(bot, rgb2 or mulc(rgb, 0.8), center=ctr)
        mb.face([top[0], top[3], bot[3], bot[0]], mulc(rgb, 0.95), center=ctr)
        mb.face([top[1], top[2], bot[2], bot[1]], mulc(rgb, 0.85), center=ctr)
        mb.face([top[2], top[3], bot[3], bot[2]], mulc(rgb, 0.9), center=ctr)


def tube(mb, x, y, z0, z1, r0, r1, rgb, sides=8):
    """Engine / missile tube along z."""
    ring = lambda z, r: [(x + r * math.cos(2 * math.pi * k / sides), y + r * math.sin(2 * math.pi * k / sides), z) for k in range(sides)]
    a, b = ring(z0, r0), ring(z1, r1)
    for k in range(sides):
        k2 = (k + 1) % sides
        mb.face([a[k], a[k2], b[k2], b[k]], rgb, center=(x, y, (z0 + z1) / 2))
    mb.face(a, mulc(rgb, 0.4), center=(x, y, (z0 + z1) / 2 + 100)) if False else None


def strut(mb, p0, p1, rgb, w=0.09):
    slab(mb, (p0[0] - w, p0[1], p0[2]), (p0[0] + w, p0[1], p0[2]), (p1[0] - w, p1[1], p1[2]), (p1[0] + w, p1[1], p1[2]), 0.08, 0.08, rgb, mirror=False, tdir=(0, 0, 1))


def wheel(mb, x, y, z, r, w):
    mb.blob(x, y, z, w, r, r, (0.10, 0.10, 0.11))


def make_prop(parent, z, length, rgb, blades=2, hub=(0.7, 0.7, 0.72), x=0.0, y=0.0):
    p = Entity(parent=parent, z=z, x=x, y=y)
    mb = craft_mb()
    for b in range(blades):
        a = math.pi * 2 * b / blades
        ca, sa = math.cos(a), math.sin(a)
        wd = length * 0.07
        mb.face([(-wd * sa, wd * ca, 0), (wd * sa, -wd * ca, 0), (length * ca + wd * 0.5 * sa, length * sa - wd * 0.5 * ca, 0.12), (length * ca - wd * 0.5 * sa, length * sa + wd * 0.5 * ca, 0.12)], rgb, n=(0, 0, 1))
    mb.cone(0, 0, length * 0.12, 0.0, 0.5, hub, sides=8)
    # cone() builds an upright cone (axis = y); rotate it onto the z axis
    for i, v in enumerate(mb.v[-9:], start=len(mb.v) - 9):
        mb.v[i] = (v[0], v[2], v[1])
    mb.build(p)
    disc = MeshBuilder()
    n = 20
    disc.raw([(0, 0, 0.05)] + [(length * math.cos(2 * math.pi * k / n), length * math.sin(2 * math.pi * k / n), 0.05) for k in range(n)],
             [(0.85, 0.85, 0.88, 0.16)] + [(0.85, 0.85, 0.88, 0.10)] * n, [(0, 1 + k, 1 + (k + 1) % n) for k in range(n)])
    blur = disc.build(p, transparent=True)
    return p, blur


def make_flame(parent, x, y, z, r, length):
    mb = MeshBuilder()
    n = 8
    mb.raw([(0, 0, -length)] + [(r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n), 0) for k in range(n)],
           [(1.0, 0.35, 0.05, 0.0)] + [(1.0, 0.85, 0.5, 0.9)] * n, [(0, 1 + k, 1 + (k + 1) % n) for k in range(n)])
    e = mb.build(parent, transparent=True, unlit=True, nofog=True)
    e.position = (x, y, z)
    return e


def glass(mb_parent, parts):
    """Canopy / cockpit glass: a transparent blue-tinted mesh built from blobs."""
    mb = craft_mb()
    for (x, y, z, rx, ry, rz) in parts:
        mb.blob(x, y, z, rx, ry, rz, (0.45, 0.68, 0.85))
    mb.c = [(c[0], c[1], c[2], 0.55) for c in mb.c]
    return mb.build(mb_parent, transparent=True)


# ---------- the models ----------
def build_skylark(parent, pal):
    p, s, a = pal
    mb = craft_mb()
    def col(z, sy, cx):
        if -2.7 < z < -2.0:
            return a
        return s if sy < -0.45 else p
    loft(mb, [(4.0, 0.04, 0.04, 0.0), (3.5, 0.42, 0.40, 0.02), (2.6, 0.62, 0.66, 0.08), (1.0, 0.64, 0.74, 0.2),
              (-1.0, 0.58, 0.66, 0.3), (-3.0, 0.38, 0.46, 0.42), (-4.6, 0.14, 0.2, 0.55)], col)
    slab(mb, (0.5, 0.95, 1.3), (0.5, 0.95, -0.3), (5.5, 1.05, 0.9), (5.5, 1.05, 0.05), 0.20, 0.10, p, mulc(p, 0.85))
    slab(mb, (4.6, 1.04, 0.85), (4.6, 1.04, 0.08), (5.5, 1.05, 0.9), (5.5, 1.05, 0.05), 0.12, 0.10, a, mulc(a, 0.85))
    for sx in (1, -1):
        strut(mb, (0.55 * sx, 0.0, 0.5), (2.9 * sx, 0.98, 0.5), mulc(p, 0.9))
        strut(mb, (0.55 * sx, 0.0, 0.0), (2.9 * sx, 0.98, 0.2), mulc(p, 0.9))
        wheel(mb, 1.05 * sx, -0.95, 1.0, 0.28, 0.1)
        strut(mb, (0.5 * sx, -0.05, 1.0), (1.0 * sx, -0.8, 1.0), (0.3, 0.3, 0.32), 0.05)
    wheel(mb, 0, -0.55, -4.3, 0.14, 0.06)
    strut(mb, (0, 0.3, -4.3), (0, -0.45, -4.3), (0.3, 0.3, 0.32), 0.04)
    slab(mb, (0.2, 0.55, -4.0), (0.2, 0.55, -4.8), (1.9, 0.6, -4.3), (1.9, 0.6, -4.85), 0.10, 0.07, p)
    slab(mb, (0, 0.5, -3.8), (0, 0.5, -4.9), (0, 2.0, -4.5), (0, 2.0, -4.95), 0.10, 0.07, a, tdir=(1, 0, 0), mirror=False)
    mb.build(parent)
    glass(parent, [(0, 0.8, 0.9, 0.5, 0.36, 1.25)])
    prop, blur = make_prop(parent, 4.05, 1.0, (0.12, 0.12, 0.13))
    return dict(prop=prop, blur=blur, flames=[], nav=((-5.5, 1.0, 0.5), (5.5, 1.0, 0.5)), strobe=(0, 2.1, -4.9), cockpit=(0, 0.9, 1.0), prop_rpm=2400)


def build_barnstormer(parent, pal):
    p, s, a = pal
    mb = craft_mb()
    def col(z, sy, cx):
        return a if z > 1.6 else (s if sy < -0.5 else p)
    loft(mb, [(3.0, 0.05, 0.05, 0.0), (2.5, 0.52, 0.52, 0.02), (1.8, 0.54, 0.54, 0.05), (0.8, 0.46, 0.56, 0.12), (-0.8, 0.40, 0.5, 0.2),
              (-2.5, 0.25, 0.3, 0.3), (-3.8, 0.08, 0.12, 0.4)], col)
    for y, c in ((-0.15, p), (1.25, p)):
        slab(mb, (0.3, y, 0.9), (0.3, y, -0.5), (4.6, y + 0.05, 0.7), (4.6, y + 0.05, -0.3), 0.12, 0.08, c, mulc(c, 0.85))
        slab(mb, (3.8, y + 0.04, 0.75), (3.8, y + 0.04, -0.28), (4.6, y + 0.05, 0.7), (4.6, y + 0.05, -0.3), 0.12, 0.08, s, mulc(s, 0.85))
    for sx in (1, -1):
        for xo in (1.4, 3.6):
            strut(mb, (xo * sx, -0.15, 0.55), (xo * sx, 1.25, 0.55), (0.30, 0.22, 0.15), 0.07)
            strut(mb, (xo * sx, -0.15, -0.25), (xo * sx, 1.25, -0.25), (0.30, 0.22, 0.15), 0.07)
        strut(mb, (0.3 * sx, 0.45, 0.4), (0.9 * sx, 1.25, 0.4), (0.2, 0.2, 0.2), 0.06)
        wheel(mb, 0.8 * sx, -1.05, 1.5, 0.34, 0.1)
        strut(mb, (0.3 * sx, -0.1, 1.5), (0.8 * sx, -0.95, 1.5), (0.25, 0.25, 0.27), 0.05)
    mb.box(0, 0.2, 0.7, 1.0, 0.45, 0.68, (0.08, 0.08, 0.10))
    mb.blob(0, 0.75, 0.2, 0.17, 0.2, 0.17, (0.85, 0.65, 0.5))                       # the pilot
    mb.blob(0, 0.92, 0.2, 0.2, 0.17, 0.2, (0.45, 0.30, 0.18))                       # helmet
    slab(mb, (0.2, 0.4, -3.2), (0.2, 0.4, -3.9), (1.6, 0.42, -3.5), (1.6, 0.42, -3.95), 0.09, 0.06, p)
    slab(mb, (0, 0.38, -3.0), (0, 0.38, -3.95), (0, 1.5, -3.7), (0, 1.5, -4.0), 0.09, 0.06, a, tdir=(1, 0, 0), mirror=False)
    mb.build(parent)
    prop, blur = make_prop(parent, 3.05, 1.15, (0.45, 0.30, 0.16))
    return dict(prop=prop, blur=blur, flames=[], nav=((-4.6, 1.3, 0.2), (4.6, 1.3, 0.2)), strobe=(0, 1.55, -4.0), cockpit=(0, 0.95, 0.3), prop_rpm=2000)


def build_falcon(parent, pal):
    p, s, a = pal
    mb = craft_mb()
    def col(z, sy, cx):
        return mulc(s, 0.9) if sy < -0.3 else p
    loft(mb, [(8.0, 0.03, 0.03, 0.0), (6.8, 0.28, 0.25, 0.0), (4.5, 0.55, 0.5, 0.05), (1.5, 0.78, 0.65, 0.1), (-2.0, 0.8, 0.62, 0.1),
              (-5.0, 0.68, 0.52, 0.05), (-7.0, 0.52, 0.42, 0.0)], col, sides=8)
    slab(mb, (0.7, 0.0, 1.5), (0.7, 0.0, -5.5), (4.6, 0.0, -2.8), (4.6, 0.0, -4.6), 0.22, 0.06, p, s)
    slab(mb, (0.5, 0.05, 4.0), (0.7, 0.05, 1.2), (1.5, 0.05, 1.6), (1.4, 0.05, 1.0), 0.10, 0.05, p, s)
    slab(mb, (0.9, 0.5, -4.0), (0.9, 0.5, -6.4), (1.4, 2.6, -5.4), (1.4, 2.6, -6.5), 0.12, 0.07, a, tdir=(1, 0, 0))
    slab(mb, (0.8, 0.0, -6.0), (0.8, 0.0, -7.5), (2.8, 0.0, -7.2), (2.8, 0.0, -8.0), 0.12, 0.06, p, s)
    for sx in (1, -1):
        mb.box(0.98 * sx, 2.8, 0.55, 2.6, -0.45, 0.25, (0.07, 0.07, 0.08), roof=mulc(p, 0.9))               # intakes
        tube(mb, 0.45 * sx, 0.0, -7.0, -8.2, 0.46, 0.38, (0.28, 0.28, 0.30))
        tube(mb, 4.75 * sx, 0.0, -4.0, -1.6, 0.12, 0.12, (0.92, 0.92, 0.94))
        slab(mb, (4.75 * sx, 0, -1.9), (4.75 * sx, 0, -2.2), (4.75 * sx, 0.3, -1.9), (4.75 * sx, 0.3, -2.2), 0.03, 0.03, a, mirror=False, tdir=(1, 0, 0))
    mb.build(parent)
    glass(parent, [(0, 0.62, 3.3, 0.46, 0.40, 1.55)])
    fl = [make_flame(parent, 0.45 * sx, 0.0, -8.2, 0.34, 6.0) for sx in (1, -1)]
    return dict(prop=None, blur=None, flames=fl, nav=((-4.8, 0.0, -2.0), (4.8, 0.0, -2.0)), strobe=(0, 2.7, -6.5), cockpit=(0, 0.95, 3.0), prop_rpm=0)


def build_atlas(parent, pal):
    p, s, a = pal
    mb = craft_mb()
    def col(z, sy, cx):
        return s if sy < -0.35 else (a if z < -15.8 else p)
    loft(mb, [(19.0, 0.05, 0.05, 0.0), (17.5, 1.0, 1.0, 0.0), (14.0, 1.9, 2.0, 0.05), (8.0, 2.1, 2.2, 0.1), (-8.0, 2.1, 2.2, 0.1),
              (-15.0, 1.5, 1.7, 0.5), (-19.5, 0.4, 0.6, 1.5)], col, sides=12)
    slab(mb, (1.8, -0.8, 5.0), (1.8, -0.8, -3.0), (16.5, 0.8, -7.5), (16.5, 0.8, -10.0), 0.7, 0.2, p, s)
    slab(mb, (0.6, 1.5, -15.5), (0.6, 1.5, -18.8), (6.5, 2.3, -18.6), (6.5, 2.3, -19.8), 0.25, 0.12, p, s)
    slab(mb, (0, 2.0, -12.5), (0, 2.0, -18.5), (0, 9.5, -17.0), (0, 9.5, -19.5), 0.28, 0.15, a, tdir=(1, 0, 0), mirror=False)
    for sx in (1, -1):
        tube(mb, 5.5 * sx, -2.0, 3.0, -2.6, 1.35, 1.25, mulc(p, 0.95), sides=10)
        tube(mb, 5.5 * sx, -2.0, 3.0, 3.2, 0.95, 0.95, (0.12, 0.12, 0.14), sides=10)
        slab(mb, (5.5 * sx, -1.0, 1.4), (5.5 * sx, -1.0, -1.0), (5.5 * sx, -0.5, 1.2), (5.5 * sx, -0.5, -0.9), 0.3, 0.3, mulc(p, 0.8), mirror=False, tdir=(1, 0, 0))
        for i in range(30):                                    # passenger windows
            z = 13.0 - i * 0.95
            mb.face([(sx * 2.1, 1.0, z), (sx * 2.1, 1.0, z - 0.5), (sx * 2.1, 1.45, z - 0.5), (sx * 2.1, 1.45, z)], (0.08, 0.12, 0.18), n=(sx, 0, 0))
    mb.face([(-1.0, 0.65, 17.0), (1.0, 0.65, 17.0), (0.8, 0.95, 16.9), (-0.8, 0.95, 16.9)], (0.08, 0.12, 0.2), n=(0, 0.2, 1))
    mb.build(parent)
    fl = []
    return dict(prop=None, blur=None, flames=fl, nav=((-16.5, 0.8, -8.0), (16.5, 0.8, -8.0)), strobe=(0, 9.7, -18.8), cockpit=(0, 1.4, 16.0), prop_rpm=0)


def build_specter(parent, pal):
    p, s, a = pal
    mb = craft_mb()
    L = [(0, 5.8), (-10.5, -2.4), (-8.2, -3.4), (-5.2, -2.6), (-3.1, -4.1), (0.0, -2.8), (3.1, -4.1), (5.2, -2.6), (8.2, -3.4), (10.5, -2.4)]
    top_c, bot_c = (0, 0.60, 0.8), (0, -0.50, 0.8)
    n = len(L)
    for i in range(n):
        x0, z0 = L[i]
        x1, z1 = L[(i + 1) % n]
        y0 = 0.05 * (1 - abs(x0) / 11)
        y1 = 0.05 * (1 - abs(x1) / 11)
        ctr = (0, 0, 0)
        mb.face([top_c, (x0, y0, z0), (x1, y1, z1)], p, center=ctr)
        mb.face([bot_c, (x0, y0 - 0.05, z0), (x1, y1 - 0.05, z1)], s, center=ctr)
        mb.face([(x0, y0, z0), (x1, y1, z1), (x1, y1 - 0.12, z1), (x0, y0 - 0.12, z0)], mulc(p, 0.8), center=ctr)
    mb.build(parent)
    glass(parent, [(0, 0.55, 2.3, 0.5, 0.3, 1.2)])
    fl = [make_flame(parent, 1.6 * sx, 0.0, -3.0, 0.5, 4.0) for sx in (1, -1)]
    for f in fl:
        f.setColorScale(0.7, 0.8, 1.0, 1.0)
    return dict(prop=None, blur=None, flames=fl, nav=((-10.4, 0.0, -2.3), (10.4, 0.0, -2.3)), strobe=(0, 0.75, -1.0), cockpit=(0, 0.75, 2.2), prop_rpm=0)


def _perf(**k):
    return k


CRAFTS = [
    dict(name='Skylark SR-22', tag='Friendly light trainer. Slow, stable, easy to fly.', build=build_skylark, engine='prop', size=11.0,
         perf=_perf(min=34.0, max=82.0, stall=38.0, pitch_speed=0.9, max_pitch=30, max_bank=50, pitch_resp=2.0, roll_resp=2.4, turn=1.5, speed_resp=0.7,
                    g_limit=3.2, hit_r=4.0, cam_dist=19.0, cam_h=5.5, gust=1.3),
         liveries=[('Classic', (0.95, 0.95, 0.92), (0.20, 0.38, 0.70), (0.85, 0.20, 0.18)), ('Sunrise', (0.98, 0.93, 0.80), (0.95, 0.55, 0.15), (0.75, 0.15, 0.20)),
                   ('Forest', (0.88, 0.92, 0.86), (0.18, 0.45, 0.28), (0.95, 0.80, 0.2)), ('Night', (0.18, 0.20, 0.26), (0.30, 0.34, 0.45), (0.95, 0.45, 0.1))]),
    dict(name='Barnstormer', tag='Open-cockpit biplane. Slow and super nimble: loops and tight turns.', build=build_barnstormer, engine='prop', size=9.2,
         perf=_perf(min=28.0, max=64.0, stall=31.0, pitch_speed=0.8, max_pitch=40, max_bank=68, pitch_resp=2.8, roll_resp=3.6, turn=1.9, speed_resp=0.9,
                    g_limit=4.6, hit_r=4.0, cam_dist=17.0, cam_h=5.0, gust=1.5),
         liveries=[('Red Baron', (0.78, 0.12, 0.10), (0.92, 0.85, 0.65), (0.15, 0.15, 0.16)), ('Mail Run', (0.15, 0.30, 0.60), (0.95, 0.80, 0.25), (0.9, 0.9, 0.9)),
                   ('Meadow', (0.85, 0.75, 0.25), (0.20, 0.45, 0.25), (0.75, 0.15, 0.15)), ('Ghost', (0.90, 0.92, 0.95), (0.55, 0.60, 0.70), (0.2, 0.25, 0.4))]),
    dict(name='Falcon F-9', tag='Fast jet fighter with afterburner. Tight turns, high speed.', build=build_falcon, engine='jet', combat_class='military_jet', size=17.0,
         perf=_perf(min=75.0, max=270.0, stall=84.0, pitch_speed=0.65, max_pitch=50, max_bank=80, pitch_resp=3.2, roll_resp=4.5, turn=2.0, speed_resp=1.1,
                    g_limit=8.0, hit_r=5.0, cam_dist=27.0, cam_h=6.5, ab=True, gust=0.7),
         liveries=[('Gunmetal', (0.52, 0.55, 0.60), (0.40, 0.43, 0.48), (0.85, 0.25, 0.15)), ('Arctic', (0.86, 0.90, 0.95), (0.62, 0.70, 0.80), (0.2, 0.4, 0.8)),
                   ('Desert', (0.78, 0.68, 0.48), (0.62, 0.52, 0.36), (0.3, 0.3, 0.25)), ('Shadow', (0.16, 0.17, 0.20), (0.12, 0.12, 0.15), (0.9, 0.1, 0.1))]),
    dict(name='Atlas A320', tag='Twin-engine airliner. Heavy and smooth: gentle turns, long glides.', build=build_atlas, engine='airliner', size=40.0,
         perf=_perf(min=72.0, max=235.0, stall=80.0, pitch_speed=0.5, max_pitch=20, max_bank=36, pitch_resp=1.1, roll_resp=1.2, turn=1.2, speed_resp=0.35,
                    g_limit=2.6, hit_r=14.0, cam_dist=62.0, cam_h=16.0, gust=0.35),
         liveries=[('Atlas Blue', (0.95, 0.95, 0.96), (0.78, 0.80, 0.84), (0.10, 0.28, 0.62)), ('Sunset Air', (0.96, 0.94, 0.90), (0.82, 0.80, 0.78), (0.90, 0.40, 0.12)),
                   ('Emerald', (0.94, 0.96, 0.94), (0.80, 0.84, 0.80), (0.10, 0.50, 0.30)), ('Cargo', (0.80, 0.82, 0.85), (0.55, 0.58, 0.62), (0.75, 0.12, 0.12))]),
    dict(name='Specter FW-1', tag='Stealthy flying wing. Quiet, fast and graceful.', build=build_specter, engine='jet', combat_class='military_jet', size=21.0,
         perf=_perf(min=62.0, max=245.0, stall=70.0, pitch_speed=0.6, max_pitch=42, max_bank=70, pitch_resp=2.4, roll_resp=3.0, turn=1.8, speed_resp=0.8,
                    g_limit=6.0, hit_r=8.0, cam_dist=34.0, cam_h=8.0, ab=False, gust=0.7),
         liveries=[('Stealth', (0.20, 0.21, 0.24), (0.15, 0.16, 0.18), (0.3, 0.3, 0.35)), ('Moonlight', (0.62, 0.64, 0.70), (0.48, 0.50, 0.56), (0.3, 0.5, 0.9)),
                   ('Ember', (0.28, 0.20, 0.20), (0.20, 0.14, 0.14), (0.95, 0.4, 0.1)), ('Frost', (0.80, 0.86, 0.92), (0.65, 0.72, 0.80), (0.3, 0.7, 0.9))]),
]


# ---------- more models: warbird, aerobatic, utility turboprop, business jet, supersonic, glider, helicopter, balloon ----------
def revolve(mb, profile, segs, col_fn):
    """Surface of revolution around the y axis (balloon envelope)."""
    for i in range(len(profile) - 1):
        (r0, y0), (r1, y1) = profile[i], profile[i + 1]
        for k in range(segs):
            a0, a1 = 2 * math.pi * k / segs, 2 * math.pi * (k + 1) / segs
            mb.face([(r0 * math.cos(a0), y0, r0 * math.sin(a0)), (r0 * math.cos(a1), y0, r0 * math.sin(a1)),
                     (r1 * math.cos(a1), y1, r1 * math.sin(a1)), (r1 * math.cos(a0), y1, r1 * math.sin(a0))], col_fn(k, i), center=(0, (y0 + y1) / 2, 0))


def make_flame_up(parent, x, y, z, r, length):
    mb = MeshBuilder()
    n = 8
    mb.raw([(0, length, 0)] + [(r * math.cos(2 * math.pi * k / n), 0, r * math.sin(2 * math.pi * k / n)) for k in range(n)],
           [(1.0, 0.35, 0.05, 0.0)] + [(1.0, 0.85, 0.5, 0.9)] * n, [(0, 1 + k, 1 + (k + 1) % n) for k in range(n)])
    e = mb.build(parent, transparent=True, unlit=True, nofog=True)
    e.position = (x, y, z)
    return e


def build_warbird(parent, pal):
    p, s, a = pal
    mb = craft_mb()
    loft(mb, [(4.6, 0.04, 0.04, 0.0), (4.0, 0.5, 0.5, 0.02), (3.0, 0.62, 0.62, 0.05), (1.0, 0.55, 0.62, 0.10), (-1.5, 0.42, 0.50, 0.18),
              (-4.0, 0.25, 0.32, 0.30), (-6.0, 0.08, 0.14, 0.38)], lambda z, sy, cx: (s if sy < -0.4 else (a if z > 3.2 else p)), sides=10)
    slab(mb, (0.5, -0.15, 1.6), (0.5, -0.15, -0.9), (3.0, -0.05, 1.1), (3.0, -0.05, -0.6), 0.24, 0.16, p, s)
    slab(mb, (3.0, -0.05, 1.1), (3.0, -0.05, -0.6), (5.6, 0.12, 0.35), (5.6, 0.12, -0.15), 0.16, 0.07, p, s)
    slab(mb, (0.25, 0.40, -4.8), (0.25, 0.40, -5.9), (1.9, 0.44, -5.4), (1.9, 0.44, -5.95), 0.10, 0.06, p, s)
    slab(mb, (0, 0.40, -4.5), (0, 0.40, -5.95), (0, 2.0, -5.5), (0, 2.0, -6.0), 0.10, 0.06, a, tdir=(1, 0, 0), mirror=False)
    mb.box(0, 0.5, 0.6, 1.3, -0.95, -0.3, mulc(s, 0.85))
    for sx in (1, -1):
        wheel(mb, 1.5 * sx, -0.85, 0.7, 0.3, 0.1)
        strut(mb, (1.5 * sx, -0.05, 0.7), (1.5 * sx, -0.8, 0.7), (0.3, 0.3, 0.32), 0.05)
        for k in range(3):
            mb.box(2.6 * sx, 0.75 + k * 0.9, 0.08, 0.5, 0.02, 0.1, (0.1, 0.1, 0.1))
    mb.build(parent)
    glass(parent, [(0, 0.78, 0.2, 0.5, 0.42, 1.5)])
    prop, blur = make_prop(parent, 4.65, 1.5, (0.1, 0.1, 0.1), blades=3)
    return dict(prop=prop, blur=blur, flames=[], nav=((-5.6, 0.1, 0.2), (5.6, 0.1, 0.2)), strobe=(0, 2.1, -6.0), cockpit=(0, 0.95, 0.4), prop_rpm=2600)


def build_sprint(parent, pal):
    p, s, a = pal
    mb = craft_mb()
    loft(mb, [(3.2, 0.04, 0.04, 0.0), (2.7, 0.45, 0.45, 0.02), (1.5, 0.5, 0.55, 0.08), (-1.0, 0.38, 0.48, 0.15), (-3.0, 0.22, 0.30, 0.25),
              (-4.2, 0.07, 0.12, 0.30)], lambda z, sy, cx: (a if (-1.8 < z < -1.0) else (s if sy < -0.3 else p)), sides=10)
    slab(mb, (0.4, 0.0, 1.1), (0.4, 0.0, -0.9), (3.7, 0.05, 0.6), (3.7, 0.05, -0.3), 0.28, 0.12, p, s)
    slab(mb, (1.6, 0.03, 0.9), (1.6, 0.03, -0.7), (3.7, 0.05, 0.6), (3.7, 0.05, -0.3), 0.20, 0.12, a, mulc(a, 0.85))
    slab(mb, (0.2, 0.28, -3.4), (0.2, 0.28, -4.3), (1.5, 0.3, -3.9), (1.5, 0.3, -4.35), 0.09, 0.06, p)
    slab(mb, (0, 0.26, -3.2), (0, 0.26, -4.35), (0, 1.5, -4.0), (0, 1.5, -4.4), 0.10, 0.07, a, tdir=(1, 0, 0), mirror=False)
    for sx in (1, -1):
        wheel(mb, 0.8 * sx, -0.95, 1.2, 0.28, 0.08)
        strut(mb, (0.3 * sx, -0.1, 1.2), (0.8 * sx, -0.85, 1.2), (0.25, 0.25, 0.27), 0.05)
    mb.build(parent)
    glass(parent, [(0, 0.62, 0.3, 0.42, 0.36, 1.2)])
    prop, blur = make_prop(parent, 3.25, 1.15, (0.08, 0.08, 0.08), blades=3)
    return dict(prop=prop, blur=blur, flames=[], nav=((-3.7, 0.1, 0.2), (3.7, 0.1, 0.2)), strobe=(0, 1.6, -4.4), cockpit=(0, 0.8, 0.3), prop_rpm=2800)


def build_skyvan(parent, pal):
    p, s, a = pal
    mb = craft_mb()
    loft(mb, [(7.5, 0.1, 0.1, 0.1), (7.0, 1.1, 1.2, 0.1), (5.5, 1.4, 1.45, 0.1), (-4.0, 1.4, 1.45, 0.1), (-6.5, 1.1, 1.2, 0.5), (-8.5, 0.4, 0.5, 1.2)],
         lambda z, sy, cx: (s if sy < -0.5 else (a if -0.5 < sy < -0.2 and z > -4 else p)), sides=8)
    slab(mb, (1.3, 1.6, 1.6), (1.3, 1.6, -1.0), (9.0, 1.7, 1.0), (9.0, 1.7, -0.4), 0.36, 0.2, p, s)
    slab(mb, (0.6, 2.0, -8.0), (0.6, 2.0, -9.3), (3.8, 2.1, -8.4), (3.8, 2.1, -9.3), 0.2, 0.12, p, s)
    props = []
    for sx in (1, -1):
        tube(mb, 4.2 * sx, 1.15, 2.4, -1.4, 0.55, 0.5, mulc(p, 0.95), sides=8)
        strut(mb, (1.3 * sx, 0.0, 0.3), (4.2 * sx, 1.2, 0.3), mulc(p, 0.8), 0.1)
        slab(mb, (3.5 * sx, 2.1, -8.0), (3.5 * sx, 2.1, -9.3), (3.5 * sx, 4.6, -8.8), (3.5 * sx, 4.6, -9.3), 0.12, 0.08, a, tdir=(1, 0, 0), mirror=False)
        wheel(mb, 1.3 * sx, -1.6, 2.0, 0.4, 0.14)
        strut(mb, (1.2 * sx, -1.1, 2.0), (1.3 * sx, -1.5, 2.0), (0.3, 0.3, 0.32), 0.06)
        for k in range(5):
            mb.face([(sx * 1.43, 0.7, 5.0 - k * 1.6), (sx * 1.43, 0.7, 4.3 - k * 1.6), (sx * 1.43, 1.2, 4.3 - k * 1.6), (sx * 1.43, 1.2, 5.0 - k * 1.6)], (0.08, 0.12, 0.18), n=(sx, 0, 0))
    mb.face([(-1.0, 0.5, 6.95), (1.0, 0.5, 6.95), (0.8, 1.2, 7.0), (-0.8, 1.2, 7.0)], (0.08, 0.12, 0.2), n=(0, 0.2, 1))
    mb.build(parent)
    for sx in (1, -1):
        props.append(make_prop(parent, 2.45, 1.55, (0.1, 0.1, 0.1), blades=3, x=4.2 * sx, y=1.15))
    return dict(prop=props[0][0], blur=props[0][1], props=props, flames=[], nav=((-9.0, 1.7, 0.3), (9.0, 1.7, 0.3)), strobe=(0, 4.7, -9.2), cockpit=(0, 1.4, 6.4), prop_rpm=1900)


def build_stratos(parent, pal):
    p, s, a = pal
    mb = craft_mb()
    loft(mb, [(8.5, 0.05, 0.05, 0.0), (7.5, 0.55, 0.55, 0.0), (5.0, 0.95, 1.0, 0.05), (-3.0, 0.95, 1.0, 0.05), (-7.0, 0.65, 0.75, 0.3), (-9.0, 0.25, 0.35, 0.55)],
         lambda z, sy, cx: (s if sy < -0.45 else (a if -0.45 < sy < -0.25 else p)), sides=10)
    slab(mb, (0.9, -0.6, 2.5), (0.9, -0.6, -1.8), (8.0, 0.2, -3.0), (8.0, 0.2, -4.2), 0.34, 0.1, p, s)
    slab(mb, (0, 0.9, -7.0), (0, 0.9, -8.9), (0, 4.0, -8.3), (0, 4.0, -9.4), 0.2, 0.1, a, tdir=(1, 0, 0), mirror=False)
    slab(mb, (0.3, 4.0, -8.3), (0.3, 4.0, -9.4), (3.2, 4.1, -8.9), (3.2, 4.1, -9.6), 0.12, 0.07, p, s)
    for sx in (1, -1):
        tube(mb, 1.8 * sx, 0.7, -3.6, -7.6, 0.58, 0.5, mulc(p, 0.9), sides=8)
        tube(mb, 1.8 * sx, 0.7, -3.6, -3.4, 0.4, 0.4, (0.1, 0.1, 0.12), sides=8)
        slab(mb, (8.0 * sx, 0.2, -3.0), (8.0 * sx, 0.2, -4.2), (8.2 * sx, 1.6, -3.9), (8.2 * sx, 1.6, -4.3), 0.06, 0.04, a, tdir=(1, 0, 0), mirror=False)
        for k in range(8):
            mb.face([(sx * 0.98, 0.4, 3.5 - k * 1.1), (sx * 0.98, 0.4, 3.0 - k * 1.1), (sx * 0.98, 0.8, 3.0 - k * 1.1), (sx * 0.98, 0.8, 3.5 - k * 1.1)], (0.08, 0.12, 0.18), n=(sx, 0, 0))
    mb.build(parent)
    glass(parent, [(0, 0.55, 6.2, 0.7, 0.4, 1.6)])
    fl = [make_flame(parent, 1.8 * sx, 0.7, -7.6, 0.4, 3.0) for sx in (1, -1)]
    return dict(prop=None, blur=None, flames=fl, nav=((-8.0, 0.2, -3.6), (8.0, 0.2, -3.6)), strobe=(0, 4.2, -9.0), cockpit=(0, 0.9, 6.0), prop_rpm=0)


def build_sst(parent, pal):
    p, s, a = pal
    mb = craft_mb()
    loft(mb, [(20.0, 0.04, 0.04, -0.2), (17.0, 0.5, 0.5, -0.1), (12.0, 0.8, 0.85, 0.0), (0.0, 0.9, 0.95, 0.0), (-10.0, 0.85, 0.9, 0.0),
              (-18.0, 0.5, 0.55, 0.1), (-21.0, 0.2, 0.3, 0.15)], lambda z, sy, cx: (s if sy < -0.5 else (a if z < -18 else p)), sides=10)
    slab(mb, (0.9, -0.1, 10.0), (0.9, -0.1, -18.0), (8.2, -0.1, -13.0), (8.2, -0.1, -18.5), 0.55, 0.08, p, s)
    slab(mb, (0, 0.9, -13.0), (0, 0.9, -21.5), (0, 6.8, -19.0), (0, 6.8, -21.6), 0.25, 0.1, a, tdir=(1, 0, 0), mirror=False)
    fl = []
    for sx in (1, -1):
        for xo in (2.3, 4.0):
            tube(mb, xo * sx, -0.75, -3.0, -17.0, 0.6, 0.55, mulc(p, 0.9), sides=8)
            tube(mb, xo * sx, -0.75, -3.0, -2.8, 0.42, 0.42, (0.1, 0.1, 0.12), sides=8)
            fl.append(make_flame(parent, xo * sx, -0.75, -17.0, 0.45, 5.0))
        for k in range(14):
            mb.face([(sx * 0.93, 0.2, 9.0 - k * 1.3), (sx * 0.93, 0.2, 8.6 - k * 1.3), (sx * 0.93, 0.5, 8.6 - k * 1.3), (sx * 0.93, 0.5, 9.0 - k * 1.3)], (0.08, 0.12, 0.18), n=(sx, 0, 0))
    mb.build(parent)
    glass(parent, [(0, 0.45, 15.2, 0.5, 0.3, 1.2)])
    return dict(prop=None, blur=None, flames=fl, nav=((-8.2, -0.1, -13.5), (8.2, -0.1, -13.5)), strobe=(0, 7.0, -21.0), cockpit=(0, 0.7, 15.0), prop_rpm=0)


def build_glider(parent, pal):
    p, s, a = pal
    mb = craft_mb()
    loft(mb, [(2.8, 0.03, 0.03, 0.0), (2.3, 0.28, 0.32, 0.05), (0.5, 0.34, 0.4, 0.1), (-2.5, 0.2, 0.22, 0.2), (-6.5, 0.06, 0.08, 0.3)],
         lambda z, sy, cx: (a if z > 1.9 else p), sides=8)
    slab(mb, (0.3, 0.5, 0.8), (0.3, 0.5, -0.1), (10.0, 0.9, 0.5), (10.0, 0.9, 0.15), 0.12, 0.04, p, s)
    slab(mb, (7.5, 0.82, 0.55), (7.5, 0.82, 0.12), (10.0, 0.9, 0.5), (10.0, 0.9, 0.15), 0.08, 0.04, a, mulc(a, 0.85))
    slab(mb, (0, 0.25, -5.4), (0, 0.25, -6.5), (0, 1.5, -6.2), (0, 1.5, -6.55), 0.07, 0.04, a, tdir=(1, 0, 0), mirror=False)
    slab(mb, (0.2, 1.5, -6.0), (0.2, 1.5, -6.55), (1.6, 1.52, -6.3), (1.6, 1.52, -6.55), 0.05, 0.03, p)
    wheel(mb, 0, -0.35, 0.6, 0.16, 0.05)
    mb.build(parent)
    glass(parent, [(0, 0.55, 1.1, 0.34, 0.3, 1.1)])
    return dict(prop=None, blur=None, flames=[], nav=((-10.0, 0.9, 0.3), (10.0, 0.9, 0.3)), strobe=(0, 1.6, -6.4), cockpit=(0, 0.6, 1.2), prop_rpm=0)


def build_heli(parent, pal):
    p, s, a = pal
    mb = craft_mb()
    loft(mb, [(2.2, 0.05, 0.05, 0.0), (1.8, 0.55, 0.55, 0.0), (0.5, 0.85, 0.9, 0.1), (-1.5, 0.7, 0.75, 0.15), (-3.0, 0.3, 0.35, 0.3)],
         lambda z, sy, cx: (s if sy < -0.5 else p), sides=10)
    tube(mb, 0.0, 0.35, -2.8, -8.0, 0.26, 0.12, p, sides=6)
    slab(mb, (0, 0.35, -6.8), (0, 0.35, -8.2), (0, 1.9, -7.8), (0, 1.9, -8.3), 0.1, 0.06, a, tdir=(1, 0, 0), mirror=False)
    slab(mb, (0.1, 0.35, -7.0), (0.1, 0.35, -7.8), (1.1, 0.4, -7.5), (1.1, 0.4, -7.8), 0.06, 0.04, p)
    for sx in (1, -1):
        mb.box(1.0 * sx, 0.3, 0.14, 4.4, -1.25, -1.1, (0.15, 0.15, 0.16))                       # skids
        strut(mb, (0.5 * sx, -0.6, 0.9), (1.0 * sx, -1.15, 0.9), (0.2, 0.2, 0.22), 0.06)
        strut(mb, (0.5 * sx, -0.6, -0.7), (1.0 * sx, -1.15, -0.7), (0.2, 0.2, 0.22), 0.06)
    mb.cyl(0, 0.0, 0.18, 0.85, 1.5, (0.3, 0.3, 0.32), sides=6)
    mb.build(parent)
    glass(parent, [(0, 0.28, 1.35, 0.78, 0.62, 1.0)])
    rotor = Entity(parent=parent, y=1.5)
    rb = craft_mb()
    for sx in (1, -1):
        slab(rb, (0.0, 0, 0.16), (0.0, 0, -0.16), (6.6 * sx, 0, 0.12), (6.6 * sx, 0, -0.12), 0.05, 0.03, (0.12, 0.12, 0.13), mirror=False)
        slab(rb, (0.16, 0, 0.0), (-0.16, 0, 0.0), (0.12, 0, 6.6 * sx), (-0.12, 0, 6.6 * sx), 0.05, 0.03, (0.12, 0.12, 0.13), mirror=False)
    rb.build(rotor)
    db = MeshBuilder()
    n = 24
    db.raw([(0, 0.02, 0)] + [(6.6 * math.cos(2 * math.pi * k / n), 0.02, 6.6 * math.sin(2 * math.pi * k / n)) for k in range(n)],
           [(0.85, 0.85, 0.88, 0.14)] + [(0.85, 0.85, 0.88, 0.08)] * n, [(0, 1 + k, 1 + (k + 1) % n) for k in range(n)])
    blur = db.build(rotor, transparent=True)
    tail = Entity(parent=parent, position=(0.2, 1.1, -8.1))
    tb = craft_mb()
    slab(tb, (0, 0.0, 0.1), (0, 0.0, -0.1), (0, 1.0, 0.07), (0, 1.0, -0.07), 0.04, 0.03, (0.12, 0.12, 0.13), mirror=True, tdir=(1, 0, 0))
    tb.build(tail)
    return dict(prop=None, blur=None, flames=[], rotor=rotor, rotor_blur=blur, tail_rotor=tail, nav=((-1.0, 0.3, 0.9), (1.0, 0.3, 0.9)), strobe=(0, 1.7, -0.5), cockpit=(0, 0.55, 1.2), prop_rpm=0)


def build_balloon(parent, pal):
    p, s, a = pal
    mb = craft_mb()
    cols = [p, s, a, s]
    profile = [(1.6, -7.5), (3.6, -6.0), (5.8, -3.5), (7.0, 0.0), (6.6, 3.5), (4.8, 6.5), (2.0, 8.6), (0.02, 9.3)]
    revolve(mb, profile, 16, lambda k, i: cols[k % 4])
    mb.box(0, 0, 1.7, 1.7, -11.0, -9.9, (0.45, 0.30, 0.18), roof=(0.35, 0.24, 0.14))
    for sx in (-1, 1):
        for sz in (-1, 1):
            strut(mb, (0.8 * sx, -9.9, 0.8 * sz), (1.4 * sx, -7.5, 1.4 * sz), (0.25, 0.2, 0.15), 0.05)
    mb.cyl(0, 0, 0.35, -9.8, -8.9, (0.55, 0.55, 0.58), sides=6)
    mb.build(parent)
    fl = [make_flame_up(parent, 0, -8.9, 0, 0.45, 3.2)]
    return dict(prop=None, blur=None, flames=fl, burner=True, nav=((-1.0, -10.3, 0.0), (1.0, -10.3, 0.0)), strobe=(0, 9.6, 0), cockpit=(0, -9.4, 0.3), prop_rpm=0)


def _pf(**k):
    d = dict(min=0.0, max=60.0, stall=-1.0, pitch_speed=0.0, max_pitch=20, max_bank=20, pitch_resp=2.0, roll_resp=2.5, turn=1.0, speed_resp=0.8,
             g_limit=3.0, hit_r=6.0, cam_dist=26.0, cam_h=7.0, gust=1.0)
    d.update(k)
    return d


CRAFTS += [
    dict(name='Warbird W-51', tag='Classic propeller fighter: fast, powerful and fun to throw around.', build=build_warbird, engine='warbird', size=11.5,
         perf=_perf(min=46.0, max=125.0, stall=51.0, pitch_speed=0.8, max_pitch=38, max_bank=62, pitch_resp=2.6, roll_resp=3.4, turn=1.8, speed_resp=0.9,
                    g_limit=6.0, hit_r=5.0, cam_dist=22.0, cam_h=6.0, gust=1.0),
         liveries=[('Olive Drab', (0.36, 0.40, 0.26), (0.62, 0.64, 0.66), (0.95, 0.85, 0.2)), ('Bare Metal', (0.72, 0.74, 0.77), (0.60, 0.62, 0.65), (0.8, 0.15, 0.15)),
                   ('Desert Sand', (0.74, 0.64, 0.44), (0.80, 0.80, 0.76), (0.2, 0.3, 0.5)), ('Black Cat', (0.10, 0.10, 0.12), (0.20, 0.20, 0.22), (0.9, 0.5, 0.1))]),
    dict(name='Sprint S-200', tag='Aerobatic monoplane. Snappy rolls and loops, built for airshows.', build=build_sprint, engine='prop', size=8.0,
         perf=_perf(min=36.0, max=108.0, stall=40.0, pitch_speed=0.7, max_pitch=55, max_bank=85, pitch_resp=3.6, roll_resp=5.5, turn=2.1, speed_resp=1.0,
                    g_limit=8.0, hit_r=4.0, cam_dist=18.0, cam_h=5.0, gust=1.2),
         liveries=[('Show Red', (0.82, 0.12, 0.10), (0.95, 0.95, 0.95), (0.1, 0.1, 0.12)), ('Electric', (0.10, 0.45, 0.85), (0.95, 0.95, 0.95), (0.98, 0.85, 0.1)),
                   ('Lime', (0.55, 0.85, 0.15), (0.12, 0.12, 0.14), (0.95, 0.95, 0.95)), ('Sunburst', (0.98, 0.65, 0.1), (0.85, 0.15, 0.12), (0.12, 0.12, 0.14))]),
    dict(name='Skyvan SV-3', tag='Rugged twin-turboprop utility plane. Steady and forgiving.', build=build_skyvan, engine='turboprop', size=19.0,
         perf=_perf(min=32.0, max=82.0, stall=35.0, pitch_speed=0.8, max_pitch=24, max_bank=40, pitch_resp=1.3, roll_resp=1.5, turn=1.3, speed_resp=0.5,
                    g_limit=3.0, hit_r=9.0, cam_dist=40.0, cam_h=10.0, gust=0.8),
         liveries=[('Expedition', (0.94, 0.94, 0.92), (0.80, 0.82, 0.84), (0.95, 0.55, 0.1)), ('Rescue', (0.95, 0.95, 0.95), (0.85, 0.2, 0.18), (0.85, 0.2, 0.18)),
                   ('Bush Green', (0.30, 0.42, 0.28), (0.55, 0.60, 0.50), (0.95, 0.85, 0.3)), ('Cargo', (0.78, 0.80, 0.82), (0.55, 0.58, 0.62), (0.15, 0.3, 0.6))]),
    dict(name='Stratos S-1', tag='Sleek business jet. Smooth, quick and quiet.', build=build_stratos, engine='airliner', size=20.0,
         perf=_perf(min=68.0, max=215.0, stall=76.0, pitch_speed=0.55, max_pitch=30, max_bank=50, pitch_resp=1.6, roll_resp=1.9, turn=1.5, speed_resp=0.5,
                    g_limit=3.5, hit_r=8.0, cam_dist=38.0, cam_h=10.0, gust=0.5),
         liveries=[('Pearl', (0.95, 0.95, 0.96), (0.80, 0.82, 0.86), (0.2, 0.3, 0.5)), ('Onyx', (0.14, 0.15, 0.18), (0.30, 0.32, 0.36), (0.85, 0.7, 0.3)),
                   ('Champagne', (0.90, 0.84, 0.70), (0.80, 0.76, 0.66), (0.55, 0.35, 0.2)), ('Azure', (0.85, 0.90, 0.96), (0.60, 0.70, 0.85), (0.1, 0.4, 0.75))]),
    dict(name='Aero SST', tag='Supersonic delta-wing airliner. The fastest thing in the hangar.', build=build_sst, engine='jet', size=44.0,
         perf=_perf(min=95.0, max=330.0, stall=105.0, pitch_speed=0.6, max_pitch=28, max_bank=48, pitch_resp=1.4, roll_resp=1.8, turn=1.4, speed_resp=0.5,
                    g_limit=3.5, hit_r=12.0, cam_dist=60.0, cam_h=14.0, ab=True, gust=0.4),
         liveries=[('Classic', (0.95, 0.95, 0.96), (0.85, 0.86, 0.88), (0.15, 0.25, 0.55)), ('Heritage', (0.92, 0.92, 0.90), (0.75, 0.75, 0.74), (0.75, 0.12, 0.12)),
                   ('Midnight', (0.20, 0.22, 0.30), (0.30, 0.32, 0.40), (0.8, 0.8, 0.9)), ('Gold', (0.92, 0.88, 0.76), (0.80, 0.74, 0.58), (0.7, 0.5, 0.15))]),
    dict(name='Aurora Glider', tag='Silent sailplane: no engine, long wings. Find thermals and soar.', build=build_glider, engine='none', size=20.0,
         perf=_perf(min=24.0, max=62.0, stall=21.0, pitch_speed=1.1, max_pitch=28, max_bank=55, pitch_resp=1.6, roll_resp=2.2, turn=1.6, speed_resp=0.4,
                    g_limit=4.5, hit_r=8.0, cam_dist=24.0, cam_h=7.0, sink=1.0, thermals=True, gust=1.4),
         liveries=[('Alpine', (0.95, 0.95, 0.96), (0.85, 0.88, 0.92), (0.85, 0.2, 0.18)), ('Sky', (0.90, 0.94, 0.98), (0.6, 0.75, 0.9), (0.15, 0.4, 0.8)),
                   ('Meadow', (0.93, 0.95, 0.90), (0.7, 0.82, 0.62), (0.2, 0.5, 0.25)), ('Sunset', (0.98, 0.92, 0.82), (0.95, 0.7, 0.4), (0.85, 0.3, 0.2))]),
    dict(name='Hummingbird H-1', tag='Helicopter: hover, fly backwards and land anywhere. W/S = forward/back, A/D = turn, E/Q = climb/descend.', build=build_heli, engine='heli', size=11.0,
         perf=_pf(min=0.0, max=60.0, mode='heli', can_land=True, max_pitch=15, max_bank=20, pitch_resp=2.2, roll_resp=2.5, g_limit=3.0, hit_r=6.0, cam_dist=26.0, cam_h=7.0, gust=1.2),
         liveries=[('Rescue', (0.92, 0.18, 0.14), (0.95, 0.95, 0.95), (0.95, 0.95, 0.95)), ('Coast Guard', (0.95, 0.95, 0.96), (0.9, 0.35, 0.1), (0.9, 0.35, 0.1)),
                   ('Police', (0.14, 0.18, 0.30), (0.95, 0.95, 0.95), (0.9, 0.8, 0.2)), ('Jungle', (0.30, 0.42, 0.28), (0.55, 0.6, 0.5), (0.9, 0.85, 0.3))]),    dict(name='Zephyr Balloon', tag='Hot-air balloon: drifts with the wind. E/Q = burner and vent, A/D = turn the view.', build=build_balloon, engine='burner', size=24.0,
         perf=_pf(min=0.0, max=30.0, mode='balloon', can_land=True, max_pitch=5, max_bank=5, g_limit=3.0, hit_r=9.0, cam_dist=48.0, cam_h=8.0, gust=0.6),
         liveries=[('Rainbow', (0.9, 0.2, 0.2), (0.95, 0.8, 0.15), (0.2, 0.5, 0.85)), ('Sunrise', (0.95, 0.55, 0.15), (0.95, 0.85, 0.35), (0.85, 0.2, 0.2)),
                   ('Forest', (0.2, 0.5, 0.3), (0.9, 0.9, 0.85), (0.55, 0.3, 0.15)), ('Ocean', (0.15, 0.4, 0.8), (0.9, 0.95, 0.98), (0.2, 0.7, 0.7))]),
]


# =====================================================================
#  SOUND (voice alerts and beeps are unchanged from the earlier versions)
# =====================================================================
SOUND_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sounds')
os.makedirs(SOUND_DIR, exist_ok=True)
RATE = 22050
PHRASES = {
    'stall': 'Stall. Stall.',
    'pull_up': 'Pull up. Pull up.',
    'terrain': 'Terrain. Terrain.',
    'low_altitude': 'Low altitude.',
    'leave_area': 'Leaving the mission area. Turn back.',
    'high_g': 'High G. High G.',
}


def write_wav(path, samples):
    data = array('h', (int(max(-1, min(1, v)) * 32767) for v in samples))
    with wave.open(path, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(data.tobytes())




def make_beep_wav(path, beeps=2, freq=880, beep_s=0.12, gap_s=0.08):
    samples = []
    for _ in range(beeps):
        n = int(RATE * beep_s)
        for i in range(n):
            env = min(1, i / 80, (n - i) / 80)
            samples.append(0.55 * env * math.sin(2 * math.pi * freq * i / RATE))
        samples.extend([0.0] * int(RATE * gap_s))
    write_wav(path, samples)


def make_warning_beep_wav(path):
    samples = []
    for freq in (1200, 900):
        n = int(RATE * 0.09)
        for i in range(n):
            env = min(1, i / 40, (n - i) / 40)
            samples.append(0.7 * env * math.sin(2 * math.pi * freq * i / RATE))
        samples.extend([0.0] * int(RATE * 0.05))
    write_wav(path, samples)


def make_event_tone_wav(path, notes):
    """Create short synthetic game-alert tones; these are not recordings of real avionics."""
    samples = []
    for freq, duration in notes:
        n = int(RATE * duration)
        for i in range(n):
            env = min(1.0, i / max(1, int(RATE * 0.012)), (n - i) / max(1, int(RATE * 0.018)))
            samples.append(0.48 * max(0.0, env) * math.sin(2 * math.pi * freq * i / RATE))
        samples.extend([0.0] * int(RATE * 0.045))
    write_wav(path, samples)


def file_ok(path):
    return os.path.exists(path) and os.path.getsize(path) > 500


VOICE_SCRIPT = (
    "import sys, pyttsx3\n"
    "e = pyttsx3.init()\n"
    "e.setProperty('rate', 160)\n"
    "e.save_to_file(sys.argv[1], sys.argv[2])\n"
    "e.runAndWait()\n"
)


def ensure_alert_sounds(try_voice=True, voice_timeout=8):
    missing = {n: t for n, t in PHRASES.items() if not file_ok(os.path.join(SOUND_DIR, f'{n}.wav'))}
    if not missing:
        print('Alert sounds already present.')
        return
    if try_voice:
        print('Trying short voice generation (max %ss)...' % voice_timeout)
        procs = {}
        for name, text in missing.items():
            path = os.path.join(SOUND_DIR, f'{name}.wav')
            try:
                procs[name] = subprocess.Popen(
                    [sys.executable, '-c', VOICE_SCRIPT, text, path],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
            except Exception as err:
                print('  could not start voice for %s: %s' % (name, err))
        deadline = monotonic() + voice_timeout
        for name, proc in procs.items():
            left = max(0.05, deadline - monotonic())
            try:
                proc.wait(timeout=left)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                except Exception:
                    pass
                print('  voice timed out for %s — using beep phrase' % name)
    freqs = {
        'stall': 660, 'pull_up': 990, 'terrain': 770,
        'low_altitude': 550, 'leave_area': 440, 'high_g': 1100,
    }
    for name in PHRASES:
        path = os.path.join(SOUND_DIR, f'{name}.wav')
        if not file_ok(path):
            make_beep_wav(path, beeps=3, freq=freqs.get(name, 880))
            print('  beep phrase: %s.wav' % name)
        else:
            print('  ok: %s.wav' % name)

# ---------------- new sound loops: one engine per aircraft type, wind, crash, objective chime ----------------
def _loopify(raw, fade):
    n = len(raw) - fade
    out = raw[:n]
    for i in range(fade):
        t = i / fade
        out[i] = raw[i] * t + raw[n + i] * (1 - t)
    return out


def make_engine_kind(path, kind):
    rnd = random.Random({'prop': 1, 'jet': 2, 'airliner': 3, 'wind': 4, 'warbird': 5, 'turboprop': 6, 'heli': 7, 'burner': 8}[kind])
    if kind in ('prop', 'warbird'):
        harm = [(50, 1.0), (100, 0.6), (150, 0.45), (200, 0.3), (300, 0.2), (450, 0.1)] if kind == 'prop' else [(40, 1.0), (80, 0.85), (120, 0.55), (160, 0.3), (280, 0.15)]
        raw, noise = [], 0.0
        for i in range(RATE):
            t = i / RATE
            s = sum(a * math.sin(2 * math.pi * f * t) for f, a in harm) * (0.75 + 0.25 * math.sin(2 * math.pi * 25 * t))
            noise = noise * 0.9 + rnd.uniform(-1, 1) * 0.1
            raw.append(s + noise * 1.5)
    else:
        fade, N = 2000, RATE * 2
        raw, lp1, lp2 = [], 0.0, 0.0
        for i in range(N + fade):
            t = i / RATE
            w = rnd.uniform(-1, 1)
            if kind == 'jet':
                lp1 += (w - lp1) * 0.55
                s = lp1 * 1.4 + 0.5 * math.sin(2 * math.pi * 80 * t) + 0.25 * math.sin(2 * math.pi * 160 * t) + 0.12 * math.sin(2 * math.pi * 1840 * t)
            elif kind == 'turboprop':
                lp1 += (w - lp1) * 0.2
                s = lp1 * 1.6 + 0.6 * math.sin(2 * math.pi * 120 * t) * (0.7 + 0.3 * math.sin(2 * math.pi * 17 * t)) + 0.15 * math.sin(2 * math.pi * 960 * t)
            elif kind == 'heli':
                lp1 += (w - lp1) * 0.12
                s = lp1 * 1.2 * (0.25 + 0.75 * max(0.0, math.sin(2 * math.pi * 11 * t)) ** 6) + 0.5 * math.sin(2 * math.pi * 30 * t) + 0.3 * math.sin(2 * math.pi * 66 * t)
            elif kind == 'burner':
                lp1 += (w - lp1) * 0.09
                s = lp1 * 2.4 * (0.6 + 0.4 * math.sin(2 * math.pi * 1.5 * t)) + 0.25 * math.sin(2 * math.pi * 55 * t)
            elif kind == 'airliner':
                lp1 += (w - lp1) * 0.18
                s = lp1 * 2.4 + 0.7 * math.sin(2 * math.pi * 38 * t) + 0.4 * math.sin(2 * math.pi * 76 * t) + 0.08 * math.sin(2 * math.pi * 900 * t)
            else:                                           # wind: noise with the lows taken out, slowly gusting
                lp1 += (w - lp1) * 0.08
                s = (w - lp1) * (0.7 + 0.3 * math.sin(2 * math.pi * 0.5 * t)) * 1.2
            raw.append(s)
        raw = _loopify(raw, fade)
    peak = max(abs(v) for v in raw) or 1.0
    write_wav(path, [v / peak * 0.6 for v in raw])


def make_crash_wav(path):
    rnd = random.Random(7)
    raw, lp = [], 0.0
    for i in range(int(RATE * 1.1)):
        t = i / RATE
        lp += (rnd.uniform(-1, 1) - lp) * 0.25
        raw.append((lp * 1.5 + 0.8 * math.sin(2 * math.pi * 55 * t)) * math.exp(-t * 4.0))
    peak = max(abs(v) for v in raw) or 1.0
    write_wav(path, [v / peak * 0.9 for v in raw])


def make_rain_wav(path):
    rnd = random.Random(11)
    fade, N = 2000, RATE * 2
    raw, lp = [], 0.0
    for i in range(N + fade):
        w = rnd.uniform(-1, 1)
        lp += (w - lp) * 0.35
        raw.append((w - lp) * (0.85 + 0.15 * math.sin(i / RATE * 9.0)))
    raw = _loopify(raw, fade)
    peak = max(abs(v) for v in raw) or 1.0
    write_wav(path, [v / peak * 0.55 for v in raw])


def make_thunder_wav(path):
    rnd = random.Random(13)
    raw, lp, lp2 = [], 0.0, 0.0
    for i in range(int(RATE * 4.5)):
        t = i / RATE
        lp += (rnd.uniform(-1, 1) - lp) * 0.06
        lp2 += (lp - lp2) * 0.2
        env = (1 - math.exp(-t * 14)) * math.exp(-t * 0.9) * (0.65 + 0.35 * math.sin(t * 5.3 + 1.0) ** 2)
        raw.append(lp2 * env * 6 + 0.35 * math.sin(2 * math.pi * 42 * t) * env)
    peak = max(abs(v) for v in raw) or 1.0
    write_wav(path, [v / peak * 0.9 for v in raw])


RAIN_FILE, THUNDER_FILE = os.path.join(SOUND_DIR, 'rain.wav'), os.path.join(SOUND_DIR, 'thunder.wav')
if not file_ok(RAIN_FILE):
    make_rain_wav(RAIN_FILE)
if not file_ok(THUNDER_FILE):
    make_thunder_wav(THUNDER_FILE)
ENGINE_FILES = {k: os.path.join(SOUND_DIR, 'engine_%s.wav' % k) for k in ('prop', 'jet', 'airliner', 'warbird', 'turboprop', 'heli', 'burner')}
WIND_FILE = os.path.join(SOUND_DIR, 'wind.wav')
CRASH_FILE = os.path.join(SOUND_DIR, 'crash.wav')
WARN_BEEP_FILE = os.path.join(SOUND_DIR, 'warning_beep.wav')
DING_FILE = os.path.join(SOUND_DIR, 'ding.wav')
for _k, _f in ENGINE_FILES.items():
    if not file_ok(_f):
        print('Making', os.path.basename(_f), '...')
        make_engine_kind(_f, _k)
if not file_ok(WIND_FILE):
    make_engine_kind(WIND_FILE, 'wind')
if not file_ok(CRASH_FILE):
    make_crash_wav(CRASH_FILE)
if not file_ok(WARN_BEEP_FILE):
    make_warning_beep_wav(WARN_BEEP_FILE)
if not file_ok(DING_FILE):
    make_beep_wav(DING_FILE, beeps=2, freq=1320, beep_s=0.10, gap_s=0.05)
ensure_alert_sounds(try_voice=True, voice_timeout=8)


# =====================================================================
#  INPUT: keyboard and the ESP32 model plane
# =====================================================================

class KeyboardInput:
    name = 'keyboard'

    def __init__(self):
        self.pitch = 0.0
        self.roll = 0.0

    def reset(self):
        self.pitch = self.roll = 0.0

    def read(self):
        dt = time.dt
        want_p = clamp(
            (held_keys['w'] + held_keys['up arrow']) - (held_keys['s'] + held_keys['down arrow']),
            -1, 1,
        )
        want_r = clamp(
            (held_keys['d'] + held_keys['right arrow']) - (held_keys['a'] + held_keys['left arrow']),
            -1, 1,
        )
        if want_p:
            self.pitch = clamp(self.pitch + want_p * KEY_PITCH_RATE * dt, -1, 1)
        else:
            self.pitch = move_toward(self.pitch, 0, dt / PITCH_RETURN_SECONDS)
        if want_r:
            self.roll = clamp(self.roll + want_r * KEY_ROLL_RATE * dt, -1, 1)
        else:
            self.roll = move_toward(self.roll, 0, dt / ROLL_RETURN_SECONDS)
        return self.pitch, self.roll



# ---------------- ESP32 plane controller ----------------
# The ESP32 sends the tilt of the model plane over Wi-Fi (WebSocket, port 81).
# 1) power the ESP32, 2) join its Wi-Fi network (SmartAircraft / aircraft123), 3) start this game.
# Different address (home Wi-Fi mode)?   python smart_aircraft_xray_esp32.py 192.168.1.50
_esp_arg = sys.argv[1] if len(sys.argv) > 1 else '192.168.4.1'
ESP32_HOST, _, _esp_port = _esp_arg.partition(':')
ESP32_PORT = int(_esp_port) if _esp_port else 81
ESP_PITCH_RANGE = 30.0     # degrees you tilt the model for FULL nose-up / nose-down stick
ESP_ROLL_RANGE = 40.0      # degrees you tilt the model for FULL left / right bank stick
ESP_PITCH_SIGN = 1         # use -1 if the game plane pitches the wrong way
ESP_ROLL_SIGN = 1          # use -1 if the game plane banks the wrong way
ESP_SMOOTH = 12.0          # higher = follows the model faster, lower = steadier
ESP_TIMEOUT = 0.6          # no data for this many seconds = ESP32 counts as disconnected


class ESP32Link(threading.Thread):
    """Background thread: keeps a WebSocket open to the ESP32 and stores the latest tilt.
    Written with the standard library only, so nothing extra has to be installed."""

    def __init__(self, host, port):
        super().__init__(daemon=True)
        self.host, self.port = host, port
        self.pitch = self.roll = 0.0     # degrees: + = nose up, + = right wing down (from the firmware)
        self.stamp = -999.0              # when the last packet arrived
        self.status = 'searching'
        self.event = ''
        self.packets = 0

    def fresh(self):
        return monotonic() - self.stamp < ESP_TIMEOUT

    def run(self):
        while True:
            try:
                self._session()
            except Exception as err:
                if self.status == 'live':
                    print('ESP32 link lost:', err)
            self.status = 'searching'
            _sleep(1.0)

    @staticmethod
    def _read(f, n):
        data = f.read(n)
        if len(data) < n:
            raise ConnectionError('connection closed')
        return data

    @staticmethod
    def _send(s, op, data=b''):
        mask = os.urandom(4)             # frames from a client must be masked
        s.sendall(bytes([0x80 | op, 0x80 | len(data)]) + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(data)))

    def _session(self):
        s = socket.create_connection((self.host, self.port), timeout=4)
        try:
            s.settimeout(4)
            key = base64.b64encode(os.urandom(16)).decode()
            s.sendall((f'GET / HTTP/1.1\r\nHost: {self.host}:{self.port}\r\nUpgrade: websocket\r\n'
                       f'Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n').encode())
            f = s.makefile('rb')
            if b' 101 ' not in f.readline():
                raise ConnectionError('ESP32 refused the WebSocket handshake')
            while f.readline() not in (b'\r\n', b'\n', b''):
                pass                      # skip the rest of the handshake headers
            buf = b''
            while True:
                head = self._read(f, 2)
                op, fin, n = head[0] & 0x0F, head[0] & 0x80, head[1] & 0x7F
                if n == 126:
                    n = struct.unpack('>H', self._read(f, 2))[0]
                elif n == 127:
                    n = struct.unpack('>Q', self._read(f, 8))[0]
                mask = self._read(f, 4) if head[1] & 0x80 else None
                data = self._read(f, n)
                if mask:
                    data = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
                if op == 8:               # close
                    return
                if op == 9:               # ping -> pong
                    self._send(s, 10, data[:125])
                elif op in (0, 1):        # text (op 0 = continuation of a split message)
                    buf = data if op == 1 else buf + data
                    if fin:
                        self._handle(buf)
                        buf = b''
        finally:
            s.close()

    def _handle(self, raw):
        d = json.loads(raw)
        self.pitch, self.roll = float(d['pitch']), float(d['roll'])
        self.event = str(d.get('ev', ''))
        self.stamp = monotonic()
        self.packets += 1
        if self.status != 'live':
            self.status = 'live'
            print(f'ESP32 connected: ws://{self.host}:{self.port}/')


class ESP32Input:
    """Turns the tilt of the model plane into a stick: (pitch, roll), each -1..+1."""
    name = 'ESP32'

    def __init__(self, link=None):
        self.link = link or ESP32Link(ESP32_HOST, ESP32_PORT)
        if not self.link.is_alive():
            self.link.start()
        self.off_p = self.off_r = 0.0     # "level" reference, set with the Z key
        self.pitch = self.roll = 0.0

    def reset(self):
        self.pitch = self.roll = 0.0

    def calibrate(self):
        """Call while holding the model level: that tilt becomes the neutral stick."""
        if not self.link.fresh():
            return False
        self.off_p, self.off_r = self.link.pitch, self.link.roll
        self.reset()
        return True

    def read(self):
        tp = clamp(ESP_PITCH_SIGN * (self.link.pitch - self.off_p) / ESP_PITCH_RANGE, -1, 1)
        tr = clamp(ESP_ROLL_SIGN * (self.link.roll - self.off_r) / ESP_ROLL_RANGE, -1, 1)
        a = 1 - math.exp(-ESP_SMOOTH * time.dt)          # soaks up hand shake and the 10-40 Hz packet steps
        self.pitch += (tp - self.pitch) * a
        self.roll += (tr - self.roll) * a
        return self.pitch, self.roll


class ControlSelector:
    """The game's `controller`: the ESP32 when it is connected, the keyboard otherwise.
    Press T to force the keyboard, Z to set the ESP32's level."""

    def __init__(self, keyboard, esp):
        self.keyboard, self.esp = keyboard, esp
        self.use_esp = True
        self._was_live = False

    @property
    def name(self):
        if not self.use_esp:
            return 'keyboard'
        return 'ESP32 (live)' if self.esp.link.fresh() else 'keyboard (ESP32 not connected)'

    def reset(self):
        self.keyboard.reset()
        self.esp.reset()

    def read(self):
        live = self.use_esp and self.esp.link.fresh()
        if live != self._was_live:        # hand-over: both start from a centred stick
            self._was_live = live
            self.reset()
        return self.esp.read() if live else self.keyboard.read()


controller = ControlSelector(KeyboardInput(), ESP32Input())


# =====================================================================
#  THE GAME: window, aircraft, loading maps, flight model, autopilot, objectives
# =====================================================================
ENGINE_VOLUME, VOICE_VOLUME, BEEP_VOLUME, WIND_VOLUME = 0.30, 1.0, 0.55, 0.35
ALERT_GAP = {'stall': 2.0, 'pull_up': 1.6, 'terrain': 2.0, 'low_altitude': 2.5, 'leave_area': 3.0, 'high_g': 2.0}
BEEP_LEAD = 0.35
OBJECTIVE_MODE = 'overfly'      # 'overfly' = fly over it, 'strike' = crash into it
OBJECTIVE_RADIUS = 260.0

print('Opening window...')
if CACHE_ENABLED:
    cache_trim()
gc.set_threshold(60000, 30, 100)   # big worlds hold ~1M small objects: avoid long garbage-collection pauses
app = Ursina()
window.title = 'Smart Aircraft - Stage 7+8 Flight Physics & Engineering Lab'
window.borderless = False
window.exit_button.visible = True
if FIXED_FUNCTION:
    try:
        Entity.default_shader = None    # fixed-function rendering: lets distance haze (fog) work
    except Exception:
        pass
camera.clip_plane_near = 1.5
camera.clip_plane_far = 90000
DETAIL_TEX = make_detail_texture()

# ---------------- sounds ----------------
def load_sfx(path):
    try:
        return app.loader.loadSfx(Filename.fromOsSpecific(path))
    except Exception as err:
        print('Audio load failed for %s: %s' % (path, err))
        return None


voices = {}
for _n in PHRASES:
    _s = load_sfx(os.path.join(SOUND_DIR, f'{_n}.wav'))
    if _s is not None:
        _s.setVolume(VOICE_VOLUME)
        voices[_n] = _s
warn_beep, crash_sfx, ding_sfx = load_sfx(WARN_BEEP_FILE), load_sfx(CRASH_FILE), load_sfx(DING_FILE)
if warn_beep is not None:
    warn_beep.setVolume(BEEP_VOLUME)

# Three distinct synthetic game cues: rival launch, player lock, and nearby visual hazard.
_COMBAT_ALARM_NOTES = {
    'launch': ((620, 0.10), (440, 0.12)),
    'lock': ((760, 0.075), (980, 0.075), (1240, 0.12)),
    'incoming': ((1120, 0.075), (760, 0.075), (1120, 0.075), (760, 0.11)),
}
combat_alarm_sounds = {}
for _alarm_name, _notes in _COMBAT_ALARM_NOTES.items():
    _alarm_path = os.path.join(SOUND_DIR, 'stage52_%s.wav' % _alarm_name)
    if not file_ok(_alarm_path):
        make_event_tone_wav(_alarm_path, _notes)
    _alarm_sound = load_sfx(_alarm_path)
    if _alarm_sound is not None:
        _alarm_sound.setVolume(0.62)
        combat_alarm_sounds[_alarm_name] = _alarm_sound
engines = {k: load_sfx(f) for k, f in ENGINE_FILES.items()}
wind_sfx = load_sfx(WIND_FILE)
rain_sfx, thunder_sfx = load_sfx(RAIN_FILE), load_sfx(THUNDER_FILE)
if rain_sfx is not None:
    rain_sfx.setLoop(True)
    rain_sfx.setVolume(0.0)
    rain_sfx.play()
engine = None
if wind_sfx is not None:
    wind_sfx.setLoop(True)
    wind_sfx.setVolume(0.0)
    wind_sfx.play()
last_alert, pending_voice = {}, None


def use_engine_sound(kind):
    global engine
    if engine is not None:
        engine.stop()
    engine = engines.get(kind)
    if engine is not None:
        engine.setLoop(True)
        engine.setVolume(ENGINE_VOLUME)
        engine.play()


def any_voice_playing():
    return any(s.status() == AudioSound.PLAYING for s in voices.values())


def alert(name, gap=None):
    global pending_voice
    gap = ALERT_GAP.get(name, 2.0) if gap is None else gap
    if clock - last_alert.get(name, -999) < gap or pending_voice is not None or any_voice_playing():
        return
    if warn_beep is not None and warn_beep.status() == AudioSound.PLAYING:
        return
    last_alert[name] = clock
    if warn_beep is not None:
        warn_beep.play()
        pending_voice = (name, clock + BEEP_LEAD)
    elif name in voices:
        voices[name].play()


def tick_pending_voice():
    global pending_voice
    if pending_voice is None or clock < pending_voice[1]:
        return
    name = pending_voice[0]
    pending_voice = None
    if name in voices:
        voices[name].play()


# ---------------- flight state ----------------
pos = [0.0, 500.0, 0.0]
# Stage 10: optional advanced force/moment flight dynamics.
flight_dynamics = FlightDynamics()
flight_model_mode = 'CLASSIC'  # switch with F11; preserve classic fallback
flight_dynamics_seeded = False
pitch = bank = heading = speed = 0.0
throttle = 0.55
stalled, stall_time, auto_recovery = False, 0.0, False
crashed, crash_timer, crash_focus = False, 0.0, None
# Non-graphic crash presentation state: aircraft tumble, camera impact shake, and dissipating smoke.
CRASH_ANIM_DURATION = max(3.6, RESPAWN_SECONDS)
crash_state = {
    'elapsed': 0.0, 'duration': CRASH_ANIM_DURATION, 'origin': None, 'target': None,
    'rotation': None, 'camera_position': None, 'camera_rotation': None, 'smoke': [],
    'reason': 'terrain'
}
load_g = 1.0
clock = 0.0
ai_mode = False
# Stage 9: waypoint-based autonomous navigation. This is a game/simulation route
# follower, not a certified autopilot or real-aircraft control law.
nav_state = {'active': False, 'waypoints': [], 'index': 0, 'arrive_radius_m': 420.0}
cam_mode = 0                                  # 0 chase, 1 cockpit, 2 far
worlds, current, terrain, clouds = {}, None, None, None
loading, load_last = None, ''
craft_idx, livery_idx, PF, parts = 0, 0, CRAFTS[0]['perf'], {}
plane = Entity()
objective = {'x': 0.0, 'y': 0.0, 'z': 0.0, 'entity': None, 'score': 0, 'msg_until': 0.0}
# Search & Rescue is a self-contained mission layer; it does not alter normal flight objectives.
rescue_state = {
    'active': False, 'scenario': '', 'survivors': [], 'rescued': 0, 'detected': 0,
    'scan_ready_at': 0.0, 'scan_radius': 3200.0, 'mission_seed': 0, 'last_scan': 0.0,
    # Stage 4 logistics and simulation state
    'aboard': 0, 'capacity': 4, 'evac_base': None, 'support_entities': [],
    'ground_teams': [], 'elapsed': 0.0, 'time_limit': 0.0,
    'difficulty': 1.0, 'difficulty_label': 'CALM', 'difficulty_check': 0.0,
    'overdue_notified': False, 'score': 0
}
sensor_state = {'mode': 'STANDARD', 'index': 0}
SENSOR_MODES = ('STANDARD', 'THERMAL', 'NIGHT VISION')

# Stage 5.3: stable fictional arcade encounters with a compact HUD, abstract forward-sector
# contact display, straight-flight arcade rockets and cosmetic flare effects. No real radar,
# guidance, countermeasure, weapon-performance or ballistic model.
PLAYER_DAMAGE_MODULES = ('LEFT WING', 'RIGHT WING', 'ENGINE', 'FLIGHT RESPONSE', 'DISPLAY SYSTEM')

# Stage 6: persistent, aircraft-specific component integrity. Health is a game
# simulation value (0-100), not a claim about real aircraft structural limits.
def _airframe_modules_for_mode(mode):
    if mode == 'heli':
        return ('MAIN ROTOR', 'TAIL ROTOR', 'ENGINE', 'FLIGHT CONTROLS', 'AVIONICS', 'LANDING GEAR')
    if mode == 'balloon':
        return ('ENVELOPE', 'BURNER', 'CONTROL LINES', 'AVIONICS', 'BASKET')
    return ('LEFT WING', 'RIGHT WING', 'ENGINE', 'FLIGHT CONTROLS', 'AVIONICS', 'LANDING GEAR')


def _new_airframe_state(mode='plane'):
    return {
        'mode': mode,
        'modules': {name: 100.0 for name in _airframe_modules_for_mode(mode)},
        'landed': False,
        'repairing': False,
        'repair_elapsed': 0.0,
        'repair_duration': 0.0,
        'damage_events': 0,
        'last_damage_reason': '',
        'last_damage_module': '',
        'last_damage_at': 0.0,
        'ui_elapsed': 0.0,
        'vertical_speed': 0.0,
        'takeoff_grace_until': 0.0,
    }


def _integrity_after_damage(current, amount):
    # Pure, bounded integrity calculation used by runtime and tests.
    try:
        current = float(current)
        amount = max(0.0, float(amount))
    except (TypeError, ValueError):
        return 100.0
    return max(0.0, min(100.0, current - amount))


def _integrity_status(value):
    value = max(0.0, min(100.0, float(value)))
    if value >= 90.0:
        return 'OK'
    if value >= 65.0:
        return 'WORN'
    if value >= 30.0:
        return 'DAMAGED'
    if value > 0.0:
        return 'CRITICAL'
    return 'FAILED'


aircraft_damage_fleet = {}
aircraft_damage_state = _new_airframe_state('plane')
airframe_smoke = None
combat_state = {
    'active': False, 'rivals': [], 'selected_id': None, 'next_id': 1,
    'disabled': 0, 'elapsed': 0.0, 'message_until': 0.0, 'wave_size': 3,
    'radar_visible': True, 'lock_progress': 0.0, 'lock_state': 'SEARCH',
    'shot_cooldown': 0.0, 'projectiles': [], 'enemy_streaks': [], 'flares': [],
    'shots_fired': 0, 'hits': 0, 'flare_cooldown': 0.0,
    'player_modules': {name: 0 for name in PLAYER_DAMAGE_MODULES},
    'damage_count': 0, 'alarm_last': {}, 'alert_until': 0.0,
    'alert_text': '', 'alert_kind': 'info',
}

_obj_rng = random.Random()


def _aircraft_module_health(name, default=100.0):
    modules = aircraft_damage_state.get('modules', {}) if isinstance(aircraft_damage_state, dict) else {}
    try:
        return max(0.0, min(100.0, float(modules.get(name, default))))
    except (TypeError, ValueError):
        return float(default)


def _apply_aircraft_damage(module=None, amount=12.0, reason='impact', silent=False):
    """Apply bounded component damage to the currently selected aircraft."""
    modules = aircraft_damage_state.setdefault('modules', {})
    eligible = [name for name, health in modules.items() if float(health) > 0.0]
    if module is None:
        if not eligible:
            return None
        module = random.choice(eligible)
    if module not in modules:
        return None
    before = float(modules[module])
    after = _integrity_after_damage(before, amount)
    if after >= before:
        return None
    modules[module] = after
    aircraft_damage_state['damage_events'] = int(aircraft_damage_state.get('damage_events', 0)) + 1
    aircraft_damage_state['last_damage_module'] = module
    aircraft_damage_state['last_damage_reason'] = str(reason)
    aircraft_damage_state['last_damage_at'] = monotonic()
    if not silent and 'message' in globals():
        message.text = 'AIRFRAME  /  %s %s  (%d%%)' % (module, _integrity_status(after), round(after))
        message.color = color.orange if after >= 30.0 else color.red
        objective['msg_until'] = monotonic() + 2.8
    return module, before, after


def _aircraft_damage_total():
    modules = aircraft_damage_state.get('modules', {})
    if not modules:
        return 0.0
    return sum(100.0 - float(v) for v in modules.values()) / len(modules)


def _aircraft_emergency_advised():
    modules = aircraft_damage_state.get('modules', {})
    if 'ENGINE' in modules and _aircraft_module_health('ENGINE') < 22.0:
        return True
    if 'MAIN ROTOR' in modules and _aircraft_module_health('MAIN ROTOR') < 28.0:
        return True
    if 'ENVELOPE' in modules and _aircraft_module_health('ENVELOPE') < 28.0:
        return True
    if 'BURNER' in modules and _aircraft_module_health('BURNER') < 22.0:
        return True
    if 'TAIL ROTOR' in modules and _aircraft_module_health('TAIL ROTOR') < 22.0:
        return True
    return _aircraft_damage_total() >= 58.0


def _repair_aircraft_now():
    modules = aircraft_damage_state.setdefault('modules', {})
    for name in list(modules):
        modules[name] = 100.0
    aircraft_damage_state['damage_events'] = 0
    aircraft_damage_state['last_damage_module'] = ''
    aircraft_damage_state['last_damage_reason'] = ''
    aircraft_damage_state['repairing'] = False
    aircraft_damage_state['repair_elapsed'] = 0.0
    aircraft_damage_state['repair_duration'] = 0.0
    return True


def set_craft(idx, liv=None):
    """Swap aircraft visuals/performance and restore that aircraft's saved condition."""
    global craft_idx, livery_idx, PF, parts, speed, aircraft_damage_state, airframe_smoke
    changed = (idx % len(CRAFTS)) != craft_idx or not parts
    craft_idx = idx % len(CRAFTS)
    livery_idx = (0 if (liv is None and changed) else (livery_idx if liv is None else liv)) % 4
    for c in list(plane.children):
        destroy(c)
    spec = CRAFTS[craft_idx]
    PF = spec['perf']
    parts = spec['build'](plane, spec['liveries'][livery_idx][1:])
    aircraft_mode = PF.get('mode', 'plane')
    if craft_idx not in aircraft_damage_fleet:
        aircraft_damage_fleet[craft_idx] = _new_airframe_state(aircraft_mode)
    aircraft_damage_state = aircraft_damage_fleet[craft_idx]
    aircraft_damage_state['mode'] = aircraft_mode
    aircraft_damage_state.setdefault('modules', {name: 100.0 for name in _airframe_modules_for_mode(aircraft_mode)})
    for module_name in _airframe_modules_for_mode(aircraft_mode):
        aircraft_damage_state['modules'].setdefault(module_name, 100.0)
    airframe_smoke = Entity(parent=plane, model='sphere', position=(0, 0.1, -6.2),
                            scale=(0.48, 0.48, 1.45), color=Color(0.22, 0.24, 0.27, 0.28),
                            unlit=True, enabled=False)
    sf = spec['size'] / 11.0
    parts['navL'] = Entity(parent=plane, model='sphere', scale=0.35 * sf, position=parts['nav'][0], color=color.red)
    parts['navR'] = Entity(parent=plane, model='sphere', scale=0.35 * sf, position=parts['nav'][1], color=color.green)
    parts['strobe_ent'] = Entity(parent=plane, model='sphere', scale=0.30 * sf, position=parts['strobe'], color=color.white)
    speed = clamp(speed, PF['min'], PF['max'])
    use_engine_sound(spec['engine'])


# ---------------- loading a map (a generator, advanced a little every frame) ----------------
def set_load_text(text):
    global load_last
    if text != load_last:
        load_last = text
        message.text, message.color = text, color.azure


def make_minimap_image(W, size=200):
    if np is not None and W.hm2d is not None:                 # fast: the whole picture at once
        xs = -W.half + 2 * W.half * (np.arange(size) + 0.5) / size
        zs = W.half - 2 * W.half * (np.arange(size) + 0.5) / size
        X, Z = xs[None, :] + 0 * zs[:, None], zs[:, None] + 0 * xs[None, :]
        h, e = W.bilin_np(X, Z), W.step * 1.5
        gx, gz = (W.bilin_np(X + e, Z) - W.bilin_np(X - e, Z)) / (2 * e), (W.bilin_np(X, Z + e) - W.bilin_np(X, Z - e)) / (2 * e)
        shade = 0.55 + 0.6 * np.maximum(0.0, (-gx * SUN[0] + SUN[1] - gz * SUN[2]) / np.sqrt(gx * gx + 1 + gz * gz))
        hr = np.maximum(h, W.sea) if W.sea is not None else h
        c = W.color(X, Z, h, 0.25 + 0 * h, hr)
        rgb = np.stack([np.clip(np.asarray(ch) * shade, 0, 1) for ch in c], axis=-1)
        yield 1.0
        image = Image.fromarray((rgb * 255).astype(np.uint8), 'RGB')
        if hasattr(W, 'draw_minimap_features'):
            W.draw_minimap_features(image)
        return image
    img = Image.new('RGB', (size, size))
    px = img.load()
    for j in range(size):
        z = W.half - 2 * W.half * (j + 0.5) / size
        for i in range(size):
            x = -W.half + 2 * W.half * (i + 0.5) / size
            h = W.bilin(x, z)
            e = W.step * 1.5
            gx, gz = (W.bilin(x + e, z) - W.bilin(x - e, z)) / (2 * e), (W.bilin(x, z + e) - W.bilin(x, z - e)) / (2 * e)
            d = (-gx * SUN[0] + SUN[1] - gz * SUN[2]) / math.sqrt(gx * gx + 1 + gz * gz)
            c = W.map_color(x, z, h, 0.55 + 0.6 * max(0.0, d))
            px[i, j] = (int(clamp(c[0], 0, 1) * 255), int(clamp(c[1], 0, 1) * 255), int(clamp(c[2], 0, 1) * 255))
        if j % 8 == 7:
            yield j / size
    if hasattr(W, 'draw_minimap_features'):
        W.draw_minimap_features(img)
    return img


# =====================================================================
#  LOCAL TERRAIN IMPORT
#  Imports elevation rasters already stored on the player's computer.
#  Supported: GeoTIFF (rasterio), Arc/Info ASCII grid, SRTM HGT, NPY,
#  and image heightmaps (PNG/JPG/BMP/TIFF). Normal map screenshots are
#  treated as brightness-based heightmaps, not as real elevation.
# =====================================================================
LOCAL_TERRAIN_SPECS = {}

# The map browser runs on loopback only. Its request handler writes a pending
# selection under this lock; the Ursina main thread consumes it in update().
MAP_PICKER_PORT = 8766
_map_picker_server = None
_map_selection = None
_map_selection_lock = threading.Lock()
_city_geocode_cache = {}
_city_geocode_last_request = 0.0
_city_geocode_lock = threading.Lock()


def _local_raster_downsample(arr, max_side=4096):
    """Keep large local DEMs within a practical memory limit."""
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 2:
        raise RealWorldError('The selected terrain file must contain one elevation band.')
    h, w = arr.shape
    if h < 2 or w < 2:
        raise RealWorldError('The selected raster is too small (minimum 2 x 2 pixels).')
    step = max(1, int(math.ceil(max(h, w) / float(max_side))))
    if step > 1:
        arr = arr[::step, ::step]
    valid = np.isfinite(arr)
    if not valid.any():
        raise RealWorldError('The selected file contains no valid elevation values.')
    # Replace NoData / NaN holes with the median valid elevation. This avoids
    # holes or enormous spikes in the mesh when a DEM has void pixels.
    if not valid.all():
        arr = arr.copy()
        arr[~valid] = float(np.nanmedian(arr))
    return arr


def _read_local_ascii_grid(path):
    """Read a standard six-line Arc/Info ASCII grid (.asc)."""
    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        header = {}
        for _ in range(6):
            line = f.readline()
            if not line:
                raise RealWorldError('The ASCII grid header is incomplete.')
            parts = line.strip().split()
            if len(parts) < 2:
                raise RealWorldError('The ASCII grid header is invalid.')
            header[parts[0].lower()] = parts[1]
        if 'ncols' not in header or 'nrows' not in header:
            raise RealWorldError('The ASCII grid must define ncols and nrows.')
        arr = np.loadtxt(f, dtype=np.float32)
    expected = (int(header['nrows']), int(header['ncols']))
    if arr.shape != expected:
        raise RealWorldError('ASCII grid size does not match its header: expected %s, got %s.' % (expected, arr.shape))
    nodata = header.get('nodata_value')
    if nodata is not None:
        arr = arr.copy()
        arr[arr == float(nodata)] = np.nan
    cell = float(header.get('cellsize', 0.0) or 0.0)
    width_km = (expected[1] * cell / 1000.0) if cell > 0 else 20.0
    return _local_raster_downsample(arr), max(0.1, width_km)


def _read_local_hgt(path):
    """Read a standard square SRTM .hgt tile (signed 16-bit, big-endian)."""
    raw = np.fromfile(path, dtype='>i2')
    side = int(round(math.sqrt(raw.size)))
    if side * side != raw.size or side not in (1201, 3601, 1801):
        raise RealWorldError('Unsupported HGT dimensions. Expected a square 1201, 1801, or 3601 sample tile.')
    arr = raw.reshape((side, side)).astype(np.float32)
    arr[arr <= -32768] = np.nan
    return _local_raster_downsample(arr), 111.32


def _read_local_raster_impl(spec):
    """Load a raster into a north-up 2-D elevation array and return its suggested width."""
    if np is None:
        raise RealWorldError('Local terrain import requires NumPy. Install it with: pip install numpy')
    path = spec['path']
    ext = os.path.splitext(path)[1].lower()

    if ext in ('.asc', '.grd'):
        return _read_local_ascii_grid(path)

    if ext == '.hgt':
        return _read_local_hgt(path)

    if ext == '.npy':
        arr = np.load(path, allow_pickle=False)
        if arr.ndim != 2:
            raise RealWorldError('The NPY file must contain a 2-D elevation array.')
        return _local_raster_downsample(arr), float(spec.get('width_km', 20.0))

    if ext in ('.tif', '.tiff'):
        try:
            import rasterio
            from rasterio.enums import Resampling
            with rasterio.open(path) as ds:
                out_h = min(ds.height, 4096)
                out_w = min(ds.width, 4096)
                band = ds.read(1, out_shape=(out_h, out_w), masked=True, resampling=Resampling.bilinear)
                band = band.astype(np.float32)
                arr = np.asarray(band.filled(np.nan), dtype=np.float32)
                width_km = float(spec.get('width_km', 20.0))
                # If the GeoTIFF is projected in metres, derive the real width.
                try:
                    if ds.crs and ds.crs.is_projected:
                        units = str(ds.crs.linear_units or '').lower()
                        factor = 1.0 if ('metre' in units or 'meter' in units) else None
                        if factor is not None:
                            width_km = abs(float(ds.transform.a) * ds.width) / 1000.0
                    elif ds.crs and ds.crs.is_geographic:
                        mid_lat = (float(ds.bounds.top) + float(ds.bounds.bottom)) * 0.5
                        width_km = abs(float(ds.bounds.right) - float(ds.bounds.left)) * 111.32 * math.cos(math.radians(mid_lat))
                except Exception:
                    pass
                return _local_raster_downsample(arr), max(0.1, width_km)
        except ImportError:
            # Pillow can still read many TIFF heightmaps, but it cannot preserve
            # GeoTIFF coordinate metadata. The user-specified width is used.
            try:
                with Image.open(path) as im:
                    arr = np.asarray(im, dtype=np.float32)
                    if arr.ndim == 3:
                        arr = np.asarray(im.convert('L'), dtype=np.float32)
                return _local_raster_downsample(arr), float(spec.get('width_km', 20.0))
            except Exception as err:
                raise RealWorldError('GeoTIFF import needs rasterio. Install it with: pip install rasterio (%s)' % err)

    # Image heightmap. For Terrarium PNG, RGB channels encode actual metres;
    # other images use their pixel brightness scaled into the supplied range.
    try:
        with Image.open(path) as im:
            if spec.get('terrarium_png'):
                rgb = np.asarray(im.convert('RGB'), dtype=np.float32)
                arr = rgb[..., 0] * 256.0 + rgb[..., 1] + rgb[..., 2] / 256.0 - 32768.0
            else:
                raw = np.asarray(im)
                if raw.ndim == 3:
                    raw = np.asarray(im.convert('L'))
                raw = raw.astype(np.float32)
                lo = float(np.nanmin(raw))
                hi = float(np.nanmax(raw))
                if hi - lo < 1e-6:
                    raise RealWorldError('This image has no brightness variation, so it cannot form a heightmap.')
                low_m = float(spec.get('min_elevation', 0.0))
                high_m = float(spec.get('max_elevation', 3000.0))
                if high_m <= low_m:
                    raise RealWorldError('Maximum elevation must be greater than minimum elevation.')
                arr = low_m + (raw - lo) * ((high_m - low_m) / (hi - lo))
        return _local_raster_downsample(arr), float(spec.get('width_km', 20.0))
    except RealWorldError:
        raise
    except Exception as err:
        raise RealWorldError('Could not read the selected terrain image: %s' % err)



def _read_local_raster(spec):
    """Convert file-system and decoder errors into safe in-game terrain messages."""
    try:
        return _read_local_raster_impl(spec)
    except RealWorldError:
        raise
    except Exception as err:
        raise RealWorldError('Could not read %s: %s' % (os.path.basename(spec.get('path', 'terrain file')), err))


def _resize_local_raster_square(source, size):
    """Bilinearly resize without changing aspect ratio; extend the short side at its edges."""
    sh, sw = source.shape
    scale = (size - 1) / float(max(sh - 1, sw - 1))
    nh = max(2, int(round((sh - 1) * scale)) + 1)
    nw = max(2, int(round((sw - 1) * scale)) + 1)
    yy = np.linspace(0, sh - 1, nh, dtype=np.float32)
    xx = np.linspace(0, sw - 1, nw, dtype=np.float32)
    y0, x0 = np.floor(yy).astype(np.int64), np.floor(xx).astype(np.int64)
    y1, x1 = np.minimum(y0 + 1, sh - 1), np.minimum(x0 + 1, sw - 1)
    fy, fx = yy - y0, xx - x0
    a = source[y0[:, None], x0[None, :]]
    b = source[y0[:, None], x1[None, :]]
    c = source[y1[:, None], x0[None, :]]
    d = source[y1[:, None], x1[None, :]]
    resized = (a * (1 - fx[None, :]) + b * fx[None, :]) * (1 - fy[:, None]) + (c * (1 - fx[None, :]) + d * fx[None, :]) * fy[:, None]
    pad_y = size - nh
    pad_x = size - nw
    return np.pad(resized, ((pad_y // 2, pad_y - pad_y // 2), (pad_x // 2, pad_x - pad_x // 2)), mode='edge')


class LocalRasterWorld(World):
    """A world built from a local elevation raster or user-supplied image heightmap."""
    detail_amp, detail_ref = 0.0, 600.0    sea = None
    cloud_alt, cloud_cover = 2400.0, 0.28

    def __init__(self, spec):
        super().__init__()
        self.spec = dict(spec)
        self.key = spec['key']
        self.title = spec.get('name') or os.path.splitext(os.path.basename(spec['path']))[0]
        self.half = float(spec.get('width_km', 20.0)) * 500.0
        self.hm_step = max(30.0, round((2 * self.half) / 500.0 / 10.0) * 10.0)
        self.sun_az, self.sun_el = 135.0, 38.0
        self.sky_zenith, self.sky_horizon = (0.19, 0.40, 0.76), (0.73, 0.84, 0.94)
        self.haze = (0.72, 0.81, 0.91)
        self.source_min = 0.0
        self.source_max = 3000.0
        self._source = None

    @property
    def cache_key(self):
        return self.key

    def prepare(self):
        if np is None:
            raise RealWorldError('Local terrain import requires NumPy. Install it with: pip install numpy')
        n = int(round(2 * self.half / self.hm_step))
        self.n, self.step = n, 2 * self.half / n
        w = n + 1
        cf = cache_file(self.cache_key, 'heights.npy') if CACHE_ENABLED else None
        if cf and os.path.exists(cf):
            try:
                arr = np.load(cf)
                if arr.shape == (w, w):
                    self.hm2d = np.asarray(arr, dtype=np.float32)
                    self.hm = self.hm2d.ravel().tolist()
                    self.source_min = float(np.nanmin(self.hm2d))
                    self.source_max = float(np.nanmax(self.hm2d))
                    self.after_prepare()
                    yield 1.0
                    return
            except Exception:
                pass

        set_load_text('Reading local terrain file...')
        source, suggested_width = _read_local_raster(self.spec)
        if not self.spec.get('width_km'):
            self.half = suggested_width * 500.0
            self.hm_step = max(30.0, round((2 * self.half) / 500.0 / 10.0) * 10.0)
            n = int(round(2 * self.half / self.hm_step))
            self.n, self.step = n, 2 * self.half / n
            w = n + 1
        self.source_min, self.source_max = float(np.nanmin(source)), float(np.nanmax(source))
        yield 0.35
        square = _resize_local_raster_square(source, w)
        # World arrays are [east-west, south-north]. Raster files are stored
        # north-to-south, so reverse their row direction for the Z axis.
        self.hm2d = np.asarray(square[::-1, :].T, dtype=np.float32)
        self.hm = self.hm2d.ravel().tolist()
        if cf:
            try:
                np.save(cf, self.hm2d)
            except Exception as err:
                print('Local terrain cache write failed:', err)
        self.after_prepare()
        yield 1.0

    def after_prepare(self):
        sx, sz = 0.0, -0.55 * self.half
        route_top = max(self.bilin(sx, float(z)) for z in np.linspace(sz, 0.35 * self.half, 28))
        ground_at_start = self.bilin(sx, sz)
        self.start = (sx, sz, 0.0, max(450.0, route_top - ground_at_start + 350.0))
        self.ceiling = max(5000.0, float(np.nanmax(self.hm2d)) + 2500.0)

    def color(self, x, z, h, slope, hr):
        # Altitude and slope shading gives generic heightmaps a readable terrain palette.
        grass = (0.34, 0.48, 0.27)
        highland = (0.48, 0.45, 0.39)
        rock = (0.43, 0.42, 0.40)
        snow = (0.91, 0.93, 0.97)
        span = max(1.0, self.source_max - self.source_min)
        relative = (h - self.source_min) / span
        c = mix(grass, highland, smooth01(0.18, 0.62, relative))
        c = mix(c, rock, smooth01(0.55, 1.3, slope) * 0.9)
        c = mix(c, snow, smooth01(0.78, 1.0, relative) * 0.8)
        return c

    def objects(self, mb, x0, z0, size, detail):
        if False:
            yield


def _suggest_local_width(path):
    """Best-effort map width suggestion; users can override it in the import dialog."""
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext == '.asc':
            with open(path, 'r', encoding='utf-8', errors='replace') as f:
                h = {}
                for _ in range(6):
                    k, v = f.readline().split()[:2]
                    h[k.lower()] = float(v)
            return max(0.1, h['ncols'] * h.get('cellsize', 0.0) / 1000.0)
        if ext == '.hgt':
            return 111.32
        if ext in ('.tif', '.tiff'):
            try:
                import rasterio
                with rasterio.open(path) as ds:
                    if ds.crs and ds.crs.is_projected and str(ds.crs.linear_units or '').lower() in ('metre', 'meter'):
                        return max(0.1, abs(float(ds.transform.a) * ds.width) / 1000.0)
                    if ds.crs and ds.crs.is_geographic:
                        mid_lat = (float(ds.bounds.top) + float(ds.bounds.bottom)) * 0.5
                        return max(0.1, abs(float(ds.bounds.right) - float(ds.bounds.left)) * 111.32 * math.cos(math.radians(mid_lat)))
            except Exception:
                pass
    except Exception:
        pass
    return 20.0


def import_local_terrain():
    """Open the OS file picker, register the chosen local raster, and load it as a game world."""
    if loading is not None:
        return
    try:
        import tkinter as tk
        from tkinter import filedialog, simpledialog, messagebox
    except Exception as err:
        message.text, message.color = 'File picker unavailable: install/enable Tkinter (%s)' % err, color.red
        return

    root = None
    try:
        root = tk.Tk()
        root.withdraw()
        try:
            root.attributes('-topmost', True)
        except Exception:
            pass
        path = filedialog.askopenfilename(
            parent=root,
            title='Select a local terrain / elevation file',
            filetypes=[
                ('Terrain and elevation files', '*.tif *.tiff *.asc *.grd *.hgt *.npy *.png *.jpg *.jpeg *.bmp *.webp'),
                ('All files', '*.*')
            ])
        if not path:
            return

        ext = os.path.splitext(path)[1].lower()
        width_default = _suggest_local_width(path)
        width = simpledialog.askfloat('Terrain size', 'Width of the imported terrain in kilometres:',
                                       initialvalue=round(width_default, 2), minvalue=0.1, maxvalue=500.0, parent=root)
        if width is None:
            return

        terrarium_png = False
        min_elevation, max_elevation = 0.0, 3000.0
        if ext in ('.png', '.jpg', '.jpeg', '.bmp', '.webp'):
            if ext == '.png':
                terrarium_png = messagebox.askyesno(
                    'PNG elevation format',
                    'Is this a Terrarium RGB elevation PNG (RGB channels encode height in metres)?\n\n'
                    'Choose No for a normal grayscale heightmap image. A normal satellite/map screenshot is not a DEM.',
                    parent=root)
            if not terrarium_png:
                min_elevation = simpledialog.askfloat('Heightmap minimum',
                    'Elevation represented by the darkest pixel (metres):', initialvalue=0.0, parent=root)
                if min_elevation is None:
                    return
                max_elevation = simpledialog.askfloat('Heightmap maximum',
                    'Elevation represented by the brightest pixel (metres):', initialvalue=3000.0, parent=root)
                if max_elevation is None or max_elevation <= min_elevation:
                    messagebox.showerror('Invalid height range', 'Maximum elevation must be greater than minimum elevation.', parent=root)
                    return

        base_name = os.path.splitext(os.path.basename(path))[0]
        identity = '%s|%s|%s|%s|%s' % (os.path.abspath(path), os.path.getmtime(path), width, min_elevation, max_elevation)
        if terrarium_png:
            identity += '|terrarium'
        key = 'local:' + hashlib.sha1(identity.encode('utf-8')).hexdigest()[:16]
        LOCAL_TERRAIN_SPECS[key] = {
            'key': key, 'path': path, 'name': base_name, 'width_km': float(width),
            'min_elevation': float(min_elevation), 'max_elevation': float(max_elevation),
            'terrarium_png': bool(terrarium_png)
        }
    except Exception as err:
        message.text, message.color = 'Could not select local terrain: %s' % err, color.red
        return
    finally:
        if root is not None:
            try:
                root.destroy()
            except Exception:
                pass

    message.text, message.color = 'IMPORTING LOCAL TERRAIN: ' + base_name, color.azure
    load_map(key)


# =====================================================================
#  SMART CITIES: REAL-WORLD URBAN GENERATION (FIRST TEST: DELHI, INDIA)
#  Building footprints/heights/parts and road centre-lines come from Overture Maps.
#  The city inherits RealWorld so elevation and mapped water use the existing pipeline.
# =====================================================================
DELHI_CITY_PLACE = dict(
    name='Delhi, India - Smart City Ultra',
    lat=28.6139,
    lon=77.2090,
    half_km=3.0,                  # 6 km x 6 km central Delhi test area
    biome='temperate',
)
CITY_DETAIL_PRESET = 'ULTRA'
CITY_INDEX_CELL = 256.0
CITY_MAX_BUILDINGS = 90000
CITY_MAX_ROAD_SEGMENTS = 100000


def _city_cache_dir(city_slug='delhi_ultra'):
    """Return a safe, per-city cache directory (no user text is used as a path)."""
    safe = re.sub(r'[^a-z0-9_-]+', '_', str(city_slug).lower()).strip('_')[:64] or 'city'
    path = os.path.join(data_root(), 'cities', safe)
    os.makedirs(path, exist_ok=True)
    return path


def _overture_cache_file_valid(path):
    if not os.path.isfile(path) or os.path.getsize(path) <= 32:
        return False
    try:
        # Validate JSON before trusting cached files; interrupted downloads must not poison retries.
        return bool(_iter_geojson_features(path))
    except Exception:
        return False


def _overture_download_file(feature_type, bbox, output_path, timeout=540):
    """Download an Overture GeoJSON extract with the official CLI.

    The CLI is installed as a console-script entry point (overturemaps.cli:cli).
    On Windows the executable may not be on PATH, so we locate the Scripts
    directory and finally invoke that entry point through the current interpreter.
    """
    if _overture_cache_file_valid(output_path):
        return output_path
    try:
        if os.path.exists(output_path):
            os.remove(output_path)
    except OSError:
        pass

    exe = shutil.which('overturemaps') or shutil.which('overturemaps.exe')
    script_dirs = {
        sysconfig.get_path('scripts'),
        os.path.join(sys.prefix, 'Scripts'),
        os.path.join(sys.exec_prefix, 'Scripts'),
        os.path.join(os.path.dirname(os.path.abspath(sys.executable)), 'Scripts'),
    }
    if not exe:
        for folder in filter(None, script_dirs):
            for filename in ('overturemaps.exe', 'overturemaps'):
                candidate = os.path.join(folder, filename)
                if os.path.isfile(candidate):
                    exe = candidate
                    break
            if exe:
                break
    if exe:
        command = [exe]
    else:
        # This is the actual console entry point declared by Overture's package.
        command = [sys.executable, '-c', 'from overturemaps.cli import cli; cli()']

    west, south, east, north = bbox
    bbox_arg = '--bbox=%.7f,%.7f,%.7f,%.7f' % (west, south, east, north)
    temp_path = output_path + '.download.geojson'
    try:
        if os.path.exists(temp_path):
            os.remove(temp_path)
    except OSError:
        pass

    args = command + [
        'download', bbox_arg, '-f', 'geojson', '--type=' + feature_type,
        '--connect_timeout=30', '--request_timeout=480', '-o', temp_path,
    ]
    print('Smart Cities: requesting Overture %s data for bbox %s' % (feature_type, bbox_arg))
    try:
        result = subprocess.run(
            args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding='utf-8', errors='replace', timeout=timeout, check=False,
    )
    except subprocess.TimeoutExpired:
        raise RealWorldError('Overture %s download timed out after %d seconds. Reduce the city area or retry.' % (feature_type, timeout))
    except OSError as exc:
        raise RealWorldError('Could not start the Overture downloader: %s' % exc)

    if result.returncode != 0 or not os.path.isfile(temp_path):
        details = (result.stderr or result.stdout or 'no diagnostic returned').strip()
        details = details[-1200:]
        if 'No module named' in details or 'overturemaps' in details.lower() and ('not found' in details.lower() or 'no module' in details.lower()):
            details += '\nInstall into this exact Python with: python -m pip install --upgrade overturemaps'
        raise RealWorldError('Overture %s download failed (exit %s). %s' % (feature_type, result.returncode, details))

    try:
        if os.path.getsize(temp_path) <= 0:
            raise RealWorldError('Overture returned an empty %s file.' % feature_type)
        _iter_geojson_features(temp_path)  # reject corrupt/incomplete output before caching it
        os.replace(temp_path, output_path)
    except RealWorldError:
        raise
    except OSError as exc:
        raise RealWorldError('Could not cache Overture %s data: %s' % (feature_type, exc))
    return output_path


def _iter_geojson_features(path):
    """Read a GeoJSON FeatureCollection or newline-delimited GeoJSON file."""
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return []
    try:
        with open(path, 'r', encoding='utf-8') as stream:
            payload = json.load(stream)
        if isinstance(payload, dict):
            if payload.get('type') == 'FeatureCollection':
                return payload.get('features') or []
            if payload.get('type') == 'Feature':
                return [payload]
        if isinstance(payload, list):
            return payload
    except json.JSONDecodeError:
        pass
    except OSError as exc:
        raise RealWorldError('Cannot read cached city data %s: %s' % (os.path.basename(path), exc))

    features = []
    try:
        with open(path, 'r', encoding='utf-8') as stream:
            for line in stream:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                if isinstance(item, dict) and item.get('type') == 'Feature':
                    features.append(item)
    except Exception as exc:
        raise RealWorldError('The Overture GeoJSON file is invalid (%s): %s' % (os.path.basename(path), exc))
    return features


def _city_float(value, default=None):
    try:
        if value is None or isinstance(value, bool):
            return default
        if isinstance(value, str):
            value = value.strip().lower().replace('meters', '').replace('meter', '').replace('metres', '').replace('metre', '').replace('m', '').strip()
        v = float(value)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _city_colour(value, fallback):
    if not isinstance(value, str):
        return fallback
    value = value.strip().lstrip('#')
    try:
        if len(value) == 3:
            value = ''.join(ch * 2 for ch in value)
        if len(value) != 6:
            return fallback
        return tuple(int(value[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    except ValueError:
        return fallback


def _city_ring_metrics(points):
    """Return signed area, centroid and bbox for a local X/Z polygon ring."""
    if len(points) < 3:
        return 0.0, (0.0, 0.0), (0.0, 0.0, 0.0, 0.0)
    twice, cx, cz = 0.0, 0.0, 0.0
    xs, zs = [], []
    for i, (x1, z1) in enumerate(points):
        x2, z2 = points[(i + 1) % len(points)]
        cross = x1 * z2 - x2 * z1
        twice += cross
        cx += (x1 + x2) * cross
        cz += (z1 + z2) * cross
        xs.append(x1); zs.append(z1)
    signed = twice * 0.5
    if abs(twice) < 1e-7:
        centroid = (sum(xs) / len(xs), sum(zs) / len(zs))
    else:
        centroid = (cx / (3.0 * twice), cz / (3.0 * twice))
    return signed, centroid, (min(xs), min(zs), max(xs), max(zs))


def _city_clean_ring(coords, lat0, lon0):
    """Convert lon/lat ring to local metres and remove duplicate/invalid vertices."""
    cos_lat = max(0.05, math.cos(math.radians(lat0)))
    points = []
    for item in coords or []:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        lon, lat = _city_float(item[0]), _city_float(item[1])
        if lon is None or lat is None:
            continue
        x = (lon - lon0) * 111320.0 * cos_lat
        z = (lat - lat0) * 111320.0
        if not points or math.hypot(x - points[-1][0], z - points[-1][1]) > 0.05:
            points.append((x, z))
    if len(points) > 2 and math.hypot(points[0][0] - points[-1][0], points[0][1] - points[-1][1]) < 0.10:
        points.pop()
    if len(points) < 3:
        return []
    signed, _centroid, _bbox = _city_ring_metrics(points)
    if abs(signed) < 2.0:
        return []
    # The ear-clipping roof triangulator expects counter-clockwise rings.
    if signed < 0:
        points.reverse()
    return points


def _city_cross(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _city_point_in_triangle(p, a, b, c):
    e = 1e-7
    c1, c2, c3 = _city_cross(a, b, p), _city_cross(b, c, p), _city_cross(c, a, p)
    return c1 >= -e and c2 >= -e and c3 >= -e


def _city_triangulate(points):
    """Ear-clip a simple polygon roof into triangles without an extra geometry package.

    Overture polygons can include interior rings (courtyards). This first city
    renderer uses the outer footprint ring for roof fill; wall/footprint geometry
    and building placement remain based on the actual outer polygon.
    """
    n = len(points)
    if n < 3:
        return []
    indices = list(range(n))
    result = []
    guard = 0
    while len(indices) > 3 and guard < n * n:
        guard += 1
        ear_found = False
        for k in range(len(indices)):
            ia = indices[k - 1]
            ib = indices[k]
            ic = indices[(k + 1) % len(indices)]
            a, b, c = points[ia], points[ib], points[ic]
            if _city_cross(a, b, c) <= 1e-7:
                continue
            if any(_city_point_in_triangle(points[j], a, b, c)
                   for j in indices if j not in (ia, ib, ic)):
                continue
            result.append((ia, ib, ic))
            del indices[k]
            ear_found = True
            break
        if not ear_found:
            break
    if len(indices) == 3:
        result.append(tuple(indices))
    if not result:
        # Conservative fallback for unusual/self-touching outlines.
        result = [(0, i, i + 1) for i in range(1, n - 1)]
    return result


def _city_feature_polygons(geometry):
    if not isinstance(geometry, dict):
        return []
    kind, coords = geometry.get('type'), geometry.get('coordinates')
    if kind == 'Polygon':
        return [coords] if coords else []
    if kind == 'MultiPolygon':
        return coords or []
    return []


def _city_estimated_height(props, area, feature_id):
    """Use source height/floors first; otherwise make a tagged conservative estimate."""
    height = _city_float(props.get('height'))
    floors = _city_float(props.get('num_floors'))
    roof_height = _city_float(props.get('roof_height'), 0.0) or 0.0
    min_height = _city_float(props.get('min_height'), 0.0) or 0.0
    if height is not None and height > 1.5:
        return clamp(height, 2.5, 350.0), min_height, floors, 'source-height', roof_height
    if floors is not None and floors > 0:
        return clamp(floors * 3.15 + roof_height, 3.0, 220.0), min_height, floors, 'floor-derived', roof_height

    cls = str(props.get('class') or props.get('subtype') or '').lower()
    if any(word in cls for word in ('industrial', 'warehouse', 'hangar')):
        estimate = 8.5 if area < 1500 else 13.0
    elif any(word in cls for word in ('commercial', 'office', 'retail')):
        estimate = 14.0 if area > 500 else 9.5
    elif any(word in cls for word in ('apart', 'residential', 'house')):
        estimate = 15.0 if area > 700 else 8.5
    elif area > 3500:
        estimate = 24.0
    elif area > 1200:
        estimate = 15.0
    elif area > 250:
        estimate = 10.0
    else:
        estimate = 6.5
    # Stable small variation prevents a repeated flat skyline while staying explicitly estimated.
    jitter = (int(hashlib.sha1(str(feature_id).encode('utf-8')).hexdigest()[:4], 16) / 65535.0 - 0.5) * 1.8
    return clamp(estimate + jitter, 3.0, 45.0), min_height, None, 'area-estimate', roof_height


def _normalise_overture_building(feature, lat0, lon0, half, is_part=False):
    if not isinstance(feature, dict):
        return []
    props = feature.get('properties') or {}
    if not isinstance(props, dict):
        props = {}
    if props.get('is_underground') is True:
        return []
    geometry = feature.get('geometry')
    if geometry is None:
        geometry = props.get('geometry')
    base_id = str(feature.get('id') or props.get('id') or ('building-%s' % id(feature)))
    parent_id = props.get('building_id')
    if isinstance(parent_id, dict):
        parent_id = parent_id.get('id')
    parent_id = str(parent_id) if parent_id is not None else None
    records = []
    part_index = 0
    for polygon in _city_feature_polygons(geometry):
        if not polygon:
            continue
        ring = _city_clean_ring(polygon[0], lat0, lon0)
        if len(ring) < 3:
            continue
        signed, centroid, bbox = _city_ring_metrics(ring)
        area = abs(signed)
        if area < 5.0 or area > 180000.0:
            continue
        if bbox[2] < -half - 100 or bbox[0] > half + 100 or bbox[3] < -half - 100 or bbox[1] > half + 100:
            continue
        fid = base_id + ('-part-%d' % part_index if part_index else '')
        height, min_height, floors, height_source, roof_height = _city_estimated_height(props, area, fid)
        fallback_facade = (0.66, 0.65, 0.62)
        cls = str(props.get('class') or props.get('subtype') or '').lower()
        if any(word in cls for word in ('commercial', 'office', 'retail')):
            fallback_facade = (0.48, 0.57, 0.65)
        elif any(word in cls for word in ('industrial', 'warehouse')):
            fallback_facade = (0.55, 0.56, 0.55)
        elif any(word in cls for word in ('residential', 'house', 'apart')):
            fallback_facade = (0.73, 0.68, 0.59)
        facade = _city_colour(props.get('facade_color'), fallback_facade)
        roof = _city_colour(props.get('roof_color'), tuple(min(1.0, c * 1.08) for c in facade))
        records.append({
            'id': fid, 'parent_id': parent_id, 'ring': ring,
            'triangles': _city_triangulate(ring),
            'bbox': bbox, 'cx': centroid[0], 'cz': centroid[1],
            'area': area, 'height': height, 'min_height': max(0.0, min_height),
            'floors': floors, 'height_source': height_source,
            'roof_height': max(0.0, min(roof_height, height * 0.45)),
            'facade': facade, 'roof': roof,
            'roof_shape': str(props.get('roof_shape') or 'flat').lower(),
            'subtype': str(props.get('subtype') or ''),
            'class': cls, 'has_parts': bool(props.get('has_parts')),
            'base_y': None, 'top_y': None,
        })
        part_index += 1
    return records


def _parse_overture_city_files(building_path, parts_path, roads_path, place, half):
    lat0, lon0 = float(place['lat']), float(place['lon'])
    building_features = _iter_geojson_features(building_path)
    part_features = _iter_geojson_features(parts_path) if os.path.isfile(parts_path) else []
    road_features = _iter_geojson_features(roads_path) if os.path.isfile(roads_path) else []

    parts = []
    part_parent_ids = set()
    for feature in part_features:
        for record in _normalise_overture_building(feature, lat0, lon0, half, True):
            parts.append(record)
            if record.get('parent_id'):
                part_parent_ids.add(record['parent_id'])

    buildings = []
    for feature in building_features:
        props = feature.get('properties') or {}
        fid = str(feature.get('id') or (props.get('id') if isinstance(props, dict) else '') or '')
        has_parts = isinstance(props, dict) and bool(props.get('has_parts'))
        if has_parts and fid and fid in part_parent_ids:
            continue
        buildings.extend(_normalise_overture_building(feature, lat0, lon0, half, False))
        if len(buildings) >= CITY_MAX_BUILDINGS:
            break
    buildings.extend(parts)
    if len(buildings) > CITY_MAX_BUILDINGS:
        buildings = buildings[:CITY_MAX_BUILDINGS]

    # Turn Overture road LineStrings into short local road segments for streamed rendering.
    cos_lat = max(0.05, math.cos(math.radians(lat0)))
    roads = []
    fallback_width = {
        'motorway': 22.0, 'trunk': 18.0, 'primary': 15.0,
        'secondary': 11.0, 'tertiary': 8.0, 'residential': 6.0,
        'unclassified': 5.5, 'service': 4.5, 'living_street': 5.0,
        'pedestrian': 4.0, 'cycleway': 2.5, 'footway': 2.0, 'path': 1.8,
    }
    for feature in road_features:
        props = feature.get('properties') or {}
        if not isinstance(props, dict):
            props = {}
        if str(props.get('subtype') or 'road').lower() != 'road':
            continue
        geom = feature.get('geometry') or {}
        if geom.get('type') != 'LineString':
            continue
        cls = str(props.get('class') or 'residential').lower()
        width = None
        rules = props.get('width_rules')
        if isinstance(rules, list):
            for rule in rules:
                if isinstance(rule, dict):
                    width = _city_float(rule.get('value'))
                    if width is not None:
                        break
        width = clamp(width if width and width > 0 else fallback_width.get(cls, 5.0), 1.5, 32.0)
        level = _city_float(props.get('level'), 0.0) or 0.0
        coords = []
        for item in geom.get('coordinates') or []:
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                continue
            lon, lat = _city_float(item[0]), _city_float(item[1])
            if lon is None or lat is None:
                continue
            coords.append(((lon - lon0) * 111320.0 * cos_lat, (lat - lat0) * 111320.0))
        for p1, p2 in zip(coords, coords[1:]):
            dx, dz = p2[0] - p1[0], p2[1] - p1[1]
            length = math.hypot(dx, dz)
            if length < 2.0 or length > 450.0:
                continue
            cx, cz = (p1[0] + p2[0]) * 0.5, (p1[1] + p2[1]) * 0.5
            if abs(cx) > half + 80 or abs(cz) > half + 80:
                continue
            roads.append({
                'a': p1, 'b': p2, 'cx': cx, 'cz': cz,
                'bbox': (min(p1[0], p2[0]), min(p1[1], p2[1]), max(p1[0], p2[0]), max(p1[1], p2[1])),
                'width': width, 'class': cls, 'level': level,
            })
            if len(roads) >= CITY_MAX_ROAD_SEGMENTS:
                break
        if len(roads) >= CITY_MAX_ROAD_SEGMENTS:
            break

    height_sources = {
        'source-height': sum(1 for b in buildings if b['height_source'] == 'source-height'),
        'floor-derived': sum(1 for b in buildings if b['height_source'] == 'floor-derived'),
        'area-estimate': sum(1 for b in buildings if b['height_source'] == 'area-estimate'),
    }
    return buildings, roads, height_sources


def _city_bbox_from_half_km(lat0, lon0, half_km):
    """Convert a city centre and half-width in kilometres into Overture's W,S,E,N bbox."""
    lat0, lon0, half_km = float(lat0), float(lon0), float(half_km)
    if not math.isfinite(half_km) or not 1.0 <= half_km <= 6.0:
        raise RealWorldError('Invalid city half-width %.4g km; expected 1–6 km.' % half_km)
    half_m = half_km * 1000.0
    dlat = half_m / 111320.0
    dlon = half_m / (111320.0 * max(0.05, math.cos(math.radians(lat0))))
    south = max(-85.0511, lat0 - dlat)
    north = min(85.0511, lat0 + dlat)
    west = max(-180.0, lon0 - dlon)
    east = min(180.0, lon0 + dlon)
    bbox = (west, south, east, north)
    actual_north_south_km = (north - south) * 111.32
    actual_east_west_km = (east - west) * 111.32 * math.cos(math.radians(lat0))
    if actual_north_south_km < 1.5 or actual_east_west_km < 1.5:
        raise RealWorldError(
            'City bounding box is unexpectedly small (%.2f x %.2f km). '
            'Check the selected map radius.' % (actual_east_west_km, actual_north_south_km))
    return bbox, actual_east_west_km, actual_north_south_km


def _download_and_parse_city(place, half, city_slug):
    """Worker-thread operation: acquire one selected city's normalized local geometry.

    `half` is in kilometres here; the city-world heightmap itself stores metres.
    """
    root = _city_cache_dir(city_slug)
    building_path = os.path.join(root, 'buildings.geojson')
    parts_path = os.path.join(root, 'building_parts.geojson')
    roads_path = os.path.join(root, 'roads.geojson')

    lat0, lon0 = float(place['lat']), float(place['lon'])
    half_km = float(half)
    bbox, actual_east_west_km, actual_north_south_km = _city_bbox_from_half_km(lat0, lon0, half_km)
    print('Smart Cities: selected footprint %.2f x %.2f km around %.6f, %.6f' % (
        actual_east_west_km, actual_north_south_km, lat0, lon0))
    half_m = half_km * 1000.0

    # Buildings are required; parts and roads are optional enrichments.
    _overture_download_file('building', bbox, building_path)
    for feature_type, path in (('building_part', parts_path), ('segment', roads_path)):
        try:
            _overture_download_file(feature_type, bbox, path)
        except Exception as exc:
            print('Optional Overture %s layer unavailable: %s' % (feature_type, exc))

    with open(os.path.join(root, 'ATTRIBUTION.txt'), 'w', encoding='utf-8') as f:
        f.write('%s Smart Cities map\n' % place.get('name', 'Selected city'))
        f.write('Building and road data: Overture Maps Foundation; sources include OpenStreetMap and other listed contributors.\n')
        f.write('Overture buildings theme includes ODbL-licensed OpenStreetMap-derived content.\n')
        f.write('Please retain attribution and comply with Overture Maps and OpenStreetMap licensing terms when redistributing derived data.\n')
        f.write('Elevation and water use the existing Smart Aircraft terrain pipeline.\n')

    return _parse_overture_city_files(building_path, parts_path, roads_path, place, half_m)


def _point_in_city_ring(x, z, ring):
    inside = False
    n = len(ring)
    for i in range(n):
        x1, z1 = ring[i]
        x2, z2 = ring[(i + 1) % n]
        if (z1 > z) != (z2 > z):
            at_x = (x2 - x1) * (z - z1) / ((z2 - z1) or 1e-12) + x1
            if x < at_x:
                inside = not inside
    return inside


def _distance_to_city_segment(px, pz, a, b):
    dx, dz = b[0] - a[0], b[1] - a[1]
    denom = dx * dx + dz * dz
    if denom <= 1e-9:
        return math.hypot(px - a[0], pz - a[1])
    t = clamp(((px - a[0]) * dx + (pz - a[1]) * dz) / denom, 0.0, 1.0)
    return math.hypot(px - (a[0] + t * dx), pz - (a[1] + t * dz))


CITY_WORLD_SPECS = {}


def _register_city_world(place, detail='ULTRA'):
    """Register a city selection and return a unique in-game world key."""
    clean_name = str(place.get('name') or 'Selected city').strip()[:80]
    lat, lon = float(place['lat']), float(place['lon'])
    half_km = float(place.get('half_km', 2.5))
    detail = str(detail or 'HIGH').upper()
    if detail not in ('LOW', 'MEDIUM', 'HIGH', 'ULTRA'):
        detail = 'HIGH'
    identity = '%s|%.6f|%.6f|%.3f|%s' % (clean_name.lower(), lat, lon, half_km, detail)
    digest = hashlib.sha1(identity.encode('utf-8')).hexdigest()[:10]
    slug_base = re.sub(r'[^a-z0-9]+', '_', clean_name.lower()).strip('_')[:28] or 'city'
    slug = '%s_%s' % (slug_base, digest)
    key = 'city:' + digest
    CITY_WORLD_SPECS[key] = {
        'place': {'name': clean_name, 'lat': lat, 'lon': lon, 'half_km': half_km,
                  'biome': 'temperate'},
        'detail': detail, 'slug': slug, 'cache_key': 'urban_' + slug,
    }
    return key


class UrbanCityWorld(RealWorld):
    """Selectable real-world city: real terrain plus streamed Overture buildings and roads."""
    detail_amp, detail_ref = 8.0, 450.0
    INDEX_CELL = CITY_INDEX_CELL

    def __init__(self, place, city_slug, detail='ULTRA'):
        self.city_place = dict(place)
        self.city_slug = str(city_slug)
        self.city_preset = str(detail or 'HIGH').upper()
        super().__init__(self.city_place)
        self.key = 'urban_' + self.city_slug
        self.title = '%s - 3D City (%s)' % (self.city_place['name'], self.city_preset)
        self.half = float(self.city_place['half_km']) * 1000.0
        terrain_steps = {'LOW': 110.0, 'MEDIUM': 75.0, 'HIGH': 50.0, 'ULTRA': 35.0}
        target_step = terrain_steps.get(self.city_preset, 50.0)
        self.hm_step = max(target_step, round(self.half * 2 / 640 / 5) * 5)
        self.city_buildings = []
        self.city_roads = []
        self.city_building_grid = {}
        self.city_road_grid = {}
        self.city_aggregate = {}
        self.city_height_sources = {'source-height': 0, 'floor-derived': 0, 'area-estimate': 0}
        self.city_data_error = None
        # Keep the preset selected by the map picker; do not overwrite it with the Delhi default.
        # Prevent the rural vegetation/village generator from filling urban parcels.
        self.village_prob = 0.0
        self.trees = None

    @property
    def cache_key(self):
        return '%s_%d_%d_%.5f_%.5f_%s' % (
            self.city_slug, self.half, self.hm_step,
            self.city_place['lat'], self.city_place['lon'], self.city_preset)

    def tree_params(self, x, z, h, slope):
        return None

    def color(self, x, z, h, slope, hr):
        base = super().color(x, z, h, slope, hr)
        # Urban land has a muted built-surface tint; mapped water retains its
        # inherited blue water palette. Small variation avoids a flat grey slab.
        variation = value_noise(x * 0.006, z * 0.006, 944)
        amount = 0.34 + 0.12 * variation
        built = mix(base, (0.47, 0.46, 0.43), amount)
        return cwhere(h <= self.sea + 0.25, base, built)

    def prepare(self):
        # Reuse the real DEM + mapped inland water pipeline; keep the game responsive.
        for pct in super().prepare():
            yield min(0.45, pct * 0.45)

        pool = ThreadPoolExecutor(max_workers=1)
        future = pool.submit(_download_and_parse_city, self.city_place, self.half / 1000.0, self.city_slug)
        try:
            while not future.done():
                yield 0.55
                _sleep(0.15)
            self.city_buildings, self.city_roads, self.city_height_sources = future.result()
        except RealWorldError:
            raise
        except Exception as exc:
            raise RealWorldError('%s building data could not be prepared: %s' % (self.city_place.get('name', 'Selected city'), exc))
        finally:
            pool.shutdown(wait=False)

        if not self.city_buildings:
            raise RealWorldError(
                'Overture returned no building footprints for %s. The requested city area was %.1f x %.1f km. '
                'Check that the selected location is urban, verify the Overture download log, or try another city centre.' % (
                    self.city_place.get('name', 'the selected city'), self.half / 500.0, self.half / 500.0))
        self._build_city_spatial_indexes()
        print('%s Smart City loaded: %d building polygons, %d road segments; height sources %s' % (
            self.city_place.get('name', 'Selected city'), len(self.city_buildings), len(self.city_roads), self.city_height_sources))
        print('Smart Cities performance: 500 m aggregates=%d, building index cells=%d, road index cells=%d' % (
            len(self.city_aggregate), len(self.city_building_grid), len(self.city_road_grid)))
        yield 0.96
        yield 1.0

    def _build_city_spatial_indexes(self):
        cell = self.INDEX_CELL
        bgrid, rgrid, aggregate = {}, {}, {}
        for index, building in enumerate(self.city_buildings):
            x0, z0, x1, z1 = building['bbox']
            building['base_y'] = self.ground(building['cx'], building['cz']) + building['min_height']
            building['top_y'] = building['base_y'] + building['height']
            ix0, ix1 = int(math.floor(x0 / cell)), int(math.floor(x1 / cell))
            iz0, iz1 = int(math.floor(z0 / cell)), int(math.floor(z1 / cell))
            for ix in range(ix0, ix1 + 1):
                for iz in range(iz0, iz1 + 1):
                    bgrid.setdefault((ix, iz), []).append(index)
            ax, az = int(math.floor(building['cx'] / 500.0)), int(math.floor(building['cz'] / 500.0))
            item = aggregate.setdefault((ax, az), [0.0, 0.0, 0.0, self.ground(building['cx'], building['cz'])])
            item[0] += building['area']
            item[1] += building['area'] * building['height']
            item[2] += 1.0

        for index, road in enumerate(self.city_roads):
            x0, z0, x1, z1 = road['bbox']
            ix0, ix1 = int(math.floor(x0 / cell)), int(math.floor(x1 / cell))
            iz0, iz1 = int(math.floor(z0 / cell)), int(math.floor(z1 / cell))
            for ix in range(ix0, ix1 + 1):
                for iz in range(iz0, iz1 + 1):
                    rgrid.setdefault((ix, iz), []).append(index)

        self.city_building_grid = bgrid
        self.city_road_grid = rgrid
        self.city_aggregate = aggregate

    def _candidate_indices(self, grid, x0, z0, x1, z1):
        c = self.INDEX_CELL
        ix0, ix1 = int(math.floor(x0 / c)), int(math.floor(x1 / c))
        iz0, iz1 = int(math.floor(z0 / c)), int(math.floor(z1 / c))
        seen = set()
        for ix in range(ix0, ix1 + 1):
            for iz in range(iz0, iz1 + 1):
                for index in grid.get((ix, iz), ()):
                    if index not in seen:
                        seen.add(index)
                        yield index

    def _emit_city_building(self, mb, building, detail, facade_detail=True):
        ring = building['ring']
        if len(ring) < 3:
            return
        area, height = building['area'], building['height']
        base = building['base_y']
        bottom = base
        top = base + height
        roof_height = building['roof_height']
        roof_base = max(bottom + 1.8, top - roof_height) if roof_height > 0.5 else top
        facade, roof = building['facade'], building['roof']
        cx, cz = building['cx'], building['cz']
        wall_center = (cx, (bottom + roof_base) * 0.5, cz)

        # Extrude the actual footprint; this is not a rectangular proxy.
        for i, (x1, z1) in enumerate(ring):
            x2, z2 = ring[(i + 1) % len(ring)]
            mb.face([
                (x1, bottom, z1), (x2, bottom, z2),
                (x2, roof_base, z2), (x1, roof_base, z1),
            ], facade, center=wall_center)

        # Roof surface. For pyramidal/hipped roofs, use an apex at the polygon centre.
        roof_shape = building['roof_shape']
        if roof_height > 1.0 and roof_shape in ('pyramidal', 'hipped', 'cone'):
            apex = (cx, top, cz)
            for i, (x1, z1) in enumerate(ring):
                x2, z2 = ring[(i + 1) % len(ring)]
                mb.face([(x1, roof_base, z1), (x2, roof_base, z2), apex], roof, n=None, center=(cx, roof_base, cz))
        else:
            for ia, ib, ic in building['triangles']:
                a, b, c = ring[ia], ring[ib], ring[ic]
                mb.face([(a[0], top, a[1]), (b[0], top, b[1]), (c[0], top, c[1])], roof, n=(0, 1, 0))

        # Ultra close-up detail: modest horizontal glazing bands on taller facades.
        if facade_detail and detail >= 3 and height >= 25.0 and area >= 120.0:
            # Fine facade bands are costly. Keep them for a small number of nearby
            # landmark-sized buildings per tile; footprints and roofs remain detailed.
            floor_count = min(6, max(2, int(height / 5.0)))
            stride = 2
            for floor in range(1, floor_count, stride):
                y0 = bottom + floor * 3.0 + 0.85
                y1 = min(y0 + 0.85, roof_base - 0.25)
                if y1 <= y0:
                    continue
                for i, p1 in enumerate(ring):
                    p2 = ring[(i + 1) % len(ring)]
                    dx, dz = p2[0] - p1[0], p2[1] - p1[1]
                    length = math.hypot(dx, dz)
                    if length < 5.0:
                        continue
                    # Keep a narrow margin at both ends and offset very slightly from the wall.
                    ux, uz = dx / length, dz / length
                    mx, mz = (p1[0] + p2[0]) * 0.5, (p1[1] + p2[1]) * 0.5
                    ox, oz = (mx - cx), (mz - cz)
                    ol = math.hypot(ox, oz) or 1.0
                    ox, oz = ox / ol * 0.045, oz / ol * 0.045
                    start, end = 0.12 * length, 0.88 * length
                    q1 = (p1[0] + ux * start + ox, p1[1] + uz * start + oz)
                    q2 = (p1[0] + ux * end + ox, p1[1] + uz * end + oz)
                    mb.face([(q1[0], y0, q1[1]), (q2[0], y0, q2[1]),
                             (q2[0], y1, q2[1]), (q1[0], y1, q1[1])],
                            (0.12, 0.20, 0.27), center=wall_center)

    def _emit_road_segment(self, mb, road):
        a, b = road['a'], road['b']
        dx, dz = b[0] - a[0], b[1] - a[1]
        length = math.hypot(dx, dz)
        if length < 1.0:
            return
        nx, nz = -dz / length, dx / length
        half_w = road['width'] * 0.5
        y1 = self.ground(a[0], a[1]) + 0.38 + max(0.0, road['level']) * 2.5
        y2 = self.ground(b[0], b[1]) + 0.38 + max(0.0, road['level']) * 2.5
        cls = road['class']
        col = (0.19, 0.20, 0.21)
        if cls in ('motorway', 'trunk', 'primary'):
            col = (0.22, 0.23, 0.24)
        elif cls in ('footway', 'path', 'pedestrian', 'cycleway'):
            col = (0.42, 0.40, 0.36)
        mb.flat([
            (a[0] + nx * half_w, y1, a[1] + nz * half_w),
            (a[0] - nx * half_w, y1, a[1] - nz * half_w),
            (b[0] - nx * half_w, y2, b[1] - nz * half_w),
            (b[0] + nx * half_w, y2, b[1] + nz * half_w),
        ], col)
        if cls in ('motorway', 'trunk', 'primary') and road['width'] >= 10.0:
            # A short centre dash with non-zero length (avoids degenerate triangles).
            mark_a = (a[0] * 0.28 + b[0] * 0.72, a[1] * 0.28 + b[1] * 0.72)
            mark_b = (a[0] * 0.72 + b[0] * 0.28, a[1] * 0.72 + b[1] * 0.28)
            y = (y1 + y2) * 0.5 + 0.10
            mark_w = 0.24
            mb.flat([
                (mark_a[0] + nx * mark_w, y, mark_a[1] + nz * mark_w),
                (mark_a[0] - nx * mark_w, y, mark_a[1] - nz * mark_w),
                (mark_b[0] - nx * mark_w, y, mark_b[1] - nz * mark_w),
                (mark_b[0] + nx * mark_w, y, mark_b[1] + nz * mark_w),
            ], (0.72, 0.69, 0.56))

    def objects(self, mb, x0, z0, size, detail):
        x1, z1 = x0 + size, z0 + size
        # City preset modifies the streamed building LOD while preserving the
        # distance-based safety limit: distant chunks always use aggregated massing.
        if detail > 0:
            if self.city_preset == 'LOW':
                detail = min(detail, 1)
            elif self.city_preset == 'MEDIUM':
                detail = min(detail, 2)
            elif self.city_preset == 'ULTRA':
                detail = min(3, detail + 1)
        if detail <= 0:
            # Distant city massing: query only the 500 m aggregate cells intersecting            # this terrain tile instead of scanning every aggregate in the whole city.
            ix0, ix1 = int(math.floor(x0 / 500.0)), int(math.floor((x1 - 1e-6) / 500.0))
            iz0, iz1 = int(math.floor(z0 / 500.0)), int(math.floor((z1 - 1e-6) / 500.0))
            for ix in range(ix0, ix1 + 1):
                for iz in range(iz0, iz1 + 1):
                    values = self.city_aggregate.get((ix, iz))
                    if values is None:
                        continue
                    cx, cz = (ix + 0.5) * 500.0, (iz + 0.5) * 500.0
                    area, weighted_h, count, ground = values
                    coverage = clamp(area / 250000.0, 0.0, 0.88)
                    if coverage < 0.035 or count < 2:
                        continue
                    avg_h = weighted_h / max(area, 1.0)
                    width = 500.0 * (0.48 + 0.38 * coverage)
                    mb.box(cx, cz, width, width * 0.82, ground, ground + avg_h * (0.65 + coverage * 0.24),
                           (0.48, 0.49, 0.50), roof=(0.60, 0.59, 0.56))
            return

        count = 0
        facade_detail_count = 0
        for index in self._candidate_indices(self.city_building_grid, x0 - 10, z0 - 10, x1 + 10, z1 + 10):
            b = self.city_buildings[index]
            if not (x0 <= b['cx'] < x1 and z0 <= b['cz'] < z1):
                continue
            if detail == 1 and b['area'] < 120.0 and b['height'] < 18.0:
                continue
            if detail == 2 and b['area'] < 28.0 and b['height'] < 8.0:
                continue
            facade_detail = detail >= 3 and facade_detail_count < 12
            self._emit_city_building(mb, b, detail, facade_detail=facade_detail)
            if facade_detail and b['height'] >= 25.0 and b['area'] >= 120.0:
                facade_detail_count += 1
            count += 1
            if count % 24 == 0:
                yield

        road_count = 0
        for index in self._candidate_indices(self.city_road_grid, x0 - 40, z0 - 40, x1 + 40, z1 + 40):
            road = self.city_roads[index]
            if not (x0 <= road['cx'] < x1 and z0 <= road['cz'] < z1):
                continue
            cls = road['class']
            if detail == 1 and cls not in ('motorway', 'trunk', 'primary', 'secondary'):
                continue
            if detail == 2 and cls in ('footway', 'path', 'pedestrian', 'cycleway'):
                continue
            self._emit_road_segment(mb, road)
            road_count += 1
            if road_count % 64 == 0:
                yield

    def hit(self, x, y, z, r):
        structure = self.struct_hit(x, y, z, r)
        if structure:
            return structure
        for index in self._candidate_indices(self.city_building_grid, x - r, z - r, x + r, z + r):
            b = self.city_buildings[index]
            if y < b['base_y'] - r or y > b['top_y'] + r:
                continue
            x0, z0, x1, z1 = b['bbox']
            if x < x0 - r or x > x1 + r or z < z0 - r or z > z1 + r:
                continue
            ring = b['ring']
            if _point_in_city_ring(x, z, ring):
                return 'a building'
            for i, a in enumerate(ring):
                if _distance_to_city_segment(x, z, a, ring[(i + 1) % len(ring)]) <= r:
                    return 'a building'
        return None

    def draw_minimap_features(self, image):
        try:
            from PIL import ImageDraw
            draw = ImageDraw.Draw(image)
            size_x, size_y = image.size
            def to_px(x, z):
                return ((x + self.half) / (2 * self.half) * size_x,
                        (self.half - z) / (2 * self.half) * size_y)
            # Road lines first, then building footprints on top.
            for road in self.city_roads:
                a, b = to_px(*road['a']), to_px(*road['b'])
                draw.line((a, b), fill=(73, 76, 78), width=1)
            for building in self.city_buildings:
                if building['area'] < 12.0:
                    continue
                pts = [to_px(x, z) for x, z in building['ring']]
                draw.polygon(pts, fill=(171, 169, 163))
        except Exception as exc:
            print('City minimap overlay skipped:', exc)



REAL_PLACES = load_places()
real_index = 0

# Keep the original keyboard shortcut as a convenient Delhi preset. Other cities
# are registered dynamically by the interactive map picker.
_DEFAULT_DELHI_KEY = _register_city_world(DELHI_CITY_PLACE, 'ULTRA')
CITY_WORLD_SPECS['city:delhi'] = CITY_WORLD_SPECS.pop(_DEFAULT_DELHI_KEY)


def world_key(key):
    if key in CITY_WORLD_SPECS:
        return CITY_WORLD_SPECS[key]['cache_key']
    return real_key(REAL_PLACES[int(key[5:]) % len(REAL_PLACES)]) if key.startswith('real:') else key


def make_world(key):
    if key in CITY_WORLD_SPECS:
        spec = CITY_WORLD_SPECS[key]
        return UrbanCityWorld(spec['place'], spec['slug'], spec['detail'])
    if key.startswith('real:'):
        return RealWorld(REAL_PLACES[int(key[5:]) % len(REAL_PLACES)])
    if key.startswith('local:'):
        spec = LOCAL_TERRAIN_SPECS.get(key)
        if spec is None:
            raise RealWorldError('This local terrain is no longer registered. Import the file again with L.')
        return LocalRasterWorld(spec)
    return WORLD_CLASSES[key]()



def _evict_inactive_city_worlds(keep_key=None):
    """Release large inactive dynamic city worlds; keep their disk caches for reuse."""
    removed = 0
    for cache_key, data in list(worlds.items()):
        if cache_key == keep_key:
            continue
        world_obj = data.get('world')
        if not isinstance(world_obj, UrbanCityWorld):
            continue
        # The new world is activated immediately after this function. Old city roots
        # are destroyed so their rendered tile meshes no longer occupy GPU memory.
        for field in ('terrain', 'clouds'):
            obj = data.get(field)
            root = getattr(obj, 'root', None)
            if root is not None:
                try:
                    destroy(root)
                except Exception:
                    pass
        for field in ('sky', 'aurora'):
            obj = data.get(field)
            if obj is not None:
                try:
                    destroy(obj)
                except Exception:
                    pass
        try:
            world_obj.city_buildings.clear()
            world_obj.city_roads.clear()
            world_obj.city_building_grid.clear()
            world_obj.city_road_grid.clear()
            world_obj.city_aggregate.clear()
        except Exception:
            pass
        worlds.pop(cache_key, None)
        removed += 1
    if removed:
        print('Smart Cities: released %d inactive city world(s); disk caches retained.' % removed)
        gc.collect()
    return removed


def load_gen(key):
    global current, terrain, clouds
    wkey = world_key(key)
    if wkey not in worlds:
        W = make_world(key)
        set_load_text(f'Building {W.title}...')
        real = key.startswith('real:')
        local = key.startswith('local:')
        city = key in CITY_WORLD_SPECS
        try:
            for pct in W.prepare():
                if city and pct < 0.46:
                    phase = 'loading %s elevation and mapped water' % W.city_place.get('name', 'city')
                elif city and pct < 0.96:
                    phase = 'downloading and indexing real building footprints and roads'
                elif city:
                    phase = 'preparing streamed 3D city chunks'
                elif local:
                    phase = 'reading local elevation data'
                elif real and pct < 0.82:
                    phase = 'getting real elevation data'
                elif real and pct < 0.97:
                    phase = 'mapping rivers, lakes and coastal water'
                else:
                    phase = 'shaping the land'
                set_load_text(f'{W.title}\n{phase} {int(pct * 100)}%')
                yield
        except RealWorldError as err:
            if city:
                extra = 'Install the Overture client into this exact Python with: ' + sys.executable + ' -m pip install --upgrade overturemaps. Then restart the game. The first download needs internet.'
            else:
                extra = 'Check the file format and elevation data.' if local else 'The first visit needs an internet connection.'
            message.text, message.color = f'Could not load {W.title}:\n{err}\n{extra}', color.red
            objective['msg_until'] = monotonic() + 7.0
            if current is None:
                yield from load_gen('mountains')
            return
        set_lighting(W.sun_az, W.sun_el, W.sun_tint, W.shade_tint)
        T = Terrain(W, DETAIL_TEX)
        sx, sz, hd, agl = W.start
        for pct in T.build_all(sx, W.ground(sx, sz) + agl, sz):
            set_load_text(f'Building {W.title}...\nterrain and scenery {int(pct * 100)}%')
            yield
        sky = build_sky(W)
        aur = build_aurora(W) if W.aurora else None
        mm = None
        mm_file = cache_file(W.cache_key, 'minimap.png') if CACHE_ENABLED else None
        if mm_file and os.path.exists(mm_file):
            try:
                mm = Image.open(mm_file).convert('RGB')
            except Exception:
                mm = None
        if mm is None:
            gen = make_minimap_image(W)
            try:
                while True:
                    next(gen)
                    yield
            except StopIteration as e:
                mm = e.value
            if mm_file and mm is not None:
                try:
                    mm.save(mm_file)
                except Exception as err:
                    print('Cache write failed:', err)
        worlds[wkey] = dict(world=W, terrain=T, clouds=Clouds(W), sky=sky, aurora=aur, minimap=mm)
        if city:
            _evict_inactive_city_worlds(keep_key=wkey)
    activate(wkey)
    reset_flight()
    place_objective(*current.start[:2])
    message.text = ''
    if isinstance(current, UrbanCityWorld):
        measured = current.city_height_sources.get('source-height', 0)
        floor_based = current.city_height_sources.get('floor-derived', 0)
        estimated = current.city_height_sources.get('area-estimate', 0)
        message.text = (f'{current.city_place.get("name", "CITY").upper()} 3D CITY / {current.city_preset}\n{len(current.city_buildings):,} building sections  |  '
                        f'{len(current.city_roads):,} road segments\n'
                        f'Heights: {measured:,} source / {floor_based:,} floor-derived / {estimated:,} estimated')
        message.color = color.cyan
        objective['msg_until'] = monotonic() + 8.0
    elif isinstance(current, RealWorld):
        if current.water_error:
            message.text, message.color = ('Terrain loaded; mapped water data unavailable. Check internet / Overpass access.', color.yellow)
        elif current.water_feature_count:
            message.text, message.color = ('Mapped %d water features from OpenStreetMap' % current.water_feature_count, color.cyan)
        else:
            message.text, message.color = ('No mapped inland water features found here; ocean water still follows elevation data.', color.yellow)
        objective['msg_until'] = monotonic() + 6.0
    gc.collect()
    # Do not gc.freeze() dynamically generated city data: city worlds are unloadable
    # and their large building/road arrays must remain collectible when another city loads.
    if rescue_state.get('active'):
        start_search_rescue(silent=True)


def activate(key):
    global current, terrain, clouds, _dash_track
    if 'combat_state' in globals() and combat_state.get('rivals'):
        stop_combat(silent=True)
    for k, d in worlds.items():
        on = k == key
        d['terrain'].root.enabled = on
        d['clouds'].root.enabled = on
        d['sky'].enabled = on
        if d['aurora'] is not None:
            d['aurora'].enabled = on
    d = worlds[key]
    current, terrain, clouds = d['world'], d['terrain'], d['clouds']
    if 'water_attribution' in globals():
        if isinstance(current, UrbanCityWorld):
            water_attribution.text = 'Buildings & roads © Overture Maps / OpenStreetMap contributors · ODbL'
        else:
            water_attribution.text = 'Hydrography © OpenStreetMap contributors · ODbL'
    set_lighting(current.sun_az, current.sun_el, current.sun_tint, current.shade_tint)
    d['fog'] = setup_atmosphere(current)
    set_minimap(d['minimap'])
    weather.apply()
    _dash_track = []


def load_map(key):
    global loading
    valid = (key in WORLD_CLASSES or key.startswith('real:') or key in CITY_WORLD_SPECS
             or (key.startswith('local:') and key in LOCAL_TERRAIN_SPECS))
    if valid and loading is None:
        loading = load_gen(key)


def run_loading():
    global loading
    t_end = perf_counter() + 0.03
    while loading is not None and perf_counter() < t_end:
        try:
            next(loading)
        except StopIteration:
            loading = None


# ---------------- flight ----------------
def sync_plane():
    plane.position = Vec3(pos[0], pos[1], pos[2])
    plane.rotation_x, plane.rotation_y, plane.rotation_z = -pitch * PITCH_SIGN, heading, bank * ROLL_SIGN


def _clear_crash_visuals():
    """Remove temporary, non-graphic crash effects before the next flight."""
    for item in list(crash_state.get('smoke', [])):
        ent = item.get('entity')
        if ent is not None:
            try:
                destroy(ent)
            except Exception:
                pass
    crash_state['smoke'] = []
    for name in ('crash_card', 'crash_flash'):
        ent = globals().get(name)
        if ent is not None:
            ent.enabled = False if name == 'crash_card' else True
            if name == 'crash_flash':
                ent.color = Color(0.95, 0.12, 0.08, 0.0)


def reset_flight():
    global pitch, bank, heading, speed, throttle, stalled, stall_time, auto_recovery, crashed, crash_timer, pending_voice, load_g, ai_mode
    _clear_crash_visuals()
    crash_state.update({'elapsed': 0.0, 'origin': None, 'target': None, 'rotation': None,
                        'camera_position': None, 'camera_rotation': None})
    x, z, hd, agl = current.start
    heading, pitch, bank, throttle = hd, 0.0, 0.0, 0.55
    speed = PF['min'] + throttle * (PF['max'] - PF['min'])
    pos[0], pos[2] = x, z
    pos[1] = current.ground(x, z) + agl
    stalled, stall_time, auto_recovery, crashed, crash_timer, load_g = False, 0.0, False, False, 0.0, 1.0
    ai_mode = False
    aircraft_damage_state['landed'] = False
    aircraft_damage_state['repairing'] = False
    aircraft_damage_state['repair_elapsed'] = 0.0
    aircraft_damage_state['repair_duration'] = 0.0
    aircraft_damage_state['takeoff_grace_until'] = 0.0
    if 'combat_state' in globals():
        combat_state['player_modules'] = {name: 0 for name in PLAYER_DAMAGE_MODULES}
        combat_state['damage_count'] = sum(1 for value in aircraft_damage_state.get('modules', {}).values() if float(value) < 99.9)
        update_combat_hud() if combat_state.get('active') else None
    if 'airframe_smoke' in globals() and airframe_smoke is not None:
        airframe_smoke.enabled = _aircraft_module_health('ENGINE', _aircraft_module_health('BURNER')) < 62.0
    update_airframe_damage_ui(force=True) if 'airframe_hud_root' in globals() and airframe_hud_root.enabled else None
    pending_voice = None
    last_alert.clear()
    controller.reset()
    reset_special()
    terrain.finish_near(pos[0], pos[1], pos[2], 2200)
    plane.enabled = True
    sync_plane()
    hr = math.radians(heading)
    camera.position = Vec3(pos[0] - math.sin(hr) * PF['cam_dist'], pos[1] + PF['cam_h'], pos[2] - math.cos(hr) * PF['cam_dist'])
    camera.rotation_z = 0
    camera.fov = BASE_FOV
    message.text = ''


def crash(reason):
    """Begin a stylised crash sequence and persist a bounded airframe impact penalty."""
    global crashed, crash_timer, crash_focus, ai_mode
    if crashed:
        return
    _apply_aircraft_damage(None, random.uniform(12.0, 22.0), reason='impact / ' + str(reason), silent=True)
    crashed, crash_timer, ai_mode = True, CRASH_ANIM_DURATION, False
    ground_y = current.ground(pos[0], pos[2])
    x0, z0 = float(pos[0]), float(pos[2])
    # Keep the animation local to the impact site; reset_flight prepares the launch site later.
    crash_focus = (x0, ground_y + 30.0, z0)
    start_y = max(float(pos[1]), ground_y + 10.0)
    hr = math.radians(heading)
    drift = min(16.0, max(4.0, speed * 0.10))
    target_x, target_z = x0 + math.sin(hr) * drift, z0 + math.cos(hr) * drift
    target_y = ground_y + 2.0
    crash_state.update({
        'elapsed': 0.0, 'duration': CRASH_ANIM_DURATION,
        'origin': Vec3(x0, start_y, z0), 'target': Vec3(target_x, target_y, target_z),
        'rotation': (float(plane.rotation_x), float(plane.rotation_y), float(plane.rotation_z)),
        'camera_position': Vec3(camera.position),
        'camera_rotation': (float(camera.rotation_x), float(camera.rotation_y), float(camera.rotation_z)),
        'reason': str(reason), 'smoke': []
    })
    plane.position = Vec3(x0, start_y, z0)
    warning.text = ''
    message.color = color.red
    message.text = f"AIRCRAFT IMPACT  /  {reason}"
    card = globals().get('crash_card')
    if card is not None:
        card.enabled = True
    title = globals().get('crash_title')
    detail = globals().get('crash_detail')
    if title is not None:
        title.text = 'FLIGHT INTERRUPTED'
    if detail is not None:
        detail.text = f'IMPACT DETECTED  ·  {str(reason).upper()}  ·  RECOVERY IN PROGRESS'
    flash = globals().get('crash_flash')
    if flash is not None:
        flash.color = Color(0.95, 0.12, 0.08, 0.26)
    # Smoke puffs are purely visual, fade upward, and have no collision or damage behavior.
    try:
        for i in range(9):
            puff = Entity(parent=scene, model='sphere', collider=None,
                          position=(x0 + random.uniform(-3.0, 3.0), ground_y + random.uniform(2.0, 5.0),
                                    z0 + random.uniform(-3.0, 3.0)),
                          scale=random.uniform(2.0, 4.0), color=Color(0.20, 0.23, 0.26, 0.52))
            puff.setTransparency(TransparencyAttrib.MAlpha)
            crash_state['smoke'].append({'entity': puff, 'age': 0.0, 'duration': random.uniform(2.0, 3.4),
                                         'rise': random.uniform(3.0, 7.0), 'drift': random.uniform(-1.8, 1.8),
                                         'base_scale': random.uniform(2.0, 4.0)})
    except Exception as exc:
        print('Crash visual effect partially unavailable:', exc)
    if crash_sfx is not None:
        crash_sfx.play()
    if engine is not None:
        engine.setVolume(0)


def _advance_crash_animation(dt):
    """Animate a short tumble, impact shake, warning flash, and dissipating smoke."""
    duration = max(0.1, float(crash_state.get('duration', CRASH_ANIM_DURATION)))
    crash_state['elapsed'] = min(duration, crash_state.get('elapsed', 0.0) + dt)
    t = clamp(crash_state['elapsed'] / duration, 0.0, 1.0)
    eased = t * t * (3.0 - 2.0 * t)
    origin, target = crash_state.get('origin'), crash_state.get('target')
    rotation = crash_state.get('rotation') or (0.0, heading, 0.0)
    if origin is not None and target is not None:
        plane.position = origin + (target - origin) * eased
        plane.rotation_x = rotation[0] + 68.0 * eased
        plane.rotation_y = rotation[1] + 18.0 * math.sin(t * math.pi)
        plane.rotation_z = rotation[2] + 112.0 * eased
    base_cam = crash_state.get('camera_position')
    base_rot = crash_state.get('camera_rotation') or (0.0, 0.0, 0.0)
    shake = (1.0 - t) * (0.52 if t < 0.25 else 0.20)
    if base_cam is not None:
        camera.position = base_cam + Vec3(random.uniform(-shake, shake),
                                          random.uniform(-shake, shake),
                                          random.uniform(-shake, shake))
        camera.rotation_z = base_rot[2] + random.uniform(-shake * 2.0, shake * 2.0)
    flash = globals().get('crash_flash')
    if flash is not None:
        alpha = 0.26 * max(0.0, 1.0 - crash_state['elapsed'] / 0.8)
        flash.color = Color(0.95, 0.12, 0.08, alpha)
    detail = globals().get('crash_detail')
    if detail is not None:
        detail.text = f'IMPACT DETECTED  ·  {crash_state.get("reason", "TERRAIN").upper()}  ·  AUTORECOVERY {max(0.0, duration - crash_state["elapsed"]):.1f}s'
    for item in list(crash_state.get('smoke', [])):
        ent = item.get('entity')
        if ent is None:
            continue
        item['age'] += dt
        q = clamp(item['age'] / max(0.1, item['duration']), 0.0, 1.0)
        ent.y += item['rise'] * dt
        ent.x += item['drift'] * dt
        ent.z += item['drift'] * 0.45 * dt
        ent.scale = item['base_scale'] * (1.0 + 1.8 * q)
        ent.color = Color(0.20, 0.23, 0.26, 0.52 * (1.0 - q))
        if q >= 1.0:
            destroy(ent)
            crash_state['smoke'].remove(item)


def objective_ground(x, z):
    h, sl = current.ground_info(x, z)
    return h, sl


def clear_objective():
    if objective['entity'] is not None:
        destroy(objective['entity'])
        objective['entity'] = None
    if current:
        for cell in current.struct:
            current.struct[cell] = [o for o in current.struct[cell] if o[6] != 'the target']


def place_objective(ref_x, ref_z, min_dist=4000.0):
    """A glowing beacon somewhere on dry, fairly flat ground."""
    clear_objective()
    lim = current.half * 0.8
    for _ in range(400):
        x, z = _obj_rng.uniform(-lim, lim), _obj_rng.uniform(-lim, lim)
        h, sl = current.ground_info(x, z)
        if (current.sea is not None and h < current.sea + 4) or sl > 0.35 or math.hypot(x - ref_x, z - ref_z) < min_dist:
            continue
        break
    else:
        return
    gh = current.ground(x, z)
    H = 1600.0
    mb = MeshBuilder()
    n = 14
    mb.raw([(60 * math.cos(2 * math.pi * k / n), 0, 60 * math.sin(2 * math.pi * k / n)) for k in range(n)] +
           [(26 * math.cos(2 * math.pi * k / n), H, 26 * math.sin(2 * math.pi * k / n)) for k in range(n)],
           [(1.0, 0.85 if OBJECTIVE_MODE != 'strike' else 0.2, 0.15, 0.55)] * n + [(1.0, 0.9, 0.4, 0.0)] * n,
           [t for k in range(n) for t in ((k, (k + 1) % n, n + (k + 1) % n), (k, n + (k + 1) % n, n + k))])
    ent = mb.build(None, transparent=True, unlit=True)
    ent.position = (x, gh, z)
    ring = MeshBuilder()
    ring.cyl(0, 0, 150, 0, 3, (1.0, 0.85, 0.2), r1=150, sides=24)
    rent = ring.build(ent, unlit=True)
    objective.update(x=x, y=gh, z=z, entity=ent)
    if OBJECTIVE_MODE == 'strike':
        current.add_struct('box', x, z, 22, 22, gh + 120, 'the target')
        tm = MeshBuilder()
        tm.box(0, 0, 44, 44, 0, 120, (0.85, 0.15, 0.12))
        tm.build(ent, unlit=True)


# =====================================================================
#  STAGE 3: SEARCH & RESCUE DISASTER RESPONSE MODE
#  Entirely fictional in-game rescue simulation. Survivors are generated
#  on safe, dry terrain; the scanner reveals them, and a helicopter can
#  pick them up with a controlled low hover.
# =====================================================================
RESCUE_SCENARIOS = (
    'FLASH-FLOOD RESPONSE',
    'EARTHQUAKE RESPONSE',
    'LANDSLIDE RESPONSE',
    'SEVERE-STORM RESPONSE',
)
RESCUE_SCAN_COOLDOWN = 3.0
RESCUE_MAX_SCAN_RANGE = 3600.0
RESCUE_PICKUP_RADIUS = 85.0


def _remove_rescue_entities():
    """Remove mission characters, base props, responders and minimap markers."""
    for survivor in rescue_state.get('survivors', []):
        for name in ('world_marker', 'map_marker'):
            ent = survivor.get(name)
            if ent is not None:
                try:
                    destroy(ent)
                except Exception:
                    pass
    for ent in rescue_state.get('support_entities', []):
        if ent is not None:
            try:
                destroy(ent)
            except Exception:
                pass
    for team in rescue_state.get('ground_teams', []):
        for name in ('root', 'map_marker'):
            ent = team.get(name)
            if ent is not None:
                try:
                    destroy(ent)
                except Exception:
                    pass
    base_marker = rescue_state.get('base_map_marker')
    if base_marker is not None:
        try:
            destroy(base_marker)
        except Exception:
            pass
    rescue_state['survivors'] = []
    rescue_state['support_entities'] = []
    rescue_state['ground_teams'] = []
    rescue_state['evac_base'] = None
    rescue_state['base_map_marker'] = None
    rescue_state['aboard'] = 0


def _find_rescue_base():
    """Find a dry, relatively flat evacuation pad near the map start."""
    W = current
    sx, sz = W.start[0], W.start[1]
    candidates = [(sx, sz)]
    for radius in (160.0, 300.0, 480.0, 700.0, 950.0, 1250.0):
        for i in range(16):
            a = 2.0 * math.pi * i / 16.0
            candidates.append((sx + math.cos(a) * radius, sz + math.sin(a) * radius))
    for x, z in candidates:
        if abs(x) > W.half - 180 or abs(z) > W.half - 180:
            continue
        try:
            h, slope = W.ground_info(x, z)
            if slope <= 0.22 and W.surface(x, z) != 'the water':
                return (float(x), float(z), float(W.ground(x, z)))
        except Exception:
            continue
    return (float(sx), float(sz), float(W.ground(sx, sz)))


def _add_support_entity(ent):
    rescue_state['support_entities'].append(ent)
    return ent


def _create_rescue_base():
    """Create a clearly marked fictional forward operating base and evacuation pad."""
    x, z, y = _find_rescue_base()
    rescue_state['evac_base'] = (x, z, y)
    root = Entity(position=(x, y, z))
    _add_support_entity(root)
    Entity(parent=root, model='cube', position=(0, 0.25, 0), scale=(150, 0.5, 150),
           color=Color(0.13, 0.16, 0.18, 1))
    Entity(parent=root, model='cube', position=(0, 0.56, 0), scale=(112, 0.12, 112),
           color=Color(0.23, 0.27, 0.28, 1))
    # H marking, built from simple geometry rather than an external texture.
    for px, pz, sx, sz in ((-22, 0, 10, 58), (22, 0, 10, 58), (0, 0, 38, 10)):
        Entity(parent=root, model='cube', position=(px, 0.68, pz), scale=(sx, 0.16, sz), color=color.white)
    for px, pz in ((-66, -66), (66, -66), (-66, 66), (66, 66)):
        Entity(parent=root, model='cylinder', position=(px, 3.0, pz), scale=(3, 6, 3),
               color=Color(0.15, 0.95, 0.48, 1))
    Entity(parent=root, model='cube', position=(0, 1.8, -93), scale=(36, 10, 22),
           color=Color(0.68, 0.72, 0.75, 1))
    Entity(parent=root, model='cube', position=(0, 7.0, -93), scale=(18, 2, 9),
           color=Color(0.18, 0.25, 0.30, 1))
    beacon = Entity(parent=root, model='cylinder', position=(0, 35, 0), scale=(5, 70, 5),
                   color=Color(0.10, 0.95, 0.42, 0.34))
    beacon.setLightOff()
    mm = globals().get('minimap')
    if mm is not None:
        rescue_state['base_map_marker'] = Entity(parent=mm, model='quad', color=color.cyan,
                                                 scale=(0.045, 0.045), position=(x / (2 * current.half),
                                                 z / (2 * current.half), -1.6))
    return (x, z, y)


def _create_ground_team(index, x, z):
    """Create a lightweight stylised AI response vehicle and minimap marker."""
    y = current.ground(x, z)
    root = Entity(position=(x, y + 1.0, z))
    Entity(parent=root, model='cube', position=(0, 2.2, 0), scale=(13, 4, 7),
           color=Color(0.86, 0.88, 0.89, 1))
    Entity(parent=root, model='cube', position=(0, 4.2, 0.4), scale=(6.2, 3.2, 6.0),
           color=Color(0.20, 0.30, 0.38, 1))
    Entity(parent=root, model='cube', position=(0, 2.25, 3.62), scale=(7, 0.9, 0.16),
           color=Color(0.85, 0.08, 0.08, 1))
    for wx in (-4.5, 4.5):
        for wz in (-2.8, 2.8):
            Entity(parent=root, model='cylinder', position=(wx, 0.1, wz), rotation_z=90,
                   scale=(1.25, 0.75, 1.25), color=Color(0.06, 0.07, 0.08, 1))
    Entity(parent=root, model='sphere', position=(0, 6.2, 0.2), scale=1.0,
           color=Color(0.15, 0.85, 1.0, 1))
    mm = globals().get('minimap')
    marker = None
    if mm is not None:
        marker = Entity(parent=mm, model='quad', color=color.azure, scale=(0.028, 0.028),
                        position=(x / (2 * current.half), z / (2 * current.half), -1.5))
    return {'root': root, 'map_marker': marker, 'target': None, 'index': index,
            'x': x, 'z': z, 'assist_count': 0}


def _create_ground_responders():
    """Deploy two AI ground response teams at the forward operating base."""
    if not rescue_state.get('evac_base'):
        return
    bx, bz, _ = rescue_state['evac_base']
    for i, offset in enumerate(((-95.0, -40.0), (95.0, -40.0))):
        preferred = (bx + offset[0], bz + offset[1])
        alternatives = [preferred, (bx, bz + (125.0 if i == 0 else -125.0)),
                       (bx + (130.0 if i == 0 else -130.0), bz)]
        chosen = (bx, bz)
        for x, z in alternatives:
            try:
                _height, slope = current.ground_info(x, z)
                if current.surface(x, z) != 'the water' and slope <= 0.55:
                    chosen = (x, z)
                    break
            except Exception:
                continue
        rescue_state['ground_teams'].append(_create_ground_team(i, chosen[0], chosen[1]))


def _spawn_disaster_scene_props():
    """Generate non-colliding, low-poly disaster dressing around the fictional incident sites."""
    W = current
    seed = rescue_state['mission_seed'] * 991 + len(rescue_state['survivors']) * 17
    rng = random.Random(seed)
    scenario = rescue_state['scenario']
    for survivor in rescue_state['survivors']:
        for _ in range(2 if scenario.startswith('SEVERE') else 3):
            a = rng.uniform(0, math.tau)
            d = rng.uniform(24.0, 62.0)
            x = survivor['x'] + math.cos(a) * d
            z = survivor['z'] + math.sin(a) * d
            if abs(x) >= W.half - 80 or abs(z) >= W.half - 80:
                continue
            try:
                if W.surface(x, z) == 'the water':
                    continue
                y = W.ground(x, z)
            except Exception:
                continue
            root = Entity(position=(x, y, z))
            _add_support_entity(root)
            if 'EARTHQUAKE' in scenario:
                for j in range(rng.randint(2, 4)):
                    Entity(parent=root, model='cube', position=(rng.uniform(-9, 9), rng.uniform(1, 4), rng.uniform(-8, 8)),
                           scale=(rng.uniform(4, 11), rng.uniform(2, 7), rng.uniform(3, 9)),
                           rotation=(rng.uniform(-18, 18), rng.uniform(0, 90), rng.uniform(-22, 22)),
                           color=Color(0.43, 0.42, 0.39, 1))
            elif 'LANDSLIDE' in scenario:
                for j in range(rng.randint(2, 4)):
                    Entity(parent=root, model='sphere', position=(rng.uniform(-11, 11), rng.uniform(2, 5), rng.uniform(-9, 9)),
                           scale=(rng.uniform(5, 12), rng.uniform(3, 8), rng.uniform(4, 10)),
                           color=Color(0.36, 0.34, 0.31, 1))
            elif 'FLOOD' in scenario:
                puddle = Entity(parent=root, model='cylinder', position=(0, 0.2, 0), scale=(24, 0.28, 18),
                                color=Color(0.10, 0.42, 0.62, 0.58))
                puddle.setTransparency(TransparencyAttrib.MAlpha)
                Entity(parent=root, model='cube', position=(8, 1.0, -4), scale=(8, 2, 3),
                       rotation_y=rng.uniform(0, 180), color=Color(0.45, 0.31, 0.18, 1))
            else:  # storm: fallen timber and scattered branches
                Entity(parent=root, model='cylinder', position=(0, 2.4, 0), rotation_x=90,
                       rotation_z=rng.uniform(-25, 25), scale=(2.6, 26, 2.6),
                       color=Color(0.30, 0.20, 0.12, 1))
                for j in range(2):
                    Entity(parent=root, model='cube', position=(rng.uniform(-8, 8), 1.2, rng.uniform(-8, 8)),
                           scale=(2, 2, rng.uniform(8, 15)), rotation_y=rng.uniform(0, 180),
                           color=Color(0.28, 0.22, 0.15, 1))


def _style_survivor_sensor(survivor):
    """Use a high-contrast beacon palette for the currently selected sensor mode."""
    mode = sensor_state['mode']
    body, head, beacon, beam = (survivor.get(k) for k in ('body', 'head', 'beacon', 'beam'))
    palettes = {
        'STANDARD': ((1.00, 0.38, 0.08, 1), (0.86, 0.68, 0.48, 1), (1.00, 0.82, 0.12, 1), (1.00, 0.20, 0.08, 0.55)),
        'THERMAL': ((1.00, 0.12, 0.015, 1), (1.00, 0.78, 0.12, 1), (1.00, 1.00, 0.78, 1), (1.00, 0.08, 0.01, 0.72)),
        'NIGHT VISION': ((0.08, 1.00, 0.12, 1), (0.62, 1.00, 0.48, 1), (0.84, 1.00, 0.80, 1), (0.05, 1.00, 0.10, 0.68)),
    }
    bcol, hcol, ecol, beamcol = palettes.get(mode, palettes['STANDARD'])
    try:
        if body is not None: body.color = Color(*bcol)
        if head is not None: head.color = Color(*hcol)
        if beacon is not None: beacon.color = Color(*ecol)
        if beam is not None: beam.color = Color(*beamcol)
    except Exception as exc:
        if not sensor_state.get('_visual_error_logged'):
            print('Sensor beacon styling skipped:', exc)
            sensor_state['_visual_error_logged'] = True


def apply_sensor_visuals():
    """Apply an obvious whole-scene palette and survivor beacon colours.

    Panda3D's scene-root colour scale is used rather than only tinting the current
    terrain node. This also affects sky, clouds, props and terrain tiles created
    after the mode is selected; the 2D HUD remains readable.
    """
    if current is None:
        return False

    mode = sensor_state.get('mode', 'STANDARD')
    light = clamp(float(getattr(weather, 'light', 1.0)), 0.45, 1.15)
    if mode == 'THERMAL':
        # Warm, high-contrast false-colour palette; survivor beacons are near-white.
        scale = (1.30 * light, 0.48 * light, 0.22 * light, 1.0)
        badge_colour = Color(1.00, 0.40, 0.10, 1)
        description = 'THERMAL PALETTE · HEAT-SIGNATURE SEARCH'
    elif mode == 'NIGHT VISION':
        # Dark green monochrome-style palette.
        scale = (0.16 * light, 1.38 * light, 0.22 * light, 1.0)
        badge_colour = Color(0.28, 1.00, 0.38, 1)
        description = 'NIGHT VISION · LOW-LIGHT SEARCH'
    else:
        scale = (light, light, light, 1.0)
        badge_colour = Color(0.28, 0.76, 1.00, 1)
        description = 'STANDARD · VISUAL SEARCH'

    applied = False
    try:
        # Panda3D scene root; 2D camera.ui elements are rendered separately.
        scene.setColorScale(*scale)
        applied = True
    except Exception as exc:
        # Fallback for engine builds where the scene root does not expose colour scale.
        try:
            if terrain is not None:
                terrain.root.setColorScale(*scale)
                d = worlds.get(current.key, {})
                if d.get('sky') is not None:
                    d['sky'].setColorScale(*scale)
                if d.get('clouds') is not None:
                    d['clouds'].root.setColorScale(*scale)
                applied = True
        except Exception as fallback_exc:
            if not sensor_state.get('_filter_error_logged'):
                print('Sensor display filter unavailable:', exc, '| fallback:', fallback_exc)
                sensor_state['_filter_error_logged'] = True

    for survivor in rescue_state.get('survivors', []):
        if survivor.get('detected') and not survivor.get('rescued') and not survivor.get('aboard'):
            _style_survivor_sensor(survivor)

    # Keep the sensor readout in sync even when the mode is changed by keyboard.
    try:
        sensor_mode_text.text = mode
        sensor_mode_text.color = badge_colour
        sensor_mode_detail.text = description
        sensor_button.text = 'SENSOR  /  ' + mode
        sensor_button.color = badge_colour
    except Exception:
        pass
    return applied


def cycle_sensor_mode():
    sensor_state['index'] = (sensor_state['index'] + 1) % len(SENSOR_MODES)
    sensor_state['mode'] = SENSOR_MODES[sensor_state['index']]
    applied = apply_sensor_visuals()
    detail = {
        'STANDARD': 'Visual search palette selected.',
        'THERMAL': 'Thermal palette selected. Press X to scan for heat signatures.',
        'NIGHT VISION': 'Night-vision palette selected. Press X to scan for survivors.',
    }.get(sensor_state['mode'], 'Sensor selected.')
    message.text = detail if applied else detail + ' (display filter unavailable)'
    message.color = color.azure
    objective['msg_until'] = monotonic() + 2.5

def _weather_rescue_profile():
    """Return dynamic mission difficulty and sensor visibility from the selected weather."""
    cfg = weather.cfg
    difficulty = clamp(0.78 + cfg.get('wind', 3.0) / 48.0 + cfg.get('turb', 0.0) * 0.35
                       + max(0.0, cfg.get('fog', 1.0) - 1.0) * 0.035, 0.72, 1.75)
    if difficulty < 0.95:
        label = 'CALM'
    elif difficulty < 1.18:
        label = 'MODERATE'
    elif difficulty < 1.42:
        label = 'CHALLENGING'
    else:
        label = 'SEVERE'
    return difficulty, label


def _sensor_weather_visibility(mode):
    name = weather.name
    profiles = {
        'STANDARD': {'clear': 1.0, 'cloudy': 0.94, 'overcast': 0.82, 'rain': 0.70,
                     'storm': 0.52, 'snow': 0.68, 'fog': 0.43},
        'THERMAL': {'clear': 1.0, 'cloudy': 0.99, 'overcast': 0.96, 'rain': 0.90,
                    'storm': 0.82, 'snow': 0.92, 'fog': 0.88},
        'NIGHT VISION': {'clear': 0.98, 'cloudy': 0.96, 'overcast': 0.90, 'rain': 0.70,
                         'storm': 0.58, 'snow': 0.76, 'fog': 0.62},
    }
    return profiles.get(mode, profiles['STANDARD']).get(name, 0.8)


def _reveal_survivor(survivor, source='aircraft'):
    if survivor.get('rescued') or survivor.get('aboard'):
        return False
    was_found = survivor.get('detected', False)
    survivor['detected'] = True
    if survivor.get('world_marker') is not None:
        survivor['world_marker'].enabled = True
    if survivor.get('map_marker') is not None:
        survivor['map_marker'].enabled = True
    _style_survivor_sensor(survivor)
    if source == 'ground':
        survivor['ground_assisted'] = True
    return not was_found


def _update_ground_responders(dt):
    """Simple AI ground crews travel over dry terrain and identify survivors near their route."""
    if not rescue_state['active'] or not rescue_state.get('ground_teams'):
        return
    W = current
    assigned = {team.get('target') for team in rescue_state['ground_teams'] if team.get('target') is not None}
    cfg = weather.cfg
    pace = 6.5 / (1.0 + cfg.get('turb', 0.0) * 0.25 + cfg.get('fog', 1.0) * 0.025)
    for team in rescue_state['ground_teams']:
        idx = team.get('target')
        if idx is not None and (idx >= len(rescue_state['survivors'])
                                or rescue_state['survivors'][idx].get('rescued')
                                or rescue_state['survivors'][idx].get('aboard')
                                or rescue_state['survivors'][idx].get('ground_assisted')):
            assigned.discard(idx)
            team['target'] = None
            idx = None
        if idx is None:
            choices = [(math.hypot(team['x'] - q['x'], team['z'] - q['z']), i)
                       for i, q in enumerate(rescue_state['survivors'])
                       if not q.get('rescued') and not q.get('aboard')
                       and not q.get('ground_assisted') and i not in assigned]
            if not choices:
                continue
            idx = min(choices)[1]
            team['target'] = idx
            assigned.add(idx)
        survivor = rescue_state['survivors'][idx]
        dx, dz = survivor['x'] - team['x'], survivor['z'] - team['z']
        dist = math.hypot(dx, dz)
        if dist <= 85.0:
            newly_revealed = _reveal_survivor(survivor, source='ground')
            if newly_revealed:
                rescue_state['detected'] = sum(1 for q in rescue_state['survivors'] if q.get('detected'))
            survivor['ground_assisted'] = True
            team['target'] = None
            assigned.discard(idx)
            team['assist_count'] += 1
            continue
        if dist < 0.01:
            continue
        step = min(pace * dt, dist)
        desired = math.degrees(math.atan2(dx, dz))
        nx = team['x'] + (dx / dist) * step
        nz = team['z'] + (dz / dist) * step
        try:
            h, slope = W.ground_info(nx, nz)
            if W.surface(nx, nz) == 'the water' or slope > 0.95:
                # Do not let a vehicle cross water or steep slopes; it will hold position.
                continue
        except Exception:
            continue
        team['x'], team['z'] = nx, nz
        team['root'].position = (nx, W.ground(nx, nz) + 1.0, nz)
        team['root'].rotation_y = desired
        if team.get('map_marker') is not None:
            team['map_marker'].position = (nx / (2.0 * W.half), nz / (2.0 * W.half), -1.5)


def _update_rescue_dynamics(dt):
    """Advance mission clock and react to changing weather without abruptly failing a mission."""
    if not rescue_state['active']:
        return
    if rescue_state['rescued'] >= len(rescue_state['survivors']) and rescue_state['survivors']:
        return
    rescue_state['elapsed'] += dt
    now = monotonic()
    if now - rescue_state.get('difficulty_check', 0.0) >= 2.0:
        difficulty, label = _weather_rescue_profile()
        rescue_state['difficulty'] = difficulty
        rescue_state['difficulty_label'] = label
        total = max(1, len(rescue_state['survivors']))
        rescue_state['time_limit'] = (240.0 + total * 48.0) / difficulty
        rescue_state['difficulty_check'] = now
    if (rescue_state['time_limit'] > 0 and rescue_state['elapsed'] > rescue_state['time_limit']
            and not rescue_state.get('overdue_notified')):
        rescue_state['overdue_notified'] = True
        message.text, message.color = 'MISSION TIME TARGET EXCEEDED — continue the rescue operation.', color.yellow
        objective['msg_until'] = now + 4.0


def _make_survivor_visuals(survivor):
    """Create a simple, non-graphic survivor figure and an emergency locator beacon."""
    root = Entity(position=(survivor['x'], survivor['y'], survivor['z']), enabled=False)
    root.setLightOff()
    body = Entity(parent=root, model='cube', position=(0, 5.0, 0), scale=(3.0, 7.0, 2.4),
                  color=Color(1.0, 0.38, 0.08, 1.0))
    head = Entity(parent=root, model='sphere', position=(0, 10.0, 0), scale=3.0,
                  color=Color(0.86, 0.68, 0.48, 1.0))
    beam = Entity(parent=root, model='cylinder', position=(0, 24.0, 0), scale=(1.1, 25.0, 1.1),
                  color=Color(1.0, 0.20, 0.08, 0.45))
    beacon = Entity(parent=root, model='sphere', position=(0, 38.0, 0), scale=5.5,
                    color=Color(1.0, 0.82, 0.12, 1.0))
    survivor['world_marker'] = root
    survivor['body'] = body
    survivor['head'] = head
    survivor['beam'] = beam
    survivor['beacon'] = beacon
    # A small minimap dot makes detected people easy to navigate toward.
    mm = globals().get('minimap')
    if mm is not None:
        survivor['map_marker'] = Entity(parent=mm, model='quad', color=color.orange,
                                        scale=(0.025, 0.025), z=-1.4, enabled=False)
        survivor['map_marker'].position = (survivor['x'] / (2.0 * current.half),
                                           survivor['z'] / (2.0 * current.half), -1.4)
    else:
        survivor['map_marker'] = None


def _spawn_rescue_survivors():
    """Generate deterministic mission locations on dry, relatively flat ground."""
    _remove_rescue_entities()
    W = current
    seed_text = '%s|%s|%d' % (W.key, W.title, rescue_state['mission_seed'])
    seed = int(hashlib.sha1(seed_text.encode('utf-8')).hexdigest()[:8], 16)
    rng = random.Random(seed)
    target_count = max(6, min(12, int(W.half / 2600.0)))
    accepted = []
    sx, sz = W.start[0], W.start[1]
    margin = max(250.0, W.half * 0.08)
    lo, hi = -W.half + margin, W.half - margin

    for _ in range(1600):
        if len(accepted) >= target_count:
            break
        x, z = rng.uniform(lo, hi), rng.uniform(lo, hi)
        if math.hypot(x - sx, z - sz) < max(1400.0, W.half * 0.12):
            continue
        h, slope = W.ground_info(x, z)
        if slope > 0.48:
            continue
        if W.sea is not None and h <= W.sea + 3.0:
            continue
        try:
            if W.surface(x, z) == 'the water':                continue
        except Exception:
            pass
        if any(math.hypot(x - q['x'], z - q['z']) < max(900.0, W.half * 0.055) for q in accepted):
            continue
        accepted.append({'x': x, 'z': z, 'y': W.ground(x, z),
                         'detected': False, 'rescued': False, 'aboard': False,
                         'ground_assisted': False,
                         'world_marker': None, 'map_marker': None})

    # On very small or mostly-water maps, relax spacing/slope while still avoiding water.
    if len(accepted) < max(4, target_count // 2):
        for _ in range(900):
            if len(accepted) >= target_count:
                break
            x, z = rng.uniform(lo, hi), rng.uniform(lo, hi)
            h, slope = W.ground_info(x, z)
            if slope > 0.85 or (W.sea is not None and h <= W.sea + 3.0):
                continue
            try:
                if W.surface(x, z) == 'the water':
                    continue
            except Exception:
                pass
            if any(math.hypot(x - q['x'], z - q['z']) < 500.0 for q in accepted):
                continue
            accepted.append({'x': x, 'z': z, 'y': W.ground(x, z),
                             'detected': False, 'rescued': False, 'aboard': False,
                             'ground_assisted': False,
                             'world_marker': None, 'map_marker': None})

    rescue_state['survivors'] = accepted
    rescue_state['rescued'] = 0
    rescue_state['detected'] = 0
    for survivor in accepted:
        _make_survivor_visuals(survivor)
    _create_rescue_base()
    _create_ground_responders()
    _spawn_disaster_scene_props()
    return len(accepted)


def start_search_rescue(silent=False):
    """Start or restart the rescue mission in the currently loaded world."""
    global ai_mode
    if aircraft_damage_state.get('repairing'):
        message.text, message.color = 'FINISH AIRBASE SERVICE BEFORE STARTING A MISSION', color.yellow
        objective['msg_until'] = monotonic() + 3.0
        return
    if 'combat_state' in globals() and combat_state.get('active'):
        stop_combat(silent=True)
    if current is None:
        message.text, message.color = 'Load a map before starting Search & Rescue.', color.yellow
        return
    rescue_state['active'] = True
    rescue_state['mission_seed'] += 1
    rescue_state['scenario'] = random.choice(RESCUE_SCENARIOS)
    rescue_state['scan_ready_at'] = 0.0
    rescue_state['last_scan'] = 0.0
    rescue_state['elapsed'] = 0.0
    rescue_state['overdue_notified'] = False
    rescue_state['score'] = 0
    rescue_state['aboard'] = 0
    rescue_state['difficulty_check'] = 0.0
    difficulty, label = _weather_rescue_profile()
    rescue_state['difficulty'], rescue_state['difficulty_label'] = difficulty, label
    clear_objective()
    count = _spawn_rescue_survivors()
    if count < 1:
        rescue_state['active'] = False
        message.text, message.color = 'No safe survivor locations found on this map. Try another area.', color.yellow
        return
    ai_mode = False
    total = max(1, count)
    rescue_state['time_limit'] = (240.0 + total * 48.0) / max(0.72, difficulty)
    if not silent:
        message.text = (f'{rescue_state["scenario"]}\n{count} people need assistance. X scans; Y changes sensor. '
                        'Use Space to pick up, then return to the marked base and press C to evacuate.')
        message.color = color.azure
        objective['msg_until'] = monotonic() + 8.0


def stop_search_rescue():
    rescue_state['active'] = False
    _remove_rescue_entities()
    clear_objective()
    rescue_arrow.enabled = False
    rescue_arrow_text.text = ''
    rescue_hud.text = ''
    sensor_mode_text.text = sensor_state['mode']
    if current is not None:
        place_objective(*current.start[:2])
    message.text, message.color = 'SEARCH & RESCUE MODE OFF', color.white
    objective['msg_until'] = monotonic() + 2.5


def scan_for_survivors():
    """Pulse the selected fictional sensor; weather and altitude affect detection range."""
    if not rescue_state['active']:
        return
    now = monotonic()
    if now < rescue_state['scan_ready_at']:
        message.text, message.color = 'SCANNER RECHARGING: %.1f s' % (rescue_state['scan_ready_at'] - now), color.yellow
        objective['msg_until'] = now + 1.5
        return
    mode = sensor_state['mode']
    base_range = {'STANDARD': 3600.0, 'THERMAL': 4300.0, 'NIGHT VISION': 3100.0}.get(mode, 3600.0)
    agl = max(0.0, pos[1] - current.ground(pos[0], pos[2]))
    altitude_factor = clamp(1.0 - max(0.0, agl - 180.0) / 5200.0, 0.48, 1.0)
    visibility = _sensor_weather_visibility(mode)
    radius = clamp(base_range * altitude_factor * visibility, 650.0, base_range)
    rescue_state['scan_radius'] = radius
    rescue_state['scan_ready_at'] = now + RESCUE_SCAN_COOLDOWN
    rescue_state['last_scan'] = now
    newly_found = []
    for survivor in rescue_state['survivors']:
        if survivor['rescued'] or survivor.get('aboard') or survivor['detected']:
            continue
        d = math.hypot(pos[0] - survivor['x'], pos[2] - survivor['z'])
        if d <= radius and _reveal_survivor(survivor, source='aircraft'):
            newly_found.append(survivor)
    rescue_state['detected'] = sum(1 for q in rescue_state['survivors'] if q['detected'])
    if newly_found:
        message.text, message.color = (f'{mode} SIGNAL: {len(newly_found)} new signal(s). '
                                       f'{rescue_state["detected"]}/{len(rescue_state["survivors"])} located.'), color.lime
        if ding_sfx is not None:
            ding_sfx.play()
    else:
        message.text, message.color = (f'NO NEW SIGNALS · {mode} · {radius / 1000:.1f} km range · '
                                       f'{rescue_state["detected"]}/{len(rescue_state["survivors"])} located.'), color.yellow
    objective['msg_until'] = now + 2.7


def rescue_nearest_survivor():
    """Load a located survivor into the helicopter; delivery happens at the evacuation base."""
    if not rescue_state['active']:
        return
    if PF.get('mode') != 'heli':
        message.text, message.color = 'PICKUP REQUIRES THE HELICOPTER. Select Hummingbird H-1 in the hangar.', color.yellow
        objective['msg_until'] = monotonic() + 4.0
        return
    if rescue_state['aboard'] >= rescue_state['capacity']:
        message.text, message.color = 'HELICOPTER CABIN FULL. Return to the evacuation base and press C.', color.yellow
        objective['msg_until'] = monotonic() + 3.0
        return
    candidates = [q for q in rescue_state['survivors'] if q['detected'] and not q['rescued'] and not q.get('aboard')]
    if not candidates:
        message.text, message.color = 'NO LOCATED SURVIVOR AVAILABLE. Scan with X first.', color.yellow
        objective['msg_until'] = monotonic() + 2.5
        return
    survivor = min(candidates, key=lambda q: math.hypot(pos[0] - q['x'], pos[2] - q['z']))
    dist = math.hypot(pos[0] - survivor['x'], pos[2] - survivor['z'])
    agl = pos[1] - current.ground(survivor['x'], survivor['z'])
    hover_limit = max(7.0, 10.0 - weather.cfg.get('turb', 0.0) * 2.0)
    if dist > RESCUE_PICKUP_RADIUS:
        message.text, message.color = ('MOVE CLOSER TO THE SIGNAL: %.0f m remaining.' % dist), color.yellow
    elif not (3.0 <= agl <= 42.0):
        message.text, message.color = 'HOLD A SAFE HOVER BETWEEN 3 AND 42 METRES ABOVE THE PICKUP SITE.', color.yellow
    elif speed > hover_limit or abs(last_vs) > 5.0:
        message.text, message.color = 'STABILISE THE HELICOPTER: reduce forward speed and vertical movement.', color.yellow
    else:
        survivor['aboard'] = True
        rescue_state['aboard'] += 1
        if survivor.get('world_marker') is not None:
            survivor['world_marker'].enabled = False
        if survivor.get('map_marker') is not None:
            survivor['map_marker'].enabled = False
        message.text, message.color = (f'SURVIVOR ONBOARD: {rescue_state["aboard"]}/{rescue_state["capacity"]}. '
                                       'Return to the green evacuation pad and press C.'), color.lime
        if ding_sfx is not None:
            ding_sfx.play()
        objective['msg_until'] = monotonic() + 3.5
        return
    objective['msg_until'] = monotonic() + 2.5


def deliver_aboard_survivors():
    """Unload the helicopter at the forward base and count survivors as safely evacuated."""
    if not rescue_state['active']:
        return
    aboard = rescue_state.get('aboard', 0)
    if aboard <= 0:
        message.text, message.color = 'NO SURVIVORS ONBOARD. Locate and pick up survivors first.', color.yellow
        objective['msg_until'] = monotonic() + 2.5
        return
    if PF.get('mode') != 'heli':
        message.text, message.color = 'EVACUATION REQUIRES THE HELICOPTER.', color.yellow
        objective['msg_until'] = monotonic() + 2.5
        return
    base = rescue_state.get('evac_base')
    if not base:
        message.text, message.color = 'EVACUATION BASE NOT AVAILABLE.', color.yellow
        return
    bx, bz, by = base
    distance = math.hypot(pos[0] - bx, pos[2] - bz)
    agl = pos[1] - current.ground(bx, bz)
    if distance > 145.0:
        message.text, message.color = 'RETURN TO THE GREEN EVACUATION PAD: %.0f m.' % distance, color.yellow
    elif speed > 16.0 or agl > 24.0 or agl < -0.5 or abs(last_vs) > 5.0:
        message.text, message.color = 'LAND OR HOLD A STABLE LOW HOVER AT THE EVACUATION PAD.', color.yellow
    else:
        delivered_now = 0
        for survivor in rescue_state['survivors']:
            if survivor.get('aboard') and not survivor.get('rescued'):
                survivor['aboard'] = False
                survivor['rescued'] = True
                delivered_now += 1
        rescue_state['rescued'] += delivered_now
        rescue_state['aboard'] = 0
        rescue_state['score'] += delivered_now * 100
        total = len(rescue_state['survivors'])
        if rescue_state['rescued'] >= total:
            ratio = rescue_state['elapsed'] / max(1.0, rescue_state['time_limit'])
            grade = 'GOLD' if ratio <= 0.70 else ('SILVER' if ratio <= 1.0 else 'BRONZE')
            message.text, message.color = (f'MISSION COMPLETE · {grade} RESPONSE · {rescue_state["rescued"]} EVACUATED'), color.lime
            rescue_hud.text = f'MISSION COMPLETE · {grade} RESPONSE · ALL SURVIVORS EVACUATED'
        else:
            message.text, message.color = (f'EVACUATED {delivered_now} PEOPLE · {rescue_state["rescued"]}/{total} SAFE. '
                                           'Continue searching.'), color.lime
        if ding_sfx is not None:
            ding_sfx.play()
    objective['msg_until'] = monotonic() + 4.0


def update_rescue_hud():
    """Update mission status, evacuation navigation and sensor mode."""
    sensor_mode_text.text = sensor_state['mode']
    rescue_hud_panel.enabled = bool(rescue_state['active'] and not combat_state.get('active', False))
    rescue_hud_accent.enabled = rescue_hud_panel.enabled
    sensor_mode_text.enabled = bool(rescue_state['active'] and not combat_state.get('active', False))
    sensor_mode_detail.enabled = sensor_mode_text.enabled
    if not rescue_state['active']:
        rescue_hud.text = ''
        rescue_arrow.enabled = False
        rescue_arrow_text.text = ''
        return
    total = len(rescue_state['survivors'])
    detected = rescue_state['detected']
    rescued = rescue_state['rescued']
    aboard = rescue_state['aboard']
    remaining = max(0.0, rescue_state['time_limit'] - rescue_state['elapsed'])
    timer = '%02d:%02d' % (int(remaining) // 60, int(remaining) % 60)
    rescue_hud.text = (f'{rescue_state["scenario"]} | FOUND {detected}/{total} | ONBOARD {aboard}/{rescue_state["capacity"]} '
                       f'| EVACUATED {rescued}/{total} | {timer} | {rescue_state["difficulty_label"]}')
    if total and rescued >= total:
        rescue_arrow.enabled = False
        rescue_arrow_text.text = ''
        return
    candidates = [q for q in rescue_state['survivors'] if q['detected'] and not q['rescued'] and not q.get('aboard')]
    # Return to base when the cabin is full or all currently known people are aboard.
    if aboard > 0 and (aboard >= rescue_state['capacity'] or not candidates):
        base = rescue_state.get('evac_base')
        if base:
            bx, bz, _ = base
            dist = math.hypot(pos[0] - bx, pos[2] - bz)
            rel = (math.degrees(math.atan2(bx - pos[0], bz - pos[2])) - heading + 180) % 360 - 180
            rescue_arrow.enabled = True
            rescue_arrow.color = color.cyan
            rescue_arrow.rotation_z = rel
            rescue_arrow_text.text = 'EVACUATION BASE  %.0f m · PRESS C AT PAD' % dist
            return
    rescue_arrow.color = color.lime
    if candidates:
        target = min(candidates, key=lambda q: math.hypot(pos[0] - q['x'], pos[2] - q['z']))
        dist = math.hypot(pos[0] - target['x'], pos[2] - target['z'])
        rel = (math.degrees(math.atan2(target['x'] - pos[0], target['z'] - pos[2])) - heading + 180) % 360 - 180
        rescue_arrow.enabled = True
        rescue_arrow.rotation_z = rel
        assist = ' · GROUND TEAM' if target.get('ground_assisted') else ''
        rescue_arrow_text.text = 'SURVIVOR SIGNAL  %.0f m%s' % (dist, assist)
    elif aboard > 0:
        base = rescue_state.get('evac_base')
        if base:
            bx, bz, _ = base
            dist = math.hypot(pos[0] - bx, pos[2] - bz)
            rel = (math.degrees(math.atan2(bx - pos[0], bz - pos[2])) - heading + 180) % 360 - 180
            rescue_arrow.enabled = True
            rescue_arrow.color = color.cyan
            rescue_arrow.rotation_z = rel
            rescue_arrow_text.text = 'RETURN TO EVACUATION BASE  %.0f m' % dist
    else:
        rescue_arrow.enabled = False
        rescue_arrow_text.text = 'NO SURVIVOR SIGNAL LOCATED'


# ---------------- the autopilot ----------------
_ai_target, _ai_hold = None, 0.0


def _nav_distance_to(point):
    return math.hypot(float(point[0]) - float(pos[0]), float(point[2]) - float(pos[2]))


def _nav_bearing_to(point):
    return math.degrees(math.atan2(float(point[0]) - float(pos[0]),
                                   float(point[2]) - float(pos[2]))) % 360.0


def _nav_start_circuit():
    """Create a bounded four-leg survey circuit in the current map."""
    if current is None:
        return False
    hr = math.radians(float(heading))
    fx, fz = math.sin(hr), math.cos(hr)
    rx, rz = math.cos(hr), -math.sin(hr)
    # Compact legs stay inside the usual 16–40 km map footprint.
    offsets = [(0, 3200), (2600, 3200), (2600, 0), (0, 0)]
    points = []
    for side, forward in offsets:
        x = clamp(float(pos[0]) + fx * forward + rx * side, -current.half * 0.78, current.half * 0.78)
        z = clamp(float(pos[2]) + fz * forward + rz * side, -current.half * 0.78, current.half * 0.78)
        y = current.ground(x, z) + 900.0
        points.append((x, y, z))
    nav_state.update({'active': True, 'waypoints': points, 'index': 0})
    return True


def _nav_append_waypoint():
    """Append a safe terrain-clear waypoint ahead of the current aircraft."""
    if current is None:
        return False
    hr = math.radians(float(heading))
    x = clamp(float(pos[0]) + math.sin(hr) * 3500.0, -current.half * 0.82, current.half * 0.82)
    z = clamp(float(pos[2]) + math.cos(hr) * 3500.0, -current.half * 0.82, current.half * 0.82)
    y = current.ground(x, z) + 1000.0
    nav_state['waypoints'].append((x, y, z))
    if not nav_state['active']:
        nav_state['active'] = True
        nav_state['index'] = len(nav_state['waypoints']) - 1
    return True


def _nav_current_target():
    """Advance reached waypoints and return the active target, or None."""
    if not nav_state.get('active'):
        return None
    points = nav_state.get('waypoints', [])
    idx = int(nav_state.get('index', 0))
    while idx < len(points) and _nav_distance_to(points[idx]) <= float(nav_state.get('arrive_radius_m', 420.0)):
        idx += 1
    nav_state['index'] = idx
    if idx >= len(points):
        nav_state['active'] = False
        message.text, message.color = 'AUTONAV ROUTE COMPLETE', color.lime
        objective['msg_until'] = monotonic() + 3.0
        return None
    return points[idx]


def ai_flight_commands(dt):
    """Terrain-aware game autopilot with optional waypoint route following."""
    global _ai_target, _ai_hold
    W = current
    look = max(1800.0, speed * 18.0)
    margin = PF['hit_r'] + 8.0
    nav_target = _nav_current_target()
    goal = nav_target is not None or objective['entity'] is not None
    if nav_target is not None:
        desired = _nav_bearing_to(nav_target)
    else:
        desired = math.degrees(math.atan2(objective['x'] - pos[0], objective['z'] - pos[2])) if goal else heading

    def safety(hd):
        """0..1 (1 = wide open): ground and obstacles along this heading, with wing margin."""
        worst, a = 1.0, math.radians(hd)
        sx, sz = math.sin(a), math.cos(a)
        climb = speed * 0.22
        for f in (0.10, 0.20, 0.32, 0.46, 0.62, 0.80, 1.0):
            d = look * f
            for lat in (-margin * 2, 0.0, margin * 2):
                x, z = pos[0] + sx * d + sz * lat, pos[2] + sz * d - sx * lat
                gnd = W.ground(x, z)
                reach = pos[1] + climb * (d / max(speed, 30.0)) * 0.6
                need = gnd + 160.0
                if need > reach:
                    worst = min(worst, 1.0 - clamp((need - reach) / 500.0, 0, 1))
                if pos[1] - gnd < 300 and W.hit(x, max(pos[1] - 60, gnd + 5), z, margin):
                    worst = min(worst, 0.05)
        return worst

    now = clock
    if _ai_target is None or now >= _ai_hold:
        best = None
        for off in (0, 10, -10, 22, -22, 36, -36, 55, -55, 85, -85, 120, -120):
            hd = heading + off
            s = safety(hd)
            diff = abs((hd - desired + 180) % 360 - 180)
            score = s * 100.0 - abs(off) * 0.10 - diff * 0.28
            if best is None or score > best[0]:
                best = (score, hd)
        _ai_target, _ai_hold = best[1], now + 1.4
    err = (_ai_target - heading + 180) % 360 - 180
    bank_t = clamp(err * 1.3, -PF['max_bank'] * 0.75, PF['max_bank'] * 0.75)
    a = math.radians(_ai_target)
    ahead = max(W.ground(pos[0] + math.sin(a) * look * f, pos[2] + math.cos(a) * look * f) for f in (0.15, 0.3, 0.5, 0.75, 1.0))
    here = W.ground(pos[0], pos[2])
    target_alt = max(here + 230.0, ahead + 200.0)
    if nav_target is not None:
        target_alt = max(target_alt, float(nav_target[1]))
    pitch_t = clamp((target_alt - pos[1]) * 0.10, -12.0, PF['max_pitch'] * 0.55)
    cruise = PF['min'] + 0.62 * (PF['max'] - PF['min'])
    need = clamp((cruise - PF['min'] + pitch * PF['pitch_speed']) / (PF['max'] - PF['min']), 0, 1)
    return pitch_t / PF['max_pitch'], bank_t / PF['max_bank'], throttle + (need - throttle) * min(1.0, 2.0 * dt)


# ---------------- the X-ray dashboard in the browser ----------------
DASHBOARD_DIR = os.path.dirname(os.path.abspath(__file__))
# Keep frequently replaced telemetry out of Downloads/OneDrive/project folders.
# Windows sync/preview processes can lock files there and deny os.replace().
def _telemetry_storage_path():
    roots = [os.environ.get('LOCALAPPDATA'), os.path.join(os.path.expanduser('~'), '.local', 'share'), os.environ.get('TEMP')]
    for root in roots:
        if not root:
            continue
        folder = os.path.join(root, 'SmartAircraft')
        try:
            os.makedirs(folder, exist_ok=True)
            probe = os.path.join(folder, '.write_test')
            with open(probe, 'w', encoding='utf-8') as f:
                f.write('ok')
            os.remove(probe)
            return os.path.join(folder, 'telemetry.json')
        except OSError:
            continue
    return None


TELEMETRY_FILE = _telemetry_storage_path()
DASHBOARD_PORT = 8765
_dash_last, _dash_track, _dash_server, _dashboard_command = 0.0, [], None, None
_telemetry_write_error_logged = False


# =====================================================================
#  WEATHER: clear, cloudy, overcast, rain, thunderstorm, snow, fog (press G)
# =====================================================================
WEATHER = {
    'clear':    dict(label='Clear', cover=1.0, cshade=1.00, fog=1.0, light=1.00, sky=(1.0, 1.0, 1.0), rain=0.0, snow=0.0, wind=3.0, turb=0.00, storm=False),
    'cloudy':   dict(label='Partly cloudy', cover=1.9, cshade=0.97, fog=1.1, light=0.96, sky=(0.96, 0.97, 1.0), rain=0.0, snow=0.0, wind=7.0, turb=0.12, storm=False),
    'overcast': dict(label='Overcast', cover=3.0, cshade=0.78, fog=1.5, light=0.80, sky=(0.74, 0.77, 0.82), rain=0.0, snow=0.0, wind=10.0, turb=0.25, storm=False),
    'rain':     dict(label='Rain', cover=3.0, cshade=0.62, fog=2.6, light=0.70, sky=(0.60, 0.64, 0.70), rain=1.0, snow=0.0, wind=13.0, turb=0.45, storm=False),
    'storm':    dict(label='Thunderstorm', cover=3.0, cshade=0.42, fog=3.2, light=0.55, sky=(0.42, 0.45, 0.52), rain=1.5, snow=0.0, wind=24.0, turb=1.00, storm=True),
    'snow':     dict(label='Snowfall', cover=3.0, cshade=0.86, fog=3.5, light=0.86, sky=(0.80, 0.82, 0.88), rain=0.0, snow=1.0, wind=9.0, turb=0.30, storm=False),
    'fog':      dict(label='Dense fog', cover=1.0, cshade=0.90, fog=9.0, light=0.92, sky=(0.86, 0.87, 0.89), rain=0.0, snow=0.0, wind=2.0, turb=0.05, storm=False),
}
WEATHER_ORDER = ['clear', 'cloudy', 'overcast', 'rain', 'storm', 'snow', 'fog']


def make_precip_textures():
    rain = Image.new('RGBA', (128, 256), (0, 0, 0, 0))
    snow = Image.new('RGBA', (128, 128), (0, 0, 0, 0))
    rp, sp = rain.load(), snow.load()
    r = random.Random(17)
    for _ in range(80):                                  # rain streaks
        x, y, ln, br = r.randrange(128), r.randrange(256), r.randrange(18, 64), r.uniform(0.5, 1.0)
        for k in range(ln):
            a = int(255 * br * (0.15 + 0.85 * k / ln))
            rp[x, (y + k) % 256] = (205, 220, 240, a)
    for _ in range(90):                                  # snow flakes (soft dots)
        cx, cy, rad = r.randrange(128), r.randrange(128), r.uniform(1.2, 3.0)
        for dx in range(-3, 4):
            for dy in range(-3, 4):
                d = math.hypot(dx, dy)
                if d < rad + 0.5:
                    sp[(cx + dx) % 128, (cy + dy) % 128] = (255, 255, 255, int(255 * clamp(1.0 - d / (rad + 0.5), 0, 1)))
    out = []
    for img in (rain, snow):
        t = Texture(img)
        try:
            t.filtering = 'bilinear'
        except Exception:
            pass
        out.append(t)
    return out


def make_tube(radius, length, segs, urep, vrep):
    verts, cols, uvs, tris = [], [], [], []
    for i in range(2):
        for k in range(segs + 1):
            a = 2 * math.pi * k / segs
            verts.append(Vec3(radius * math.cos(a), radius * math.sin(a), -length / 2 + length * i))
            cols.append(Color(1, 1, 1, 1))
            uvs.append(Vec2(k / segs * urep, i * vrep))
    for k in range(segs):
        a, b = k, k + 1
        tris += [(a, b, b + segs + 1), (a, b + segs + 1, a + segs + 1)]
    return Mesh(vertices=verts, triangles=tris, colors=cols, uvs=uvs)


class WeatherSystem:
    TUBES = ((5.0, 6, 3, 0.55), (14.0, 8, 4, 0.42), (34.0, 10, 5, 0.32))      # radius, around, along, alpha

    def __init__(self):
        self.name, self.cfg = 'clear', WEATHER['clear']
        self.tex, self.tubes, self.offs = None, [], [0.0] * 3
        self.wx = self.wz = 0.0
        self.wind_dir, self.wind_speed = 0.0, 3.0
        self.flash, self.timer, self.bolt, self.bolt_t, self.thunder = 0.0, 6.0, None, 0.0, []
        self.light = 1.0
        self.gust = dict(dp=0.0, db=0.0, dvs=0.0, shake=0.0)
        self._rng = random.Random(5)

    @property
    def label(self):
        return self.cfg['label']

    def cycle(self, step=1):
        self.set(WEATHER_ORDER[(WEATHER_ORDER.index(self.name) + step) % len(WEATHER_ORDER)])

    def set(self, name):
        self.name, self.cfg = name, WEATHER[name]
        self.apply()

    def _ensure_tubes(self):
        if self.tubes:
            return
        self.tex = make_precip_textures()
        for rad, ur, vr, al in self.TUBES:
            e = make_entity(None, make_tube(rad, 120.0, 24, ur, vr), texture=self.tex[0], transparent=True, nofog=True, unlit=True)
            e.setDepthWrite(False)
            e.enabled = False
            self.tubes.append(e)

    def apply(self):
        """Push the current weather onto the active world: haze, sky, clouds, light, wind, precipitation."""
        if current is None or current.key not in worlds:
            return
        cfg, W, d = self.cfg, current, worlds[current.key]
        k = clamp((cfg['fog'] - 1.0) / 5.0, 0.0, 0.85)
        col = mix(W.haze, mulc((0.64, 0.66, 0.70), cfg['light']), k)
        fog = d.get('fog')
        if fog is not None:
            try:
                fog.setColor(col[0], col[1], col[2])
                fog.setExpDensity(W.fog_density * cfg['fog'])
            except Exception:
                pass
        window.color = Color(col[0], col[1], col[2], 1)
        d['sky'].setColorScale(cfg['sky'][0], cfg['sky'][1], cfg['sky'][2], 1)
        drop = 900.0 if cfg['storm'] else (400.0 if (cfg['rain'] or cfg['snow']) else 0.0)
        d['clouds'].reset(cfg['cover'], drop)
        cs = cfg['cshade']
        d['clouds'].root.setColorScale(cs, cs, cs * 1.03, 1)
        self.light = cfg['light']
        terrain.root.setColorScale(self.light, self.light, self.light, 1)
        self.wind_dir = (hrand(W.seed, 3, 91) * 360.0 + WEATHER_ORDER.index(self.name) * 37.0) % 360.0
        self.wind_speed = cfg['wind']
        a = math.radians(self.wind_dir)
        self.wx, self.wz = math.sin(a) * self.wind_speed, math.cos(a) * self.wind_speed
        self._ensure_tubes()
        for e, (rad, ur, vr, al) in zip(self.tubes, self.TUBES):
            e.texture = self.tex[0] if cfg['rain'] > 0 else self.tex[1]
        if rain_sfx is not None:
            rain_sfx.setVolume(0.0)
        sensor_apply = globals().get('apply_sensor_visuals')
        if callable(sensor_apply):
            sensor_apply()

    def _bolt(self, bx, bz, ground, top):
        mb = MeshBuilder()
        pts, n = [], 14
        for i in range(n + 1):
            f = i / n
            pts.append((bx + self._rng.uniform(-1, 1) * 90 * (1 - f * 0.8), top + (ground - top) * f, bz + self._rng.uniform(-1, 1) * 90 * (1 - f * 0.8)))
        for (x0, y0, z0), (x1, y1, z1) in zip(pts, pts[1:]):
            for dx, dz in ((9, 0), (0, 9)):
                mb.raw([(x0 - dx, y0, z0 - dz), (x0 + dx, y0, z0 + dz), (x1 + dx, y1, z1 + dz), (x1 - dx, y1, z1 - dz)], [(0.92, 0.95, 1.0, 1.0)] * 4, [(0, 1, 2), (0, 2, 3)])
        return mb.build(None, unlit=True, nofog=True)

    def update(self, dt, flying, hangar):
        cfg = self.cfg
        # ---- rain / snow streaks around the camera, aligned with the air flowing past the plane ----
        amount = max(cfg['rain'], cfg['snow'])
        show = amount > 0 and not hangar and current is not None
        if self.tubes:
            hr, pr = math.radians(heading), math.radians(pitch)
            vx, vy, vz = math.sin(hr) * math.cos(pr) * speed, math.sin(pr) * speed, math.cos(hr) * math.cos(pr) * speed
            fall = 9.0 if cfg['rain'] > 0 else 1.8
            ax, ay, az = vx, vy + fall, vz
            ln = math.sqrt(ax * ax + ay * ay + az * az) or 1.0
            for i, (e, (rad, ur, vr, al)) in enumerate(zip(self.tubes, self.TUBES)):
                e.enabled = show
                if not show:
                    continue
                e.position = camera.world_position
                e.rotation_y = math.degrees(math.atan2(ax, az))
                e.rotation_x = -math.degrees(math.asin(clamp(ay / ln, -1, 1)))
                e.setColorScale(1, 1, 1, clamp(al * min(amount, 1.2), 0, 0.8))
                self.offs[i] += dt * ln / (120.0 / vr) * (1.0 + 0.2 * i)
                try:
                    e.setTexOffset(TextureStage.getDefault(), 0.0, self.offs[i])
                except Exception:
                    pass
        if rain_sfx is not None:
            rain_sfx.setVolume(0.5 * min(1.0, amount) if (amount > 0 and cfg['rain'] > 0) else 0.0)
        # ---- lightning and thunder ----
        if cfg['storm'] and flying and current is not None:
            self.timer -= dt
            if self.timer <= 0:
                self.timer = self._rng.uniform(5.0, 13.0)
                a = math.radians(heading + self._rng.uniform(-70, 70))
                dist = self._rng.uniform(1800.0, 7000.0)
                bx, bz = pos[0] + math.sin(a) * dist, pos[2] + math.cos(a) * dist
                g = current.ground(bx, bz)
                if self.bolt is not None:
                    destroy(self.bolt)
                self.bolt, self.bolt_t, self.flash = self._bolt(bx, bz, g, max(g + 400.0, current.cloud_alt - 900.0)), 0.28, 1.0
                self.thunder.append((clock + dist / 343.0, dist))
        if self.bolt is not None:
            self.bolt_t -= dt
            if self.bolt_t <= 0:
                destroy(self.bolt)
                self.bolt = None
        if self.flash > 0:
            self.flash = max(0.0, self.flash - dt * 4.5)
            if terrain is not None:
                k = self.light * (1.0 + 1.1 * self.flash)
                terrain.root.setColorScale(k, k, k * 1.05, 1)
            ov = globals().get('flash_overlay')
            if ov is not None:
                ov.color = Color(0.85, 0.9, 1.0, 0.30 * self.flash)
        for item in list(self.thunder):
            if clock >= item[0]:
                self.thunder.remove(item)
                if thunder_sfx is not None:
                    thunder_sfx.setVolume(clamp(1.0 - item[1] / 9000.0, 0.25, 1.0))
                    thunder_sfx.play()
        # ---- turbulence ----
        if flying:
            I = cfg['turb'] * PF.get('gust', 1.0)
            if I > 0:
                t = clock
                self.gust = dict(dp=(value_noise(t * 0.55, 3.1, 301) - 0.5) * 12.0 * I, db=(value_noise(t * 0.8, 7.7, 302) - 0.5) * 28.0 * I,
                                 dvs=(value_noise(t * 0.4, 1.3, 303) - 0.5) * 18.0 * I, shake=I * 0.35 * (0.3 + speed / 200.0))
            else:
                self.gust = dict(dp=0.0, db=0.0, dvs=0.0, shake=0.0)
        return self.gust

    def hud_line(self):
        frm = (self.wind_dir + 180.0) % 360.0
        return f"{self.label}   wind {self.wind_speed:.0f} m/s from {frm:03.0f}"


weather = WeatherSystem()


# =====================================================================
#  SPECIAL FLIGHT MODELS: helicopter (hover, reverse, land), hot-air balloon (wind drift, burner), glider thermals
# =====================================================================
last_vs = 0.0                 # vertical speed of helicopter / balloon (m/s)
bal_v = [0.0, 0.0]            # balloon ground velocity (it travels with the wind)


def reset_special():
    global last_vs, bal_v, speed, throttle
    last_vs = 0.0
    bal_v = [weather.wx, weather.wz]
    mode = PF.get('mode', 'plane')
    if mode == 'heli':
        speed, throttle = 0.0, 0.5
    elif mode == 'balloon':
        speed, throttle = math.hypot(*bal_v), 0.47


def thermal_lift(x, z):
    """Rising warm air over land (m/s): the glider's fuel."""
    if current is None:
        return 0.0
    if current.sea is not None and current.ground_true(x, z) < current.sea + 5:
        return 0.0
    return max(0.0, value_noise(x * 0.0006 + 40.0, z * 0.0006, 311) - 0.58) * 26.0


def special_flight(mode, dt, pitch_cmd, roll_cmd, gust):
    global pitch, bank, heading, speed, load_g, last_vs, bal_v
    if mode == 'heli':
        engine_power = 0.18 + 0.82 * (_aircraft_module_health('ENGINE') / 100.0)
        rotor_power = 0.22 + 0.78 * (_aircraft_module_health('MAIN ROTOR') / 100.0)
        control_power = 0.28 + 0.72 * (_aircraft_module_health('FLIGHT CONTROLS') / 100.0)
        tail_power = _aircraft_module_health('TAIL ROTOR') / 100.0
        speed += (clamp(pitch_cmd, -0.25, 1.0) * 55.0 * engine_power - speed) * (1 - math.exp(-0.9 * dt))
        pitch += (-clamp(pitch_cmd, -1, 1) * 14.0 - pitch) * (1 - math.exp(-PF['pitch_resp'] * control_power * dt))
        bank += (roll_cmd * 18.0 - bank) * (1 - math.exp(-PF['roll_resp'] * control_power * dt))
        heading += (roll_cmd * 48.0 + (1.0 - tail_power) * 12.0) * dt
        last_vs += ((throttle - 0.5) * 28.0 * rotor_power * engine_power - last_vs) * (1 - math.exp(-1.6 * dt))
        hr = math.radians(heading)
        pos[0] += (math.sin(hr) * speed + weather.wx) * dt
        pos[2] += (math.cos(hr) * speed + weather.wz) * dt
        pos[1] += (last_vs + gust['dvs']) * dt
    else:                                                                                                   # balloon
        envelope_h = _aircraft_module_health('ENVELOPE') / 100.0
        burner_h = _aircraft_module_health('BURNER') / 100.0
        controls_h = _aircraft_module_health('CONTROL LINES') / 100.0
        leak_sink = (1.0 - envelope_h) * 3.0
        last_vs += (((throttle - 0.47) * 14.0 * burner_h - leak_sink) - last_vs) * (1 - math.exp(-0.5 * dt))
        k = 1 - math.exp(-0.35 * dt)
        bal_v[0] += (weather.wx - bal_v[0]) * k
        bal_v[1] += (weather.wz - bal_v[1]) * k
        heading += roll_cmd * 25.0 * controls_h * dt
        pitch += (0.0 - pitch) * (1 - math.exp(-2 * dt))
        bank += (0.0 - bank) * (1 - math.exp(-2 * dt))
        pos[0] += bal_v[0] * dt
        pos[2] += bal_v[1] * dt
        pos[1] += (last_vs + gust['dvs'] * 0.4) * dt
        speed = math.hypot(*bal_v)
    load_g = 1.0 + abs(bank) / 90.0


def ai_heli_commands(dt):
    """Helicopter autopilot: climb over what is ahead, turn toward the objective, cruise."""
    W = current
    goal = objective['entity'] is not None
    desired = math.degrees(math.atan2(objective['x'] - pos[0], objective['z'] - pos[2])) if goal else heading
    err = (desired - heading + 180) % 360 - 180
    a = math.radians(heading)
    ahead = max(W.ground(pos[0] + math.sin(a) * d, pos[2] + math.cos(a) * d) for d in (100, 250, 450, 700, 1000))
    alt_t = max(W.ground(pos[0], pos[2]) + 170.0, ahead + 150.0)
    if any(W.hit(pos[0] + math.sin(a) * d, pos[1], pos[2] + math.cos(a) * d, 12.0) for d in (80, 160, 280)):
        alt_t = pos[1] + 220.0
    thr = 0.5 + clamp((alt_t - pos[1]) * 0.02 - last_vs * 0.09, -0.45, 0.45)
    need = ahead + 120.0 - pos[1]                       # terrain rising ahead: slow down and climb first
    fwd = 0.75 if need < 30 else (0.35 if need < 120 else 0.05)
    return (fwd if abs(err) < 40 else min(fwd, 0.1)), clamp(err / 35.0, -1, 1), thr


# ---------------- interactive browser map picker ----------------
_MAP_PICKER_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Smart Aircraft - World & City Selector</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"
      integrity="sha256-p4NxAoJBhIIN+hmNHrzRCf9tD/miZyoHS5obTRR9BMY=" crossorigin="">
<style>
:root{color-scheme:dark;font-family:Segoe UI,Arial,sans-serif;background:#101923;color:#eaf2f8}
*{box-sizing:border-box}body{margin:0;min-height:100vh;display:flex;flex-direction:column}
header{padding:14px 18px;background:#172635;border-bottom:1px solid #334a5d;display:flex;gap:14px;align-items:center;flex-wrap:wrap}
header h1{font-size:18px;margin:0;font-weight:650}header p{margin:3px 0 0;color:#b6c8d6;font-size:12px}
main{display:grid;grid-template-columns:minmax(260px,320px) 1fr;gap:0;flex:1;min-height:540px}
aside{padding:18px;background:#13212e;border-right:1px solid #334a5d;display:flex;flex-direction:column;gap:13px}
#map{height:calc(100vh - 70px);min-height:540px;background:#d7e1e8}
label{display:block;font-size:12px;color:#b9cbd8;margin-bottom:6px}input,select{width:100%;padding:10px;border:1px solid #40596d;border-radius:7px;background:#0e1923;color:#edf5fb;font-size:14px}
button{border:0;border-radius:8px;padding:12px 14px;background:#1984c5;color:white;font-weight:700;font-size:14px;cursor:pointer}
button:disabled{opacity:.45;cursor:not-allowed}.hint{font-size:12px;line-height:1.45;color:#a9bdcc}.readout{font-size:13px;line-height:1.6;background:#0d1924;border:1px solid #30485b;border-radius:8px;padding:10px;min-height:76px;word-break:break-word}
.status{font-size:12px;line-height:1.45;min-height:32px;color:#8fd6a2}.status.error{color:#ff9c9c}.attribution{font-size:11px;color:#9eb1bf}
@media(max-width:760px){main{grid-template-columns:1fr;grid-template-rows:auto 1fr}aside{border-right:0;border-bottom:1px solid #334a5d}#map{height:58vh;min-height:380px}}
</style>
</head>
<body>
<header><div><h1>SMART AIRCRAFT · WORLD & CITY SELECTOR</h1><p>Search for a city or click the map, then choose terrain or a real 3D city.</p></div></header>
<main>
<aside>
  <div><label for="worldType">World type</label><select id="worldType">
    <option value="terrain" selected>Real terrain only</option>
    <option value="city">3D city with real buildings</option>
  </select></div>
  <section id="citySearchPanel" style="display:none">
    <label for="quickCity">Popular city shortcuts</label>
    <div style="display:flex;gap:7px"><select id="quickCity">
      <option value="Delhi, India" selected>Delhi, India</option>
      <option value="Mumbai, India">Mumbai, India</option>
      <option value="Bengaluru, India">Bengaluru, India</option>
      <option value="Chennai, India">Chennai, India</option>
      <option value="Kolkata, India">Kolkata, India</option>
      <option value="Hyderabad, India">Hyderabad, India</option>
      <option value="Pune, India">Pune, India</option>
      <option value="Jaipur, India">Jaipur, India</option>
      <option value="New York, USA">New York, USA</option>
      <option value="London, UK">London, UK</option>
      <option value="Tokyo, Japan">Tokyo, Japan</option>
      <option value="Singapore">Singapore</option>
      <option value="Paris, France">Paris, France</option>
      <option value="Dubai, UAE">Dubai, UAE</option>
    </select><button id="useQuickCity" type="button" style="white-space:nowrap;padding:9px 11px">SELECT</button></div>
    <label for="cityQuery" style="margin-top:8px">Or search any city</label>
    <div style="display:flex;gap:7px"><input id="cityQuery" maxlength="100" value="Delhi, India" placeholder="e.g. Mumbai, India"><button id="searchCity" type="button" style="white-space:nowrap;padding:9px 11px">SEARCH</button></div>
    <label for="cityResults" style="margin-top:8px">Search results</label>
    <select id="cityResults" size="3" style="height:auto;min-height:78px"><option value="">Search for a city above</option></select>
    <div class="hint">Search is manual (no autocomplete). Choose a result, then click the map to refine the city centre.</div>
  </section>
  <div><label for="placeName">World / city name</label><input id="placeName" maxlength="64" value="Custom map" placeholder="e.g. Mumbai, India"></div>
  <div><label for="radius">Half-width of generated area</label><select id="radius"></select></div>
  <div id="biomePanel"><label for="biome">Terrain appearance</label><select id="biome">
    <option value="temperate" selected>Temperate</option><option value="alpine">Alpine</option><option value="himalaya">Himalaya</option><option value="desert">Desert</option><option value="tropical">Tropical</option><option value="arctic">Arctic</option><option value="volcanic">Volcanic</option><option value="mediterranean">Mediterranean</option><option value="savanna">Savanna</option>
  </select></div>
  <div id="cityDetailPanel" style="display:none"><label for="cityDetail">Building detail</label><select id="cityDetail">
    <option value="LOW">Low — best performance</option><option value="MEDIUM">Medium</option><option value="HIGH">High</option><option value="ULTRA" selected>Ultra — most geometry</option>
  </select><div class="hint">Ultra uses the densest available building geometry. Source heights are used when available; missing heights remain estimates.</div></div>
  <div class="readout" id="readout">No location selected yet.<br>Search for a city or click anywhere on the map.</div>
  <button id="useLocation" disabled>GENERATE WORLD IN GAME</button>
  <div class="status" id="status">Choose a world type, select a location and send it to Smart Aircraft.</div>
  <div class="hint" id="worldHint">Terrain mode downloads elevation and mapped water data.</div>
  <div class="hint">City footprints and road geometry come from Overture Maps. City downloads can be large; start with a 2–3 km half-width. Building height coverage varies.</div>
  <div class="attribution">Map tiles and geocoding © OpenStreetMap contributors · ODbL. Building and road data © Overture Maps Foundation and contributors.</div>
</aside>
<div id="map" aria-label="Interactive map"></div>
</main>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"
        integrity="sha256-20nQCchB9co0qIjJZRGuk2/Z9VM+kNiyxNV1lvTlZBo=" crossorigin=""></script>
<script>
const map = L.map('map', {worldCopyJump:true}).setView([28.6139,77.2090], 11);
L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
  maxZoom:19, attribution:'© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap contributors</a>'
}).addTo(map);
let marker=null, area=null, selected=null, selectedCity=null, cityResults=[];
const radiusEl=document.getElementById('radius');
const readout=document.getElementById('readout');
const statusEl=document.getElementById('status');
const useBtn=document.getElementById('useLocation');
const worldTypeEl=document.getElementById('worldType');
const citySearchPanel=document.getElementById('citySearchPanel');
const cityDetailPanel=document.getElementById('cityDetailPanel');
const biomePanel=document.getElementById('biomePanel');
const cityResultsEl=document.getElementById('cityResults');
function escapeHtml(value){return String(value).replace(/[&<>"']/g,ch=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]));}
function cityMode(){return worldTypeEl.value==='city';}
function rebuildRadiusOptions(){
  const vals=cityMode()?[1,2,3,4,5,6]:[5,10,15,20,30,40];
  const previous=Number(radiusEl.value);
  radiusEl.innerHTML='';
  vals.forEach(v=>{const o=document.createElement('option');o.value=String(v);o.textContent=cityMode()?`${v} km half-width (${2*v} × ${2*v} km city)`:`${v} km half-width (${2*v} × ${2*v} km terrain)`;radiusEl.appendChild(o);});
  radiusEl.value=String(vals.includes(previous)?previous:(cityMode()?3:20));
}
function updateMode(){
  const city=cityMode();citySearchPanel.style.display=city?'block':'none';cityDetailPanel.style.display=city?'block':'none';biomePanel.style.display=city?'none':'block';
  document.getElementById('worldHint').textContent=city?'Search a city name or click the map. Building footprints, roads and real elevation are loaded separately.':'Terrain mode downloads elevation and mapped water data.';
  useBtn.textContent=city?'GENERATE 3D CITY IN GAME':'GENERATE TERRAIN IN GAME';rebuildRadiusOptions();updateArea();
}
function updateArea(){
  if(!selected) return;
  const r=Number(radiusEl.value), lat=selected.lat, lon=selected.lon;
  const dLat=r/111.32,dLon=r/(111.32*Math.max(0.05,Math.cos(lat*Math.PI/180)));
  const south=Math.max(-85.0511,lat-dLat),north=Math.min(85.0511,lat+dLat),west=lon-dLon,east=lon+dLon;
  const bounds=[[south,west],[north,east]];
  if(area) area.setBounds(bounds); else area=L.rectangle(bounds,{color:cityMode()?'#5ad7ff':'#ffcc55',weight:2,fillColor:cityMode()?'#38aee8':'#f5bd46',fillOpacity:0.12,dashArray:'7 5'}).addTo(map);
  area.setStyle({color:cityMode()?'#5ad7ff':'#ffcc55',fillColor:cityMode()?'#38aee8':'#f5bd46'});
  readout.innerHTML='<b>'+ (cityMode()?'3D city centre':'Selected terrain centre') +'</b><br>'+(selectedCity?escapeHtml(selectedCity)+'<br>':'')+'Latitude: '+lat.toFixed(6)+'<br>Longitude: '+lon.toFixed(6)+'<br>Half-width: '+r+' km<br>Footprint: '+(2*r)+' × '+(2*r)+' km';
}
map.on('click',function(e){
  selected={lat:e.latlng.lat,lon:e.latlng.lng};
  if(marker) marker.setLatLng(e.latlng); else marker=L.marker(e.latlng).addTo(map);
  useBtn.disabled=false;updateArea();statusEl.textContent='Centre selected. Click again to refine the centre.';statusEl.classList.remove('error');
});
radiusEl.addEventListener('change',updateArea);worldTypeEl.addEventListener('change',updateMode);
document.getElementById('useQuickCity').addEventListener('click',()=>{
  document.getElementById('cityQuery').value=document.getElementById('quickCity').value;
  document.getElementById('searchCity').click();
});
document.getElementById('searchCity').addEventListener('click',async()=>{
  const q=document.getElementById('cityQuery').value.trim();if(!q)return;
  const btn=document.getElementById('searchCity');btn.disabled=true;statusEl.textContent='Searching for city…';statusEl.classList.remove('error');
  try{
    const response=await fetch('/geocode',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({query:q})});
    const result=await response.json();if(!response.ok||!result.ok)throw new Error(result.error||'No city results.');
    cityResults=result.results||[];cityResultsEl.innerHTML='';
    if(!cityResults.length){const o=document.createElement('option');o.textContent='No city found — click the map instead';o.value='';cityResultsEl.appendChild(o);}
    cityResults.forEach((item,i)=>{const o=document.createElement('option');o.value=String(i);o.textContent=item.display_name;cityResultsEl.appendChild(o);});
    if(cityResults.length){cityResultsEl.selectedIndex=0;selectCityResult(0);statusEl.textContent='Choose a result or click the map to refine the centre.';}else statusEl.textContent='No matching city found. You can still click the map.';
  }catch(err){statusEl.textContent='City search failed: '+err.message+'. You can still click the map and enter a city name.';statusEl.classList.add('error');}
  finally{btn.disabled=false;}
});
function selectCityResult(i){
  const item=cityResults[i];if(!item)return;
  selected={lat:Number(item.lat),lon:Number(item.lon)};selectedCity=item.display_name;document.getElementById('placeName').value=item.name||item.display_name.split(',')[0];
  const ll=[selected.lat,selected.lon];if(marker)marker.setLatLng(ll);else marker=L.marker(ll).addTo(map);map.setView(ll,13);useBtn.disabled=false;updateArea();
}
cityResultsEl.addEventListener('change',()=>selectCityResult(Number(cityResultsEl.value)));
useBtn.addEventListener('click',async function(){
  if(!selected)return;useBtn.disabled=true;statusEl.textContent='Sending selection to Smart Aircraft…';statusEl.classList.remove('error');
  const r=Number(radiusEl.value);const typedName=document.getElementById('placeName').value.trim();
  const payload={world_type:worldTypeEl.value,lat:selected.lat,lon:selected.lon,half_km:r,biome:document.getElementById('biome').value,name:typedName||selectedCity||'Selected location',city_detail:document.getElementById('cityDetail').value};
  try{const response=await fetch('/select',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});const result=await response.json();if(!response.ok||!result.ok)throw new Error(result.error||'The game did not accept this location.');statusEl.textContent=cityMode()?'City sent. Return to Smart Aircraft; elevation, building footprints and roads are loading.':'Location sent. Return to Smart Aircraft; terrain generation will start.';}
  catch(err){statusEl.textContent='Could not contact the game: '+err.message;statusEl.classList.add('error');useBtn.disabled=false;}
});
const pickerParams=new URLSearchParams(window.location.search);
if(pickerParams.get('world')==='city') worldTypeEl.value='city';
updateMode();
</script>
</body>
</html>"""


def start_map_picker(city_mode=False):
    """Open the local map picker, optionally opening directly in 3D-city selection mode."""
    global _map_picker_server
    if _map_picker_server is None:
        class MapPickerHandler(http.server.BaseHTTPRequestHandler):
            def _reply(self, status, payload, content_type='application/json; charset=utf-8'):
                body = payload if isinstance(payload, bytes) else payload.encode('utf-8')
                self.send_response(status)
                self.send_header('Content-Type', content_type)
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                route = self.path.split('?', 1)[0]
                if route in ('/', '/index.html'):
                    self._reply(200, _MAP_PICKER_HTML, 'text/html; charset=utf-8')
                elif route == '/favicon.ico':
                    self._reply(204, b'', 'image/x-icon')
                else:
                    self._reply(404, '{"ok":false,"error":"Not found"}')

            def do_POST(self):
                global _map_selection, _city_geocode_last_request
                try:
                    length = int(self.headers.get('Content-Length', '0'))
                    if length <= 0 or length > 16384:
                        raise ValueError('Invalid request size.')
                    payload = json.loads(self.rfile.read(length).decode('utf-8'))

                    if self.path == '/geocode':
                        query = str(payload.get('query', '')).strip()[:100]
                        if len(query) < 2:
                            raise ValueError('Enter a city name and country.')
                        cache_key = query.casefold()
                        if cache_key in _city_geocode_cache:
                            self._reply(200, json.dumps({'ok': True, 'results': _city_geocode_cache[cache_key], 'cached': True}))
                            return
                        # Nominatim is a limited public service: explicit search only,
                        # one request/second, identifiable User-Agent, and cached results.
                        with _city_geocode_lock:
                            wait = 1.05 - (monotonic() - _city_geocode_last_request)
                            if wait > 0:
                                _sleep(wait)
                            params = urllib.parse.urlencode({'q': query, 'format': 'jsonv2', 'limit': 6, 'addressdetails': 1})
                            req = urllib.request.Request(
                                'https://nominatim.openstreetmap.org/search?' + params,
                                headers={'User-Agent': 'SmartAircraftCityPicker/1.0', 'Accept': 'application/json'})
                            _city_geocode_last_request = monotonic()
                            try:
                                with urllib.request.urlopen(req, timeout=15) as response:
                                    geocoded = json.loads(response.read().decode('utf-8'))
                            except Exception as exc:
                                raise ValueError('City search service unavailable: %s' % exc)
                        results = []
                        for item in geocoded if isinstance(geocoded, list) else []:
                            try:
                                lat_v, lon_v = float(item['lat']), float(item['lon'])
                            except Exception:
                                continue
                            address = item.get('address') or {}
                            city_name = (address.get('city') or address.get('town') or address.get('municipality')
                                         or address.get('village') or str(item.get('name') or query))
                            results.append({'lat': lat_v, 'lon': lon_v,
                                             'display_name': str(item.get('display_name') or query)[:220],
                                             'name': str(city_name)[:64]})
                        _city_geocode_cache[cache_key] = results
                        self._reply(200, json.dumps({'ok': True, 'results': results, 'cached': False}))
                        return

                    if self.path != '/select':
                        self._reply(404, '{"ok":false,"error":"Not found"}')
                        return
                    lat, lon = float(payload['lat']), float(payload['lon'])
                    half_km = float(payload.get('half_km', 20.0))
                    biome = str(payload.get('biome', 'temperate'))
                    name = str(payload.get('name', '')).strip()[:64] or 'Selected location'
                    world_type = str(payload.get('world_type', 'terrain')).lower()
                    detail = str(payload.get('city_detail', 'HIGH')).upper()
                    if world_type not in ('terrain', 'city'):
                        raise ValueError('Unknown world type.')
                    if not math.isfinite(lat) or not -85.0511 <= lat <= 85.0511:
                        raise ValueError('Latitude must be between -85.0511 and 85.0511 degrees.')
                    if not math.isfinite(lon) or not -180.0 <= lon <= 180.0:
                        raise ValueError('Longitude must be between -180 and 180 degrees.')
                    if world_type == 'city':
                        if not math.isfinite(half_km) or not 1.0 <= half_km <= 6.0:
                            raise ValueError('City half-width must be between 1 and 6 km. Start with 2–3 km for Ultra.')
                        if detail not in ('LOW', 'MEDIUM', 'HIGH', 'ULTRA'):
                            raise ValueError('Unknown city detail preset.')
                    else:
                        if not math.isfinite(half_km) or not 5.0 <= half_km <= 40.0:
                            raise ValueError('Terrain half-width must be between 5 and 40 km.')
                        if biome not in BIOMES:
                            raise ValueError('Unknown terrain appearance.')
                    selection = {'lat': lat, 'lon': lon, 'half_km': half_km,
                                 'biome': biome, 'name': name, 'world_type': world_type,
                                 'city_detail': detail}
                    with _map_selection_lock:
                        _map_selection = selection
                    self._reply(200, json.dumps({'ok': True}))
                except Exception as exc:
                    self._reply(400, json.dumps({'ok': False, 'error': str(exc)}))

            def log_message(self, *args):
                pass

        class ReusableThreadingTCPServer(socketserver.ThreadingTCPServer):
            allow_reuse_address = True
            daemon_threads = True

        try:
            _map_picker_server = ReusableThreadingTCPServer(('127.0.0.1', MAP_PICKER_PORT), MapPickerHandler)
            threading.Thread(target=_map_picker_server.serve_forever, daemon=True,
                             name='SmartAircraftMapPicker').start()        except OSError as exc:
            message.text = 'Could not start map picker: %s' % exc
            message.color = color.red
            print('Map picker server could not start:', exc)
            return

    url = 'http://127.0.0.1:%d/' % MAP_PICKER_PORT
    print('Terrain map picker:', url)
    try:
        opened = webbrowser.open(url, new=2)
        if not opened:
            message.text = 'Map picker URL: ' + url
            message.color = color.azure
    except Exception as exc:
        message.text = 'Open this map picker URL in your browser: ' + url
        message.color = color.azure
        print('Could not open browser automatically:', exc)


def consume_map_picker_selection():
    """Run on the Ursina main thread: add the clicked site and load real elevation."""
    global real_index, _map_selection
    if loading is not None:
        return False
    with _map_selection_lock:
        selection = _map_selection
        if selection is not None:
            _map_selection = None
    if selection is None:
        return False

    lat, lon = selection['lat'], selection['lon']
    radius = selection['half_km']
    if selection.get('world_type') == 'city':
        place = {'name': selection.get('name') or 'Selected city', 'lat': lat, 'lon': lon,
                 'half_km': radius, 'biome': 'temperate'}
        city_key = _register_city_world(place, selection.get('city_detail', 'HIGH'))
        spec = CITY_WORLD_SPECS[city_key]
        message.text = ('CITY SELECTED: %s\nArea: %.1f × %.1f km · %s detail\nPreparing elevation, buildings and roads...' %
                        (place['name'], radius * 2, radius * 2, spec['detail']))
        message.color = color.azure
        load_map(city_key)
        return True

    # Terrain-only selection continues through the original real-elevation flow.
    display_name = '%s (%.4f, %.4f)' % (selection['name'], lat, lon)
    place = {'name': display_name, 'lat': lat, 'lon': lon,
             'half_km': radius, 'biome': selection['biome']}
    REAL_PLACES.append(place)
    real_index = len(REAL_PLACES) - 1
    message.text = 'MAP LOCATION SELECTED: %s\nDownloading elevation and building terrain...' % display_name
    message.color = color.azure
    load_map('real:%d' % real_index)
    return True


def start_xray_dashboard():
    global _dashboard_server
    class QuietHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=DASHBOARD_DIR, **kwargs)
        def do_GET(self):
            if self.path.split('?', 1)[0] == '/telemetry.json':
                try:
                    if not TELEMETRY_FILE or not os.path.isfile(TELEMETRY_FILE):
                        body = b'{}'
                    else:
                        with open(TELEMETRY_FILE, 'rb') as f:
                            body = f.read()
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json; charset=utf-8')
                    self.send_header('Content-Length', str(len(body)))
                    self.send_header('Cache-Control', 'no-store')
                    self.end_headers()
                    self.wfile.write(body)
                except OSError:
                    self.send_error(503, 'Telemetry temporarily unavailable')
                return
            super().do_GET()
        def do_POST(self):
            global _dashboard_command
            if self.path != '/control':
                self.send_error(404); return
            try:
                length = int(self.headers.get('Content-Length', '0'))
                payload = json.loads(self.rfile.read(length) or b'{}')
                _dashboard_command = payload
                body = json.dumps({'ok': True}).encode()
                self.send_response(200); self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(body))); self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers(); self.wfile.write(body)
            except Exception:
                self.send_error(400)
        def log_message(self, *args):
            pass
    try:
        _dashboard_server = socketserver.ThreadingTCPServer(("127.0.0.1", DASHBOARD_PORT), QuietHandler)
        _dashboard_server.daemon_threads = True
        threading.Thread(target=_dashboard_server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{DASHBOARD_PORT}/dashboard.html"
        print("X-ray dashboard:", url)
        try:
            webbrowser.open(url)
        except Exception:
            pass
    except OSError as exc:
        print("X-ray dashboard server could not start:", exc)


# =====================================================================
#  USER INTERFACE, HANGAR, MAIN LOOP
# =====================================================================
def panel(pos, size, parent=camera.ui, alpha=0.72):
    """Reusable dark glass-style HUD panel."""
    return Entity(parent=parent, model='quad', color=Color(0.025, 0.045, 0.070, alpha * 0.68),
                  scale=size, position=pos, z=1)


def _hud_accent(pos, size, tint=Color(0.12, 0.72, 0.95, 0.95)):
    return Entity(parent=camera.ui, model='quad', color=tint, scale=size, position=pos, z=0.85)


# --- left telemetry card ---
_hud_left = window.top_left + Vec2(0.255, -0.165)
_flight_card_panel = panel(_hud_left, (0.365, 0.225), alpha=0.52)
_flight_card_accent = _hud_accent(window.top_left + Vec2(0.018, -0.025), (0.006, 0.245))
brand = Text('SMART AIRCRAFT', parent=camera.ui,
             position=window.top_left + Vec2(0.035, -0.030), origin=(-0.5, 0.5),
             scale=0.62, color=Color(0.36, 0.84, 1.0, 1))
brand_subtitle = Text('FLIGHT OPERATIONS  /  MK-IV', parent=camera.ui,
                      position=window.top_left + Vec2(0.035, -0.060), origin=(-0.5, 0.5),
                      scale=0.36, color=Color(0.58, 0.68, 0.78, 1))
hud = Text(text='', position=window.top_left + Vec2(0.035, -0.088),
           origin=(-0.5, 0.5), scale=0.59, color=Color(0.88, 0.93, 0.98, 1))

# --- centered status / alert strip ---
_main_status_panel = panel((0, 0.472), (0.64, 0.046), alpha=0.62)
_main_status_accent_left = _hud_accent((-0.375, 0.472), (0.006, 0.044), Color(0.15, 0.78, 0.94, 0.95))
_main_status_accent_right = _hud_accent((0.375, 0.472), (0.006, 0.044), Color(0.15, 0.78, 0.94, 0.55))
status = Text(text='SYSTEM INITIALISING', parent=camera.ui, origin=(0, 0),
              position=(0, 0.48), scale=0.62, color=Color(0.55, 0.88, 1, 1))
esp_badge = Text(text='', parent=camera.ui, origin=(0, 0),
                 position=(0, 0.438), scale=0.52, color=Color(0.72, 0.80, 0.88, 1))
warning = Text(text='', parent=camera.ui, origin=(0, 0), y=0.390,
               scale=1.0, color=Color(1.0, 0.30, 0.22, 1))
message = Text(text='Loading...', parent=camera.ui, origin=(0, 0),
               position=(0, -0.39), scale=0.78, color=Color(0.36, 0.84, 1.0, 1))
flash_overlay = Entity(parent=camera.ui, model='quad', color=Color(1, 1, 1, 0),
                       scale=(3, 2), z=-2)
hint = Text('W/S PITCH   A/D BANK   E/Q POWER   H HANGAR   V CAM   G WX   Y SENSOR   N RESCUE   B ENCOUNTERS   K TARGET   U RADAR   F ROCKET   J FLARES   M MAP',
            parent=camera.ui, origin=(0, 0), position=(0, -0.478),
            scale=0.38, color=Color(0.68, 0.77, 0.86, 1))
_hint_panel = panel((0, -0.478), (1.72, 0.045), alpha=0.74)
_hint_panel.z = 0.95
water_attribution = Text('Hydrography © OpenStreetMap contributors · ODbL', parent=camera.ui,
                         origin=(1, 0), position=window.bottom_right + Vec2(-0.012, 0.030),
                         scale=0.34, color=Color(0.72, 0.79, 0.86, 1))

# --- throttle / flight condition card ---
panel(window.bottom_left + Vec2(0.17, 0.075), (0.31, 0.082), alpha=0.78)
Text('POWER', parent=camera.ui, position=window.bottom_left + Vec2(0.035, 0.104),
     origin=(-0.5, 0), scale=0.48, color=Color(0.60, 0.72, 0.83, 1))
thr_back = Entity(parent=camera.ui, model='quad', color=Color(0.10, 0.17, 0.22, 1),
                  scale=(0.265, 0.018), position=window.bottom_left + Vec2(0.04, 0.065), z=0.5)
thr_fill = Entity(parent=camera.ui, model='quad', origin=(-0.5, 0),
                  color=color.lime, scale=(0.26, 0.018),
                  position=window.bottom_left + Vec2(0.04, 0.065), z=0.4)

# --- minimap and action stack ---
mm_pos = window.top_right + Vec2(-0.215, -0.225)
map_panel = panel(mm_pos + Vec2(0, -0.005), (0.365, 0.385), alpha=0.62)
map_title = Text('TACTICAL MAP', parent=camera.ui, origin=(0, 0),
                 position=mm_pos + Vec2(0, 0.193), scale=0.60,
                 color=Color(0.48, 0.86, 1.0, 1))
minimap = Entity(parent=camera.ui, model='quad', scale=0.295,
                 position=mm_pos + Vec2(0, -0.014), z=0.6)
mm_marker = Entity(parent=minimap, model=Mesh(vertices=[(-.5, -.5, 0), (.5, -.5, 0), (0, .7, 0)],
                      triangles=[(0, 1, 2)]), color=color.white, scale=0.06, z=-1)
mm_obj = Entity(parent=minimap, model='quad', color=color.yellow, scale=0.035, z=-1)

_button_x = mm_pos.x
_button_y = mm_pos.y - 0.145
_button_gap = 0.035
_BUTTON_COLOR = Color(0.10, 0.25, 0.34, 0.96)
import_terrain_button = Button(text='IMPORT TERRAIN  [L]', parent=camera.ui,
                               scale=(0.178, 0.029), position=(_button_x, _button_y),
                               color=_BUTTON_COLOR, on_click=lambda: import_local_terrain())
map_picker_button = Button(text='SELECT MAP  [M]', parent=camera.ui,
                           scale=(0.178, 0.029), position=(_button_x, _button_y - _button_gap),
                           color=_BUTTON_COLOR, on_click=lambda: start_map_picker())
search_rescue_button = Button(text='RESCUE MODE  [N]', parent=camera.ui,
                              scale=(0.178, 0.029), position=(_button_x, _button_y - 2 * _button_gap),
                              color=_BUTTON_COLOR,
                              on_click=lambda: (stop_search_rescue() if rescue_state['active'] else start_search_rescue()))
sensor_button = Button(text='SENSOR  /  STANDARD', parent=camera.ui,
                       scale=(0.178, 0.029), position=(_button_x, _button_y - 3 * _button_gap),
                       color=_BUTTON_COLOR, on_click=lambda: cycle_sensor_mode())
city_map_button = Button(text='SELECT 3D CITY', parent=camera.ui,
                         scale=(0.178, 0.029), position=(_button_x, _button_y - 4 * _button_gap),
                         color=_BUTTON_COLOR, on_click=lambda: start_map_picker(city_mode=True))
combat_button = Button(text='AIR ENCOUNTERS  [B]', parent=camera.ui,
                       scale=(0.178, 0.029), position=(_button_x, _button_y - 5 * _button_gap),
                       color=_BUTTON_COLOR,
                       on_click=lambda: (stop_combat() if combat_state['active'] else start_combat()))
radar_button = Button(text='RADAR DISPLAY  [U]', parent=camera.ui,
                      scale=(0.178, 0.029), position=(_button_x, _button_y - 6 * _button_gap),
                      color=_BUTTON_COLOR, on_click=lambda: toggle_combat_radar())

# Press 1 to open/close the six-map quick selector. Number keys no longer load maps directly.
_map_menu_open = False
_map_menu_names = ('Metropolis', 'Alpine Valley', 'Archipelago', 'Red Canyon', 'Glacier Valley', 'Grand Alps')
_map_menu_buttons = []
def toggle_quick_map_menu():
    global _map_menu_open
    _map_menu_open = not _map_menu_open
    for _b in _map_menu_buttons:
        _b.enabled = _map_menu_open
def choose_quick_map(index):
    global _map_menu_open
    if 0 <= index < len(WORLD_ORDER):
        _map_menu_open = False
        for _b in _map_menu_buttons:
            _b.enabled = False
        load_map(WORLD_ORDER[index])
for _i, _name in enumerate(_map_menu_names):
    _b = Button(text=_name, parent=camera.ui, scale=(0.155, 0.027),
                position=(mm_pos.x - 0.185, mm_pos.y + 0.105 - _i * 0.034),
                color=_BUTTON_COLOR, enabled=False,
                on_click=lambda i=_i: choose_quick_map(i))
    _map_menu_buttons.append(_b)

# --- rescue mission and sensor instrument strip ---
rescue_hud_panel = panel((0, 0.300), (0.84, 0.078), alpha=0.55)
rescue_hud_panel.enabled = False
rescue_hud_accent = _hud_accent((-0.412, 0.300), (0.006, 0.067), Color(0.95, 0.50, 0.16, 1))
rescue_hud_accent.enabled = False
rescue_hud = Text(text='', parent=camera.ui, origin=(0, 0),
                  position=(0, 0.318), scale=0.52, color=Color(0.80, 1.0, 0.86, 1))
sensor_mode_text = Text(text='STANDARD', parent=camera.ui, origin=(0, 0),
                        position=(0, 0.268), scale=0.58, color=Color(0.42, 0.82, 1.0, 1), enabled=False)
sensor_mode_detail = Text(text='VISUAL SEARCH', parent=camera.ui, origin=(0, 0),
                          position=(0, 0.238), scale=0.36, color=Color(0.60, 0.72, 0.82, 1), enabled=False)

# Stage 6.1 combat presentation: slim telemetry, objective ribbon and a separate sector display.
# The layout borrows broad flight-sim conventions without duplicating another game's art or symbology.
combat_hud_root = Entity(parent=camera.ui, enabled=False)
combat_telemetry_panel = panel(window.top_left + Vec2(0.205, -0.205), (0.335, 0.292),
                               parent=combat_hud_root, alpha=0.55)
Entity(parent=combat_hud_root, model='quad', color=Color(0.18, 0.78, 0.72, 0.92),
       scale=(0.005, 0.278), position=window.top_left + Vec2(0.039, -0.205), z=0.82)
combat_telemetry_title = Text('FLIGHT TELEMETRY  /  LIVE', parent=combat_hud_root,
                              origin=(-0.5, 0), position=window.top_left + Vec2(0.055, -0.090),
                              scale=0.39, color=Color(0.48, 0.92, 0.88, 1))
combat_telemetry_text = Text('', parent=combat_hud_root, origin=(-0.5, 0.5),
                             position=window.top_left + Vec2(0.055, -0.120),
                             scale=0.46, color=Color(0.87, 0.93, 0.97, 1))
combat_status_panel = panel((0, 0.438), (0.50, 0.060), parent=combat_hud_root, alpha=0.60)
combat_status_text = Text('AIRSPACE LIVE  /  STANDBY', parent=combat_hud_root, origin=(0, 0),
                          position=(0, 0.454), scale=0.50, color=Color(0.86, 0.95, 0.98, 1))
combat_team_back = Entity(parent=combat_hud_root, model='quad', color=Color(0.06, 0.10, 0.15, 0.96),
                          scale=(0.405, 0.009), position=(0, 0.417), z=0.65)
combat_team_blue = Entity(parent=combat_hud_root, model='quad', origin=(-0.5, 0),
                          color=Color(0.22, 0.70, 0.94, 0.98), scale=(0.202, 0.009),
                          position=(-0.202, 0.417), z=0.60)
combat_team_amber = Entity(parent=combat_hud_root, model='quad', origin=(0.5, 0),
                           color=Color(0.98, 0.48, 0.22, 0.98), scale=(0.001, 0.009),
                           position=(0.202, 0.417), z=0.59)
combat_target_text = Text('NO CONTACT SELECTED', parent=combat_hud_root, origin=(0, 0),
                          position=(0, 0.345), scale=0.44, color=Color(0.84, 0.93, 0.97, 1))
combat_damage_text = Text('AIRFRAME  /  ALL MODULES NOMINAL', parent=combat_hud_root, origin=(-0.5, 0),
                          position=window.top_left + Vec2(0.055, -0.354), scale=0.35,
                          color=Color(0.48, 0.94, 0.74, 1))
combat_alert_text = Text('', parent=combat_hud_root, origin=(0, 0),
                         position=(0, 0.286), scale=0.50, color=Color(1.0, 0.45, 0.28, 1))
combat_center_tick_h = Entity(parent=combat_hud_root, model='quad', color=Color(0.82, 0.93, 0.96, 0.64),
                              scale=(0.026, 0.0017), position=(0, 0.0), z=0.42)
combat_center_tick_v = Entity(parent=combat_hud_root, model='quad', color=Color(0.82, 0.93, 0.96, 0.64),
                              scale=(0.0017, 0.026), position=(0, 0.0), z=0.42)

# Stage 6 diagnostics are opt-in: the panel is hidden during normal flight.
airframe_hud_root = Entity(parent=camera.ui, enabled=False)
panel((0.705, -0.205), (0.405, 0.285), parent=airframe_hud_root, alpha=0.76)
Entity(parent=airframe_hud_root, model='quad', color=Color(0.18, 0.78, 0.64, 0.95), scale=(0.006, 0.278), position=(0.508, -0.205), z=0.85)
airframe_hud_title = Text('AIRFRAME CONDITION  /  F6', parent=airframe_hud_root,
                          origin=(-0.5, 0.5), position=(0.525, -0.080), scale=0.46,
                          color=Color(0.48, 0.93, 0.83, 1))
airframe_hud_text = Text('', parent=airframe_hud_root, origin=(-0.5, 0.5),
                         position=(0.525, -0.116), scale=0.405,
                         color=Color(0.86, 0.92, 0.96, 1))
airframe_hud_hint = Text('ENTER  SERVICE AT AIRBASE  ·  BACKSPACE  BRAKE', parent=airframe_hud_root,
                         origin=(-0.5, 0), position=(0.525, -0.329), scale=0.31,
                         color=Color(0.55, 0.72, 0.80, 1))

# Compact forward-sector game scope. Contacts are fictional UI markers, not a real sensor model.
radar_hud_root = Entity(parent=camera.ui, enabled=False)
radar_panel = panel(mm_pos + Vec2(0, -0.035), (0.285, 0.315), parent=radar_hud_root, alpha=0.74)
radar_title_text = Text('SECTOR AWARENESS', parent=radar_hud_root, origin=(-0.5, 0),
                        position=mm_pos + Vec2(-0.120, 0.090), scale=0.40,
                        color=Color(0.42, 0.95, 0.76, 1))
radar_scope = Entity(parent=radar_hud_root, model='quad', color=Color(0.012, 0.055, 0.050, 0.98),
                     scale=(0.205, 0.205), position=mm_pos + Vec2(0.0, -0.020), z=0.65)
_sector_angles = [math.radians(-58.0 + 116.0 * i / 36.0) for i in range(37)]
_sector_vertices = [(0.0, -0.42, 0.0)] + [(0.84 * math.sin(a), -0.42 + 0.84 * math.cos(a), 0.0) for a in _sector_angles]
_sector_triangles = [(0, i + 1, i + 2) for i in range(36)]
radar_fan = Entity(parent=radar_scope, model=Mesh(vertices=_sector_vertices, triangles=_sector_triangles),
                  color=Color(0.07, 0.33, 0.25, 0.42), z=-0.025, unlit=True)
radar_fan.double_sided = True
_arc_vertices, _arc_triangles = [], []
for _radius in (0.30, 0.56, 0.82):
    for _i in range(36):
        _a0, _a1 = _sector_angles[_i], _sector_angles[_i + 1]
        _inner = _radius - 0.006
        _pts = [(_inner * math.sin(_a0), -0.42 + _inner * math.cos(_a0), 0.0),
                (_radius * math.sin(_a0), -0.42 + _radius * math.cos(_a0), 0.0),
                (_radius * math.sin(_a1), -0.42 + _radius * math.cos(_a1), 0.0),
                (_inner * math.sin(_a1), -0.42 + _inner * math.cos(_a1), 0.0)]
        _k = len(_arc_vertices)
        _arc_vertices.extend(_pts)
        _arc_triangles.extend([(_k, _k + 1, _k + 2), (_k, _k + 2, _k + 3)])
radar_arcs = Entity(parent=radar_scope, model=Mesh(vertices=_arc_vertices, triangles=_arc_triangles),
                    color=Color(0.14, 0.63, 0.47, 0.68), z=-0.035, unlit=True)
radar_arcs.double_sided = True
Entity(parent=radar_scope, model='quad', color=Color(0.18, 0.62, 0.48, 0.58),
       scale=(0.004, 0.82), position=(0, -0.01, -0.045))
Entity(parent=radar_scope, model='quad', color=Color(0.18, 0.62, 0.48, 0.40),
       scale=(0.72, 0.003), position=(0, -0.20, -0.045))
radar_sweep = Entity(parent=radar_scope, model='quad', color=Color(0.38, 1.0, 0.72, 0.72),
                     scale=(0.004, 0.74), position=(0, -0.03, -0.055))
radar_player_marker = Entity(parent=radar_scope, model='quad', color=Color(0.45, 1.0, 0.78, 1),
                             scale=(0.060, 0.060), position=(0, -0.42, -0.08))
radar_target_text = Text('NO CONTACT', parent=radar_hud_root, origin=(-0.5, 0),
                         position=mm_pos + Vec2(-0.120, -0.126), scale=0.36,
                         color=Color(0.78, 0.88, 0.90, 1))
radar_lock_text = Text('SEARCH', parent=radar_hud_root, origin=(-0.5, 0),
                       position=mm_pos + Vec2(-0.120, -0.151), scale=0.36,
                       color=Color(0.70, 0.82, 0.84, 1))
radar_lock_back = Entity(parent=radar_hud_root, model='quad', color=Color(0.08, 0.18, 0.17, 1),
                         scale=(0.16, 0.008), position=mm_pos + Vec2(0.040, -0.151), z=0.55)
radar_lock_fill = Entity(parent=radar_hud_root, model='quad', origin=(-0.5, 0),
                         color=Color(0.20, 0.88, 0.65, 1), scale=(0.001, 0.008),
                         position=mm_pos + Vec2(-0.040, -0.151), z=0.50)

# --- lower glass-cockpit instrument cluster ---
_instrument_panel = panel((0.17, -0.395), (0.56, 0.082), alpha=0.58)
_hud_accent((-0.161, -0.382), (0.006, 0.083), Color(0.15, 0.78, 0.94, 0.95))
Text('FLIGHT DATA  /  LIVE TELEMETRY', parent=camera.ui, origin=(-0.5, 0),
     position=(-0.095, -0.367), scale=0.34, color=Color(0.55, 0.72, 0.83, 1))
flight_speed_text = Text('IAS  --- km/h', parent=camera.ui, origin=(-0.5, 0),
                         position=(-0.095, -0.414), scale=0.49, color=Color(0.45, 0.91, 1.0, 1))
flight_alt_text = Text('ALT  --- m', parent=camera.ui, origin=(-0.5, 0),
                       position=(0.045, -0.414), scale=0.49, color=Color(0.91, 0.95, 0.98, 1))
flight_heading_text = Text('HDG  ---°', parent=camera.ui, origin=(-0.5, 0),
                           position=(0.185, -0.414), scale=0.49, color=Color(0.91, 0.95, 0.98, 1))
flight_vs_text = Text('V/S  --- m/s', parent=camera.ui, origin=(-0.5, 0),
                      position=(0.325, -0.414), scale=0.49, color=Color(0.91, 0.95, 0.98, 1))
flight_g_text = Text('G  --.-', parent=camera.ui, origin=(-0.5, 0),
                     position=(0.425, -0.414), scale=0.49, color=Color(1.0, 0.75, 0.35, 1))

# Small system-status lamps give the top ribbon a restrained avionics-console appearance.
status_lamps = []
for lamp_x, lamp_name, lamp_colour in ((0.355, 'PWR', Color(0.20, 0.92, 0.48, 1)),
                                       (0.405, 'GPS', Color(0.20, 0.92, 0.48, 1)),
                                       (0.455, 'LINK', Color(0.24, 0.72, 1.0, 1))):
    lamp = Entity(parent=camera.ui, model='sphere', color=lamp_colour, scale=0.009,
                  position=(lamp_x, 0.472, -0.2))
    Text(lamp_name, parent=camera.ui, origin=(-0.5, 0), position=(lamp_x + 0.012, 0.466),
         scale=0.34, color=Color(0.60, 0.72, 0.82, 1))
    status_lamps.append(lamp)

# Non-graphic impact card and subtle red flash. Hidden during normal flight.
crash_flash = Entity(parent=camera.ui, model='quad', color=Color(0.95, 0.12, 0.08, 0.0),
                     scale=(3, 2), z=-1.8)
crash_card = Entity(parent=camera.ui, enabled=False)
Entity(parent=crash_card, model='quad', color=Color(0.018, 0.028, 0.040, 0.94),
       scale=(0.74, 0.20), position=(0, 0.02), z=1)
Entity(parent=crash_card, model='quad', color=Color(0.95, 0.20, 0.12, 0.98),
       scale=(0.008, 0.16), position=(-0.355, 0.02), z=0.8)
crash_title = Text('FLIGHT INTERRUPTED', parent=crash_card, origin=(0, 0),
                   position=(0, 0.045), scale=1.05, color=Color(1.0, 0.40, 0.28, 1))
crash_detail = Text('IMPACT DETECTED  ·  RECOVERY IN PROGRESS', parent=crash_card,
                    origin=(0, 0), position=(0, -0.020), scale=0.52,
                    color=Color(0.78, 0.86, 0.92, 1))
crash_footer = Text('AIRCRAFT SYSTEMS PAUSED  /  AUTOMATIC RESET', parent=crash_card,
                    origin=(0, 0), position=(0, -0.067), scale=0.40,
                    color=Color(0.55, 0.66, 0.76, 1))

obj_arrow = Entity(parent=camera.ui, model=Mesh(vertices=[(-.5, -.5, 0), (.5, -.5, 0), (0, .8, 0)],
                   triangles=[(0, 1, 2)]), color=color.yellow, scale=0.040,
                   position=(0, 0.180), z=0)
obj_text = Text(text='', parent=camera.ui, origin=(0, 0),
                position=(0, 0.145), scale=0.62, color=color.yellow)
rescue_arrow = Entity(parent=camera.ui, model=Mesh(vertices=[(-.5, -.5, 0), (.5, -.5, 0), (0, .8, 0)],
                      triangles=[(0, 1, 2)]), color=color.lime, scale=0.045,
                      position=(0, 0.105), z=0, enabled=False)
rescue_arrow_text = Text(text='', parent=camera.ui, origin=(0, 0),
                         position=(0, 0.075), scale=0.60, color=color.lime)

# Consistent button typography and hover feedback across Ursina versions.
for _btn in (import_terrain_button, map_picker_button, search_rescue_button, sensor_button, city_map_button, combat_button, radar_button):
    try:
        _btn.highlight_color = Color(0.18, 0.42, 0.56, 1)
        _btn.pressed_color = Color(0.06, 0.16, 0.23, 1)
        if getattr(_btn, 'text_entity', None) is not None:
            _btn.text_entity.color = Color(0.92, 0.96, 1.0, 1)
            _btn.text_entity.scale = 0.72
    except Exception:
        pass

def set_minimap(img):
    if img is not None:
        minimap.texture = Texture(img)


# ---------------- the hangar: choose aircraft and paint ----------------
hangar_open, hangar_angle = False, 30.0
hg = Entity(parent=camera.ui, enabled=False)
panel((0, 0.40), (0.62, 0.20), parent=hg, alpha=0.6)
panel((0, -0.30), (0.95, 0.30), parent=hg, alpha=0.6)
hg_title = Text('HANGAR', parent=hg, origin=(0, 0), position=(0, 0.46), scale=1.1, color=color.yellow)
hg_name = Text('', parent=hg, origin=(0, 0), position=(0, 0.40), scale=1.9)
hg_tag = Text('', parent=hg, origin=(0, 0), position=(0, 0.345), scale=0.9)
hg_index = Text('', parent=hg, origin=(0.5, 0), position=(0.30, 0.46), scale=0.9, color=color.light_gray)
hg_paint = Text('', parent=hg, origin=(0, 0), position=(0, -0.20), scale=1.1, color=color.cyan)
hg_help = Text('<- ->  change aircraft      up / down  change paint      Enter / H  fly', parent=hg, origin=(0, 0), position=(0, -0.485), scale=0.8)
hg_bars = []
for _i, _lab in enumerate(('SPEED', 'AGILITY', 'STABILITY')):
    Text(_lab, parent=hg, origin=(-0.5, 0), position=(-0.42, -0.26 - _i * 0.045), scale=0.85)
    Entity(parent=hg, model='quad', origin=(-0.5, 0), color=Color(1, 1, 1, 0.15), scale=(0.55, 0.02), position=(-0.22, -0.26 - _i * 0.045), z=0.5)
    hg_bars.append(Entity(parent=hg, model='quad', origin=(-0.5, 0), color=color.azure, scale=(0.3, 0.02), position=(-0.22, -0.26 - _i * 0.045), z=0.4))
hg_btns = [
    Button(text='< Prev', parent=hg, scale=(0.14, 0.055), position=(-0.30, -0.40), color=color.azure, on_click=lambda: hangar_change(-1, 0)),
    Button(text='Next >', parent=hg, scale=(0.14, 0.055), position=(-0.14, -0.40), color=color.azure, on_click=lambda: hangar_change(1, 0)),
    Button(text='Paint', parent=hg, scale=(0.14, 0.055), position=(0.04, -0.40), color=color.violet, on_click=lambda: hangar_change(0, 1)),
    Button(text='FLY!', parent=hg, scale=(0.20, 0.065), position=(0.28, -0.40), color=color.green, on_click=lambda: close_hangar()),
]


def hangar_refresh():
    spec = CRAFTS[craft_idx]
    pf = spec['perf']
    hg_name.text, hg_tag.text = spec['name'], spec['tag']
    hg_index.text = '%d / %d' % (craft_idx + 1, len(CRAFTS))
    hg_paint.text = 'Paint: ' + spec['liveries'][livery_idx][0]
    vals = (pf['max'] / 280.0, pf['roll_resp'] / 4.6, clamp(1.15 - pf['roll_resp'] / 5.0 + (0.2 if pf['speed_resp'] < 0.5 else 0), 0.1, 1.0))
    for b, v in zip(hg_bars, vals):
        b.scale = (0.55 * clamp(v, 0.05, 1.0), 0.02)
    message.text = ''


def hangar_change(dm, dp):
    if dm:
        set_craft(craft_idx + dm)
    if dp:
        set_craft(craft_idx, livery_idx + dp)
    hangar_refresh()


def open_hangar():
    global hangar_open
    if current is None or loading is not None:
        return
    if combat_state.get('active'):
        stop_combat(silent=True)
    hangar_open = True
    hg.enabled = True
    plane.enabled = True
    hangar_refresh()


def close_hangar():
    global hangar_open
    hangar_open = False
    hg.enabled = False
    plane.enabled = cam_mode != 1


def hangar_update(dt):
    global hangar_angle
    hangar_angle += 26.0 * dt
    R = CRAFTS[craft_idx]['size'] * 2.0 + 6
    a = math.radians(hangar_angle)
    cx, cy, cz = pos[0] + math.sin(a) * R, pos[1] + R * 0.30, pos[2] + math.cos(a) * R
    camera.position = Vec3(cx, cy, cz)
    dx, dy, dz = pos[0] - cx, pos[1] - cy, pos[2] - cz
    camera.rotation_y = math.degrees(math.atan2(dx, dz))
    camera.rotation_x = -math.degrees(math.atan2(dy, math.hypot(dx, dz)))
    camera.rotation_z = 0
    camera.fov = 55
    terrain.update(pos[0], pos[1], pos[2], dt)
    terrain.animate(clock)


# ---------------- ESP32 status line ----------------
_esp_last = None


def esp_badge_update():
    global _esp_last
    if not controller.use_esp:
        st, text, col = 0, 'INPUT: KEYBOARD   (T = use the ESP32 again)', color.light_gray
    elif controller.esp.link.fresh():
        st, text, col = 1, 'ESP32 CONNECTED - tilt the model to fly   (Z = set level)', color.green
    else:
        st, text, col = 2, 'ESP32 not connected - using the keyboard', color.yellow
    if st != _esp_last:
        _esp_last = st
        esp_badge.text, esp_badge.color = text, col


# ---------------- dashboard bridge (same JSON the browser page already understands) ----------------
def publish_xray_data(force=False):
    global _dash_last, _dash_track
    if current is None:
        return
    now = monotonic()
    if not force and now - _dash_last < 0.4:
        return
    _dash_last = now
    W, half = current, current.half
    ground = W.ground(pos[0], pos[2])
    risks, n = [], 40
    for ix in range(n):
        x = -half + (ix + 0.5) * (2 * half / n)
        for iz in range(n):
            z = -half + (iz + 0.5) * (2 * half / n)
            h = W.bilin(x, z)
            if h >= pos[1] - 120:
                risks.append({'x': x, 'z': z, 'h': h})
    pt = {'x': float(pos[0]), 'z': float(pos[2])}
    if not _dash_track or math.hypot(pt['x'] - _dash_track[-1]['x'], pt['z'] - _dash_track[-1]['z']) > 60:
        _dash_track = (_dash_track + [pt])[-500:]
    obstacles = [{'kind': k, 'x': x, 'z': z, 'a': a, 'b': b, 'top': top, 'label': label} for k, x, z, a, b, top, label in W.dash_obstacles(pos[0], pos[2])]
    payload = {
        'map': W.title, 'map_key': W.key, 'position': {'x': float(pos[0]), 'y': float(pos[1]), 'z': float(pos[2])},
        'heading': float(heading), 'speed_kmh': float(speed * 3.6), 'altitude': float(pos[1]), 'agl': float(pos[1] - ground), 'g': float(load_g),
        'pitch': float(pitch), 'bank': float(bank), 'crashed': bool(crashed), 'warning': warning.text, 'obstacles': obstacles,
        'terrain_risks': risks,
        'terrain_grid': [[round(float(W.ground(-half + ix * (2 * half / 32), -half + iz * (2 * half / 32))), 1) for ix in range(33)] for iz in range(33)],
        'track': _dash_track, 'ai_mode': bool(ai_mode), 'aircraft': CRAFTS[craft_idx]['name'],
        'objective': ({'x': objective['x'], 'y': objective['y'], 'z': objective['z'], 'mode': OBJECTIVE_MODE,
                       'distance': float(math.hypot(pos[0] - objective['x'], pos[2] - objective['z'])), 'score': objective['score']}
                      if objective['entity'] is not None else None),
        'map_half': half, 'map_warn': half * 0.9, 'map_limit': half * 1.04,
        'search_rescue': ({'scenario': rescue_state['scenario'], 'total': len(rescue_state['survivors']),
                           'detected': rescue_state['detected'], 'rescued': rescue_state['rescued'],
                           'aboard': rescue_state['aboard'], 'difficulty': rescue_state['difficulty_label'],
                           'sensor_mode': sensor_state['mode'], 'elapsed': rescue_state['elapsed'],
                           'evac_base': rescue_state['evac_base']}
                          if rescue_state['active'] else None),
        'air_encounters': ({'active': bool(combat_state['active']),
                            'rivals_active': sum(1 for r in combat_state.get('rivals', []) if r.get('alive')),
                            'rivals_disabled': int(combat_state.get('disabled', 0)),
                            'player_modules': dict(combat_state.get('player_modules', {})),
                            'module_damage_count': int(combat_state.get('damage_count', 0)),
                            'selected_rival': combat_state.get('selected_id'),
                            'lock_state': combat_state.get('lock_state', 'SEARCH'),
                            'lock_progress': float(combat_state.get('lock_progress', 0.0)),
                            'shots_fired': int(combat_state.get('shots_fired', 0)),
                            'hits': int(combat_state.get('hits', 0)),
                            'visual_warning_streaks': len(combat_state.get('enemy_streaks', []))}),
        'aircraft_damage': {'modules': dict(aircraft_damage_state.get('modules', {})),
                            'damage_events': int(aircraft_damage_state.get('damage_events', 0)),
                            'landed': bool(aircraft_damage_state.get('landed')),
                            'repairing': bool(aircraft_damage_state.get('repairing')),
                            'emergency_landing_advised': bool(_aircraft_emergency_advised())},
        'timestamp': now}
    global _telemetry_write_error_logged
    # Dashboard is optional; do not write telemetry when it is not installed.
    if not TELEMETRY_FILE or not os.path.isfile(os.path.join(DASHBOARD_DIR, 'dashboard.html')):
        return
    tmp = '%s.%d.%d.tmp' % (TELEMETRY_FILE, os.getpid(), threading.get_ident())
    try:
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(payload, f, separators=(',', ':'))
            f.flush()
        os.replace(tmp, TELEMETRY_FILE)
        _telemetry_write_error_logged = False
    except OSError as exc:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
        if not _telemetry_write_error_logged:
            print('X-ray telemetry write skipped (dashboard data folder is locked/unavailable):', exc)
            _telemetry_write_error_logged = True


# ---------------- camera ----------------
def update_camera(dt):
    hr, pr = math.radians(heading), math.radians(pitch)
    dx, dy, dz = math.sin(hr) * math.cos(pr), math.sin(pr), math.cos(hr) * math.cos(pr)
    frac = clamp((speed - PF['min']) / (PF['max'] - PF['min']), 0, 1)
    if cam_mode == 1:                                      # cockpit
        cx, cy, cz = parts.get('cockpit', (0, 1, 1))[0], parts.get('cockpit', (0, 1, 1))[1], parts.get('cockpit', (0, 1, 1))[2]
        camera.position = Vec3(pos[0] + dx * cz, pos[1] + cy + dy * cz, pos[2] + dz * cz)
        camera.rotation_x, camera.rotation_y, camera.rotation_z = -pitch * PITCH_SIGN, heading, bank * ROLL_SIGN
        camera.fov = BASE_FOV + 8 + 14 * frac
        return
    if cam_mode == 3:                                      # cinematic side-offset chase
        right_x, right_z = math.cos(hr), -math.sin(hr)
        side = PF['cam_dist'] * 0.34
        rear = PF['cam_dist'] * (1.05 + 0.10 * frac)
        tx = pos[0] - dx * rear + right_x * side
        ty = pos[1] - dy * rear * 0.30 + PF['cam_h'] * 1.12 + 48.0
        tz = pos[2] - dz * rear + right_z * side
        k = 1 - math.exp(-5.4 * dt)
        camera.position = Vec3(camera.x + (tx - camera.x) * k,
                               camera.y + (ty - camera.y) * k,
                               camera.z + (tz - camera.z) * k)
        floor = current.ground(camera.x, camera.z) + 5
        if camera.y < floor:
            camera.y = floor
        ahead = PF['cam_dist'] * 0.30
        lx, ly, lz = pos[0] + dx * ahead - camera.x, pos[1] + dy * ahead - camera.y, pos[2] + dz * ahead - camera.z
        camera.rotation_y = math.degrees(math.atan2(lx, lz))
        camera.rotation_x = -math.degrees(math.atan2(ly, math.hypot(lx, lz)))
        camera.rotation_z = bank * CAMERA_BANK_LEAN * 0.78 * ROLL_SIGN
        camera.fov = BASE_FOV + 12 + 15 * frac
        return
    mult = 3.2 if cam_mode == 2 else 1.0 + 0.18 * frac
    tx, ty, tz = pos[0] - dx * PF['cam_dist'] * mult, pos[1] - dy * PF['cam_dist'] * mult + PF['cam_h'] * mult, pos[2] - dz * PF['cam_dist'] * mult
    k = 1 - math.exp(-(6.0 + speed * 0.03) * dt)
    camera.position = Vec3(camera.x + (tx - camera.x) * k, camera.y + (ty - camera.y) * k, camera.z + (tz - camera.z) * k)
    floor = current.ground(camera.x, camera.z) + 4
    if camera.y < floor:
        camera.y = floor
    ahead = PF['cam_dist'] * 0.8 + 10
    lx, ly, lz = pos[0] + dx * ahead - camera.x, pos[1] + dy * ahead - camera.y, pos[2] + dz * ahead - camera.z
    camera.rotation_y = math.degrees(math.atan2(lx, lz))
    camera.rotation_x = -math.degrees(math.atan2(ly, math.hypot(lx, lz)))
    camera.rotation_z = bank * CAMERA_BANK_LEAN * ROLL_SIGN
    camera.fov = BASE_FOV + 16 * frac
    sh = weather.gust['shake']
    if sh > 0.01:
        camera.position = Vec3(camera.x + random.uniform(-sh, sh), camera.y + random.uniform(-sh, sh), camera.z + random.uniform(-sh, sh))


# ---------------- Stage 5.1: arcade radar and air encounters ----------------
# All radar and firing behaviour below is fictional game logic. The projectiles are
# non-guided visual energy bolts with simple game collision; no real-world weapons,
# radar processing, guidance, ballistics or bombing systems are modeled.

def _combat_live_rivals():
    return [r for r in combat_state['rivals'] if r.get('alive', False)]


def _combat_angle_delta(target, current_angle):
    return (target - current_angle + 180.0) % 360.0 - 180.0


def _combat_selected_rival():
    return next((r for r in _combat_live_rivals()
                 if r['id'] == combat_state.get('selected_id')), None)


def _combat_forward_vector():
    hr, pr = math.radians(heading), math.radians(pitch)
    cp = math.cos(pr)
    return (math.sin(hr) * cp, math.sin(pr), math.cos(hr) * cp)


def _build_lightweight_rival_mesh(parent, palette, variant=0):
    """Build one low-poly mesh per NPC instead of the full player aircraft rig.

    The old encounter startup duplicated the complete Falcon/Specter model,
    transparent canopy, engine flames and extra child entities three times in
    one input event. This compact mesh keeps the silhouettes readable while
    avoiding that expensive burst of allocations.
    """
    p, s, a = palette
    mb = MeshBuilder(sun=(0.35, 0.82, 0.44))
    center = (0.0, 0.0, 0.0)

    # Fuselage, nose points toward local +Z.
    nose = (0.0, 0.16, 7.2 if variant == 0 else 6.5)
    top_mid = (0.0, 0.32, 1.0)
    tail_top = (0.0, 0.16, -5.7)
    left_mid, right_mid = (-0.48, 0.08, 0.8), (0.48, 0.08, 0.8)
    left_tail, right_tail = (-0.28, 0.07, -5.5), (0.28, 0.07, -5.5)
    mb.face([nose, left_mid, left_tail, tail_top], p, center=center)
    mb.face([nose, tail_top, right_tail, right_mid], p, center=center)
    mb.face([nose, right_mid, top_mid, left_mid], a, center=center)
    mb.face([tail_top, left_tail, right_tail], s, center=center)

    # Delta wings with a dark lower surface.
    wing_root_z = 2.1 if variant == 0 else 1.6
    wing_tip_z = -3.6 if variant == 0 else -3.1
    for sign in (-1.0, 1.0):
        root_front = (sign * 0.38, 0.08, wing_root_z)
        root_back = (sign * 0.42, 0.02, -1.7)
        tip_front = (sign * 5.0, 0.02, wing_tip_z)
        tip_back = (sign * 3.0, 0.01, 0.6)
        mb.face([root_front, tip_front, tip_back, root_back], p, center=center)
        mb.face([(x, y - 0.12, z) for x, y, z in
                 (root_front, root_back, tip_back, tip_front)], s, center=center)

    # Small tailplanes and canted fins.
    for sign in (-1.0, 1.0):
        mb.face([(sign * 0.25, 0.12, -4.2), (sign * 2.0, 0.10, -5.4),
                 (sign * 1.45, 0.10, -6.0), (sign * 0.22, 0.12, -5.2)], a, center=center)
        mb.face([(sign * 0.24, 0.12, -4.7), (sign * 0.92, 1.05, -5.8),
                 (sign * 0.34, 0.16, -6.0)], s, center=center)

    body = mb.build(parent, unlit=True, nofog=True)
    if body is not None:
        body.double_sided = True
    return body


def _combat_make_rival(rival_id, index):
    """Create a low-cost NPC jet visual and its two radar markers."""
    W = current
    rng = random.Random((int(rival_id) * 7919) ^ int(monotonic() * 1000))
    angle = (2.0 * math.pi * index / max(1, combat_state['wave_size'])) + rng.uniform(-0.22, 0.22)
    radius = min(rng.uniform(1700.0, 2900.0), max(650.0, W.half * 0.52))
    x = clamp(pos[0] + math.sin(angle) * radius, -W.half * 0.78, W.half * 0.78)
    z = clamp(pos[2] + math.cos(angle) * radius, -W.half * 0.78, W.half * 0.78)
    ground = W.ground(x, z)
    agl = clamp((pos[1] - W.ground(pos[0], pos[2])) + rng.uniform(160.0, 520.0), 520.0, 1800.0)
    y = ground + agl
    variant = 0 if index % 2 == 0 else 1
    spec = CRAFTS[2 if variant == 0 else 4]
    palette = spec['liveries'][3 if variant == 0 else 2][1:]
    root = Entity(position=(x, y, z), rotation_y=rng.uniform(0, 360))
    try:
        _build_lightweight_rival_mesh(root, palette, variant)
        root.scale = 0.92 if variant == 0 else 0.82
        rival_flames = [
            Entity(parent=root, model='sphere', position=(-0.15, 0.10, -5.55), scale=(0.12, 0.12, 0.78),
                   color=Color(1.0, 0.34, 0.12, 0.78), unlit=True),
            Entity(parent=root, model='sphere', position=(0.15, 0.10, -5.55), scale=(0.12, 0.12, 0.78),
                   color=Color(1.0, 0.34, 0.12, 0.78), unlit=True),
        ]
        marker3d = Entity(parent=root, model='sphere', position=(0, 0.65, 0), scale=0.48,
                          color=Color(1.0, 0.22, 0.18, 0.92), unlit=True)
        radar_marker = Entity(parent=minimap, model='sphere', scale=0.022,
                              color=Color(1.0, 0.25, 0.20, 1), position=(0, 0, -1))
        radar_ui_marker = Entity(parent=radar_scope, model='quad', scale=(0.075, 0.075),
                                 color=Color(1.0, 0.30, 0.22, 1), position=(0, 0, -0.06))
    except Exception:
        destroy(root)
        raise
    heading_to_player = math.degrees(math.atan2(pos[0] - x, pos[2] - z))
    now = monotonic()
    return {
        'id': int(rival_id), 'name': 'RIVAL-%02d' % int(rival_id),
        'root': root, 'marker3d': marker3d, 'radar_marker': radar_marker,
        'radar_ui_marker': radar_ui_marker, 'flames': rival_flames,
        'pos': [float(x), float(y), float(z)], 'heading': float(heading_to_player),
        'pitch': 0.0, 'bank': 0.0, 'speed': rng.uniform(58.0, 82.0),
        'cruise': rng.uniform(58.0, 82.0), 'turn_rate': rng.uniform(25.0, 34.0),
        'state': 'INTERCEPT', 'integrity': 3, 'alive': True,
        'next_challenge': now + rng.uniform(2.0, 5.0),
        'evasive_sign': -1.0 if index % 2 else 1.0,
        'evasive_until': 0.0, 'forced_evasive_until': 0.0,
        'phase': rng.uniform(0, math.tau), 'tag_flash': 0.0,
        'next_launch': now + rng.uniform(5.0, 9.0),
        'ground_y': float(ground), 'ground_check_at': now + 0.8,
        'rng_seed': rng.randrange(1, 1_000_000),
    }


def start_combat(count=3):
    """Start a fictional encounter; NPC meshes are spawned across separate frames."""
    if current is None or loading is not None or hangar_open:
        return
    spec = CRAFTS[craft_idx]
    if spec.get('combat_class') != 'military_jet' or spec.get('engine') != 'jet':
        message.text, message.color = 'AIR ENCOUNTERS AVAILABLE ONLY FOR THE FALCON F-9 OR SPECTER FW-1', color.yellow
        objective['msg_until'] = monotonic() + 3.5
        return
    if rescue_state.get('active'):
        message.text, message.color = 'FINISH OR EXIT SEARCH & RESCUE BEFORE AIR ENCOUNTERS', color.yellow
        objective['msg_until'] = monotonic() + 3.0
        return
    if aircraft_damage_state.get('landed') or aircraft_damage_state.get('repairing'):
        message.text, message.color = 'AIR ENCOUNTERS REQUIRE AN AIRBORNE AIRCRAFT', color.yellow
        objective['msg_until'] = monotonic() + 3.0
        return

    # Stop/clean any previous encounter before initializing the next wave.
    stop_combat(silent=True)
    wave_size = int(clamp(count, 1, 5))
    combat_state.update({
        'active': True, 'selected_id': None, 'disabled': 0,
        'elapsed': 0.0, 'message_until': monotonic() + 4.0, 'wave_size': wave_size,
        'radar_visible': True, 'lock_progress': 0.0, 'lock_state': 'SEARCH',
        'shot_cooldown': 0.0, 'projectiles': [], 'enemy_streaks': [], 'flares': [],
        'player_vapor': [], 'vapor_clock': 0.0,
        'shots_fired': 0, 'hits': 0, 'flare_cooldown': 0.0,
        'player_modules': {name: 0 for name in PLAYER_DAMAGE_MODULES},
        'damage_count': 0, 'alarm_last': {}, 'alert_until': 0.0, 'alert_text': '', 'alert_kind': 'info',
        'spawn_queue': list(range(wave_size)), 'next_spawn_at': monotonic() + 0.10,
        'spawn_error': '',
    })
    combat_hud_root.enabled = True
    set_combat_ui_mode(True)
    combat_button.text = 'END AIR ENCOUNTERS  [B]'
    radar_button.text = 'HIDE RADAR  [U]'
    message.text, message.color = 'AIR ENCOUNTER INITIALIZING  /  CONTACTS SPAWNING', color.cyan
    objective['msg_until'] = monotonic() + 3.0
    update_combat_hud()
    update_combat_radar()


def stop_combat(silent=False):
    """Remove temporary rivals and game-only projectile effects."""
    for rival in combat_state.get('rivals', []):
        for key in ('root', 'radar_marker', 'radar_ui_marker'):
            ent = rival.get(key)
            if ent is not None:
                try:
                    destroy(ent)
                except Exception:
                    pass
    _clear_combat_effects(combat_state.get('projectiles', []))
    _clear_combat_effects(combat_state.get('enemy_streaks', []))
    _clear_combat_effects(combat_state.get('flares', []))
    _clear_combat_effects(combat_state.get('player_vapor', []))
    combat_state['rivals'] = []
    combat_state['projectiles'] = []
    combat_state['enemy_streaks'] = []
    combat_state['flares'] = []
    combat_state['player_vapor'] = []
    combat_state['vapor_clock'] = 0.0
    combat_state.update({'active': False, 'selected_id': None,
                         'shot_cooldown': 0.0, 'lock_progress': 0.0,
                         'lock_state': 'SEARCH', 'alert_until': 0.0, 'alert_text': '',
                         'spawn_queue': [], 'next_spawn_at': 0.0})
    for name in ('combat_hud_root', 'radar_hud_root'):
        hud_root = globals().get(name)
        if hud_root is not None:
            hud_root.enabled = False
    btn = globals().get('combat_button')
    if btn is not None:
        btn.text = 'AIR ENCOUNTERS  [B]'
    rbtn = globals().get('radar_button')
    if rbtn is not None:
        rbtn.text = 'RADAR DISPLAY  [U]'
    set_combat_ui_mode(False)
    if not silent and current is not None:
        message.text, message.color = 'AIR ENCOUNTERS ENDED', color.azure
        objective['msg_until'] = monotonic() + 2.0


def cycle_combat_target():
    live = _combat_live_rivals()
    if not combat_state['active'] or not live:
        return
    ids = [r['id'] for r in live]
    try:
        i = ids.index(combat_state.get('selected_id'))
    except ValueError:
        i = -1
    combat_state['selected_id'] = ids[(i + 1) % len(ids)]
    combat_state['lock_progress'] = 0.0
    combat_state['lock_state'] = 'TRACK'
    update_combat_hud()
    update_combat_radar()


def toggle_combat_radar():
    combat_state['radar_visible'] = not combat_state.get('radar_visible', True)
    radar_button.text = 'HIDE RADAR  [U]' if combat_state['radar_visible'] else 'SHOW RADAR  [U]'
    update_combat_radar()
    if combat_state.get('active'):
        message.text, message.color = ('RADAR DISPLAY ON' if combat_state['radar_visible'] else 'RADAR DISPLAY HIDDEN'), color.cyan
        objective['msg_until'] = monotonic() + 1.5


def _combat_alignment(rival):
    dx = rival['pos'][0] - pos[0]
    dy = rival['pos'][1] - pos[1]
    dz = rival['pos'][2] - pos[2]
    distance = math.sqrt(dx * dx + dy * dy + dz * dz)
    fx, fy, fz = _combat_forward_vector()
    alignment = (fx * dx + fy * dy + fz * dz) / max(distance, 1e-6)
    return distance, alignment


def _update_combat_lock(dt):
    """Slow, fictional lock meter for contacts inside the forward game sector."""
    previous = combat_state.get('lock_state', 'SEARCH')
    rival = _combat_selected_rival()
    if rival is None:
        combat_state['lock_progress'] = max(0.0, combat_state.get('lock_progress', 0.0) - dt * 1.5)
        combat_state['lock_state'] = 'SEARCH'
        return
    distance, alignment = _combat_alignment(rival)
    # Broad arcade-only forward sector, not a real radar field-of-view specification.
    in_game_envelope = distance <= 4800.0 and distance >= 100.0 and alignment >= 0.935
    if in_game_envelope:
        combat_state['lock_progress'] = min(1.0, combat_state.get('lock_progress', 0.0) + dt / 1.25)
        combat_state['lock_state'] = 'LOCKED' if combat_state['lock_progress'] >= 1.0 else 'ACQUIRING'
    else:
        combat_state['lock_progress'] = max(0.0, combat_state.get('lock_progress', 0.0) - dt * 0.8)
        combat_state['lock_state'] = 'TRACK' if alignment >= 0.45 and distance <= 6500.0 else 'SEARCH'
    if combat_state['lock_state'] == 'LOCKED' and previous != 'LOCKED':
        play_combat_alarm('lock')
        set_combat_alert('RADAR LOCK  /  RIVAL CONTACT CONFIRMED', 'lock', 1.8)


def update_combat_radar():
    """Show only alive contacts in the forward-facing game sector."""
    visible = bool(combat_state.get('active') and combat_state.get('radar_visible', True))
    radar_hud_root.enabled = visible
    if not visible:
        return
    selected = _combat_selected_rival()
    selected_visible = False
    if radar_sweep is not None:
        radar_sweep.rotation_z = math.sin(monotonic() * 0.78) * 57.0
    for rival in combat_state.get('rivals', []):
        marker = rival.get('radar_ui_marker')
        if marker is None:
            continue
        dx = rival['pos'][0] - pos[0]
        dz = rival['pos'][2] - pos[2]
        distance, alignment = _combat_alignment(rival)
        relative = (math.atan2(dx, dz) - math.radians(heading) + math.pi) % (2.0 * math.pi) - math.pi
        in_sector = abs(relative) <= math.radians(58.0) and distance <= 6500.0
        radius = min(distance / 6500.0, 1.0) * 0.78
        marker.position = (math.sin(relative) * radius, -0.42 + math.cos(relative) * radius, -0.06)
        marker.enabled = rival.get('alive', False) and in_sector
        if selected is rival:
            selected_visible = marker.enabled
        marker.color = (Color(1.0, 0.84, 0.28, 1) if selected is rival
                        else Color(1.0, 0.30, 0.22, 1))
        marker.scale = (0.080, 0.080) if selected is rival else (0.064, 0.064)
    if selected is None:
        radar_target_text.text = 'NO CONTACT'
    elif not selected_visible:
        radar_target_text.text = 'CONTACT OUT OF SECTOR'
    else:
        dist = math.dist((pos[0], pos[1], pos[2]), tuple(selected['pos']))
        radar_target_text.text = '%s  /  %.1f KM' % (selected['name'], dist / 1000.0)
    state = combat_state.get('lock_state', 'SEARCH')
    radar_lock_text.text = 'LOCK' if state == 'LOCKED' else ('ACQUIRING' if state == 'ACQUIRING' else state)
    radar_lock_text.color = Color(0.35, 1.0, 0.65, 1) if state == 'LOCKED' else Color(0.88, 0.78, 0.38, 1)
    progress = clamp(float(combat_state.get('lock_progress', 0.0)), 0.0, 1.0)
    radar_lock_fill.scale = (0.16 * progress, 0.008)
    radar_lock_fill.color = Color(0.28, 1.0, 0.62, 1) if progress >= 1.0 else Color(0.20, 0.78, 0.62, 1)


def _clear_combat_effects(items):
    for item in list(items or []):
        ent = item.get('entity') if isinstance(item, dict) else item
        if ent is not None:
            try:
                destroy(ent)
            except Exception:
                pass
        for puff in (item.get('smoke', []) if isinstance(item, dict) else []):
            try:
                destroy(puff.get('entity'))
            except Exception:
                pass


def set_combat_ui_mode(enabled):
    """Swap the general simulator chrome for a compact flight-combat layout."""
    for ent_name in ('map_panel', 'map_title', 'minimap'):
        ent = globals().get(ent_name)
        if ent is not None:
            ent.enabled = not enabled
    for ent_name in ('import_terrain_button', 'map_picker_button', 'search_rescue_button',
                     'sensor_button', 'city_map_button', 'combat_button', 'radar_button'):
        ent = globals().get(ent_name)
        if ent is not None:
            ent.enabled = not enabled
    for ent_name in ('_flight_card_panel', '_flight_card_accent', 'brand', 'brand_subtitle', 'hud',
                     '_instrument_panel', 'flight_speed_text', 'flight_alt_text', 'flight_heading_text',
                     'flight_vs_text', 'flight_g_text', '_hint_panel', 'hint', 'message', 'thr_back', 'thr_fill',
                     '_main_status_panel', '_main_status_accent_left', '_main_status_accent_right'):
        ent = globals().get(ent_name)
        if ent is not None:
            ent.enabled = not enabled
    for ent_name in ('rescue_hud_panel', 'rescue_hud_accent', 'rescue_hud', 'sensor_mode_text', 'sensor_mode_detail'):
        ent = globals().get(ent_name)
        if ent is not None:
            ent.enabled = (not enabled and rescue_state.get('active', False))
    if globals().get('status') is not None:
        status.text = 'AIRSPACE LIVE  /  SIMULATION MODE' if enabled else status.text
        status.enabled = not enabled
    if globals().get('esp_badge') is not None:
        esp_badge.enabled = not enabled


def set_combat_alert(text_value, kind='info', duration=1.7):
    combat_state['alert_text'] = text_value
    combat_state['alert_kind'] = kind
    combat_state['alert_until'] = monotonic() + duration
    combat_alert_text.text = text_value
    combat_alert_text.color = (Color(1.0, 0.35, 0.24, 1) if kind == 'danger' else
                               Color(1.0, 0.78, 0.30, 1) if kind == 'warning' else
                               Color(0.42, 0.95, 0.78, 1))


def play_combat_alarm(name, gap=1.1):
    now = monotonic()
    last = combat_state.setdefault('alarm_last', {}).get(name, -999.0)
    if now - last < gap:
        return
    sound = combat_alarm_sounds.get(name)
    if sound is not None:
        try:
            sound.stop()
            sound.play()
        except Exception:
            pass
    combat_state['alarm_last'][name] = now


def _make_arcade_rocket(position, face_heading, face_pitch, tint):
    """Create a one-entity, abstract arcade energy-bolt visual.

    The firing path deliberately uses only Ursina's standard sphere model.
    This avoids the unavailable 'cylinder'/'cone' model lookups reported by
    some Ursina installations and keeps projectile creation to one renderable.    """
    return Entity(model='sphere', position=position,
                  rotation_y=face_heading, rotation_x=-face_pitch,
                  scale=(0.19, 0.19, 1.42), color=tint, unlit=True)


def _spawn_smoke_puff(position, trail):
    puff = Entity(model='sphere', position=position, scale=0.34,
                  color=Color(0.58, 0.62, 0.66, 0.48), unlit=True)
    try:
        puff.setTransparency(TransparencyAttrib.MAlpha)
    except Exception:
        pass
    trail.append({'entity': puff, 'age': 0.0, 'life': 0.58})
    while len(trail) > 8:
        old = trail.pop(0)
        destroy(old['entity'])


def _update_smoke_trail(trail, dt):
    remaining = []
    for puff in trail:
        puff['age'] += dt
        entity = puff.get('entity')
        life = max(0.01, puff['life'])
        ratio = max(0.0, 1.0 - puff['age'] / life)
        if entity is None or ratio <= 0.0:
            if entity is not None:
                destroy(entity)
            continue
        entity.scale = 0.34 + (1.0 - ratio) * 0.72
        entity.setColorScale(1, 1, 1, 0.44 * ratio)
        remaining.append(puff)
    trail[:] = remaining


def deploy_visual_flares():
    """Cosmetic flare-like particles; they do not alter incoming projectile paths."""
    if not combat_state.get('active') or PF.get('mode') != 'plane':
        return
    now = monotonic()
    if now < combat_state.get('flare_cooldown', 0.0):
        return
    fx, fy, fz = _combat_forward_vector()
    origin = (pos[0] - fx * 15.0, pos[1] - fy * 15.0, pos[2] - fz * 15.0)
    for i in range(7):
        angle = (math.tau * i / 7.0) + random.uniform(-0.25, 0.25)
        vx = math.cos(angle) * random.uniform(25.0, 55.0) - fx * 18.0
        vy = random.uniform(-18.0, 20.0)
        vz = math.sin(angle) * random.uniform(25.0, 55.0) - fz * 18.0
        ent = Entity(model='sphere', position=origin, scale=random.uniform(0.32, 0.52),
                     color=Color(1.0, random.uniform(0.48, 0.78), 0.22, 0.95), unlit=True)
        combat_state['flares'].append({'entity': ent, 'pos': list(origin), 'velocity': (vx, vy, vz), 'life': 0.9})
    combat_state['flare_cooldown'] = now + 2.8
    set_combat_alert('VISUAL FLARE BURST', 'info', 1.0)


def _update_flare_particles(dt):
    remain = []
    for flare in combat_state.get('flares', []):
        flare['life'] -= dt
        p = flare['pos']
        vx, vy, vz = flare['velocity']
        p[0] += vx * dt; p[1] += vy * dt; p[2] += vz * dt
        ent = flare.get('entity')
        if ent is not None:
            ent.position = Vec3(*p)
            ent.setColorScale(1, 1, 1, clamp(flare['life'] / 0.9, 0.0, 1.0))
        if flare['life'] <= 0.0:
            if ent is not None:
                destroy(ent)
        else:
            remain.append(flare)
    combat_state['flares'] = remain


def _update_player_vapor_trail(dt):
    """Capped, cosmetic wing-vapor puffs for fast turns; no aerodynamic model."""
    trail = combat_state.setdefault('player_vapor', [])
    active = (combat_state.get('active') and PF.get('engine') == 'jet'
              and throttle > 0.78 and speed > PF.get('min', 0.0) + 0.66 * (PF.get('max', 1.0) - PF.get('min', 0.0))
              and abs(bank) > 16.0 and current is not None
              and (pos[1] - current.ground(pos[0], pos[2])) > 650.0)
    combat_state['vapor_clock'] = max(0.0, float(combat_state.get('vapor_clock', 0.0)) - dt)
    if active and combat_state['vapor_clock'] <= 0.0:
        fx, fy, fz = _combat_forward_vector()
        hr = math.radians(heading)
        right = (math.cos(hr), 0.0, -math.sin(hr))
        span = clamp(float(PF.get('hit_r', 14.0)) * 1.25, 18.0, 34.0)
        for sign in (-1.0, 1.0):
            p = (pos[0] + right[0] * span * sign - fx * 10.0,
                 pos[1] - fy * 10.0 + 1.0,
                 pos[2] + right[2] * span * sign - fz * 10.0)
            puff = Entity(model='sphere', position=p, scale=(0.26, 0.20, 0.68),
                          color=Color(0.78, 0.88, 0.97, 0.26), unlit=True)
            try:
                puff.setTransparency(TransparencyAttrib.MAlpha)
            except Exception:
                pass
            trail.append({'entity': puff, 'age': 0.0, 'life': 2.25})
        combat_state['vapor_clock'] = 0.16
        while len(trail) > 36:
            old = trail.pop(0)
            if old.get('entity') is not None:
                destroy(old['entity'])
    remaining = []
    for puff in trail:
        puff['age'] += dt
        ent = puff.get('entity')
        life = max(0.01, float(puff.get('life', 2.25)))
        ratio = clamp(1.0 - puff['age'] / life, 0.0, 1.0)
        if ent is None or ratio <= 0.0:
            if ent is not None:
                destroy(ent)
            continue
        ent.setColorScale(1, 1, 1, 0.24 * ratio)
        ent.scale = (0.26 + 0.30 * (1.0 - ratio), 0.20 + 0.18 * (1.0 - ratio),
                     0.68 + 0.50 * (1.0 - ratio))
        remaining.append(puff)
    combat_state['player_vapor'] = remaining


def _spawn_rival_visual_streak(rival, now):
    """A straight, non-steering visual streak. It never homes, collides or damages."""
    hr, pr = math.radians(rival['heading']), math.radians(rival.get('pitch', 0.0))
    cp = math.cos(pr)
    direction = (math.sin(hr) * cp, math.sin(pr), math.cos(hr) * cp)
    start = (rival['pos'][0] + direction[0] * 22.0,
             rival['pos'][1] + direction[1] * 22.0,
             rival['pos'][2] + direction[2] * 22.0)
    ent = _make_arcade_rocket(start, rival['heading'], rival.get('pitch', 0.0),
                              Color(1.0, 0.48, 0.22, 1))
    combat_state['enemy_streaks'].append({
        'entity': ent, 'pos': list(start),
        'velocity': (direction[0] * 920.0, direction[1] * 920.0, direction[2] * 920.0),
        'life': 4.2, 'smoke': [], 'trail_clock': 0.0, 'warned': False,
    })
    play_combat_alarm('launch', gap=2.0)
    set_combat_alert('RIVAL LAUNCH EVENT', 'warning', 1.5)


def _update_enemy_visual_streaks(dt):
    remaining = []
    for streak in combat_state.get('enemy_streaks', []):
        streak['life'] -= dt
        streak['trail_clock'] -= dt
        p = streak['pos']
        vx, vy, vz = streak['velocity']
        p[0] += vx * dt; p[1] += vy * dt; p[2] += vz * dt
        ent = streak.get('entity')
        if ent is not None:
            ent.position = Vec3(*p)
        if streak['trail_clock'] <= 0.0:
            _spawn_smoke_puff(tuple(p), streak['smoke'])
            streak['trail_clock'] = 0.075
        _update_smoke_trail(streak['smoke'], dt)
        # This is only a proximity cue for a non-colliding visual streak.
        distance = math.dist(tuple(p), (pos[0], pos[1], pos[2]))
        if distance < 1050.0 and not streak.get('warned'):
            streak['warned'] = True
            play_combat_alarm('incoming', gap=1.6)
            set_combat_alert('INBOUND VISUAL HAZARD  /  NO COLLISION MODEL', 'danger', 2.0)
        if streak['life'] <= 0.0:
            if ent is not None:
                destroy(ent)
            _clear_combat_effects([{'smoke': streak['smoke']}])
        else:
            remaining.append(streak)
    combat_state['enemy_streaks'] = remaining


def _apply_random_module_damage(now):
    modules = aircraft_damage_state.setdefault('modules', {})
    available = [name for name, health in modules.items() if float(health) > 0.0]
    if not available:
        set_combat_alert('AIRFRAME CRITICAL  /  ALL MODULES FAILED', 'danger', 2.0)
        return
    selected = random.choice(available)
    amount = random.uniform(10.0, 19.0)
    result = _apply_aircraft_damage(selected, amount, reason='encounter pressure', silent=True)
    if result:
        _, before, after = result
        set_combat_alert('%s  /  %s  %d%%' % (selected, _integrity_status(after), round(after)), 'danger', 2.2)
        message.text, message.color = 'AIRFRAME DAMAGE  /  %s %d%%' % (selected, round(after)), color.orange
        objective['msg_until'] = now + 2.2
        # Keep Stage 5 telemetry fields populated for dashboards made against older builds.
        legacy_key = selected if selected in PLAYER_DAMAGE_MODULES else 'FLIGHT RESPONSE'
        legacy_level = 0 if after >= 75 else (1 if after >= 35 else 2)
        combat_state.setdefault('player_modules', {})[legacy_key] = max(
            int(combat_state.get('player_modules', {}).get(legacy_key, 0)), legacy_level)
        combat_state['damage_count'] = sum(1 for value in modules.values() if float(value) < 99.9)
        update_airframe_damage_ui(force=True)
        update_combat_hud()



def _find_runway_base(world, x, z):
    """Return the nearest runway corridor containing the given world position."""
    for base in getattr(world, 'bases', []):
        dx, dz = x - base.cx, z - base.cz
        along, cross = (dz, dx) if base.rot90 else (dx, dz)
        if abs(along) <= base.length * 0.5 + 25.0 and abs(cross) <= 38.0:
            return base, along, cross
    return None


def _runway_heading_error(base, aircraft_heading):
    runway_axis = 0.0 if base.rot90 else 90.0
    delta_a = abs((aircraft_heading - runway_axis + 180.0) % 360.0 - 180.0)
    delta_b = abs((aircraft_heading - (runway_axis + 180.0) + 180.0) % 360.0 - 180.0)
    return min(delta_a, delta_b)


def update_airframe_damage_ui(force=False):
    if 'airframe_hud_root' not in globals() or not airframe_hud_root.enabled:
        return
    modules = aircraft_damage_state.get('modules', {})
    mode = aircraft_damage_state.get('mode', 'plane')
    lines = [CRAFTS[craft_idx]['name'] + '  /  ' + ('LANDED' if aircraft_damage_state.get('landed') else 'AIRBORNE')]
    for name, health in modules.items():
        lines.append('%-16s %3d%%  %s' % (name[:16], round(float(health)), _integrity_status(health)))
    if aircraft_damage_state.get('repairing'):
        progress = clamp(aircraft_damage_state.get('repair_elapsed', 0.0) / max(0.1, aircraft_damage_state.get('repair_duration', 1.0)), 0, 1)
        lines.append('SERVICE  /  %d%%' % round(progress * 100))
    elif _aircraft_emergency_advised():
        lines.append('STATUS  /  EMERGENCY LANDING ADVISED')
    else:
        lines.append('STATUS  /  AIRFRAME SERVICEABLE')
    airframe_hud_text.text = '\n'.join(lines)
    airframe_hud_text.color = Color(1.0, 0.66, 0.38, 1) if _aircraft_emergency_advised() else Color(0.86, 0.92, 0.96, 1)


def toggle_airframe_panel():
    airframe_hud_root.enabled = not airframe_hud_root.enabled
    if airframe_hud_root.enabled:
        update_airframe_damage_ui(force=True)


def _begin_airbase_repair():
    global speed, throttle, ai_mode
    if current is None or aircraft_damage_state.get('repairing'):
        return
    mode = PF.get('mode', 'plane')
    agl = pos[1] - current.ground(pos[0], pos[2])
    base_hit_test = _find_runway_base(current, pos[0], pos[2])
    parked = (aircraft_damage_state.get('landed') and speed < 1.8) if mode == 'plane' else (
        mode in ('heli', 'balloon') and agl <= 4.5 and speed < 3.0 and abs(last_vs) < 1.8)
    if not parked or base_hit_test is None:
        message.text, message.color = 'AIRBASE SERVICE  /  LAND ON A RUNWAY AND STOP NEAR THE BASE', color.yellow
        objective['msg_until'] = monotonic() + 3.5
        return
    if _aircraft_damage_total() < 0.5:
        message.text, message.color = 'AIRFRAME SERVICEABLE  /  NO REPAIRS REQUIRED', color.lime
        objective['msg_until'] = monotonic() + 2.5
        return
    missing = sum(100.0 - float(v) for v in aircraft_damage_state.get('modules', {}).values())
    state = aircraft_damage_state
    state['repairing'] = True
    state['landed'] = True
    state['repair_elapsed'] = 0.0
    state['repair_duration'] = clamp(5.0 + missing / 85.0, 5.0, 15.0)
    state['service_base'] = base_hit_test[0].label
    speed = 0.0
    throttle = 0.0
    ai_mode = False
    message.text, message.color = 'AIRBASE SERVICE  /  REPAIRS IN PROGRESS', color.cyan
    objective['msg_until'] = monotonic() + 2.5
    update_airframe_damage_ui(force=True)


def _advance_airbase_repair(dt):
    global speed, throttle, pitch, bank
    state = aircraft_damage_state
    if not state.get('repairing'):
        return False
    state['repair_elapsed'] += dt
    speed = 0.0
    throttle = 0.0
    pitch = move_toward(pitch, 0.0, 8.0 * dt)
    bank = move_toward(bank, 0.0, 10.0 * dt)
    ground = current.ground(pos[0], pos[2])
    pos[1] = ground + max(2.7, CRASH_ALTITUDE + PF.get('hit_r', 5.0) * 0.15)
    if state['repair_elapsed'] >= state['repair_duration']:
        _repair_aircraft_now()
        state['landed'] = True
        message.text, message.color = 'AIRBASE SERVICE COMPLETE  /  ALL MODULES RESTORED', color.lime
        objective['msg_until'] = monotonic() + 4.0
        if airframe_smoke is not None:
            airframe_smoke.enabled = False
        update_airframe_damage_ui(force=True)
    return True


def _update_runway_roll(dt, roll_cmd):
    """Low-complexity ground roll for fixed-wing landing, taxi and takeoff."""
    global speed, throttle, heading, pitch, bank
    if aircraft_damage_state.get('repairing'):
        _advance_airbase_repair(dt)
        return
    brake = 1.0 if held_keys.get('backspace', 0) else 0.0
    target_ground_speed = max(0.0, throttle * PF['max'] * 0.55)
    speed += (target_ground_speed - speed) * (1.0 - math.exp(-0.85 * dt))
    if brake:
        speed = max(0.0, speed - 48.0 * dt)
    heading += clamp(roll_cmd, -1.0, 1.0) * 12.0 * dt
    pitch = move_toward(pitch, 0.0, 5.0 * dt)
    bank = move_toward(bank, 0.0, 8.0 * dt)
    hr = math.radians(heading)
    pos[0] += math.sin(hr) * speed * dt
    pos[2] += math.cos(hr) * speed * dt
    pos[1] = current.ground(pos[0], pos[2]) + max(2.7, CRASH_ALTITUDE + PF.get('hit_r', 5.0) * 0.15)
    takeoff_speed = max(PF.get('stall', 0.0) * 1.05, PF['min'] + 8.0)
    if _find_runway_base(current, pos[0], pos[2]) is None:
        aircraft_damage_state['landed'] = False
        aircraft_damage_state['takeoff_grace_until'] = 0.0
        return
    if throttle > 0.72 and speed >= takeoff_speed:
        aircraft_damage_state['landed'] = False
        aircraft_damage_state['takeoff_grace_until'] = clock + 1.4
        message.text, message.color = 'TAKEOFF  /  PITCH UP TO CLIMB', color.cyan
        objective['msg_until'] = monotonic() + 2.5


def _register_runway_touchdown(base, vertical_speed):
    """Classify a runway touchdown and preserve moderate hard-landing damage."""
    global throttle
    gear = _aircraft_module_health('LANDING GEAR')
    align_error = _runway_heading_error(base, heading)
    speed_limit = max(PF.get('stall', PF['min']) * 1.25, PF['min'] + 16.0)
    gentle = (speed <= speed_limit and vertical_speed >= -5.0 and vertical_speed <= 2.5
              and abs(bank) <= 16.0 and -9.0 <= pitch <= 12.0 and align_error <= 22.0 and gear >= 30.0)
    survivable = (speed <= speed_limit * 1.18 and vertical_speed >= -9.0
                  and abs(bank) <= 28.0 and align_error <= 34.0)
    if not gentle and not survivable:
        return False
    if not gentle:
        _apply_aircraft_damage('LANDING GEAR', random.uniform(18.0, 32.0), 'hard runway touchdown', silent=True)
        wing_names = [n for n in ('LEFT WING', 'RIGHT WING') if n in aircraft_damage_state.get('modules', {})]
        if wing_names and abs(bank) > 18.0:
            _apply_aircraft_damage(random.choice(wing_names), random.uniform(7.0, 14.0), 'hard runway touchdown', silent=True)
        message.text, message.color = 'HARD LANDING  /  AIRFRAME INSPECTION REQUIRED', color.orange
    else:
        message.text, message.color = 'RUNWAY LANDING  /  TAXI TO A STOP', color.lime
    aircraft_damage_state['landed'] = True
    aircraft_damage_state['takeoff_grace_until'] = 0.0
    throttle = min(throttle, 0.18)
    pos[1] = current.ground(pos[0], pos[2]) + max(2.7, CRASH_ALTITUDE + PF.get('hit_r', 5.0) * 0.15)
    objective['msg_until'] = monotonic() + 3.0
    update_airframe_damage_ui(force=True)
    return True

def _combat_disable_rival(rival, now):
    rival['alive'] = False
    combat_state['disabled'] += 1
    for key in ('root', 'radar_marker', 'radar_ui_marker'):
        ent = rival.get(key)
        if ent is not None:
            ent.enabled = False
    message.text, message.color = '%s DISABLED  /  ENCOUNTER HIT CONFIRMED' % rival['name'], color.lime
    objective['msg_until'] = now + 2.5
    live = _combat_live_rivals()
    if live:
        if combat_state.get('selected_id') == rival['id']:
            combat_state['selected_id'] = live[0]['id']
            combat_state['lock_progress'] = 0.0
    else:
        combat_state['active'] = False
        combat_button.text = 'START NEXT WAVE  [B]'
        message.text, message.color = 'WAVE COMPLETE  /  ALL RIVALS DISABLED', color.lime
        objective['msg_until'] = now + 5.0
        combat_state['message_until'] = now + 5.0
        _clear_combat_effects(combat_state.get('projectiles', []))
        _clear_combat_effects(combat_state.get('enemy_streaks', []))
        _clear_combat_effects(combat_state.get('player_vapor', []))
        combat_state['player_vapor'] = []
        combat_state['projectiles'] = []
        combat_state['enemy_streaks'] = []
        radar_hud_root.enabled = False
        radar_button.text = 'RADAR DISPLAY  [U]'
        set_combat_ui_mode(False)
    update_combat_hud()


def _combat_hit_rival(rival, now):
    """Apply one non-graphic arcade hit to an NPC aircraft."""
    if not rival.get('alive'):
        return
    rival['integrity'] = max(0, int(rival['integrity']) - 1)
    rival['tag_flash'] = 0.60
    rival['forced_evasive_until'] = now + 2.0
    rival['evasive_sign'] *= -1.0
    combat_state['hits'] += 1
    if rival['marker3d'] is not None:
        rival['marker3d'].color = Color(1.0, 0.78, 0.20, 1)
        rival['marker3d'].scale = 1.0 + (3 - rival['integrity']) * 0.15
    if rival['integrity'] <= 0:
        _combat_disable_rival(rival, now)
    else:
        stage = 'DAMAGED' if rival['integrity'] == 2 else 'CRITICAL'
        message.text, message.color = '%s  /  %s  /  %d HITS TO DISABLE' % (
            rival['name'], stage, rival['integrity']), color.orange if rival['integrity'] == 2 else color.red
        objective['msg_until'] = now + 1.8
    update_combat_hud()
    update_combat_radar()


def fire_selected_rival():
    """Launch a fixed-direction, non-guided arcade energy bolt after game lock."""
    if not combat_state.get('active'):
        return
    if CRAFTS[craft_idx].get('combat_class') != 'military_jet':
        message.text, message.color = 'SELECT THE FALCON F-9 OR SPECTER FW-1 IN THE HANGAR', color.yellow
        objective['msg_until'] = monotonic() + 2.0
        return
    now = monotonic()
    if now < combat_state.get('shot_cooldown', 0.0):
        return
    rival = _combat_selected_rival()
    if rival is None:
        if combat_state.get('spawn_queue'):
            set_combat_alert('CONTACTS STILL SPAWNING', 'warning', 1.2)
        else:
            set_combat_alert('NO ACTIVE CONTACT SELECTED', 'warning', 1.2)
        return
    if combat_state.get('lock_state') != 'LOCKED' or combat_state.get('lock_progress', 0.0) < 1.0:
        set_combat_alert('NO GAME LOCK  /  KEEP CONTACT IN FRONT', 'warning', 1.4)
        return
    # Cap active visuals so holding/repeatedly tapping F cannot create an
    # unbounded number of projectile and smoke entities.
    active_shots = combat_state.get('projectiles', [])
    if len(active_shots) >= 3:
        set_combat_alert('FIRING EFFECT LIMIT  /  WAIT FOR A SHOT TO EXPIRE', 'warning', 1.2)
        return
    fx, fy, fz = _combat_forward_vector()
    start = (pos[0] + fx * 18.0, pos[1] + fy * 18.0, pos[2] + fz * 18.0)
    rocket = None
    try:
        rocket = _make_arcade_rocket(start, heading, pitch, Color(0.30, 0.90, 1.0, 1))
        combat_state['projectiles'].append({
            'entity': rocket, 'pos': list(start),
            'velocity': (fx * 1400.0, fy * 1400.0, fz * 1400.0),
            'life': 3.2, 'smoke': [], 'trail_clock': 0.0,
        })
    except Exception:
        if rocket is not None:
            try:
                destroy(rocket)
            except Exception:
                pass
        import traceback
        traceback.print_exc()
        set_combat_alert('FIRING EFFECT FAILED  /  SEE TERMINAL', 'danger', 3.0)
        return
    combat_state['shot_cooldown'] = now + 0.65
    combat_state['shots_fired'] += 1
    set_combat_alert('ARCADE ENERGY BOLT RELEASED', 'info', 1.0)
    update_combat_hud()


def _update_combat_projectiles(dt, now):
    """Advance fixed-direction, non-guided arcade bolts with capped smoke."""
    remaining = []
    for shot in list(combat_state.get('projectiles', [])):
        ent = shot.get('entity')
        try:
            shot['life'] -= dt
            shot['trail_clock'] -= dt
            old = shot['pos']
            vx, vy, vz = shot['velocity']
            new_pos = [old[0] + vx * dt, old[1] + vy * dt, old[2] + vz * dt]
            shot['pos'] = new_pos
            if ent is not None:
                ent.position = Vec3(*new_pos)
            if shot['trail_clock'] <= 0.0:
                _spawn_smoke_puff(tuple(new_pos), shot['smoke'])
                shot['trail_clock'] = 0.095
            _update_smoke_trail(shot['smoke'], dt)
            hit = None
            for rival in _combat_live_rivals():
                if math.dist(new_pos, tuple(rival['pos'])) <= 135.0:
                    hit = rival
                    break
            if hit is not None:
                if ent is not None:
                    destroy(ent)
                _clear_combat_effects([{'smoke': shot['smoke']}])
                _combat_hit_rival(hit, now)
                continue
            if shot['life'] <= 0.0:
                if ent is not None:
                    destroy(ent)
                _clear_combat_effects([{'smoke': shot['smoke']}])
                continue
            remaining.append(shot)
        except Exception as exc:
            # A temporary visual error must not terminate the simulator loop.
            import traceback
            traceback.print_exc()
            if ent is not None:
                try:
                    destroy(ent)
                except Exception:
                    pass
            _clear_combat_effects([{'smoke': shot.get('smoke', [])}])
            set_combat_alert('PROJECTILE EFFECT RECOVERED: %s' % exc, 'warning', 2.5)
    combat_state['projectiles'] = remaining


def _update_combat_rival(rival, dt, now):
    """Simple, deliberately game-like steering for one rival aircraft."""
    W = current
    x, y, z = rival['pos']
    if now >= rival.get('ground_check_at', 0.0):
        try:
            rival['ground_y'] = W.ground(x, z)
        except Exception:
            rival['ground_y'] = rival.get('ground_y', y - 520.0)
        rival['ground_check_at'] = now + 0.85
    local_ground = rival.get('ground_y', y - 520.0)
    dx, dz = pos[0] - x, pos[2] - z
    distance = math.hypot(dx, dz)
    if distance > min(9000.0, W.half * 0.88):
        rival['state'] = 'DISENGAGE'
        target_heading = math.degrees(math.atan2(-x, -z))
        target_alt = local_ground + 1000.0
        speed_target = rival['cruise'] * 0.92
    elif distance > 5200.0:
        rival['state'] = 'PATROL'
        target_heading = rival['heading'] + 22.0 * math.sin(now * 0.23 + rival['phase'])
        target_alt = max(W.ground(x, z) + 760.0, pos[1] + 420.0)
        speed_target = rival['cruise'] * 0.94
    elif distance > 2400.0:
        rival['state'] = 'INTERCEPT'
        target_heading = math.degrees(math.atan2(dx, dz))
        target_alt = pos[1] + 180.0
        speed_target = rival['cruise']
    else:
        rival['state'] = 'EVASIVE'
        # Weave around the player using a slowly changing game-state orbit, not a real intercept solution.
        side = rival['evasive_sign']
        target_heading = math.degrees(math.atan2(dx, dz)) + side * 48.0
        target_alt = pos[1] + 260.0 * math.sin(now * 0.7 + rival['phase'])
        speed_target = rival['cruise'] * 1.08
        if now >= rival['evasive_until']:
            rival['evasive_sign'] *= -1.0
            rival['evasive_until'] = now + 2.6 + (rival['id'] % 3) * 0.5

    # A recent game hit briefly makes the rival weave away.
    if now < rival.get('forced_evasive_until', 0.0):
        rival['state'] = 'EVASIVE'
        target_heading += rival['evasive_sign'] * 34.0
        target_alt += 90.0 * math.sin(now * 1.8 + rival['phase'])
        speed_target = rival['cruise'] * 1.04

    # Keep NPCs inside the playable area and above local terrain.
    target_heading = target_heading % 360.0
    delta = _combat_angle_delta(target_heading, rival['heading'])
    max_turn = rival['turn_rate'] * dt
    turn = clamp(delta, -max_turn, max_turn)
    rival['heading'] = (rival['heading'] + turn) % 360.0
    rival['bank'] = clamp(turn / max(dt, 1e-4) * 1.05, -48.0, 48.0)
    target_alt = max(target_alt, local_ground + 520.0)
    vertical_step = clamp(target_alt - y, -42.0 * dt, 42.0 * dt)
    rival['pos'][1] += vertical_step
    rival['speed'] += (speed_target - rival['speed']) * (1.0 - math.exp(-0.7 * dt))
    hr = math.radians(rival['heading'])
    rival['pos'][0] += math.sin(hr) * rival['speed'] * dt
    rival['pos'][2] += math.cos(hr) * rival['speed'] * dt
    rival['pitch'] = clamp(math.degrees(math.atan2(vertical_step, max(1.0, rival['speed'] * dt))) * 0.08, -12.0, 12.0)
    if max(abs(rival['pos'][0]), abs(rival['pos'][2])) > W.half * 0.84:
        rival['state'] = 'DISENGAGE'
    root = rival.get('root')
    if root is not None:
        root.position = Vec3(*rival['pos'])
        root.rotation_y = rival['heading']
        root.rotation_x = -rival['pitch']
        root.rotation_z = rival['bank']
    marker = rival.get('radar_marker')
    if marker is not None:
        marker.position = (rival['pos'][0] / (2.0 * W.half), rival['pos'][2] / (2.0 * W.half), -1)
        marker.color = Color(1.0, 0.72, 0.20, 1) if rival['id'] == combat_state.get('selected_id') else Color(1.0, 0.25, 0.20, 1)
        marker.scale = 0.026 if rival['id'] == combat_state.get('selected_id') else 0.020
    for flame_index, flame in enumerate(rival.get('flames', [])):
        if flame is not None:
            pulse = 0.72 + 0.22 * math.sin(now * 17.0 + flame_index * 0.8)
            flame.scale = (0.12, 0.12, pulse)
    if rival.get('tag_flash', 0.0) > 0:
        rival['tag_flash'] = max(0.0, rival['tag_flash'] - dt)
        if rival.get('marker3d') is not None:
            rival['marker3d'].color = Color(1.0, 0.78, 0.20, 1) if rival['tag_flash'] > 0.20 else Color(1.0, 0.22, 0.18, 0.92)

    # Close-range encounter pressure now creates random, non-graphic module damage.
    if distance < 1250.0 and now >= rival['next_challenge']:
        rival['next_challenge'] = now + 7.5 + (rival['id'] % 3) * 1.4
        _apply_random_module_damage(now)
    # Rivals occasionally emit a visual-only streak along their current heading.
    # It has no seeker, collision, damage, or steering behaviour.
    if distance < 5200.0 and now >= rival.get('next_launch', now + 999.0):
        rival['next_launch'] = now + 10.0 + (rival['id'] % 3) * 2.0
        _spawn_rival_visual_streak(rival, now)


def update_combat_hud():
    if not combat_state.get('active') and not combat_state.get('rivals'):
        combat_hud_root.enabled = False
        return
    combat_hud_root.enabled = True
    live = _combat_live_rivals()
    selected = next((r for r in live if r['id'] == combat_state.get('selected_id')), None)
    combat_status_text.text = 'AIRSPACE LIVE  /  CONTACTS %02d  /  DISABLED %02d' % (len(live), combat_state['disabled'])
    if selected is not None:
        d = math.dist((pos[0], pos[1], pos[2]), tuple(selected['pos']))
        combat_target_text.text = '%s  ·  %s  ·  %.1f KM  ·  %s' % (
            selected['name'], selected['state'], d / 1000.0, combat_state.get('lock_state', 'SEARCH'))
    else:
        if combat_state.get('spawn_queue'):
            combat_target_text.text = 'SPAWNING CONTACTS  /  %d REMAINING' % len(combat_state['spawn_queue'])
        else:
            combat_target_text.text = 'WAVE COMPLETE  /  PRESS B FOR NEXT WAVE' if not live else 'NO CONTACT SELECTED'
    modules = aircraft_damage_state.get('modules', {})
    damaged = [('%s %d%%' % (name, round(float(health))))
               for name, health in modules.items() if float(health) < 99.9]
    if damaged:
        combat_damage_text.text = 'AIRFRAME  /  ' + '   '.join(damaged[:2])
        combat_damage_text.color = Color(1.0, 0.55, 0.28, 1) if _aircraft_damage_total() >= 35.0 else Color(1.0, 0.78, 0.38, 1)
    else:
        combat_damage_text.text = 'AIRFRAME  /  ALL SYSTEMS NOMINAL'
        combat_damage_text.color = Color(0.48, 0.94, 0.74, 1)
    total = max(1, int(combat_state.get('wave_size', 3)))
    progress = clamp(float(combat_state.get('disabled', 0)) / total, 0.0, 1.0)
    combat_team_blue.scale = (0.405 * (1.0 - progress), 0.009)
    combat_team_blue.position = (-0.2025, 0.417, 0.60)
    combat_team_amber.scale = (max(0.001, 0.405 * progress), 0.009)
    combat_team_amber.position = (0.2025, 0.417, 0.59)
    agl = max(0.0, pos[1] - current.ground(pos[0], pos[2])) if current is not None else 0.0
    left_wing = _aircraft_module_health('LEFT WING', _aircraft_module_health('MAIN ROTOR'))
    right_wing = _aircraft_module_health('RIGHT WING', _aircraft_module_health('TAIL ROTOR'))
    engine_health = _aircraft_module_health('ENGINE', _aircraft_module_health('BURNER'))
    controls_health = _aircraft_module_health('FLIGHT CONTROLS', _aircraft_module_health('FLIGHT RESPONSE'))
    combat_telemetry_text.text = (
        'IAS   %4.0f km/h     ALT  %5.0f m\n'
        'HDG   %03.0f°          V/S  %+4.0f m/s\n'
        'THR   %3.0f%%           G    %3.1f\n'
        'ENG   %3.0f%%           CTRL %3.0f%%\n'
        'WING  L %3.0f%% / R %3.0f%%   AGL %4.0f m' %
        (speed * 3.6, pos[1], heading % 360, last_vs, throttle * 100.0, load_g,
         engine_health, controls_health, left_wing, right_wing, agl))
    update_combat_radar()


def _update_combat(dt):
    if not combat_state.get('active'):
        if combat_state.get('message_until', 0.0) and monotonic() > combat_state['message_until'] and not _combat_live_rivals():
            combat_hud_root.enabled = False
            combat_state['message_until'] = 0.0
        _update_flare_particles(dt)
        _update_player_vapor_trail(dt)
        return
    now = monotonic()
    combat_state['elapsed'] += dt

    # Spread NPC construction across frames instead of building three complete
    # aircraft meshes synchronously inside the B-key input callback.
    queue = combat_state.get('spawn_queue', [])
    if queue and now >= combat_state.get('next_spawn_at', 0.0):
        spawn_index = queue.pop(0)
        try:
            rival_id = combat_state['next_id']
            rival = _combat_make_rival(rival_id, spawn_index)
            combat_state['next_id'] = rival_id + 1
            combat_state['rivals'].append(rival)
            if combat_state.get('selected_id') is None:
                combat_state['selected_id'] = rival['id']
            combat_state['next_spawn_at'] = now + 0.28
            if not queue:
                set_combat_alert('ALL CONTACTS SPAWNED', 'info', 1.1)
        except Exception as exc:
            combat_state['spawn_queue'] = []
            combat_state['spawn_error'] = str(exc)
            message.text, message.color = 'AIR ENCOUNTER SPAWN FAILED: %s' % exc, color.red
            objective['msg_until'] = monotonic() + 5.0
            if not _combat_live_rivals():
                stop_combat(silent=True)
            return
        update_combat_hud()
        update_combat_radar()

    _update_combat_lock(dt)
    _update_combat_projectiles(dt, now)
    _update_enemy_visual_streaks(dt)
    _update_flare_particles(dt)
    _update_player_vapor_trail(dt)
    for rival in _combat_live_rivals():
        _update_combat_rival(rival, dt, now)
    if now >= combat_state.get('alert_until', 0.0):
        combat_alert_text.text = ''
    if int(combat_state['elapsed'] * 4) != int((combat_state['elapsed'] - dt) * 4):
        update_combat_hud()
        update_combat_radar()


# =====================================================================
#  STAGES 7 + 8: ENGINEERING FLIGHT MODEL + EXPERIMENT TELEMETRY LAB
#  This is an explicitly estimated analysis model, not certified aircraft data.
# =====================================================================
engineering_state = {
    'panel': False, 'recording': False, 'samples': [], 'sample_timer': 0.0,
    'panel_timer': 0.0, 'last_sample': None, 'last_export': '',
    'record_started': 0.0, 'sample_limit': 18000,
}
engineering_panel = None


def _isa_air_density(altitude_m):
    """Troposphere ISA approximation; returns kg/m^3, bounded for game altitudes."""
    h = clamp(float(altitude_m), 0.0, 11000.0)
    temperature = max(216.65, 288.15 - 0.0065 * h)
    pressure = 101325.0 * (temperature / 288.15) ** 5.2558797
    return pressure / (287.05 * temperature)


def _engineering_reference_values():
    """Transparent generic estimates; replace with measured/spec data per aircraft."""
    spec = CRAFTS[craft_idx]
    size = max(4.0, float(spec.get('size', 11.0)))
    mode = PF.get('mode', 'plane')
    # Generic scale-based defaults. These are deliberately marked ESTIMATED in the UI.
    mass = float(PF.get('mass_kg', max(650.0, size ** 3 * 1.05)))
    area = float(PF.get('wing_area_m2', max(10.0, size ** 2 * 2.05)))
    cd0 = float(PF.get('cd0', 0.028))
    induced = float(PF.get('induced_drag_k', 0.052))
    cl_alpha = float(PF.get('cl_alpha_per_deg', 0.095))
    cl_max = float(PF.get('cl_max', 1.45))
    return mode, mass, area, cd0, induced, cl_alpha, cl_max


def calculate_engineering_snapshot(dt=0.0):
    """Compute readable engineering estimates without changing the flight integrator."""
    mode, mass, area, cd0, induced, cl_alpha, cl_max = _engineering_reference_values()
    v = max(0.0, float(speed))
    altitude = max(0.0, float(pos[1]))
    rho = _isa_air_density(altitude)
    q = 0.5 * rho * v * v
    gamma = math.degrees(math.asin(clamp(float(last_vs) / max(v, 1.0), -0.95, 0.95)))
    alpha = clamp(float(pitch) - gamma, -18.0, 28.0)
    cl = clamp(0.22 + cl_alpha * alpha, -0.65, cl_max)
    cd = cd0 + induced * cl * cl
    lift = q * area * cl
    drag = q * area * cd
    weight = mass * 9.80665
    # Propulsive output is a normalised estimate unless the aircraft spec supplies max_thrust_n.
    thrust_max = float(PF.get('max_thrust_n', max(1800.0, mass * 5.2)))
    engine_health = _aircraft_module_health('ENGINE') / 100.0 if 'ENGINE' in aircraft_damage_state.get('modules', {}) else 1.0
    thrust = throttle * thrust_max * engine_health
    result = {
        'time_s': float(clock), 'speed_mps': v, 'speed_kmh': v * 3.6,
        'altitude_m': altitude, 'agl_m': altitude - float(current.ground(pos[0], pos[2])) if current else altitude,
        'heading_deg': float(heading) % 360.0, 'pitch_deg': float(pitch), 'bank_deg': float(bank),
        'vertical_speed_mps': float(last_vs), 'g_load': float(load_g), 'throttle_pct': float(throttle) * 100.0,
        'density_kg_m3': rho, 'dynamic_pressure_pa': q, 'angle_of_attack_deg': alpha,
        'lift_coefficient_est': cl, 'drag_coefficient_est': cd,
        'lift_n_est': lift, 'drag_n_est': drag, 'thrust_n_est': thrust,
        'weight_n_est': weight, 'lift_weight_ratio_est': lift / max(weight, 1.0),
        'engine_health_pct': engine_health * 100.0, 'aircraft_mode': mode,
        'model_quality': 'ESTIMATED_GENERIC',
        'flight_model': flight_model_mode,
        'sideslip_deg': flight_dynamics.last.get('sideslip_deg', 0.0),
        'roll_rate_dps': flight_dynamics.last.get('roll_rate_dps', 0.0),
        'pitch_rate_dps': flight_dynamics.last.get('pitch_rate_dps', 0.0),
        'yaw_rate_dps': flight_dynamics.last.get('yaw_rate_dps', 0.0),
        'vertical_accel_mps2': flight_dynamics.last.get('vertical_accel_mps2', 0.0),
        'stall_margin_deg': flight_dynamics.last.get('stall_margin_deg', 99.0),
    }
    if flight_model_mode == 'ADVANCED' and flight_dynamics.last:
        diag = flight_dynamics.last
        result.update({
            'speed_mps': diag.get('airspeed_mps', v),
            'speed_kmh': diag.get('airspeed_mps', v) * 3.6,
            'density_kg_m3': diag.get('density_kg_m3', rho),
            'dynamic_pressure_pa': diag.get('dynamic_pressure_pa', q),
            'angle_of_attack_deg': diag.get('angle_of_attack_deg', alpha),
            'lift_coefficient_est': diag.get('cl_est', cl),
            'drag_coefficient_est': diag.get('cd_est', cd),
            'lift_n_est': diag.get('lift_n_est', lift),
            'drag_n_est': diag.get('drag_n_est', drag),
            'thrust_n_est': diag.get('thrust_n_est', thrust),
            'lift_weight_ratio_est': diag.get('lift_n_est', lift) / max(weight, 1.0),
        })
    return result


ENGINEERING_FIELDS = [
    'time_s','speed_mps','speed_kmh','altitude_m','agl_m','heading_deg','pitch_deg','bank_deg',
    'vertical_speed_mps','g_load','throttle_pct','density_kg_m3','dynamic_pressure_pa',
    'angle_of_attack_deg','lift_coefficient_est','drag_coefficient_est','lift_n_est','drag_n_est',
    'thrust_n_est','weight_n_est','lift_weight_ratio_est','engine_health_pct','aircraft_mode','model_quality',
    'flight_model','sideslip_deg','roll_rate_dps','pitch_rate_dps','yaw_rate_dps','vertical_accel_mps2','stall_margin_deg'
]


def toggle_engineering_panel():
    global engineering_panel
    engineering_state['panel'] = not engineering_state['panel']
    if engineering_panel is None:
        engineering_panel = Text('', parent=camera.ui, position=(-0.865, 0.205), origin=(-0.5, 0.5),
                                 scale=0.72, color=Color(0.68, 0.91, 0.83, 1), background=True,
                                 enabled=False)
    engineering_panel.enabled = engineering_state['panel']
    if engineering_panel.enabled:
        _update_engineering_panel(force=True)


def _update_engineering_panel(force=False):
    if not engineering_state['panel'] or engineering_panel is None:
        return
    if not force and engineering_state['panel_timer'] < 0.18:
        return
    engineering_state['panel_timer'] = 0.0
    try:
        d = calculate_engineering_snapshot()
        rec = 'RECORDING' if engineering_state['recording'] else 'STANDBY'
        engineering_panel.text = (
            'ENGINEERING LAB  /  STAGES 7+8+10\n'
            f'FLIGHT MODEL    {flight_model_mode}\n'
            'MODEL: GENERIC ESTIMATE  |  NOT CALIBRATED\n'
            f'LOGGER: {rec}   SAMPLES: {len(engineering_state["samples"])}\n'
            f'AIRSPEED       {d["speed_kmh"]:7.1f} km/h\n'
            f'ALTITUDE       {d["altitude_m"]:7.0f} m   AGL {d["agl_m"]:6.0f} m\n'
            f'AOA            {d["angle_of_attack_deg"]:7.2f} deg\n'
            f'DYNAMIC PRESS  {d["dynamic_pressure_pa"]:7.0f} Pa\n'
            f'LIFT (EST)     {d["lift_n_est"]:7.0f} N\n'
            f'DRAG (EST)     {d["drag_n_est"]:7.0f} N\n'
            f'THRUST (EST)   {d["thrust_n_est"]:7.0f} N\n'
            f'LIFT / WEIGHT  {d["lift_weight_ratio_est"]:7.2f}\n'
            f'G-LOAD         {d["g_load"]:7.2f} g\n'
            f'ENGINE HEALTH  {d["engine_health_pct"]:7.1f} %\n'
            'NUM 2 hide  |  NUM 3 record  |  NUM 5 export CSV'
        )
    except Exception as exc:
        engineering_panel.text = 'ENGINEERING LAB ERROR\n' + str(exc)[:100]


def toggle_engineering_recording():
    if engineering_state['recording']:
        engineering_state['recording'] = False
        message.text, message.color = 'EXPERIMENT RECORDING STOPPED  /  %d SAMPLES' % len(engineering_state['samples']), color.azure
    else:
        engineering_state['samples'] = []
        engineering_state['recording'] = True
        engineering_state['record_started'] = monotonic()
        engineering_state['sample_timer'] = 0.0
        message.text, message.color = 'EXPERIMENT RECORDING STARTED  /  10 Hz', color.lime
    objective['msg_until'] = monotonic() + 2.0
    _update_engineering_panel(force=True)


def export_engineering_csv():
    rows = engineering_state['samples']
    if not rows:
        message.text, message.color = 'NO EXPERIMENT DATA  /  PRESS F8 TO RECORD FIRST', color.yellow
        objective['msg_until'] = monotonic() + 2.4
        return ''
    out_dir = os.path.join(os.path.expanduser('~'), 'Documents', 'SmartAircraft_Experiments')
    os.makedirs(out_dir, exist_ok=True)
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    path = os.path.join(out_dir, 'flight_experiment_' + stamp + '.csv')
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=ENGINEERING_FIELDS, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    engineering_state['last_export'] = path
    message.text, message.color = 'EXPERIMENT EXPORTED  /  ' + path, color.lime
    objective['msg_until'] = monotonic() + 5.0
    return path


def update_engineering_lab(dt):
    engineering_state['panel_timer'] += dt
    if engineering_state['recording']:
        engineering_state['sample_timer'] += dt
        if engineering_state['sample_timer'] >= 0.10:
            engineering_state['sample_timer'] %= 0.10
            try:
                row = calculate_engineering_snapshot(dt)
                engineering_state['samples'].append(row)
                if len(engineering_state['samples']) > engineering_state['sample_limit']:
                    del engineering_state['samples'][:len(engineering_state['samples']) - engineering_state['sample_limit']]
            except Exception as exc:
                engineering_state['recording'] = False
                print('Engineering logger stopped:', exc)
                message.text, message.color = 'ENGINEERING LOGGER STOPPED  /  ' + str(exc)[:90], color.red
    _update_engineering_panel()


# ---------------- the main loop ----------------
hud_timer, _prev_y = 0.0, 0.0


def update():
    global clock, crash_timer, load_g, stalled, stall_time, auto_recovery, pitch, bank, heading, speed, throttle, ai_mode
    global _dashboard_command, hud_timer, _prev_y, last_vs
    if loading is None and consume_map_picker_selection():
        return
    if loading is not None:
        run_loading()
        return
    if current is None:
        return
    dt = min(time.dt, 0.08)
    frame_start_y = float(pos[1])
    clock += dt
    tick_pending_voice()
    esp_badge_update()
    if _dashboard_command:
        command, _dashboard_command = _dashboard_command, None
        if command.get('action') == 'set_map' and command.get('map') in WORLD_CLASSES:
            load_map(command['map'])
            return
        if command.get('action') == 'set_ai':
            ai_mode = bool(command.get('enabled'))
            message.text = 'AI AUTOPILOT ENABLED' if ai_mode else 'MANUAL CONTROL'
            objective['msg_until'] = monotonic() + 2.0
            if ai_mode:
                throttle = max(throttle, 0.6)
    d = worlds[current.key]
    d['sky'].position = camera.world_position
    if d['aurora'] is not None:
        d['aurora'].position = camera.world_position
        d['aurora'].setColorScale(1, 1, 1, 0.62 + 0.38 * math.sin(clock * 0.7))
    weather.update(dt, False, hangar_open) if (hangar_open or crashed) else None
    if hangar_open:
        hangar_update(dt)
        return
    if crashed:
        crash_timer -= dt
        _advance_crash_animation(dt)
        terrain.update(crash_focus[0], crash_focus[1], crash_focus[2], dt, budget=0.02)
        if crash_timer <= 0:
            reset_flight()
        return

    # ---- controls ----
    mode = PF.get('mode', 'plane')
    if ai_mode and mode == 'balloon':
        ai_mode = False
        message.text, message.color = 'A balloon has no autopilot: it drifts with the wind', color.yellow
        objective['msg_until'] = monotonic() + 2.5
    if ai_mode:
        pitch_cmd, roll_cmd, throttle = ai_heli_commands(dt) if mode == 'heli' else ai_flight_commands(dt)
    else:
        pi, ri = controller.read()
        pitch_cmd, roll_cmd = shape(pi), shape(ri)
        throttle = clamp(throttle + (held_keys['e'] - held_keys['q']) * THROTTLE_RATE * dt, 0, 1)
    rng = PF['max'] - PF['min']
    gust = weather.update(dt, True, False)
    _update_rescue_dynamics(dt)
    if aircraft_damage_state.get('repairing'):
        _advance_airbase_repair(dt)
    elif mode == 'plane' and aircraft_damage_state.get('landed'):
        _update_runway_roll(dt, roll_cmd)
    elif mode == 'plane':
        if speed < PF['stall']:
            if not stalled:
                stalled, stall_time = True, 0.0
        elif speed > PF['stall'] + rng * 0.05:
            stalled, stall_time, auto_recovery = False, 0.0, False
        if stalled:
            stall_time += dt
            if stall_time >= STALL_AUTO_SECONDS:
                auto_recovery = True
        if auto_recovery:
            pitch_target = -20.0
            if throttle < 0.75:
                throttle += THROTTLE_RATE * dt
        else:
            pitch_target = pitch_cmd * PF['max_pitch']
        bank_target = roll_cmd * PF['max_bank']
        pitch_target += gust['dp']
        bank_target += gust['db']

        # Stage 6 component condition affects handling and propulsion in a bounded way.
        wing_l = _aircraft_module_health('LEFT WING')
        wing_r = _aircraft_module_health('RIGHT WING')
        controls_h = _aircraft_module_health('FLIGHT CONTROLS') / 100.0
        engine_h = _aircraft_module_health('ENGINE') / 100.0
        wing_balance = (wing_r - wing_l) / 100.0 * 8.0
        pitch_response = PF['pitch_resp'] * (0.28 + 0.72 * controls_h)
        roll_response = PF['roll_resp'] * (0.22 + 0.78 * controls_h) * (0.55 + 0.45 * min(wing_l, wing_r) / 100.0)
        engine_output = 0.18 + 0.82 * engine_h
        bank_target += wing_balance

        # ---- Stage 10 force/moment flight dynamics ----
        if flight_model_mode == 'ADVANCED':
            global flight_dynamics_seeded
            if not flight_dynamics_seeded:
                flight_dynamics.seed(speed, heading, pitch, bank, last_vs)
                flight_dynamics_seeded = True
            mode_name, mass_est, area_est, cd0_est, k_est, cla_est, clmax_est = _engineering_reference_values()
            size_est = max(4.0, float(CRAFTS[craft_idx].get('size', 11.0)))
            params = flight_dynamics.params
            params.mass_kg = max(250.0, mass_est)
            params.wing_area_m2 = max(5.0, area_est)
            params.span_m = max(3.0, float(PF.get('wing_span_m', size_est * 1.15)))
            params.chord_m = params.wing_area_m2 / params.span_m
            params.cd0, params.induced_k = cd0_est, k_est
            params.cl_alpha_per_deg, params.cl_max = cla_est, clmax_est
            params.max_thrust_n = max(500.0, float(PF.get('max_thrust_n', mass_est * 5.2)))
            params.ixx = max(500.0, mass_est * params.span_m * params.span_m * 0.035)
            params.iyy = max(700.0, mass_est * params.chord_m * params.chord_m * 0.42)
            params.izz = max(900.0, mass_est * params.span_m * params.span_m * 0.055)
            # Wind and gusts are passed as air-mass motion; engine and control health remain bounded.
            diag = flight_dynamics.step(dt, pos[1], pitch_cmd, roll_cmd, throttle,
                wind_x=weather.wx, wind_z=weather.wz, gust_pitch=gust['dp'], gust_roll=gust['db'],
                engine_health=engine_h, control_health=controls_h, wing_balance=wing_balance,
                thrust_scale=1.0)
            fs = flight_dynamics.state
            speed, heading, pitch, bank, last_vs = fs.speed, fs.heading, fs.pitch, fs.bank, fs.vertical_speed
            hr, pr = math.radians(heading), math.radians(flight_dynamics.state.flight_path_angle)
            pos[0] += math.sin(hr) * math.cos(pr) * speed * dt + weather.wx * dt
            pos[1] += last_vs * dt + gust['dvs'] * dt
            pos[2] += math.cos(hr) * math.cos(pr) * speed * dt + weather.wz * dt
            stalled = diag.get('stall_margin_deg', 99.0) < 0.0
            load_g = fs.load_factor
        else:
            pitch += (pitch_target - pitch) * (1 - math.exp(-pitch_response * dt))
            bank += (bank_target - bank) * (1 - math.exp(-roll_response * dt))
            speed += (PF['min'] + throttle * rng * engine_output - pitch * PF['pitch_speed'] - speed) * (1 - math.exp(-PF['speed_resp'] * dt))
            heading += math.degrees(9.81 * math.tan(math.radians(bank)) / max(speed, 30.0)) * PF['turn'] * dt
            hr, pr = math.radians(heading), math.radians(pitch)
            pos[0] += math.sin(hr) * math.cos(pr) * speed * dt
            pos[1] += math.sin(pr) * speed * dt
            pos[2] += math.cos(hr) * math.cos(pr) * speed * dt
            pos[0] += weather.wx * dt
            pos[2] += weather.wz * dt
            pos[1] += gust['dvs'] * dt
            if stalled:
                pos[1] -= STALL_SINK * dt
            if PF.get('sink'):
                pos[1] -= PF['sink'] * dt
            if PF.get('thermals'):
                pos[1] += thermal_lift(pos[0], pos[2]) * dt
            load_g = 1.0 / max(0.15, abs(math.cos(math.radians(bank)))) + abs(pitch) / 80.0
    else:
        stalled = False
        special_flight(mode, dt, pitch_cmd, roll_cmd, gust)
    sync_plane()
    update_engineering_lab(dt)

    # ---- crashes and the objective ----
    W = current
    ground = W.ground(pos[0], pos[2])
    agl = pos[1] - ground
    hit = None
    takeoff_grace = clock < aircraft_damage_state.get('takeoff_grace_until', 0.0)
    if not aircraft_damage_state.get('landed') and not takeoff_grace and agl < CRASH_ALTITUDE + PF['hit_r'] * 0.15:
        surf = W.surface(pos[0], pos[2])
        if mode == 'plane' and surf != 'the water':
            runway_data = _find_runway_base(W, pos[0], pos[2])
            vertical_speed = (pos[1] - frame_start_y) / max(dt, 0.001)
            aircraft_damage_state['vertical_speed'] = vertical_speed
            if runway_data and _register_runway_touchdown(runway_data[0], vertical_speed):
                pass
            else:
                hit = surf
        elif PF.get('can_land') and surf != 'the water' and last_vs > -6.0 and speed < 25.0:
            if last_vs < -3.5:
                module = 'LANDING GEAR' if 'LANDING GEAR' in aircraft_damage_state.get('modules', {}) else 'BASKET'
                _apply_aircraft_damage(module, random.uniform(8.0, 18.0), 'firm landing', silent=True)
            pos[1] = ground + CRASH_ALTITUDE + PF['hit_r'] * 0.15 + 0.05
            last_vs = max(last_vs, 0.0)
        else:
            hit = surf
    if not hit and not aircraft_damage_state.get('landed') and not takeoff_grace:
        hit = W.hit(pos[0], pos[1], pos[2], PF['hit_r'])
    edge = max(abs(pos[0]), abs(pos[2]))
    if not hit and edge > W.half * 1.04:
        hit = 'the edge of the mission area'
    if hit:
        if hit == 'the target':
            objective['score'] += 1
            crash(hit)
            message.text = f"TARGET HIT!  score {objective['score']}\nrestarting..."
            place_objective(*W.start[:2])
        else:
            crash(hit)
        return
    if (not rescue_state['active'] and OBJECTIVE_MODE == 'overfly' and objective['entity'] is not None
            and math.hypot(pos[0] - objective['x'], pos[2] - objective['z']) < OBJECTIVE_RADIUS):
        objective['score'] += 1
        message.text, message.color = f"OBJECTIVE REACHED!  score {objective['score']}", color.yellow
        objective['msg_until'] = monotonic() + 2.5
        if ding_sfx is not None:
            ding_sfx.play()
        place_objective(pos[0], pos[2])
    if objective['msg_until'] and monotonic() > objective['msg_until']:
        objective['msg_until'] = 0.0
        message.text = ''

    # Stage 4 AI ground teams move on dry terrain and reveal nearby survivor signals.
    _update_ground_responders(dt)
    # Stage 6 airframe condition visuals, service state and optional diagnostic panel.
    engine_health = _aircraft_module_health('ENGINE', _aircraft_module_health('BURNER'))
    if airframe_smoke is not None:
        airframe_smoke.enabled = engine_health < 62.0 and not aircraft_damage_state.get('repairing')
        airframe_smoke.scale = (0.38 + (62.0 - engine_health) * 0.012,
                                0.38 + (62.0 - engine_health) * 0.012,
                                1.0 + (62.0 - engine_health) * 0.035)
    if airframe_hud_root.enabled:
        aircraft_damage_state['ui_elapsed'] = aircraft_damage_state.get('ui_elapsed', 0.0) - dt
        if aircraft_damage_state['ui_elapsed'] <= 0.0:
            aircraft_damage_state['ui_elapsed'] = 0.30
            update_airframe_damage_ui(force=True)
    # Stage 5.2 rival aircraft encounter, compact radar and module damage.
    _update_combat(dt)

    # ---- the world around you ----
    terrain.update(pos[0], pos[1], pos[2], dt)
    terrain.animate(clock)
    d['clouds'].update(pos[0], pos[2])
    update_camera(dt)

    # ---- aircraft animation and sound ----
    for pr, bl in (parts.get('props') or ([(parts['prop'], parts['blur'])] if parts.get('prop') is not None else [])):
        pr.rotation_z += parts['prop_rpm'] * (0.35 + throttle) * dt
        bl.enabled = throttle > 0.3
    if parts.get('rotor') is not None:
        parts['rotor'].rotation_y += (700.0 + 500.0 * throttle) * dt
        parts['tail_rotor'].rotation_x += 1800.0 * dt
    for fl in parts.get('flames', ()):
        if parts.get('burner'):
            fl.enabled = throttle > 0.5
            fl.scale = (1.0, 0.4 + max(0.0, throttle - 0.5) * 3.0, 1.0)
            continue
        ab = PF.get('ab') and throttle > 0.85
        fl.enabled = throttle > 0.12
        fl.scale = (1.0, 1.0, 0.25 + throttle * (1.7 if ab else 0.9))
    parts['strobe_ent'].enabled = (clock % 1.3) < 0.12
    if engine is not None:
        engine.setPlayRate(clamp(0.6 + 0.7 * throttle + 0.35 * (speed - PF['min']) / rng, 0.5, 2.0))
        engine.setVolume(ENGINE_VOLUME * (0.6 + 0.4 * throttle))
    if wind_sfx is not None:
        wind_sfx.setVolume(WIND_VOLUME * (1.8 if engine is None else 1.0) * clamp((speed - PF['min']) / max(rng, 1.0), 0, 1) ** 1.3)
        wind_sfx.setPlayRate(0.8 + 0.5 * clamp(speed / PF['max'], 0, 1))

    # ---- warnings (the beep + voice system from the earlier versions) ----
    if aircraft_damage_state.get('repairing') or aircraft_damage_state.get('landed'):
        warning.text = ''
    elif stalled and not auto_recovery:
        warning.text = f'STALL!  Lower the nose and add throttle.  Auto-recovery in {math.ceil(STALL_AUTO_SECONDS - stall_time)} s'
        alert('stall')
    elif auto_recovery:
        warning.text = 'STALL - auto-recovery in progress'
    elif load_g >= PF['g_limit']:
        warning.text = f'HIGH G  {load_g:.1f}  - ease the bank / pitch'
        alert('high_g')
    elif edge > W.half * 0.9:
        warning.text = 'LEAVING THE MISSION AREA - TURN BACK'
        alert('leave_area')
    elif agl < PULL_UP_ALTITUDE and (mode == 'plane' or speed > 25):
        warning.text = 'PULL UP'
        alert('pull_up')
    elif agl < LOW_ALTITUDE and (mode == 'plane' or speed > 25):
        warning.text = 'LOW ALTITUDE'
        alert('low_altitude')
    elif agl < TERRAIN_ALTITUDE and pitch < -8 and mode == 'plane':
        warning.text = 'TERRAIN'
        alert('terrain')
    elif _aircraft_emergency_advised():
        warning.text = 'AIRFRAME DEGRADED  /  LAND AT THE NEAREST AIRBASE'
    else:
        warning.text = ''

    # ---- on-screen information (10 times a second) ----
    mm_marker.position = (pos[0] / (2 * W.half), pos[2] / (2 * W.half), -1)
    mm_marker.rotation_z = heading
    thr_fill.scale = (0.26 * throttle, 0.022)
    thr_fill.color = color.orange if throttle > 0.85 else color.lime
    hud_timer -= dt
    if hud_timer <= 0:
        hud_timer = 0.1
        vs = (pos[1] - _prev_y) / 0.1 if _prev_y else 0.0
        _prev_y = pos[1]
        compass = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'][int(((heading % 360) + 22.5) // 45) % 8]
        goal = objective['entity'] is not None
        dist = math.hypot(pos[0] - objective['x'], pos[2] - objective['z']) if goal else 0.0
        hud.text = (f"{CRAFTS[craft_idx]['name']}  |  {W.title}\n"
                    f"{speed * 3.6:4.0f} km/h  |  ALT {pos[1]:.0f} m\n"
                    f"HDG {heading % 360:03.0f} {compass}  |  THR {throttle * 100:.0f}%\n"
                    f"{weather.hud_line()}")
        update_rescue_hud()
        sensor_mode_text.text = sensor_state['mode']
        flight_speed_text.text = f'IAS  {speed * 3.6:4.0f} km/h'
        flight_alt_text.text = f'ALT  {pos[1]:5.0f} m'
        avionics_health = _aircraft_module_health('AVIONICS')
        if avionics_health < 25.0:
            flight_heading_text.text = 'HDG  DATA LOST'
            flight_heading_text.color = color.orange
        elif avionics_health < 60.0:
            flight_heading_text.text = f'HDG  {heading % 360:03.0f}°  DEG'
            flight_heading_text.color = color.orange
        else:
            flight_heading_text.text = f'HDG  {heading % 360:03.0f}°'
            flight_heading_text.color = Color(0.91, 0.95, 0.98, 1)
        if len(status_lamps) > 1:
            status_lamps[1].color = Color(0.96, 0.58, 0.18, 1) if avionics_health < 60.0 else Color(0.20, 0.92, 0.48, 1)
        flight_vs_text.text = f'V/S  {vs:+4.0f} m/s'
        flight_g_text.text = f'G  {load_g:3.1f}'
        flight_g_text.color = Color(1.0, 0.38, 0.24, 1) if load_g > 3.2 else Color(1.0, 0.75, 0.35, 1)
        if aircraft_damage_state.get('repairing'):
            status.text = 'AIRBASE SERVICE  /  %d%%' % round(100.0 * aircraft_damage_state.get('repair_elapsed', 0.0) / max(0.1, aircraft_damage_state.get('repair_duration', 1.0)))
            status.color = color.cyan
        elif aircraft_damage_state.get('landed'):
            status.text = 'RUNWAY  /  TAXI OR HOLD  /  ENTER SERVICE'
            status.color = color.lime
        elif _aircraft_emergency_advised():
            status.text = 'AIRFRAME DEGRADED  /  LAND AT AIRBASE'
            status.color = color.orange
        else:
            status.text = 'AUTOPILOT  /  ENGAGED' if ai_mode else 'FLIGHT CONTROL  /  MANUAL'
            status.color = color.cyan if ai_mode else color.white
        if goal:
            rel = (math.degrees(math.atan2(objective['x'] - pos[0], objective['z'] - pos[2])) - heading + 180) % 360 - 180
            obj_arrow.enabled = True
            obj_arrow.rotation_z = rel
            obj_text.text = f'{dist / 1000:.1f} km'
            mm_obj.enabled = True
            mm_obj.position = (objective['x'] / (2 * W.half), objective['z'] / (2 * W.half), -1)
        else:
            obj_arrow.enabled, mm_obj.enabled, obj_text.text = False, False, ''
        if _aircraft_module_health('AVIONICS') < 18.0:
            obj_arrow.enabled = False
            mm_obj.enabled = False
            obj_text.text = 'NAV DATA DEGRADED'
        publish_xray_data()


FLIGHT_KEYS = ('w', 's', 'a', 'd', 'up arrow', 'down arrow', 'left arrow', 'right arrow')


def input(key):
    global ai_mode, cam_mode, throttle
    if key == '1' and loading is None and not hangar_open:
        toggle_quick_map_menu()
        return
    if key == '9' and loading is None and not hangar_open:
        load_map('city:delhi')
        return
    if key in ('7', '8') and loading is None and current is not None and not hangar_open:
        global real_index
        real_index = (real_index + (1 if key == '7' else -1)) % len(REAL_PLACES)
        load_map('real:%d' % real_index)
        return
    if key == 'l' and loading is None and not hangar_open:
        import_local_terrain()
        return
    if key == 'm' and loading is None and not hangar_open:
        start_map_picker()
        return
    if loading is not None or current is None:
        return
    if hangar_open:
        if key in ('left arrow', 'a'):
            hangar_change(-1, 0)
        elif key in ('right arrow', 'd'):
            hangar_change(1, 0)
        elif key in ('up arrow', 'w'):
            hangar_change(0, 1)
        elif key in ('down arrow', 's'):
            hangar_change(0, -1)
        elif key in ('enter', 'space', 'h', 'tab', 'escape'):
            close_hangar()
        return
    if key in ('h', 'tab'):
        open_hangar()
    elif key == 'n':
        if rescue_state['active']:
            stop_search_rescue()
        else:
            start_search_rescue()
    elif key == 'x':
        scan_for_survivors()
    elif key == 'space':
        rescue_nearest_survivor()
    elif key == 'c':
        deliver_aboard_survivors()
    elif key == 'b':
        try:
            stop_combat() if combat_state['active'] else start_combat()
        except Exception as exc:
            import traceback
            traceback.print_exc()
            try:
                stop_combat(silent=True)
            except Exception:
                pass
            message.text, message.color = 'AIR ENCOUNTER ERROR: %s' % exc, color.red
            objective['msg_until'] = monotonic() + 6.0
    elif key == 'k':
        cycle_combat_target()
    elif key == 'u':
        toggle_combat_radar()
    elif key == 'f':
        try:
            fire_selected_rival()
        except Exception as exc:
            import traceback
            traceback.print_exc()
            set_combat_alert('FIRING ERROR: %s' % exc, 'danger', 3.5)
    elif key == 'j':
        deploy_visual_flares()
    elif key == 'num 1':
        toggle_airframe_panel()
    elif key == 'num 2':
        toggle_engineering_panel()
    elif key == 'num 3':
        toggle_engineering_recording()
    elif key == 'num 5':
        export_engineering_csv()
    elif key == 'num 6':
        global flight_model_mode, flight_dynamics_seeded
        flight_model_mode = 'ADVANCED' if flight_model_mode == 'CLASSIC' else 'CLASSIC'
        flight_dynamics_seeded = False
        message.text, message.color = 'FLIGHT MODEL  /  ' + flight_model_mode, color.cyan
        objective['msg_until'] = monotonic() + 2.5
    elif key == 'enter':
        _begin_airbase_repair()
    elif key == 'y':
        cycle_sensor_mode()
    elif key == 'g':
        weather.cycle()
        message.text, message.color = 'WEATHER: ' + weather.label, color.cyan
        objective['msg_until'] = monotonic() + 2.0
    elif key == 'v':
        cam_mode = (cam_mode + 1) % 4
        plane.enabled = cam_mode != 1
        camera.rotation_z = 0
        camera_names = ('CHASE', 'COCKPIT', 'WIDE CHASE', 'CINEMATIC OFFSET')
        message.text, message.color = 'CAMERA  /  ' + camera_names[cam_mode], color.cyan
        objective['msg_until'] = monotonic() + 1.6
    elif key == 'r':
        reset_flight()
    elif key == 'i':
        if PF.get('mode') not in ('plane', 'heli'):
            message.text, message.color = 'WAYPOINT AUTONAV SUPPORTS AIRCRAFT AND HELICOPTERS', color.yellow
        elif _nav_start_circuit():
            ai_mode = True
            throttle = max(throttle, 0.62)
            message.text, message.color = 'AUTONAV CIRCUIT ACTIVE  /  P TO PAUSE', color.cyan
        objective['msg_until'] = monotonic() + 3.0
    elif key == 'o':
        if _nav_append_waypoint():
            message.text, message.color = 'WAYPOINT ADDED  /  TOTAL %d' % len(nav_state['waypoints']), color.cyan
        objective['msg_until'] = monotonic() + 2.5
    elif key == 'p':
        if PF.get('mode') == 'balloon':
            message.text, message.color = 'A balloon has no autopilot: it drifts with the wind', color.yellow
            objective['msg_until'] = monotonic() + 2.5
            return
        ai_mode = not ai_mode
        message.text, message.color = ('AI AUTOPILOT ENABLED' if ai_mode else 'MANUAL CONTROL'), color.cyan
        objective['msg_until'] = monotonic() + 2.0
    elif key == 't':
        controller.use_esp = not controller.use_esp
        message.text = 'INPUT: ESP32' if controller.use_esp else 'INPUT: KEYBOARD'
        objective['msg_until'] = monotonic() + 2.0
    elif key == 'z':
        ok = controller.esp.calibrate()
        message.text = 'ESP32 LEVEL SET - this tilt is now neutral' if ok else 'ESP32 not connected'
        objective['msg_until'] = monotonic() + 2.5
    elif key == 'num 4':
        cache_clear()
        message.text, message.color = 'Cache cleared (it will be rebuilt as you fly)', color.yellow
        objective['msg_until'] = monotonic() + 2.5
    elif key == 'escape':
        application.quit()


set_craft(0)
if os.path.exists(os.path.join(DASHBOARD_DIR, 'dashboard.html')):
    start_xray_dashboard()
print('Starting Smart Aircraft Stage 9.0. V cycles CHASE / COCKPIT / WIDE / CINEMATIC views; B encounters; K target; U sector display; F arcade energy bolt; J visual flares; NUM 1 airframe diagnostics.')
load_map('mountains')
app.run()