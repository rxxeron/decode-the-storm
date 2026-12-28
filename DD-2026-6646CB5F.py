"""Decode the Storm - Team Parasites (DD-2026-6646CB5F).

How it works, in short:
  1. Forecast  - roll wind, storms, no-fly zones and blackouts forward with the engine's own formulas.
  2. Fly       - simulate any leg tick by tick (wind-corrected, steering around hazards) to get exact time + battery.
  3. Plan      - every drone holds a route of trips (hub, orders). Orders are inserted where they add the most
                 points per tick of drone time, then a small seeded local search keeps improving the plan.
  4. Act       - a drone leaves a hub only when it can finish the segment AND reach a hub afterwards.
"""

from __future__ import annotations

import itertools
import math
import random

P = {
    "mu": 0.065,       # points a tick of drone time is worth (opportunity cost)
    "kS": 1.0,         # ... scaled per class: Heavies are scarce, Scouts are not
    "kR": 1.0,
    "kH": 1.0,
    "mu_c": 0.08,      # same, for ticks spent recharging
    "eb": 0.008,       # points per unit of battery (energy-efficiency score)
    "ew": 0.00027,     # points per unit of useful work
    "margin": 3.0,     # battery kept in reserve on every segment
    "marginf": 0.04,   # plus this share of the segment's energy
    "stormf": 1.12,    # extra reserve on legs that cross a storm
    "storma": 7.0,     # extra battery wanted at launch when a storm is near the route
    "nfz_pts": 7.0,    # points lost per no-fly-zone hit
    "iters": 20,       # local-search rounds per tick
    "prior": 45000.0,  # expected total order value on a map
    "endgame": 200.0,  # time value fades out after this tick
    "stop": 1.0,       # fixed cost per trip, discourages needless launches
    "share": None,     # force a fleet split (testing only)
    "airpick": 0,
    "lean": 0,
    "eps": 0.1,         # smallest predicted gain worth changing the plan for
    "hs": 0.7,         # penalty for a Heavy trip with nothing heavy on board
    "idle": 0,         # move idle drones toward demand
    "decay": 0.4,      # how fast extra cover at a hub loses value
    "shift": 0.04,     # discount per tick of repositioning flight
    "more": 0.05,      # preference for one more drone when drafting
    "recon": 22.0,     # longest detour accepted for a recon scan
    "quiet": 1,        # local-search rounds on ticks where nothing changed
    "ecap": 700,       # route scorings after which the search stops for this tick
    "budget": 86000,   # route scorings per game before the search is throttled
    "maxseq": 5,
    "trips": 3,        # trips planned ahead per drone
    "zfix": 1,
    "padrule": 1,      # pads go to drones with a trip waiting first
    "place": 0,
    "idrop": 0.0,      # how fast an idle drone lowers its asking price
    "ifloor": 0.4,
    "iwait": 1,
    "disc": 0.01,       # how fast planned value fades with distance into the future
    "cap": 900,        # trip simulations allowed per tick (keeps CPU bounded)
}

K_MARGIN, K_MARGINF, K_STORMA = P["margin"], 1.0 + P["marginf"], P["storma"]
K_NFZ, K_STOP, K_HS, K_EB, K_DISC = P["nfz_pts"], P["stop"], P["hs"], P["eb"], P["disc"]

SPECS = {  # speed, payload, battery, base drain, sensor, cost
    "SCOUT": (42.0, 4.0, 85.0, 0.9, 160.0, 80),
    "RUNNER": (32.0, 7.5, 115.0, 1.1, 100.0, 110),
    "HEAVY": (22.0, 16.0, 155.0, 1.5, 80.0, 150),
}
PW = {"STANDARD": 1.0, "URGENT": 2.0, "CRITICAL": 4.0}
R_DROP = 19.9
R_DOCK = 24.9
END = 240
BAD = -1e9
hypot = math.hypot
sqrt = math.sqrt
ceil = math.ceil


def seg_hits(x1, y1, x2, y2, cx, cy, r):
    dx, dy = x2 - x1, y2 - y1
    q = dx * dx + dy * dy
    if q <= 1e-12:
        return hypot(cx - x1, cy - y1) <= r
    k = ((cx - x1) * dx + (cy - y1) * dy) / q
    k = 0.0 if k < 0.0 else (1.0 if k > 1.0 else k)
    return hypot(cx - x1 - k * dx, cy - y1 - k * dy) <= r


class Drone:
    __slots__ = ("id", "cls", "speed", "cap", "bmax", "base", "sensor", "x", "y", "b", "cargo", "load", "dock", "dead", "k", "mu", "muc")


class SkyFleetController:
    # ------------------------------------------------------------------ draft
    def select_fleet(self, config: dict) -> list[dict] | None:
        try:
            return self.draft(config)
        except Exception:
            return None

    def draft(self, config):
        budget = int(config["fleet_budget"])
        size = int(config["max_fleet_size"])
        hubs = config["hubs"]
        share = P["share"] or self.pick_share(config)
        best = None
        for a in range(size + 1):
            for b in range(size + 1 - a):
                for c in range(size + 1 - a - b):
                    cost = 80 * a + 110 * b + 150 * c
                    if cost > budget or a + b + c == 0:
                        continue
                    gap = abs(80 * a / budget - share[0]) + abs(110 * b / budget - share[1]) + abs(150 * c / budget - share[2])
                    gap += 1.5 * (budget - cost) / budget - P["more"] * (a + b + c)
                    if best is None or gap < best[0] - 1e-9:
                        best = (gap, a, b, c)
        _, a, b, c = best
        out = [("HEAVY", 0)] * c + [("RUNNER", 0)] * b + [("SCOUT", 0)] * a
        n = len(hubs)
        draft = []
        order = list(range(n))
        if P["place"] == 1:  # hubs with more pads first
            order.sort(key=lambda i: (-hubs[i]["charge_pads"], i))
        elif P["place"] == 2:  # central hubs first
            order.sort(key=lambda i: (hypot(hubs[i]["x"] - 500, hubs[i]["y"] - 500), i))
        elif P["place"] == 3:  # outer hubs first
            order.sort(key=lambda i: (-hypot(hubs[i]["x"] - 500, hubs[i]["y"] - 500), i))
        for j, (c, _) in enumerate(out):
            draft.append({"drone_class": c, "home_hub": hubs[order[j % n]]["id"]})
        return draft

    def pick_share(self, config):
        """Share of the budget spent on Scouts, Runners and Heavies."""
        return (0.30, 0.40, 0.30)

    # ------------------------------------------------------------------- init
    def __init__(self, config: dict) -> None:
        self.hubs = {h["id"]: (float(h["x"]), float(h["y"])) for h in config["hubs"]}
        self.hub_ids = [h["id"] for h in config["hubs"]]
        self.pads = {h["id"]: int(h["charge_pads"]) for h in config["hubs"]}
        self.rng = random.Random(20261228)
        self.nfz = {}
        self.black = {}
        for b in config.get("initial_hub_blackouts", []):
            self.black[b["id"]] = (b["hub_id"], b["start_tick"], b["end_tick"])
        self.surge = {}
        self.zones = {z["id"]: z for z in config.get("initial_recon_zones", [])}
        self.routes = {}
        self.seen = {}
        self.retry = {}
        self.jobs = {}
        self.going = {}
        self.waits = {}
        self.scale = {}
        self.asked = {}
        self.last = None
        self.spent = 0
        self.demand = {h: [500.0, 300.0, 300.0] for h in self.hub_ids}  # value seen per hub by cargo size
        self.legs = {}
        self.sky = None
        self.close = {}
        self.calm = False
        self.storms = []
        self.sig = None
        self.fails = 0
        self.risky = False

    # --------------------------------------------------------------- forecast
    def same_sky(self, state, t):
        """True if the stored wind and storm forecast still holds, so it need not be rebuilt."""
        w = state["wind"]
        now = (w["vx"], w["vy"], tuple([(e["tick"], e["vx"], e["vy"]) for e in state["wind_forecast"]]), tuple([(s["id"], s["surge_status"], s["target_radius"]) for s in state["storms"]]), len(self.nfz), len(state["no_fly_zones"]))
        old, self.sky = self.sky, now
        if now != old:
            return False
        for s, pos in zip(state["storms"], self.storms):
            if s["surge_status"] == "SURGE":
                return False
            x, y, r = pos[t]
            if abs(x - s["x"]) + abs(y - s["y"]) > 0.05 or abs(r - s["radius"]) > 0.05:
                return False
        return True

    def watch_zones(self, state, t):
        """No-fly zones and blackouts seen so far, and which hubs they close."""
        for z in state["no_fly_zones"]:
            self.nfz[z["id"]] = (z["x"], z["y"], z["radius"], z["start_tick"], z["end_tick"])
        self.zlist = [z for z in self.nfz.values() if z[4] >= t]
        for b in state["hub_blackouts"]:
            self.black[b["id"]] = (b["hub_id"], b["start_tick"], b["end_tick"])
        self.shut = {h: [(z[3], z[4]) for z in self.zlist if hypot(z[0] - self.hubs[h][0], z[1] - self.hubs[h][1]) <= z[2] + 5.0] for h in self.hub_ids}
        self.outs = {h: [] for h in self.hub_ids}
        for h, a, e in self.black.values():
            if e >= t:
                self.outs[h].append((a, e))
        for v in self.outs.values():
            v.sort()
        self.calm = not any(self.outs.values()) and not any(self.shut.values())
        if len(self.close) > 50000:
            self.close = {}

    def forecast(self, state):
        t = state["tick"]
        self.t = t
        if self.same_sky(state, t):
            self.watch_zones(state, t)
            return
        w = state["wind"]
        ent = [(t, w["vx"], w["vy"])] + [(e["tick"], e["vx"], e["vy"]) for e in state["wind_forecast"]]
        H = END + 130
        wind = [(0.0, 0.0)] * (H + 1)
        i = 0
        for k in range(t, H + 1):
            while i + 1 < len(ent) and ent[i + 1][0] <= k:
                i += 1
            wind[k] = (0.35 * ent[i][1], 0.35 * ent[i][2])
        self.wind = wind
        # next tick at which the drift changes
        chg = [H + 1] * (H + 2)
        for k in range(H - 1, t - 1, -1):
            chg[k] = k + 1 if wind[k + 1] != wind[k] else chg[k + 1]
        self.chg = chg
        storms = []
        sig = [len(ent), ent[-1]]
        for s in state["storms"]:
            sid = s["id"]
            st = s["surge_status"]
            base, target = s["base_radius"], s["target_radius"]
            if st == "WARNING":
                if self.surge.get(sid, (None, 0, 0))[0] != "W":
                    self.surge[sid] = ("W", t + 10, target)
            elif st == "SURGE":
                if self.surge.get(sid, (None, 0, 0))[0] != "S":
                    self.surge[sid] = ("S", t, target)
            else:
                self.surge[sid] = ("C", 0, 0)
            sig.append((sid, st))
            mode, t0, _ = self.surge[sid]
            x, y, vx, vy = s["x"], s["y"], s["vx"], s["vy"]
            pos = [None] * (H + 1)
            pos[t] = (x, y, s["radius"])
            for k in range(t + 1, H + 1):
                wx, wy = wind[k]
                x += vx + wx * (0.15 / 0.35)
                y += vy + wy * (0.15 / 0.35)
                if x < 0:
                    x = -x
                    vx = abs(vx)
                elif x > 1000:
                    x = 2000 - x
                    vx = -abs(vx)
                if y < 0:
                    y = -y
                    vy = abs(vy)
                elif y > 1000:
                    y = 2000 - y
                    vy = -abs(vy)
                r = base
                if mode != "C" and t0 <= k <= max(t0 + 50, t + 12):
                    r = base + (target - base) * min(1.0, (k - t0) / 5.0)
                pos[k] = (x, y, r)
            storms.append(pos)
        self.storms = storms
        self.watch_zones(state, t)
        sig.append(len(self.nfz))
        if sig != self.sig:
            self.sig = sig
            self.legs = {}
        elif len(self.legs) > 40000:
            self.legs = {}

    # ----------------------------------------------------------------- flight
    def aim(self, x, y, k, tx, ty, r, speed, avoid):
        """Where to point the MOVE at tick k so the net motion heads for (tx, ty) around hazards."""
        wx, wy = self.wind[k]
        dx, dy = tx - x, ty - y
        dist = hypot(dx, dy)
        go = max(0.0, dist - r)
        if dist < 1e-6:
            return x, y
        ux, uy = dx / dist, dy / dist
        obs = []
        for (cx, cy, cr, a, e) in self.zlist:
            dc = hypot(cx - x, cy - y)
            t1 = k + max(0.0, dc - cr) / speed - 1.5
            t2 = k + (dc + cr) / speed + 2.0
            if e < t1 or a > t2:
                continue
            if hypot(cx - tx, cy - ty) <= cr - r + 1.0:
                continue
            obs.append((cx, cy, cr + 2.5))
        if avoid:
            for pos in self.storms:
                cx, cy, cr = pos[k]
                dc = hypot(cx - x, cy - y)
                q = min(len(pos) - 1, k + int(max(0.0, dc - 0.6 * cr) / speed))
                cx, cy, cr = pos[q]
                if hypot(cx - tx, cy - ty) <= cr - r + 3.0:
                    continue
                obs.append((cx, cy, cr + 5.0))
        ex, ey = x + ux * go, y + uy * go
        hit = False
        for cx, cy, cr in obs:
            if hypot(cx - x, cy - y) <= go + cr + 0.01 and seg_hits(x, y, ex, ey, cx, cy, cr):
                hit = True
                break
        if hit:
            best = None
            base = math.atan2(uy, ux)
            for (cx, cy, cr) in obs:
                dc = hypot(cx - x, cy - y)
                if dc < 1e-6:
                    continue
                ac = math.atan2(cy - y, cx - x)
                if dc > cr + 0.01:
                    off = math.asin(cr / dc) + 0.004
                    L = sqrt(dc * dc - cr * cr)
                else:
                    off = math.pi / 2 + min(1.2, 0.12 + (cr - dc) / 12.0)
                    L = speed
                for sg in (1, -1):
                    an = ac + sg * off
                    hx, hy = math.cos(an), math.sin(an)
                    px, py = x + hx * L, y + hy * L
                    cost = L + hypot(tx - px, ty - py)
                    if best is not None and cost >= best[0]:
                        continue
                    if seg_hits(px, py, tx, ty, cx, cy, cr - 6):
                        cost += 0.6 * cr
                    far = max(L, 1.6 * speed)
                    qx, qy = x + hx * far, y + hy * far
                    for (ox, oy, orr) in obs:
                        if ox != cx or oy != cy:
                            if hypot(ox - x, oy - y) <= far + orr and seg_hits(x, y, qx, qy, ox, oy, orr - 0.5):
                                cost += 400.0
                            elif seg_hits(px, py, tx, ty, ox, oy, orr - 6):
                                cost += 0.6 * orr
                    if best is None or cost < best[0] - 1e-9:
                        best = (cost, hx, hy, L)
            if best:
                ux, uy, go = best[1], best[2], max(best[3], speed)
        along = wx * ux + wy * uy
        cross2 = max(0.0, wx * wx + wy * wy - along * along)
        if cross2 >= speed * speed:
            net = 0.5
        else:
            net = along + sqrt(speed * speed - cross2)
        net = min(max(net, 0.5), go)
        ax, ay = x + net * ux - wx, y + net * uy - wy
        return min(1000.0, max(0.0, ax)), min(1000.0, max(0.0, ay))

    def step(self, x, y, k, ax, ay, D, load):
        """Engine MOVE physics for one tick -> (x, y, drain, nfz_hit)."""
        sp = D.speed
        for pos in self.storms:
            cx, cy, cr = pos[k]
            if hypot(x - cx, y - cy) <= cr:
                sp *= 0.55
                break
        for (cx, cy, cr, a, e) in self.zlist:
            if a <= k <= e and hypot(x - cx, y - cy) <= cr:
                sp *= 0.5
                break
        dx, dy = ax - x, ay - y
        dd = hypot(dx, dy)
        wx, wy = self.wind[k]
        if dd > 1e-6:
            s = min(dd, sp) / dd
            nx, ny = x + dx * s + wx, y + dy * s + wy
        else:
            nx, ny = x + wx, y + wy
        nx, ny = min(1000.0, max(0.0, nx)), min(1000.0, max(0.0, ny))
        e = D.base + 0.035 * hypot(nx - x, ny - y) + 0.12 * load
        for pos in self.storms:
            cx, cy, cr = pos[k]
            if seg_hits(x, y, nx, ny, cx, cy, cr + 0.3):
                e *= 2.4
                break
        hit = 0
        for (cx, cy, cr, a, q) in self.zlist:
            if a <= k <= q and seg_hits(x, y, nx, ny, cx, cy, cr + 0.05):
                e += 6.0
                hit = 1
                break
        return nx, ny, e, hit

    def fly(self, D, x, y, k, tx, ty, r, load, avoid):
        """Tick-by-tick leg with the engine's MOVE physics -> (ticks, energy, x, y, nfz_hits)."""
        n = 0
        en = 0.0
        hits = 0
        storms = self.storms
        zones = self.zlist
        wind = self.wind
        base = D.base
        while hypot(tx - x, ty - y) > r + 0.35:
            if n >= 60 or k >= END + 60:
                return None
            sp = D.speed
            slow = False
            near = []
            for pos in storms:
                c = pos[k]
                gap = hypot(x - c[0], y - c[1]) - c[2]
                if gap <= 0.0 and not slow:
                    sp *= 0.55
                    slow = True
                if gap <= 75.0:  # no move is longer than this, so farther storms cannot matter
                    near.append(c)
            slow = False
            live = []
            for z in zones:
                if z[3] <= k <= z[4]:
                    gap = hypot(x - z[0], y - z[1]) - z[2]
                    if gap <= 0.0 and not slow:
                        sp *= 0.5
                        slow = True
                    if gap <= 75.0:
                        live.append(z)
            ax, ay = self.aim(x, y, k, tx, ty, r, sp, avoid)
            dx, dy = ax - x, ay - y
            dd = hypot(dx, dy)
            wx, wy = wind[k]
            if dd > 1e-6:
                f = min(dd, sp) / dd
                nx, ny = x + dx * f + wx, y + dy * f + wy
            else:
                nx, ny = x + wx, y + wy
            nx, ny = min(1000.0, max(0.0, nx)), min(1000.0, max(0.0, ny))
            e = base + 0.035 * hypot(nx - x, ny - y) + 0.12 * load
            for cx, cy, cr in near:
                if seg_hits(x, y, nx, ny, cx, cy, cr + 0.3):
                    e *= 2.4
                    break
            for z in live:
                if seg_hits(x, y, nx, ny, z[0], z[1], z[2] + 0.05):
                    e += 6.0
                    hits += 1
                    break
            x, y = nx, ny
            en += e
            n += 1
            k += 1
        return n, en, x, y, hits

    def best_fly(self, D, x, y, k, tx, ty, r, load):
        key = (D.cls, x, y, k, tx, ty, r, load)
        f = self.flown.get(key)
        if f is None:
            f = self.flown[key] = self.best_fly_raw(D, x, y, k, tx, ty, r, load)
        return f

    def best_fly_raw(self, D, x, y, k, tx, ty, r, load):
        a = self.fly(D, x, y, k, tx, ty, r, load, True)
        if a is not None and not a[4]:
            line = hypot(tx - x, ty - y) - r
            if a[1] <= 1.02 * (a[0] * (D.base + 0.12 * load) + 0.035 * line) + 0.05:
                return a, True
        b = self.fly(D, x, y, k, tx, ty, r, load, False) if self.storms else None
        if a is None or b is None:
            return (a or b), a is not None
        ca = a[0] * 0.26 + a[1] * 0.03 + a[4] * 7
        cb = b[0] * 0.26 + b[1] * 0.03 + b[4] * 7
        return (a, True) if ca <= cb + 0.05 else (b, False)

    def leg(self, D, x, y, k, tx, ty, r, load):
        """Fast leg estimate: closed form in clear air, cached simulation near hazards."""
        if k >= END + 40:
            return None
        dx, dy = tx - x, ty - y
        dist = hypot(dx, dy)
        rem = dist - r
        if rem <= 0.35:
            return 0, 0.0, x, y, 0
        ux, uy = dx / dist, dy / dist
        sp2 = D.speed * D.speed
        wx, wy = self.wind[k]
        al = wx * ux + wy * uy
        side = sp2 - (wx * wx + wy * wy - al * al)
        v = al + sqrt(side) if side > 0.0 else 0.0
        if v < 1.0:  # the wind is stronger than the drone in this direction
            return None
        n = ceil((rem - 0.35) / v)
        c = self.chg[k] - k
        if n > c:  # the wind changes on the way
            left = rem - c * v
            n = c
            q = k + c
            while True:
                wx, wy = self.wind[q]
                al = wx * ux + wy * uy
                side = sp2 - (wx * wx + wy * wy - al * al)
                v = al + sqrt(side) if side > 0.0 else 0.0
                if v < 1.0:
                    return None
                c = self.chg[q] - q
                m = ceil((left - 0.35) / v)
                if m <= c:
                    n += m
                    break
                n += c
                left -= c * v
                q += c
                if n > 60:
                    return None
        if n > 85:  # hopeless headwind
            return None
        ex, ey = x + ux * rem, y + uy * rem
        hit = None
        t2 = k + n
        midx, midy, half = 0.5 * (x + ex), 0.5 * (y + ey), 0.5 * rem
        for z in self.zlist:
            if z[3] <= t2 + 1 and z[4] >= k - 1:
                mx, my = z[0] - midx, z[1] - midy
                far = half + z[2] + 3.5
                if mx * mx + my * my <= far * far and seg_hits(x, y, ex, ey, z[0], z[1], z[2] + 3.0):
                    hit = (hit or []) + [(z[0], z[1], z[2] + 3.0, z)]
        for pos in self.storms:
            cx, cy, cr = pos[k + n // 2]
            mx, my = cx - midx, cy - midy
            far = half + cr + 5.0 * n + 25.0
            if mx * mx + my * my > far * far:
                continue
            al = ((cx - x) * ux + (cy - y) * uy) / rem  # where along the leg we pass the storm
            cx, cy, cr = pos[k + int(n * min(1.0, max(0.0, al)))]
            if seg_hits(x, y, ex, ey, cx, cy, cr + (22.0 if self.exact else 5.0)):
                hit = (hit or []) + [(cx, cy, cr + 5.0, None)]
                self.risky = True
        en = n * (D.base + 0.12 * load) + 0.035 * rem
        if hit is None:
            return n, en, ex, ey, 0
        if self.exact:
            key = (D.cls, int(x), int(y), k, tx, ty, load)
            f = self.legs.get(key)
            if f is None:
                f, _ = self.best_fly(D, x, y, k, tx, ty, r, load)
                if f is None:
                    f = 0
                elif f[1] > 1.25 * f[0] * (D.base + 0.12 * load + 0.035 * D.speed):  # goes through a storm: surges can grow
                    f = (f[0], f[1] * P["stormf"], f[2], f[3], f[4])
                self.legs[key] = f
            if f == 0:
                return None
            return f
        # planning estimate: tangent-arc-tangent detour, or a straight storm crossing if cheaper
        hits = 0
        add = 0.0
        for (cx, cy, cr, zone) in hit:
            da, db = hypot(cx - x, cy - y), hypot(cx - ex, cy - ey)
            det = 1e9
            if da > cr and db > cr:
                c = ((x - cx) * (ex - cx) + (y - cy) * (ey - cy)) / (da * db)
                th = math.acos(max(-1.0, min(1.0, c))) - math.acos(cr / da) - math.acos(cr / db)
                det = sqrt(da * da - cr * cr) + sqrt(db * db - cr * cr) + cr * max(0.0, th) - rem
                det = max(0.0, det)
            if zone:
                inside = 0
                if db <= cr - 4.0 and (zone[3] <= t2 + 1 or not P["zfix"]):
                    inside += 1 + int((cr - db) / (0.5 * D.speed))
                if P["zfix"] and da <= cr - 3.0 and zone[3] <= k + 1:
                    inside += 1 + int((cr - da) / (0.5 * D.speed))
                if inside:
                    hits += inside
                    en += 6.0 * inside
                    if P["zfix"]:
                        det = 0.5 * D.speed * inside
                elif det > 1e8:
                    det = 0.6 * cr
                add += det if det < 1e8 else 0.0
            else:
                h = abs((ey - y) * cx - (ex - x) * cy + ex * y - ey * x) / max(1e-6, rem)
                chord = 2.0 * sqrt(max(0.0, cr * cr - h * h))
                chord = min(chord, rem)
                slow = chord * 0.7
                burn = 1.4 * (chord / D.speed + 1.0) * (D.base + 0.12 * load + 0.035 * D.speed)
                if det > slow + 8.0 * burn:
                    add += slow
                    en += burn
                else:
                    add += det
        m = ceil(add / D.speed) if add > 0.25 * D.speed else 0
        return n + m, en + add / D.speed * (D.base + 0.12 * load) + 0.035 * add, ex, ey, hits

    def hover_cost(self, x, y, k):
        """Battery needed to hang in the air from tick k until the game ends."""
        e = 0.3
        for q in range(k, END):
            d = 0.6
            for pos in self.storms:
                cx, cy, cr = pos[q]
                if hypot(x - cx, y - cy) <= cr + 2.0:
                    d = 1.44
                    break
            for z in self.zlist:
                if z[3] <= q <= z[4] and hypot(x - z[0], y - z[1]) <= z[2]:
                    d += 6.0
                    break
            e += d
        return e

    def near_hub(self, x, y):
        best, bd = None, 1e9
        for h in self.hub_ids:
            hx, hy = self.hubs[h]
            d = hypot(hx - x, hy - y)
            if d < bd:
                best, bd = h, d
        return best

    def wait_power(self, h, k):
        """Ticks until hub h has power again, if it is dark at tick k."""
        if h is not None:
            for a, e in self.outs[h]:
                if a - 3 <= k <= e:
                    return min(e, END) - k + 1 if k < END else 0
        return 0

    def closed(self, h, k):
        """True if a no-fly zone covers hub h around tick k (landing or leaving would be a violation)."""
        for a, e in self.shut[h]:
            if a - 6 <= k <= e and e - k > 3:
                return True
        return False

    def end_hub(self, D, x, y, k):
        """Closest hub to finish at, unless a blackout there makes a slightly farther one better."""
        if self.calm:
            h = self.close.get((x, y))
            if h is None:
                h = self.close[(x, y)] = self.near_hub(x, y)
            return h
        best, bc = None, 1e9
        for h in self.hub_ids:
            hx, hy = self.hubs[h]
            n = max(0.0, hypot(hx - x, hy - y) - 25.0) / D.speed
            c = n + 0.5 * self.wait_power(h, int(k + n)) if self.outs[h] else n
            if P["zfix"] and self.closed(h, k + n):
                c += 40.0
            if c < bc:
                best, bc = h, c
        return best

    def charge_ticks(self, h, k, amount):
        """Ticks to gain `amount` battery at hub h from tick k, counting blackouts."""
        n = ceil(amount / 9.0 - 1e-6)
        if n <= 0:
            return 0
        end = k + n
        for a, e in self.outs[h]:
            if e < k:
                continue
            if a < end:
                s = max(a, k)
                end += e + 1 - s
        return end - k

    # ------------------------------------------------------------- evaluation
    def worth(self, o, k, loaded):
        """Score points for delivering order o at tick k."""
        if k > o["expire_tick"] or k >= END:
            return 0.0
        v = o["v"]
        if o["perishable"]:
            fl = o["first_loaded_tick"]
            if fl is None:
                fl = loaded
            v *= max(0.35, 1.0 - o["decay_rate"] * (k - fl))
        dl = o["deadline_tick"]
        if k <= dl:
            if o["priority"] == "STANDARD":
                g = 700.0
            else:
                g = 700.0 + 60.0 * (dl - k) / max(1, dl - o["spawn_tick"])
        else:
            g = 225.0
        far = k - self.t - 8  # later plans are likelier to change
        far = max(0.35, 1.0 - K_DISC * far) if far > 0 else 1.0
        return (v * g * self.unit + o["work"] * self.ew) * far

    def segment(self, D, x, y, k, b, dock, seq, load, end, need_load):
        """One hop chain: (load) -> drops -> end hub. Returns None if the battery cannot do it."""
        k0 = k + 1 if need_load else k
        q = k0
        self.risky = False
        e = 0.0
        hits = 0
        times = []
        leg = self.leg
        zlist = self.zlist
        for o in seq:
            f = leg(D, x, y, q, o["x"], o["y"], R_DROP, load)
            if f is None:
                return None
            n, de, x, y, h = f
            q += n
            e += de + 0.3
            hits += h
            for z in zlist:  # dropping inside an active zone is a violation too
                if z[3] <= q <= z[4] and hypot(z[0] - x, z[1] - y) <= z[2]:
                    hits += 1
                    e += 6.0
            times.append(q)
            q += 1
            load -= o["weight"]
        if end is None:
            end = self.end_hub(D, x, y, q)
        hx, hy = self.hubs[end]
        f = leg(D, x, y, q, hx, hy, R_DOCK, load)
        if f is None:
            return None
        if q + f[0] >= END and seq:
            back = self.hover_cost(x, y, q)
            if back < f[1]:
                f = (max(0, END - q), back, x, y, 0)
        if dock is None:
            need = (e + f[1]) * 1.01 + 1.2
        else:
            need = (e + f[1]) * K_MARGINF + K_MARGIN
            if self.risky:  # storms move and grow: launch with more in the tank
                need = max(need, min(D.bmax, need + K_STORMA))
        if e + f[1] < 1e-6:
            need = 0.0
        c = 0
        if need > b:
            if dock is None or need > D.bmax:
                if not (dock is not None and need - K_MARGIN <= D.bmax and b >= D.bmax - 0.01):
                    return None
            else:
                c = self.charge_ticks(dock, k, need - b)
        used = e + f[1]
        return c, times, q + f[0] + c, f[2], f[3], min(D.bmax, b + c * 9.0) - used, used, hits + f[4], end, k0 - 1 + c, need

    def trip(self, D, x, y, k, b, dock, seq, load, end, need_load):
        """Cached trip_raw: most candidate routes share their first trips."""
        key = (D.cls, x, y, k, b, dock, load, end, need_load, self.exact, *[o["id"] for o in seq])
        r = self.memo.get(key, 0)
        if r == 0:
            self.work += 1
            r = self.memo[key] = self.trip_raw(D, x, y, k, b, dock, seq, load, end, need_load)
        return r

    def trip_raw(self, D, x, y, k, b, dock, seq, load, end, need_load):
        """Best way to run a drop sequence, adding one recharge stop if the range demands it."""
        s = self.segment(D, x, y, k, b, dock, seq, load, end, need_load)
        if s is None and end is not None:
            s = self.segment(D, x, y, k, b, dock, seq, load, None, need_load)
            if s is None:
                s = self.segment(D, x, y, k, b, dock, seq, load, self.near_hub(seq[-1]["x"], seq[-1]["y"]) if seq else end, need_load)
        elif s is None and seq:
            s = self.segment(D, x, y, k, b, dock, seq, load, self.near_hub(seq[-1]["x"], seq[-1]["y"]), need_load)
        if s is not None:
            val = -s[7] * K_NFZ
            for o, tt in zip(seq, s[1]):
                val += self.worth(o, tt + s[0], s[9])
            return val, s[2], s[3], s[4], s[5], s[6], s[8], (s[0], s[10], None, 0)
        best = None
        n = len(seq)
        for j in range(n + 1):
            if j == 0:
                px, py = x, y
            else:
                px, py = seq[j - 1]["x"], seq[j - 1]["y"]
            if j < n:
                qx, qy = seq[j]["x"], seq[j]["y"]
                direct = hypot(qx - px, qy - py)
            head = seq[:j]
            tail = seq[j:]
            hl = load
            for o in head:
                hl -= o["weight"]
            for m in self.hub_ids:
                if m == dock and j == 0:
                    continue
                hx, hy = self.hubs[m]
                if j < n and hypot(hx - px, hy - py) + hypot(qx - hx, qy - hy) > 1.5 * direct + 160:
                    continue
                a = self.segment(D, x, y, k, b, dock, head, load, m, need_load)
                if a is None:
                    continue
                if tail:
                    z = self.segment(D, a[3], a[4], a[2], a[5], m, tail, hl, None, False)
                    if z is None:
                        continue
                    val = -(a[7] + z[7]) * K_NFZ
                    for o, tt in zip(head, a[1]):
                        val += self.worth(o, tt + a[0], a[9])
                    for o, tt in zip(tail, z[1]):
                        val += self.worth(o, tt + z[0], a[9])
                    r = (val, z[2], z[3], z[4], z[5], a[6] + z[6], z[8], (a[0], a[10], m, j))
                else:
                    val = -a[7] * K_NFZ
                    for o, tt in zip(head, a[1]):
                        val += self.worth(o, tt + a[0], a[9])
                    r = (val, a[2], a[3], a[4], a[5], a[6], a[8], (a[0], a[10], m, j))
                sc = r[0] - r[1] * D.mu - self.wait_power(r[6], r[1]) * D.muc
                if best is None or sc > best[0] + 1e-9:
                    best = (sc, r)
        return best[1] if best else None

    def score(self, D, route, want=False):
        return self.score_raw(D, route, want)

    def score_raw(self, D, route, want=False):
        """Total worth of a route (list of (hub or None, [orders])). want=True also returns the first step."""
        self.evals += 1
        x, y, b, k, dock = D.x, D.y, D.b, self.t, D.dock
        total = 0.0
        used = 0.0
        first = None
        for i, (h, seq) in enumerate(route):
            nxt = route[i + 1][0] if i + 1 < len(route) else None
            if h is None:
                r = self.trip(D, x, y, k, b, dock, seq, D.load, nxt, False)
                if r is None:
                    return (BAD, None) if want else BAD
                step = ("carry", r[7])
            else:
                if dock != h:
                    g = self.trip(D, x, y, k, b, dock, [], 0.0, h, False)
                    if g is None:
                        return (BAD, None) if want else BAD
                    if g[6] != h:
                        g2 = self.trip(D, g[2], g[3], g[1], g[4], g[6], [], 0.0, h, False)
                        if g2 is None or g2[6] != h:
                            return (BAD, None) if want else BAD
                        if first is None:
                            first = ("goto", g[7], g[6])
                        used += g[5]
                        total += g[0]
                        g = g2
                    if first is None:
                        first = ("goto", g[7], h)
                    if want:
                        return total, first
                    x, y, k, b = g[2], g[3], g[1], g[4]
                    used += g[5]
                    total += g[0]  # no-fly hits on the way to the pickup
                load = 0.0
                for o in seq:
                    load += o["weight"]
                if load > D.cap + 1e-6:
                    return (BAD, None) if want else BAD
                r = self.trip(D, x, y, k, b, h, seq, load, nxt, True)
                if r is None:
                    return (BAD, None) if want else BAD
                step = ("load", r[7])
                total -= K_STOP * D.mu
                if D.cap > 10.0:  # keep Heavies free for cargo only they can lift
                    for o in seq:
                        if o["weight"] > 7.5:
                            break
                    else:
                        total -= K_HS
            if first is None:
                first = step
            total += r[0]
            k, x, y, b, dock = r[1], r[2], r[3], r[4], r[6]
            used += r[5]
            if want:  # acting: later trips will be re-planned anyway
                break
        total -= D.mu * (min(k, END) - self.t) + D.muc * ((D.b - b) / 9.0 + self.wait_power(dock, k)) + K_EB * used
        return (total, first) if want else total

    # --------------------------------------------------------------- planning
    def uid(self, route):
        """Small id for a route's content, so equal routes share cached results within a tick."""
        u = self.uids.get(id(route))
        if u is None:
            c = tuple([(h, tuple([o["id"] for o in q])) for h, q in route])
            u = self.kinds.setdefault(c, len(self.kinds))
            self.uids[id(route)] = u
            self.keep.append(route)  # keeps id(route) valid for the whole tick
        return u

    def insertions(self, D, route, base, o):
        """Cached find_slot: the search asks the same question many times in one tick."""
        key = (D.id, self.uid(route), o["id"])
        r = self.slots.get(key, 0)
        if r == 0:
            r = self.slots[key] = self.find_slot(D, route, base, o)
        return r

    def find_slot(self, D, route, base, o):
        """Best way to add order o to a drone's route -> (gain, new_route)."""
        if o["weight"] > D.cap:
            return None
        best = None
        hub = o["hub_id"]
        n = len(route)
        start = 1 if n and route[0][0] is None else 0
        for i in range(start, n):
            h, seq = route[i]
            if h != hub or len(seq) >= P["maxseq"]:
                continue
            if sum(a["weight"] for a in seq) + o["weight"] > D.cap + 1e-6:
                continue
            for j in range(len(seq) + 1):
                r = route[:i] + [(h, seq[:j] + [o] + seq[j:])] + route[i + 1:]
                g = self.score(D, r) - base
                if best is None or g > best[0]:
                    best = (g, r)
        if n - start < P["trips"]:
            for i in range(start, n + 1):
                r = route[:i] + [(hub, [o])] + route[i:]
                g = self.score(D, r) - base
                if best is None or g > best[0]:
                    best = (g, r)
        return best

    def reach_ok(self, D, o):
        key = (D.id, o["id"])
        r = self.near_by.get(key)
        if r is None:
            r = self.near_by[key] = self.reach(D, o)
        return r

    def reach(self, D, o):
        hx, hy = self.hubs[o["hub_id"]]
        d = max(0.0, hypot(hx - D.x, hy - D.y) - 25.0) + max(0.0, o["dist"] - 45.0)
        return self.t + d / (D.speed + 5.0) <= o["expire_tick"]

    def fill(self, live, routes, val, cand, noise=0.0):
        """Greedy: repeatedly place the order with the largest gain."""
        table = {}
        lim = 2 * P["cap"]
        for o in cand:
            if self.work > lim or self.evals > 2 * P["ecap"]:
                break
            for D in live:
                if o["weight"] <= D.cap and self.reach_ok(D, o):
                    r = self.insertions(D, routes[D.id], val[D.id], o)
                    if r and r[0] > 1e-6:
                        table[(o["id"], D.id)] = r
        left = {o["id"]: o for o in cand}
        while table:
            bk, bg = None, 0.0
            for key, r in table.items():
                g = r[0]
                if noise:
                    g *= 1.0 + noise * (self.rng.random() - 0.5)
                if bk is None or g > bg + 1e-12:
                    bk, bg = key, g
            oid, did = bk
            g, route = table[bk]
            routes[did] = route
            val[did] += g
            del left[oid]
            for key in [q for q in table if q[0] == oid or q[1] == did]:
                del table[key]
            D = self.byid[did]
            if self.work > lim or self.evals > 2 * P["ecap"]:
                continue
            for o in left.values():
                if o["weight"] <= D.cap and self.reach_ok(D, o):
                    r = self.insertions(D, route, val[did], o)
                    if r and r[0] > 1e-6:
                        table[(o["id"], did)] = r
        return left

    def without(self, route, ids):
        out = []
        for h, seq in route:
            if h is None:
                out.append((h, seq))
                continue
            s = [o for o in seq if o["id"] not in ids]
            if s:
                out.append((h, s))
        return out

    def plan(self, live, orders):
        t = self.t
        routes, val = {}, {}
        planned = set()
        for D in live:
            old = self.routes.get(D.id, [])
            r = []
            if D.cargo:
                carried = [o["id"] for h, s in old if h is None for o in s]
                carried += [o["id"] for h, s in old if h is not None for o in s if o["id"] in D.cargo]
                seq = [orders[i] for i in dict.fromkeys(carried + list(D.cargo)) if i in D.cargo and i in orders]
                r.append((None, seq))
            for h, s in old:
                if h is None:
                    continue
                s = [orders[o["id"]] for o in s if o["id"] in orders and orders[o["id"]]["status"] == "AVAILABLE" and orders[o["id"]]["hub_id"] == h and o["id"] not in planned]
                if s:
                    r.append((h, s))
                    planned.update(o["id"] for o in s)
            v = self.score(D, r)
            if D.cargo and len(D.cargo) > 1:
                self.exact = True  # settle the drop order on exact flight times, not estimates
                _, r = self.reorder(D, r, self.score(D, r))
                self.exact = False
                v = self.score(D, r)
            if v <= BAD / 2 and len(r) > (1 if D.cargo else 0):
                for h, s in r:
                    if h is not None:
                        planned.difference_update(o["id"] for o in s)
                r = r[:1] if D.cargo else []
                v = self.score(D, r)
            routes[D.id], val[D.id] = r, v
        # drop planned orders that have stopped paying for themselves
        for D in live:
            r = routes[D.id]
            for o in [o for h, s in r if h is not None for o in s]:
                r2 = self.without(routes[D.id], {o["id"]})
                v2 = self.score(D, r2)
                if v2 > val[D.id] + 1e-6:
                    routes[D.id], val[D.id] = r2, v2
                    planned.discard(o["id"])
        free = [o for o in orders.values() if o["status"] == "AVAILABLE" and o["id"] not in planned and o["expire_tick"] > t + 2]
        free.sort(key=lambda o: (-o["v"], o["id"]))
        fresh = [o for o in free if self.retry.get(o["id"], 0) <= t][:24]
        left = {o["id"]: o for o in free}
        for o in fresh:
            del left[o["id"]]
        rest = self.fill(live, routes, val, fresh)
        for i in rest:
            self.retry[i] = t + 4
        left.update(rest)
        # local search: remove a few related orders, rebuild, keep if better
        cur = sum(val.values())
        # full search when something changed, a light one on quiet ticks
        news = (len(self.seen), len(self.nfz), len(self.black), len(live))
        idle = {D.id for D in live if D.dock and not D.cargo}
        if self.last is None or news != self.last[0] or not idle <= self.last[1]:
            cap = P["iters"]  # a new order or hazard, or a drone just became free
        else:
            cap = P["quiet"]
        if self.spent > P["budget"] * (t + 20) / 240.0:
            cap = min(cap, 2)
        self.last = (news, idle)
        for it in range(cap):
            if self.work > P["cap"] or self.evals > P["ecap"]:
                break
            inplan = [(D.id, o) for D in live for h, s in routes[D.id] if h is not None for o in s]
            if not inplan:
                break
            seed = inplan[self.rng.randrange(len(inplan))]
            so = seed[1]
            m = self.rng.randint(1, 4)
            mode = self.rng.random()
            if mode < 0.35:
                rem = [o for d, o in inplan if d == seed[0]][:5]
            else:
                rem = sorted((o for _, o in inplan), key=lambda o: ((0 if o["hub_id"] == so["hub_id"] else 250) + hypot(o["x"] - so["x"], o["y"] - so["y"]), o["id"]))[:m + 1]
            ids = {o["id"] for o in rem}
            r2, v2 = dict(routes), dict(val)
            for D in live:
                if any(o["id"] in ids for h, s in r2[D.id] if h is not None for o in s):
                    r2[D.id] = self.without(r2[D.id], ids)
                    v2[D.id] = self.score(D, r2[D.id])
            extra = [o for o in left.values()]
            if len(extra) > 4:
                extra = self.rng.sample(sorted(extra, key=lambda o: o["id"]), 4)
            cand = rem + extra
            l2 = self.fill(live, r2, v2, cand, 0.3 if mode > 0.7 else 0.0)
            tot = sum(v2.values())
            if tot > cur + P["eps"]:
                cur = tot
                routes, val = r2, v2
                for o in cand:
                    left.pop(o["id"], None)
                left.update(l2)
        self.routes = routes
        return left

    def reorder(self, D, r, v):
        seq = r[0][1]
        if len(seq) > 4:
            return v, r
        best, br = v, r
        for p in itertools.permutations(seq):
            q = [(None, list(p))] + r[1:]
            g = self.score(D, q)
            if g > best + 0.15:
                best, br = g, q
        return best, br

    # ----------------------------------------------------------------- acting
    def last_drop(self, D, route, h):
        """No hub is within reach: deliver what we can first, which also makes the drone lighter."""
        hx, hy = self.hubs[h]
        f, _ = self.best_fly(D, D.x, D.y, self.t, hx, hy, R_DOCK, D.load)
        if f is not None and f[1] + 0.5 <= D.b:
            return None
        best = None
        for o in route[0][1]:
            g, _ = self.best_fly(D, D.x, D.y, self.t, o["x"], o["y"], R_DROP, D.load)
            if g is None or g[4] or g[1] + 1.0 > D.b or self.worth(o, self.t + g[0], self.t) <= 0.0:
                continue
            if best is None or g[1] < best[0]:
                best = (g[1], o)
        if best is None:
            return None
        o = best[1]
        if hypot(o["x"] - D.x, o["y"] - D.y) <= 19.99:
            return {"type": "DELIVER", "drone_id": D.id, "order_id": o["id"], "debug_label": "drop_last"}
        return self.move(D, o["x"], o["y"], R_DROP, "last_" + o["id"])

    def in_zone(self, x, y, k):
        for z in self.zlist:
            if z[3] <= k <= z[4] and hypot(x - z[0], y - z[1]) <= z[2]:
                return True
        return False

    def wait_outside(self, D, h):
        """The way to hub h is closed by a no-fly zone: hover until it opens, if the battery allows."""
        t = self.t
        hx, hy = self.hubs[h]
        f, _ = self.best_fly(D, D.x, D.y, t, hx, hy, R_DOCK, D.load)
        if f is not None and not f[4]:
            return None
        ends = [e for a, e in self.shut[h] if a <= t + 25 and e >= t]
        if not ends or self.in_zone(D.x, D.y, t):
            return None
        go = max(ends) + 1
        need = 1.5
        for k in range(t, min(go, END)):
            need += 0.6
            for pos in self.storms:
                cx, cy, cr = pos[k]
                if hypot(D.x - cx, D.y - cy) <= cr + 2.0:
                    need += 0.84
                    break
            for z in self.zlist:
                if z[3] <= k <= z[4] and hypot(D.x - z[0], D.y - z[1]) <= z[2] + 1.0:
                    return None  # this spot closes too
        if go < END:
            f, _ = self.best_fly(D, D.x, D.y, go, hx, hy, R_DOCK, D.load)
            if f is None or f[4]:
                return None
            need += f[1]
        if need > D.b:
            return None
        return {"type": "IDLE", "drone_id": D.id, "debug_label": "wait_zone_" + h}

    def safe_hub(self, D, prefer=None):
        """Hub to land at from here, chosen by simulated battery cost instead of plain distance."""
        opts = []
        for h in self.hub_ids:
            hx, hy = self.hubs[h]
            f, _ = self.best_fly(D, D.x, D.y, self.t, hx, hy, R_DOCK, D.load)
            if f is not None:
                left = D.b - f[1]
                if h == prefer and left >= 2.5 and not f[4]:
                    return h
                trap = 15 if P["zfix"] and self.closed(h, self.t + f[0]) else 0
                opts.append((f[0] + 0.5 * self.wait_power(h, self.t + f[0]) + 6 * f[4] + trap, -left, h))
        if not opts:
            return self.near_hub(D.x, D.y)
        ok = [o for o in opts if -o[1] >= 2.5]
        if ok:
            return min(ok)[2]
        return min(opts, key=lambda o: o[1])[2]

    def move(self, D, tx, ty, r, tag, nxt=None):
        f, avoid = self.best_fly(D, D.x, D.y, self.t, tx, ty, r, D.load)
        sp = D.speed
        for pos in self.storms:
            cx, cy, cr = pos[self.t]
            if hypot(D.x - cx, D.y - cy) <= cr:
                sp *= 0.55
                break
        for (cx, cy, cr, a, e) in self.zlist:
            if a <= self.t <= e and hypot(D.x - cx, D.y - cy) <= cr:
                sp *= 0.5
                break
        ax, ay = self.aim(D.x, D.y, self.t, tx, ty, r, sp, avoid)
        if nxt and P["lean"] and f is not None and f[0] == 1:
            ax, ay = self.lean(D, tx, ty, r, sp, ax, ay, nxt)
        return {"type": "MOVE", "drone_id": D.id, "x": ax, "y": ay, "debug_label": tag}

    def lean(self, D, tx, ty, r, sp, ax, ay, nxt):
        """Arriving this tick with reach to spare: land on the side facing the next stop."""
        k = self.t
        wx, wy = self.wind[k]
        x0, y0, e0, h0 = self.step(D.x, D.y, k, ax, ay, D, D.load)
        dn = hypot(nxt[0] - tx, nxt[1] - ty)
        q = min(1.0, r / dn) if dn > 1e-6 else 0.0
        gx, gy = tx + (nxt[0] - tx) * q, ty + (nxt[1] - ty) * q
        cx, cy = D.x + wx, D.y + wy
        lo, hi = 0.0, 1.0
        for _ in range(12):
            m = 0.5 * (lo + hi) if lo or hi < 1.0 else 1.0
            px, py = x0 + (gx - x0) * m, y0 + (gy - y0) * m
            if hypot(px - cx, py - cy) <= sp - 0.05:
                lo = m
                if m >= 1.0:
                    break
            else:
                hi = m
        if lo < 0.05:
            return ax, ay
        bx, by = x0 + (gx - x0) * lo - wx, y0 + (gy - y0) * lo - wy
        if not (0.0 <= bx <= 1000.0 and 0.0 <= by <= 1000.0):
            return ax, ay
        x1, y1, e1, h1 = self.step(D.x, D.y, k, bx, by, D, D.load)
        if h1 > h0 or e1 > e0 + 1.6 or D.b - e1 < 6.0 or hypot(x1 - tx, y1 - ty) > r + 0.3:
            return ax, ay
        return bx, by

    def to_hub(self, D, h, tag, nxt=None):
        hx, hy = self.hubs[h]
        return self.move(D, hx, hy, R_DOCK, tag, nxt)

    def charge(self, D, h, tag="charge"):
        if D.b >= D.bmax - 0.01:
            return {"type": "IDLE", "drone_id": D.id, "debug_label": "ready"}
        return {"type": "CHARGE", "drone_id": D.id, "hub_id": h, "debug_label": tag}

    def act(self, D):
        route = self.routes.get(D.id, [])
        if route:
            v, first = self.score(D, route, True)
            if route[0][0] is None and route[0][1]:
                # a drop that now means breaking into a no-fly zone may cost more than it pays
                o = route[0][1][0]
                f = self.leg(D, D.x, D.y, self.t, o["x"], o["y"], R_DROP, D.load)
                if D.dock and f is not None and f[4] and self.in_zone(D.x, D.y, self.t):
                    pays = sum([self.worth(q, self.t + f[0], self.t) for q in route[0][1]])
                    if f[4] * K_NFZ > pays:
                        return self.charge(D, D.dock, "wait_zone")
                if f is None or f[4] or any(a <= self.t + f[0] + 1 and self.t <= e and hypot(zx - f[2], zy - f[3]) <= zr for zx, zy, zr, a, e in self.zlist):
                    alt = [(None, route[0][1][1:])] + route[1:]
                    v2, first2 = self.score(D, alt, True)
                    if v2 > v + 0.5:
                        v, first, route = v2, first2, alt
                        if D.dock:
                            return {"type": "UNLOAD", "drone_id": D.id, "hub_id": D.dock, "order_ids": [o["id"]], "debug_label": "give_back"}
            if first is None and D.cargo:
                # cannot finish: get to the closest hub and recharge
                if D.dock:
                    return self.charge(D, D.dock, "charge_stuck")
                h = self.safe_hub(D)
                return self.last_drop(D, route, h) or self.wait_outside(D, h) or self.to_hub(D, h, "safe_rtb")
            if first is not None:
                kind, info = first[0], first[1]
                c, need, via, j = info
                self.asked[D.id] = need
                if D.dock and (c > 0 or need > D.b + 1e-6) and D.b < D.bmax - 0.01:
                    return self.charge(D, D.dock)
                h, seq = route[0]
                if D.dock and not D.cargo and self.shut[D.dock] and self.in_zone(D.x, D.y, self.t + 1):
                    # parked safely inside an active no-fly zone: do not break out of it
                    tx, ty = (seq[0]["x"], seq[0]["y"]) if kind == "load" else self.hubs[via or first[2]]
                    f, _ = self.best_fly(D, D.x, D.y, self.t + (kind == "load"), tx, ty, R_DROP if kind == "load" else R_DOCK, 0.0)
                    if f is None or f[4]:
                        return self.charge(D, D.dock, "wait_zone")
                if kind == "goto":
                    go = via or first[2]
                    return self.to_hub(D, go, "to_" + go, (seq[0]["x"], seq[0]["y"]) if seq and go == h else None)
                if kind == "load":
                    return {"type": "LOAD", "drone_id": D.id, "hub_id": h, "order_ids": [o["id"] for o in seq], "debug_label": "load_%d" % len(seq)}
                if via is not None and j == 0:
                    if D.dock != via:
                        return self.to_hub(D, via, "via_" + via)
                    return self.charge(D, via)
                if not seq:
                    return self.to_hub(D, self.safe_hub(D), "rtb")
                o = seq[0]
                if hypot(o["x"] - D.x, o["y"] - D.y) <= 19.99:
                    return {"type": "DELIVER", "drone_id": D.id, "order_id": o["id"], "debug_label": "drop_" + o["priority"][:4]}
                if len(seq) > 1:
                    nxt = (seq[1]["x"], seq[1]["y"])
                else:
                    nxt = self.hubs[route[1][0] if len(route) > 1 else self.near_hub(o["x"], o["y"])]
                return self.move(D, o["x"], o["y"], R_DROP, "to_" + o["id"], nxt)
        if not D.cargo and D.id in self.jobs and (D.dock or self.t < END - 30):
            kind, what = self.jobs[D.id]
            if kind == "scan":
                z = self.zones[what]
                return self.move(D, z["x"], z["y"], D.sensor - 3.0, "scan_" + what)
            return self.to_hub(D, what, "shift_" + what)
        if D.dock:
            return self.charge(D, D.dock)
        h = self.safe_hub(D, self.going.get(D.id))
        self.going[D.id] = h
        hx, hy = self.hubs[h]
        f, _ = self.best_fly(D, D.x, D.y, self.t, hx, hy, R_DOCK, D.load)
        rest = END - self.t
        if (f is None or f[1] + 1.0 > D.b or f[0] >= rest) and D.b > self.hover_cost(D.x, D.y, self.t):
            return {"type": "IDLE", "drone_id": D.id, "debug_label": "hover_end"}
        return self.wait_outside(D, h) or self.to_hub(D, h, "rtb")

    def idle_jobs(self, live, state):
        """Give drones without a route something useful: scan a recon zone, or wait where demand is."""
        t = self.t
        jobs = {}
        idle = [D for D in live if not self.routes.get(D.id) and not D.cargo]
        free = {D.id for D in idle if not D.dock}
        self.going = {i: h for i, h in self.going.items() if i in free}
        if not idle:
            return jobs
        if P["zfix"]:
            for D in idle:
                if not D.dock:
                    continue
                for a, e in self.shut[D.dock]:
                    out = 2 + int(95.0 / D.speed)
                    if a - out - 3 <= t <= a - out and e - a > 15:
                        best = None
                        for h in self.hub_ids:
                            if h == D.dock or self.closed(h, a + 5):
                                continue
                            hx, hy = self.hubs[h]
                            f = self.leg(D, D.x, D.y, t, hx, hy, R_DOCK, 0.0)
                            if f and not f[4] and f[1] * 1.08 + 4.0 < D.b and (best is None or f[0] < best[0]):
                                best = (f[0], h)
                        if best:
                            jobs[D.id] = ("shift", best[1])
                            self.going[D.id] = best[1]
        up = {z["id"] for z in state["recon_zones"]}
        for zid in sorted(self.zones):
            z = self.zones[zid]
            if zid not in up and z["active_tick"] <= t:
                continue
            if z["expire_tick"] < t or t > 205:
                continue
            best = None
            for D in idle:
                if D.id in jobs:
                    continue
                d = hypot(z["x"] - D.x, z["y"] - D.y)
                if D.dock and d <= D.sensor - 1.0:
                    continue
                n = ceil(max(0.0, d - D.sensor + 2.0) / D.speed)
                if z["active_tick"] > t + n:
                    continue
                f = self.leg(D, D.x, D.y, t, z["x"], z["y"], D.sensor - 3.0, 0.0)
                if f is None or t + f[0] > z["expire_tick"]:
                    continue
                h = self.near_hub(f[2], f[3])
                g = self.leg(D, f[2], f[3], t + f[0], self.hubs[h][0], self.hubs[h][1], R_DOCK, 0.0)
                if g is None or (f[1] + g[1]) * 1.05 + 5.0 > D.b or f[4] + g[4]:
                    continue
                c = f[0] + 0.5 * g[0] + (6 if D.cls != "SCOUT" else 0)
                c += 0.5 * self.wait_power(h, int(t + f[0] + g[0]))  # a dark hub at the end makes a scan cost more
                if best is None or c < best[0]:
                    best = (c, D.id)
            if best and best[0] <= P["recon"]:
                jobs[best[1]] = ("scan", zid)
        if not P["idle"] or t > 195:
            return jobs
        cover = {h: [0.0, 0.0, 0.0] for h in self.hub_ids}

        def add(h, D, w):
            for c in range(3):
                if D.cap >= (1.0, 7.0, 8.0)[c]:
                    cover[h][c] += w

        for D in live:
            if self.routes.get(D.id):
                last = self.routes[D.id][-1][1]
                x, y = (last[-1]["x"], last[-1]["y"]) if last else (D.x, D.y)
                add(self.near_hub(x, y), D, 0.5)
        for D in sorted(idle, key=lambda q: (-q.cap, q.id)):
            if D.id in jobs:
                continue
            if not D.dock and (D.id in self.going or not P["airpick"]):  # keep a destination once chosen
                h = self.safe_hub(D, self.going.get(D.id))
                self.going[D.id] = h
                add(h, D, 1.0)
                jobs[D.id] = ("shift", h)
                continue
            here = D.dock or self.safe_hub(D)
            best = None
            for h in self.hub_ids:
                u = 0.0
                for c in range(3):
                    if D.cap >= (1.0, 7.0, 8.0)[c]:
                        u += self.demand[h][c] * P["decay"] ** cover[h][c]
                hx, hy = self.hubs[h]
                n = max(0.0, hypot(hx - D.x, hy - D.y) - 25.0) / D.speed
                u *= max(0.0, 1.0 - n * P["shift"])
                if h != here:
                    u *= 0.85
                    if any(a - 8 <= t + n <= e for a, e in self.outs[h]) and D.b < 0.8 * D.bmax:
                        u *= 0.3
                    f = self.leg(D, D.x, D.y, t, hx, hy, R_DOCK, 0.0)
                    if f is None or f[1] * 1.08 + 4.0 > D.b or f[4] or (D.dock and D.b - f[1] < 0.35 * D.bmax):
                        u = -1.0
                if best is None or u > best[0] + 1e-12:
                    best = (u, h)
            h = best[1]
            add(h, D, 1.0)
            if h != D.dock:
                jobs[D.id] = ("shift", h)
                self.going[D.id] = h
            else:
                self.going.pop(D.id, None)
        return jobs

    def share_pads(self, acts):
        """When a hub has more drones than pads, charge the ones with a trip waiting first."""
        want = {}
        for i, a in enumerate(acts):
            if a["type"] == "CHARGE":
                want.setdefault(a["hub_id"], []).append(i)
        for h, ids in want.items():
            if len(ids) <= self.pads[h]:
                continue

            def rank(i):
                D = self.byid[acts[i]["drone_id"]]
                busy = bool(self.routes.get(D.id) or D.cargo)
                left = max(0.0, self.asked.get(D.id, D.bmax) - D.b) if busy else D.b
                return (not busy, left, D.id)

            ids.sort(key=rank)
            for i in ids[self.pads[h]:]:
                acts[i] = {"type": "IDLE", "drone_id": acts[i]["drone_id"], "debug_label": "pad_wait"}

    def fallback(self, d):
        """Plain safe behaviour for one drone, used only if the planner ever raises."""
        x, y = d["x"], d["y"]
        h = self.near_hub(x, y)
        hx, hy = self.hubs[h]
        if hypot(hx - x, hy - y) <= 24.9:
            return {"type": "CHARGE", "drone_id": d["id"], "hub_id": h, "debug_label": "fallback"}
        return {"type": "MOVE", "drone_id": d["id"], "x": hx, "y": hy, "debug_label": "fallback"}

    def decide(self, state: dict) -> list[dict]:
        try:
            return self.think(state)
        except Exception:
            self.fails += 1
            self.routes = {}
            return [self.fallback(d) for d in state["drones"] if not d["crashed"]]

    def think(self, state):
        self.forecast(state)
        t = self.t
        self.evals = 0
        self.work = 0
        self.memo = {}
        self.slots = {}
        self.uids = {}
        self.kinds = {}
        self.keep = []
        self.near_by = {}
        self.flown = {}
        for o in state["orders"]:
            if o["id"] not in self.seen:
                self.seen[o["id"]] = o["base_reward"] * PW[o["priority"]]
                self.demand[o["hub_id"]][0 if o["weight"] <= 4.0 else (1 if o["weight"] <= 7.5 else 2)] += self.seen[o["id"]]
        total = sum(self.seen.values()) + max(0.0, 1.0 - t / 205.0) * P["prior"]
        self.unit = 1.0 / max(1.0, total)
        self.ew = P["ew"]
        fade = 1.0 if t < P["endgame"] else max(0.1, 1.0 - (t - P["endgame"]) / 15.0)
        self.mu = P["mu"] * fade
        self.mu_c = P["mu_c"] * fade
        orders = {}
        for o in state["orders"]:
            o = dict(o)
            o["v"] = o["base_reward"] * PW[o["priority"]]
            hx, hy = self.hubs[o["origin_hub_id"]]
            o["work"] = (o["weight"] + 2.0) * hypot(o["x"] - hx, o["y"] - hy)
            hx, hy = self.hubs[o["hub_id"]]
            o["dist"] = hypot(o["x"] - hx, o["y"] - hy)
            orders[o["id"]] = o
        live = []
        self.byid = {}
        for k, d in enumerate(state["drones"]):
            if d["crashed"]:
                continue
            D = Drone()
            D.id, D.cls, D.k = d["id"], d["drone_class"], k
            D.speed, D.cap, D.bmax, D.base, D.sensor, _ = SPECS[D.cls]
            D.x, D.y, D.b, D.load = d["x"], d["y"], d["battery"], d["payload_weight"]
            D.cargo = list(d["cargo"])
            n = self.waits.get(D.id, 0)
            if D.id in self.scale and self.routes.get(D.id):
                sc = self.scale[D.id]
            else:
                sc = max(P["ifloor"], 1.0 - P["idrop"] * max(0, n - P["iwait"]))
            self.scale[D.id] = sc
            D.mu = self.mu * P["k" + D.cls[0]] * sc
            D.muc = self.mu_c * sc
            D.dock = None
            h = self.near_hub(D.x, D.y)
            if hypot(self.hubs[h][0] - D.x, self.hubs[h][1] - D.y) <= 24.99:
                D.dock = h
            live.append(D)
            self.byid[D.id] = D
        self.exact = False
        self.plan(live, orders)
        self.spent += self.evals
        for D in live:  # ticks spent parked with nothing to do
            idle = D.dock and not self.routes.get(D.id) and not D.cargo and D.b >= 0.9 * D.bmax
            self.waits[D.id] = self.waits.get(D.id, 0) + 1 if idle else 0
        self.exact = True
        self.memo = {}
        self.jobs = self.idle_jobs(live, state)
        acts = []
        raw = {d["id"]: d for d in state["drones"]}
        for D in live:
            try:
                acts.append(self.act(D))
            except Exception:
                self.fails += 1
                self.routes.pop(D.id, None)
                acts.append(self.fallback(raw[D.id]))
        if P["padrule"]:
            self.share_pads(acts)
        return acts
