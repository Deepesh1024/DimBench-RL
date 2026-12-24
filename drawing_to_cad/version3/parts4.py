"""New part types for drawing to CAD: slotted plate, flange, bushing, L-bracket, stepped block, and a U-bracket that is only for testing.

Every part is made twice: solid() builds it from primitives, program() writes the CadQuery text a model should answer. They share
only the sampled numbers, so comparing the two finds mistakes in either. spec() says what the drawing must print.

Sizes are kept in the unit of the sheet (mm, or inches on some sheets), on a grid that prints exactly.
"""
import math
import random

import cadquery as cq

V, Z1, X1 = cq.Vector, cq.Vector(0, 0, 1), cq.Vector(1, 0, 0)
THREADS = {4: (0.7, 3.3), 5: (0.8, 4.2), 6: (1.0, 5.0), 8: (1.25, 6.8), 10: (1.5, 8.5)}
UNC = {"10-24 UNC": 0.150, "1/4-20 UNC": 0.201, "5/16-18 UNC": 0.257, "3/8-16 UNC": 0.313}


class Retry(Exception):
    """This draw of the numbers gives no sensible part."""


class Unit:
    def __init__(self, inch):
        self.inch, self.k = inch, 25.4 if inch else 1.0

    def m(self, mm):
        """A length given in mm, in the unit of the sheet (for limits, not for printed sizes)."""
        return mm / self.k

    def pick(self, r, lo, hi, step=1.0):
        """A size on the grid between two lengths of the sheet. step is in mm; inch sheets use 1/8 or 1/4 inch."""
        g = (0.25 if step >= 5 else 0.125) if self.inch else step
        a, b = math.ceil(lo / g - 1e-9), math.floor(hi / g + 1e-9)
        if b < a:
            raise Retry
        return round(r.randint(a, b) * g, 4)

    def of(self, r, mm, inch):
        return r.choice(inch if self.inch else mm)


def num(v):
    return f"{round(v, 4):g}"


class Group:
    """Equal holes or slots on a grid. Along each axis: first position, pitch, count, and how the drawing gives the position."""

    def __init__(self, kind, xs, ys, dia, thread=None, slot=None):
        self.kind, self.xs, self.ys, self.dia, self.thread, self.slot = kind, xs, ys, dia, thread, slot  # slot: (overall length, angle)

    @property
    def centres(self):
        (x0, dx, nx, _), (y0, dy, ny, _) = self.xs, self.ys
        return [(round(x0 + dx * i, 4), round(y0 + dy * j, 4)) for i in range(nx) for j in range(ny)]

    @property
    def reach(self):
        """Half sizes along x and y."""
        if self.slot:
            a, b = self.slot[0] / 2, self.dia / 2
            return (a, b) if self.slot[1] == 0 else (b, a)
        return self.dia / 2, self.dia / 2


class P:
    """Common parts of all types. N(v) writes a size in the program."""
    turned = False

    def __init__(self, r, u, how):
        self.r, self.u, self.how, self.groups = r, u, how, []
        for _ in range(60):
            try:
                self.groups = []
                self.sample(r, u)
                return
            except Retry:
                continue
        raise Retry

    def N(self, v):
        return f"{num(v)} * u" if self.u.inch else num(v)

    # ------------------------------------------------------------------------------------------ hole patterns
    def axis(self, lo, hi, full, need, nmax, how, step=0.5):
        """Positions between lo and hi for features that need `need` mm around their centre. full: the size of the part along the axis."""
        r, u = self.r, self.u
        a, b = lo + need, hi - need
        if b < a:
            raise Retry
        n = r.randint(1, nmax)
        if how == "centred":  # symmetric about the middle of the part: only the pitch is printed
            mid = full / 2
            room = 2 * min(mid - a, b - mid)
            if room < 0:
                raise Retry
            while n > 1 and room / (n - 1) < 2 * need:
                n -= 1
            if n == 1:
                return (mid, 0, 1, how)
            d = u.pick(r, 2 * need, room / (n - 1), 1 if step < 5 else step)
            return (mid - d * (n - 1) / 2, d, n, how)
        while n > 1 and (b - a) / (n - 1) < 2 * need:
            n -= 1
        if n == 1:
            return (u.pick(r, a, b, step), 0, 1, how)
        d = u.pick(r, 2 * need, (b - a) / (n - 1), step)
        return (u.pick(r, a, b - d * (n - 1), step), d, n, how)

    def hole_size(self, kinds=("plain", "plain", "tapped"), most=1e9):
        r, u = self.r, self.u
        for _ in range(12):
            if r.choice(kinds) == "tapped":
                if u.inch:
                    t = r.choice(list(UNC))
                    d = UNC[t]
                else:
                    m = r.choice(list(THREADS))
                    t, d = f"M{m}x{THREADS[m][0]:g}", THREADS[m][1]
                if d <= most:
                    return "tapped", d, t
            else:
                d = u.of(r, (4, 4.5, 5, 5.5, 6, 6.6, 8, 9, 10, 11, 12), (0.125, 0.188, 0.25, 0.281, 0.344, 0.406, 0.5))
                if d <= most:
                    return "plain", d, None
        raise Retry

    def hows(self):
        """How each axis of a pattern is dimensioned, following the sheet: from the edge or, sometimes, centred."""
        return [("centred" if self.how != "ordinate" and self.r.random() < 0.4 else self.how) for _ in range(2)]

    def group(self, box, full, nx=3, ny=2, kinds=("plain", "plain", "tapped"), slots=0.0, step=0.5):
        """A pattern inside box = (x0, x1, y0, y1) that keeps clear of the other patterns of the same face."""
        u, (hx, hy) = self.u, self.hows()
        edge = u.m(3)
        if self.r.random() < slots:
            w = u.of(self.r, (5, 6, 8, 10, 12), (0.25, 0.375, 0.5))
            ang = self.r.choice((0, 90))
            span = (box[1] - box[0], box[3] - box[2])[ang == 90]
            ln = u.pick(self.r, w * 1.8, min(w * 5, span - 2 * edge), 1)
            rx, ry = (ln / 2, w / 2) if ang == 0 else (w / 2, ln / 2)
            return Group("slot", self.axis(box[0], box[1], full[0], rx + edge, 2, hx, step), self.axis(box[2], box[3], full[1], ry + edge, 2, hy, step),
                         w, slot=(ln, ang))
        kind, d, t = self.hole_size(kinds)
        big = d if kind == "plain" else d * 1.28  # the thread is larger than the drilled hole
        need = big / 2 + edge
        return Group(kind, self.axis(box[0], box[1], full[0], need, nx, hx, step), self.axis(box[2], box[3], full[1], need, ny, hy, step), d, thread=t)

    def expr(self, ax, full, i):
        """One coordinate of a pattern, from printed sizes only."""
        a, d, n, how = ax
        N = self.N
        if how == "centred":
            if n == 1:
                return f"{full} / 2"
            return f"{full} / 2 + {N(d)} * ({i} - {num((n - 1) / 2)})"
        if n == 1:
            return N(a)
        if how == "chain":
            return f"{N(a)} + {N(d)} * {i}"
        return f"{N(a)} + ({N(a + d)} - {N(a)}) * {i}"  # both positions are printed from the same edge

    def points(self, g, fx, fy):
        loops = (f" for i in range({g.xs[2]})" if g.xs[2] > 1 else "") + (f" for j in range({g.ys[2]})" if g.ys[2] > 1 else "")
        return f"[({self.expr(g.xs, fx, 'i')}, {self.expr(g.ys, fy, 'j')}){loops}]"

    def shape(self, g):
        """The outline of one hole or slot."""
        if not g.slot:
            return f"circle({self.N(g.dia)} / 2)"
        ln, w = self.slot_text(g)
        return f"slot2D({ln}, {w}, {g.slot[1]})"

    def slot_text(self, g):
        N, w = self.N, g.dia
        if g.how == "radius":  # printed: distance between the arc centres, and R
            return f"{N(g.slot[0] - w)} + 2 * {N(w / 2)}", f"2 * {N(w / 2)}"
        return N(g.slot[0]), N(w)

    def lines(self, *body):
        return "\n".join(["import cadquery as cq"] + (["u = 25.4"] if self.u.inch else []) + [b for b in body if b])

    # ------------------------------------------------------------------------------------------ primitives, in mm
    def box(self, x, y, z, l, w, h):
        k = self.u.k
        return cq.Solid.makeBox(l * k, w * k, h * k, V(x * k, y * k, z * k))

    def cyl(self, d, h, x, y, z, axis=Z1):
        k = self.u.k
        return cq.Solid.makeCylinder(d / 2 * k, h * k, V(x * k, y * k, z * k), axis)

    def cut_group(self, s, g, z, h, wall=False):
        """Cuts a pattern of a face through h, starting at z. wall: the pattern lies in the YZ plane and z is an x."""
        for a, b in g.centres:
            tools = []
            if g.slot:
                ln, ang = g.slot
                e, w = (ln - g.dia) / 2, g.dia
                da, db = (e, 0) if ang == 0 else (0, e)
                for t in (-1, 1):
                    tools.append(self.cyl(w, h, z, a + t * da, b + t * db, X1) if wall else self.cyl(w, h, a + t * da, b + t * db, z))
                la, lb = (2 * e, w) if ang == 0 else (w, 2 * e)
                tools.append(self.box(z, a - la / 2, b - lb / 2, h, la, lb) if wall else self.box(a - la / 2, b - lb / 2, z, la, lb, h))
            else:
                tools.append(self.cyl(g.dia, h, z, a, b, X1) if wall else self.cyl(g.dia, h, a, b, z))
            s = s.cut(*tools)
        return s


def slot_style(p):
    for g in p.groups:
        g.how = p.r.choice(("overall", "radius")) if g.slot else None
        if g.slot and p.u.inch and g.how == "radius" and abs(g.dia / 2 * 1000 - round(g.dia / 2 * 1000)) > 1e-6:
            g.how = "overall"


class SlotPlate(P):
    family, title = "slotplate", ("Slide Plate", "Adjustment Plate", "Mounting Plate", "Motor Plate", "Slotted Base", "Rail Plate", "Sensor Plate")

    def sample(self, r, u):
        m = u.m
        self.L, self.W = u.pick(r, m(70), m(220), 5), u.pick(r, m(40), m(130), 5)
        self.T = u.of(r, (3, 4, 5, 6, 8, 10, 12, 15), (0.125, 0.25, 0.375, 0.5))
        self.R = r.choice((0, 0, u.of(r, (3, 5, 6, 8, 10), (0.125, 0.25, 0.375))))
        self.arc = r.random() < 0.7  # rounded or cut corners
        nz = r.choice((1, 2, 2, 3))
        z = [self.L * k / nz for k in range(nz + 1)]
        q = max(self.R, 0)
        want = r.randrange(nz)
        for k in range(nz):
            self.groups.append(self.group((z[k] + (q if k == 0 else 0), z[k + 1] - (q if k == nz - 1 else 0), 0, self.W), (self.L, self.W),
                                          nx=2 if nz > 1 else 3, slots=1.0 if k == want else 0.35))
        if nz > 1:  # patterns centred along the length would land on top of each other
            seen = []
            for g in self.groups:
                rx, ry = g.reach
                for x, y in g.centres:
                    if any(abs(x - a) < rx + ra + m(3) and abs(y - b) < ry + rb + m(3) for a, b, ra, rb in seen):
                        raise Retry
                seen += [(x, y, rx, ry) for x, y in g.centres]
        slot_style(self)
        self.size = (self.L, self.W, self.T)

    def solid(self):
        s, k = self.box(0, 0, 0, self.L, self.W, self.T), self.u.k
        if self.R:
            e = [x for x in s.Edges() if abs(x.tangentAt(0).z) > 0.99]
            s = s.fillet(self.R * k, e) if self.arc else s.chamfer(self.R * k, None, e)
        for g in self.groups:
            s = self.cut_group(s, g, -1, self.T + 2)
        return s

    def program(self):
        N = self.N
        out = [f'result = cq.Workplane("XY").box({N(self.L)}, {N(self.W)}, {N(self.T)}, centered=False)',
               self.R and f'result = result.edges("|Z").{"fillet" if self.arc else "chamfer"}({N(self.R)})']
        for g in self.groups:
            out.append(f'result = result.cut(cq.Workplane("XY").pushPoints({self.points(g, N(self.L), N(self.W))}).{self.shape(g)}.extrude({N(self.T)}))')
        return self.lines(*out)


class Flange(P):
    family, turned = "flange", True
    title = ("Flange", "Bearing Cover", "Hub Flange", "End Cap", "Adapter Flange", "Pipe Flange", "Locating Ring")

    def sample(self, r, u):
        m = u.m
        self.D, self.T = u.pick(r, m(50), m(170), 5), u.of(r, (6, 8, 10, 12, 15, 20), (0.25, 0.375, 0.5, 0.75))
        self.bore = u.pick(r, m(8), self.D * 0.38, 1)
        self.hub = None
        if r.random() < 0.6:
            self.hub = (u.pick(r, self.bore + m(8), self.D * 0.62, 1), u.pick(r, m(4), m(30), 1))
        self.recess = None
        if r.random() < 0.4:
            top = (self.hub[0] if self.hub else self.D * 0.55)
            self.recess = (u.pick(r, self.bore + m(4), min(top - m(3), self.D * 0.6), 1), u.pick(r, m(2), max(m(2), self.T * 0.55), 1))
            if self.recess[1] > self.T - m(2):
                raise Retry
        inner = max(self.hub[0] if self.hub else 0, self.recess[0] if self.recess else 0, self.bore)
        self.n = r.choice((3, 4, 4, 6, 6, 8))
        self.kind, self.d, self.thread = self.hole_size(most=(self.D - inner) / 2 - m(6))
        self.pcd = u.pick(r, inner + self.d + m(5), self.D - self.d - m(5), 1)
        if math.sin(math.pi / self.n) * self.pcd < self.d + m(3):
            raise Retry
        self.half = r.random() < 0.4  # first hole half a step off the X axis
        self.C = r.choice((0, 0, u.of(r, (1, 1.5, 2), (0.125,))))
        if self.C and self.C > self.T / 3:
            self.C = 0
        self.H = self.T + (self.hub[1] if self.hub else 0)
        self.size = (self.D, self.D, self.H)

    def angles(self):
        return [2 * math.pi * k / self.n + (math.pi / self.n if self.half else 0) for k in range(self.n)]

    def solid(self):
        k = self.u.k
        s = self.cyl(self.D, self.T, 0, 0, 0)
        if self.C:
            s = s.chamfer(self.C * k, None, [e for e in s.Edges() if e.geomType() == "CIRCLE" and e.Center().z < 1e-6])
        if self.hub:
            s = s.fuse(self.cyl(self.hub[0], self.hub[1], 0, 0, self.T))
        s = s.cut(self.cyl(self.bore, self.H + 2, 0, 0, -1))
        if self.recess:
            s = s.cut(self.cyl(self.recess[0], self.recess[1] + 1, 0, 0, -1))
        return s.cut(*[self.cyl(self.d, self.T + 2, self.pcd / 2 * math.cos(a), self.pcd / 2 * math.sin(a), -1) for a in self.angles()])

    def program(self):
        N = self.N
        return self.lines(
            f'result = cq.Workplane("XY").circle({N(self.D)} / 2).extrude({N(self.T)})',
            self.C and f'result = result.faces("<Z").edges().chamfer({N(self.C)})',
            self.hub and f'result = result.faces(">Z").workplane().circle({N(self.hub[0])} / 2).extrude({N(self.hub[1])})',
            f'result = result.faces(">Z").workplane().hole({N(self.bore)})',
            self.recess and f'result = result.cut(cq.Workplane("XY").circle({N(self.recess[0])} / 2).extrude({N(self.recess[1])}))',
            f'result = result.cut(cq.Workplane("XY").polarArray({N(self.pcd)} / 2, {f"360 / {self.n} / 2" if self.half else 0}, 360, {self.n})'
            f'.circle({N(self.d)} / 2).extrude({N(self.T)}))')


class Bushing(P):
    family, turned = "bushing", True
    title = ("Bushing", "Flanged Bushing", "Spacer Sleeve", "Bearing Sleeve", "Guide Bush", "Adapter Sleeve", "Collar")

    def sample(self, r, u):
        m = u.m
        n = r.choice((1, 2, 2, 2, 3))
        d = [u.pick(r, m(18), m(80), 1)]
        while len(d) < n:
            d.append(u.pick(r, m(18), m(80), 1))
            if abs(d[-1] - d[-2]) < m(4):
                raise Retry
        if n == 3 and d[1] < d[0] and d[1] < d[2]:  # a waist has no side from which its diameter can be dimensioned cleanly
            raise Retry
        self.dias, self.lens = d, [u.pick(r, m(6), m(45), 1) for _ in range(n)]
        self.L = round(sum(self.lens), 4)
        if not m(15) <= self.L <= m(110):
            raise Retry
        thin = min(d)
        self.bore = u.pick(r, m(6), thin - m(6), 1)
        self.left = self.right = None  # larger bores at the ends: (diameter, depth)
        for side, dia, ln in (("left", d[0], self.lens[0]), ("right", d[-1], self.lens[-1])):
            if r.random() < 0.4 and dia - m(4) >= self.bore + m(3):
                setattr(self, side, (u.pick(r, self.bore + m(3), dia - m(4), 1), u.pick(r, m(2), max(m(2), min(ln, self.L * 0.4)), 1)))
        for side, ln in ((self.left, self.lens[0]), (self.right, self.lens[-1])):
            if side and side[1] > ln:
                raise Retry
        if (self.left[1] if self.left else 0) + (self.right[1] if self.right else 0) > self.L - m(4):
            raise Retry
        self.C = r.choice((0, 0, u.of(r, (0.5, 1, 1.5), (0.063,))))
        self.cross = None
        if r.random() < 0.35:
            k = max(range(n), key=lambda i: self.lens[i])
            cd = u.of(r, (3, 4, 5, 6), (0.125, 0.188, 0.25))
            lo = sum(self.lens[:k])
            self.cross = (u.pick(r, lo + cd / 2 + m(3), lo + self.lens[k] - cd / 2 - m(3), 0.5), cd)
            for edge in (self.left[1] if self.left else -99, self.L - self.right[1] if self.right else -99):
                if abs(self.cross[0] - edge) < cd / 2 + m(1.5):  # not on the shoulder of a larger bore
                    raise Retry
        big = max(d)
        self.size = (self.L, big, big)

    def solid(self):
        k, x, s = self.u.k, 0, None
        for d, l in zip(self.dias, self.lens):
            c = self.cyl(d, l, x, 0, 0, X1)
            s, x = c if s is None else s.fuse(c), x + l
        s = s.clean()
        if self.C:
            s = s.chamfer(self.C * k, None, [e for e in s.Edges() if e.geomType() == "CIRCLE" and (e.Center().x < 1e-6 or e.Center().x > self.L * k - 1e-6)])
        s = s.cut(self.cyl(self.bore, self.L + 2, -1, 0, 0, X1))
        if self.left:
            s = s.cut(self.cyl(self.left[0], self.left[1] + 1, -1, 0, 0, X1))
        if self.right:
            s = s.cut(self.cyl(self.right[0], self.right[1] + 1, self.L - self.right[1], 0, 0, X1))
        if self.cross:
            R = max(self.dias)
            s = s.cut(self.cyl(self.cross[1], 2 * R, self.cross[0], -R, 0, V(0, 1, 0)))
        return s

    def program(self):
        N, out = self.N, []
        for k, (d, l) in enumerate(zip(self.dias, self.lens)):
            out.append(f'result = cq.Workplane("YZ").circle({N(d)} / 2).extrude({N(l)})' if k == 0 else
                       f'result = result.faces(">X").workplane().circle({N(d)} / 2).extrude({N(l)})')
        out.append(self.C and f'result = result.faces("<X or >X").edges().chamfer({N(self.C)})')
        out.append(f'result = result.cut(cq.Workplane("YZ").circle({N(self.bore)} / 2).extrude({N(self.L)}))')
        if self.left:
            out.append(f'result = result.cut(cq.Workplane("YZ").circle({N(self.left[0])} / 2).extrude({N(self.left[1])}))')
        if self.right:
            out.append(f'result = result.cut(cq.Workplane("YZ", origin=({N(self.L)} - {N(self.right[1])}, 0, 0)).circle({N(self.right[0])} / 2).extrude({N(self.right[1])}))')
        if self.cross:
            out.append(f'result = result.cut(cq.Workplane("XZ", origin=({N(self.cross[0])}, 0, 0)).circle({N(self.cross[1])} / 2).extrude(100, both=True))')
        return self.lines(*out)


class Angle(P):
    """L-bracket: base on z = 0, wall on x = 0."""
    family, walls = "angle", 1
    title = ("Angle Bracket", "L Bracket", "Mounting Bracket", "Support Angle", "Sensor Bracket", "Corner Bracket", "Shelf Bracket")

    def sample(self, r, u):
        m = u.m
        self.L, self.W, self.H = u.pick(r, m(35), m(120), 5), u.pick(r, m(25), m(100), 5), u.pick(r, m(30), m(110), 5)
        self.T = u.of(r, (3, 4, 5, 6, 8, 10), (0.125, 0.25, 0.375))
        self.S = self.T if r.random() < 0.6 else u.of(r, (3, 4, 5, 6, 8, 10), (0.125, 0.25, 0.375))  # wall thickness
        inner = self.L - self.walls * self.S
        if inner < m(18) or self.H - self.T < m(18):
            raise Retry
        self.rib = None
        room_y = (0, self.W)
        if self.walls == 1 and r.random() < 0.3 and self.W >= m(45):
            t = u.of(r, (3, 4, 5, 6), (0.125, 0.25))
            self.rib = (t, u.pick(r, m(10), inner * 0.7, 1), u.pick(r, m(10), (self.H - self.T) * 0.7, 1))
        # base pattern: along X, and the wall pattern: Y along its first axis and Z along the second
        self.base = self.group((self.S, self.L - (self.walls - 1) * self.S, *room_y), (self.L, self.W), nx=2, slots=0.25, step=0.5) if r.random() < 0.9 else None
        self.wall = self.group((0, self.W, self.T, self.H), (self.W, self.H), nx=3, ny=2, slots=0.25, step=0.5) if r.random() < 0.85 or not self.base else None
        for g, full in ((self.base, self.L), (self.wall, self.H)):  # centred only makes sense across the width
            if g is None:
                continue
            if (g.xs if g is self.base else g.ys)[3] == "centred":
                raise Retry
        if self.rib:  # keep the holes off the rib
            half = self.rib[0] / 2 + m(3)
            for g, ax in ((self.base, 1), (self.wall, 0)):
                if g and any(abs(c[ax] - self.W / 2) < half + g.reach[ax] for c in g.centres):
                    raise Retry
        self.groups = [g for g in (self.base, self.wall) if g]
        slot_style(self)
        self.size = (self.L, self.W, self.H)

    def solid(self):
        s = self.box(0, 0, 0, self.L, self.W, self.T).fuse(self.box(0, 0, 0, self.S, self.W, self.H))
        if self.walls == 2:
            s = s.fuse(self.box(self.L - self.S, 0, 0, self.S, self.W, self.H))
        s = s.clean()
        if self.rib:
            t, a, b = (v * self.u.k for v in self.rib)
            S, T, y = self.S * self.u.k, self.T * self.u.k, self.W * self.u.k / 2
            w = cq.Wire.makePolygon([V(S, y - t / 2, T), V(S + a, y - t / 2, T), V(S, y - t / 2, T + b)], close=True)
            s = s.fuse(cq.Solid.extrudeLinear(w, [], V(0, t, 0))).clean()
        if self.base:
            s = self.cut_group(s, self.base, -1, self.T + 1)
        if self.wall:
            s = self.cut_group(s, self.wall, -1, (self.L if self.walls == 2 else self.S) + (2 if self.walls == 2 else 1), wall=True)
        return s

    def program(self):
        N, L, W, H, T, S = self.N, *(self.N(v) for v in (self.L, self.W, self.H, self.T, self.S))
        out = [f'result = cq.Workplane("XY").box({L}, {W}, {T}, centered=False)',
               f'result = result.union(cq.Workplane("XY").box({S}, {W}, {H}, centered=False))']
        if self.walls == 2:
            out.append(f'result = result.union(cq.Workplane("XY").box({S}, {W}, {H}, centered=False).translate(({L} - {S}, 0, 0)))')
        if self.rib:
            t, a, b = map(N, self.rib)
            out.append(f'result = result.union(cq.Workplane("XZ", origin=(0, {W} / 2 + {t} / 2, 0)).polyline([({S}, {T}), ({S} + {a}, {T}), ({S}, {T} + {b})]).close().extrude({t}))')
        if self.base:
            out.append(f'result = result.cut(cq.Workplane("XY").pushPoints({self.points(self.base, L, W)}).{self.shape(self.base)}.extrude({T}))')
        if self.wall:
            out.append(f'result = result.cut(cq.Workplane("YZ").pushPoints({self.points(self.wall, W, H)}).{self.shape(self.wall)}.extrude({L if self.walls == 2 else S}))')
        return self.lines(*out)


class UBracket(Angle):
    """Two walls. Never used for training."""
    family, walls = "ubracket", 2
    title = ("U Bracket", "Channel Bracket", "Clevis Bracket", "Yoke", "Saddle Bracket", "Bearing Support")


class Step(P):
    """Block with a step on the right, or with a groove across it."""
    family = "step"
    title = ("Stepped Block", "Clamp Jaw", "Guide Rail", "Stop Block", "Slotted Block", "Tool Rest", "Shoulder Block")

    def sample(self, r, u):
        m = u.m
        self.L, self.W, self.H = u.pick(r, m(50), m(170), 5), u.pick(r, m(25), m(90), 5), u.pick(r, m(20), m(60), 5)
        self.groove = r.random() < 0.45
        if self.groove:
            self.w, self.d = u.pick(r, m(8), self.L * 0.35, 1), u.pick(r, m(4), self.H - m(6), 1)
            self.a = u.pick(r, m(12), self.L - self.w - m(12), 1)
            areas = [((0, self.a), self.H), ((self.a + self.w, self.L), self.H)]
        else:
            self.a, self.h = u.pick(r, self.L * 0.25, self.L * 0.75, 1), u.pick(r, m(6), self.H - m(6), 1)
            areas = [((0, self.a), self.H), ((self.a, self.L), self.h)]
        self.deep = []
        for (x0, x1), top in areas:
            if r.random() < 0.8:
                g = self.group((x0, x1, 0, self.W), (self.L, self.W), nx=2)
                if g.xs[3] == "centred":
                    raise Retry
                blind = top >= m(15) and r.random() < 0.35
                self.deep.append((g, top, u.pick(r, m(6), top - m(4), 1) if blind else None))
        if not self.deep:
            raise Retry
        self.groups = [g for g, _, _ in self.deep]
        slot_style(self)
        self.size = (self.L, self.W, self.H)

    def solid(self):
        s = self.box(0, 0, 0, self.L, self.W, self.H)
        s = s.cut(self.box(self.a, -1, self.H - self.d, self.w, self.W + 2, self.d + 1) if self.groove else
                  self.box(self.a, -1, self.h, self.L, self.W + 2, self.H))
        for g, top, dep in self.deep:
            s = self.cut_group(s, g, top - dep if dep else -1, dep + 1 if dep else top + 2)
        return s

    def program(self):
        N, L, W, H, a = self.N, *(self.N(v) for v in (self.L, self.W, self.H, self.a))
        out = [f'result = cq.Workplane("XY").box({L}, {W}, {H}, centered=False)']
        if self.groove:
            out.append(f'result = result.cut(cq.Workplane("XY").box({N(self.w)}, {W}, {N(self.d)}, centered=False).translate(({a}, 0, {H} - {N(self.d)})))')
        else:
            out.append(f'result = result.cut(cq.Workplane("XY").box({L} - {a}, {W}, {H} - {N(self.h)}, centered=False).translate(({a}, 0, {N(self.h)})))')
        for g, top, dep in self.deep:
            org = f', origin=(0, 0, {N(top)} - {N(dep)})' if dep else ""
            out.append(f'result = result.cut(cq.Workplane("XY"{org}).pushPoints({self.points(g, L, W)}).{self.shape(g)}.extrude({N(dep or top)}))')
        return self.lines(*out)


class Hub(P):
    """Small round part as real shops draw it: holes placed from the centre, the diameter across the circle, a set screw from the side.
    Added after the first real drawing (a pulley hub) was tried on version 2, before any training of this round."""
    family, turned = "hub", True
    title = ("Pulley Hub", "Shaft Collar", "Motor Hub", "Set Screw Hub", "Encoder Hub", "Clamping Ring", "Wheel Adapter", "Spacer Ring")

    def sample(self, r, u):
        m = u.m
        fine = lambda lo, hi: round(r.uniform(lo, hi), 2) if not u.inch and r.random() < 0.35 else u.pick(r, lo, hi, 0.5)
        self.D = u.pick(r, m(12), m(80), 1 if r.random() < 0.7 else 0.5)
        self.T = u.pick(r, max(m(3), self.D * 0.12), min(m(30), self.D * 0.9), 0.5)
        self.bore = u.pick(r, m(3), self.D * 0.45, 0.5)
        self.hub = None
        if r.random() < 0.3:
            self.hub = (u.pick(r, self.bore + m(4), self.D * 0.7, 0.5), u.pick(r, m(2), m(20), 0.5))
        self.H = round(self.T + (self.hub[1] if self.hub else 0), 4)
        inner = max(self.bore, self.hub[0] if self.hub else 0)
        self.n = r.choice((0, 2, 3, 4, 4, 4, 4, 6))
        self.holes = None
        if self.n:
            small = (2.5, 3, 3.3, 3.4, 4, 4.2, 4.5, 5, 5.5, 6.6) if not u.inch else (0.125, 0.15, 0.188, 0.201, 0.25)
            d = r.choice(small)
            tapped = {2.5: "M3x0.5", 3.3: "M4x0.7", 4.2: "M5x0.8", 0.15: "10-24 UNC", 0.201: "1/4-20 UNC"}.get(d)
            lo, hi = inner / 2 + d / 2 + m(0.8), self.D / 2 - d / 2 - m(0.8)
            if hi < lo:
                raise Retry
            if self.n == 4 and r.random() < 0.75:  # a square or rectangle of holes, by x and y from the centre
                a = fine(lo / math.sqrt(2), hi / math.sqrt(2))
                b = a if r.random() < 0.8 else fine(lo / math.sqrt(2), hi / math.sqrt(2))
                if not lo <= math.hypot(a, b) <= hi or min(a, b) * 2 < d + m(1):
                    raise Retry
                self.holes = ("xy", d, tapped, a, b, r.choice(("half", "half", "pitch")))
            else:
                pcd = u.pick(r, 2 * lo, 2 * hi, 0.5)
                if math.sin(math.pi / self.n) * pcd < d + m(1):
                    raise Retry
                self.holes = ("pcd", d, tapped, pcd, r.random() < 0.4, None)
        self.screw = None
        if r.random() < 0.55 or not self.holes:
            zone = (self.T, self.H) if self.hub and self.hub[1] >= m(6) and r.random() < 0.6 else (0, self.T)
            R = (self.hub[0] if zone[0] else self.D) / 2
            opts = [q for q in ((2.5, "M3x0.5"), (3.3, "M4x0.7"), (4.2, "M5x0.8"), (5.0, "M6x1")) if q[0] + 1.5 <= zone[1] - zone[0]] if not u.inch else \
                [q for q in ((0.15, "10-24 UNC"), (0.201, "1/4-20 UNC")) if q[0] + m(1.5) <= zone[1] - zone[0]]
            if opts:
                d, t = r.choice(opts)
                mid = round((zone[0] + zone[1]) / 2, 4)
                z = mid if abs(mid * 1000 - round(mid * 1000)) < 1e-6 and r.random() < 0.6 else u.pick(r, zone[0] + d / 2 + m(0.7), zone[1] - d / 2 - m(0.7), 0.5)
                deep = u.pick(r, R - self.bore / 2 + m(0.5), R + self.bore / 2 * 0.8, 0.5) if r.random() < 0.7 else None  # into the bore, or no depth: up to it
                self.screw = (d, t, z, R, deep)
                if self.holes and self.holes[0] == "pcd" and self.angles_near(-math.pi / 2, (d + self.holes[1]) / 2 + m(0.5)):
                    raise Retry
                if self.holes and self.holes[0] == "xy" and self.holes[3] < (d + self.holes[1]) / 2 + m(0.5):
                    raise Retry
        if not self.holes and not self.screw:
            raise Retry
        self.size = (self.D, self.D, self.H)

    def spots(self):
        kind, d, _, a, b, _ = self.holes
        if kind == "xy":
            return [(x * a, y * b) for x in (-1, 1) for y in (-1, 1)]
        return [(a / 2 * math.cos(t), a / 2 * math.sin(t)) for t in (2 * math.pi * k / self.n + (math.pi / self.n if b else 0) for k in range(self.n))]

    def angles_near(self, t, gap):
        return any(abs(x - self.holes[3] / 2 * math.cos(t)) < gap and y < 0 for x, y in self.spots())

    def solid(self):
        s = self.cyl(self.D, self.T, 0, 0, 0)
        if self.hub:
            s = s.fuse(self.cyl(self.hub[0], self.hub[1], 0, 0, self.T))
        s = s.cut(self.cyl(self.bore, self.H + 2, 0, 0, -1))
        if self.holes:
            s = s.cut(*[self.cyl(self.holes[1], self.T + 1, x, y, -1) for x, y in self.spots()])
        if self.screw:
            d, _, z, R, deep = self.screw
            s = s.cut(self.cyl(d, deep if deep else R, 0, -R, z, V(0, 1, 0)))
        return s

    def program(self):
        N, out = self.N, []
        out.append(f'result = cq.Workplane("XY").circle({N(self.D)} / 2).extrude({N(self.T)})')
        if self.hub:
            out.append(f'result = result.faces(">Z").workplane().circle({N(self.hub[0])} / 2).extrude({N(self.hub[1])})')
        out.append(f'result = result.faces(">Z").workplane().hole({N(self.bore)})')
        if self.holes:
            kind, d, _, a, b, how = self.holes
            if kind == "xy":
                x, y = ((f"-{N(v)} + 2 * {N(v)} * {i}" if how == "half" else f"{N(2 * v)} * ({i} - 0.5)") for v, i in ((a, "i"), (b, "j")))
                out.append(f'result = result.cut(cq.Workplane("XY").pushPoints([({x}, {y}) for i in range(2) for j in range(2)]).circle({N(d)} / 2).extrude({N(self.T)}))')
            else:
                out.append(f'result = result.cut(cq.Workplane("XY").polarArray({N(a)} / 2, {f"360 / {self.n} / 2" if b else 0}, 360, {self.n}).circle({N(d)} / 2).extrude({N(self.T)}))')
        if self.screw:
            d, _, z, R, deep = self.screw
            out.append(f'result = result.cut(cq.Workplane("XZ", origin=(0, -{N(2 * R)} / 2, {N(z)})).circle({N(d)} / 2).extrude(-{N(deep) if deep else f"{N(2 * R)} / 2"}))')
        return self.lines(*out)


TYPES = {c.family: c for c in (SlotPlate, Flange, Bushing, Angle, Step, UBracket, Hub)}
