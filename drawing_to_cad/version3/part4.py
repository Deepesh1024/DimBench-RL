"""Turn the model's CadQuery program into a solid without running it as code.

The text is parsed, and only the drawing steps listed below are carried out, on plain numbers within limits. Anything
else (another import, another function, an attribute, a loop, a file) is refused. The geometry then runs in its own
process with a time and memory limit, because even an allowed step can take the geometry kernel too long.

No Gradio or model import, so it can be tested on its own.
"""
import ast
import json
import math
import re
import subprocess
import sys

PLANES = {"XY", "YZ", "XZ"}
SELECT = {">X", "<X", ">Y", "<Y", ">Z", "<Z", "|X", "|Y", "|Z", "<X or >X", ">X or <X", "<Y or >Y", ">Y or <Y", "<Z or >Z", ">Z or <Z"}
# step -> (fewest and most plain arguments, keywords)
STEPS = {"box": (3, 3, {"centered"}), "faces": (1, 1, set()), "edges": (0, 1, set()), "workplane": (0, 0, {"origin"}),
         "circle": (1, 1, set()), "rect": (2, 2, set()), "extrude": (1, 1, {"both"}), "pushPoints": (1, 1, set()),
         "hole": (1, 2, set()), "cboreHole": (3, 4, set()), "cskHole": (3, 4, set()), "chamfer": (1, 2, set()),
         "fillet": (1, 1, set()), "slot2D": (2, 3, set()), "polarArray": (4, 4, set()), "polyline": (1, 1, set()), "close": (0, 0, set()), "cut": (1, 1, set()), "union": (1, 1, set()), "translate": (1, 1, set())}
MAX_SIZE, MAX_POINTS, MAX_LINES, MAX_TEXT = 5000.0, 200, 40, 6000


class Refused(ValueError):
    """The program asks for something that is not on the list."""


def program(text):
    """The code in the model's answer, without a ``` fence if there is one."""
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)(?:```|\Z)", text, re.S)
    return (max(m, key=len) if m else text).strip()


class Builder:
    def __init__(self, cq):
        self.cq, self.names = cq, {}

    def run(self, code):
        if len(code) > MAX_TEXT:
            raise Refused("the program is too long")
        try:
            body = ast.parse(code).body
        except SyntaxError as e:
            raise Refused(f"the program is cut off or not valid Python (line {e.lineno})") from None
        if len(body) > MAX_LINES:
            raise Refused("the program has too many steps")
        for n in body:
            if isinstance(n, ast.Import):
                if [(a.name, a.asname) for a in n.names] != [("cadquery", "cq")]:
                    raise Refused("it imports something other than cadquery")
            elif isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) and n.targets[0].id != "cq":
                self.names[n.targets[0].id] = self.value(n.value, {})
            else:
                raise Refused(f"line {n.lineno} is not a drawing step")
        out = self.names.get("result")
        if not isinstance(out, self.cq.Workplane):
            raise Refused("it does not end with a part called result")
        return out

    def number(self, v):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or abs(v) > MAX_SIZE:
            raise Refused("a size is missing, not a number or far too large")
        return v

    def value(self, n, loc):
        if isinstance(n, ast.Constant):
            if isinstance(n.value, (bool, str)):
                return n.value
            return self.number(n.value)
        if isinstance(n, ast.Name):
            if n.id in loc:
                return loc[n.id]
            if n.id in self.names:
                return self.names[n.id]
            raise Refused(f"it uses {n.id!r} before setting it")
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -self.number(self.value(n.operand, loc))
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            a, b = self.number(self.value(n.left, loc)), self.number(self.value(n.right, loc))
            if isinstance(n.op, ast.Div) and b == 0:
                raise Refused("it divides by zero")
            return self.number(a + b if isinstance(n.op, ast.Add) else a - b if isinstance(n.op, ast.Sub) else a * b if isinstance(n.op, ast.Mult) else a / b)
        if isinstance(n, (ast.Tuple, ast.List)):
            if len(n.elts) > MAX_POINTS:
                raise Refused("it places too many holes")
            return [self.value(x, loc) for x in n.elts] if isinstance(n, ast.List) else tuple(self.value(x, loc) for x in n.elts)
        if isinstance(n, ast.ListComp):
            return self.points(n, loc)
        if isinstance(n, ast.Call):
            return self.step(n, loc)
        raise Refused(f"line {n.lineno} has something that is not a drawing step")

    def points(self, n, loc):
        """[(x + dx * i, y + dy * j) for i in range(a) for j in range(b)]"""
        spots = [dict(loc)]
        for g in n.generators:
            c = g.iter
            if (g.ifs or g.is_async or not isinstance(g.target, ast.Name) or not isinstance(c, ast.Call) or not isinstance(c.func, ast.Name)
                    or c.func.id != "range" or len(c.args) != 1 or c.keywords):
                raise Refused("a loop is not a plain row of holes")
            k = self.value(c.args[0], loc)
            if isinstance(k, bool) or not isinstance(k, int) or not 0 < k <= MAX_POINTS or len(spots) * k > MAX_POINTS:
                raise Refused("it places too many holes")
            spots = [dict(s, **{g.target.id: i}) for s in spots for i in range(k)]
        return [self.value(n.elt, s) for s in spots]

    def coords(self, v, size):
        if not isinstance(v, (tuple, list)) or len(v) != size:
            raise Refused("a position is incomplete")
        return tuple(self.number(x) for x in v)

    def step(self, n, loc):
        f, W = n.func, self.cq.Workplane
        if not isinstance(f, ast.Attribute) or any(k.arg is None for k in n.keywords) or any(isinstance(a, ast.Starred) for a in n.args):
            raise Refused(f"line {n.lineno} calls something that is not a drawing step")
        kw = {k.arg: self.value(k.value, loc) for k in n.keywords}
        if len(kw) != len(n.keywords):
            raise Refused("a setting is given twice")
        if isinstance(f.value, ast.Name) and f.value.id == "cq":
            if f.attr != "Workplane" or len(n.args) != 1 or set(kw) - {"origin"}:
                raise Refused(f"cq.{f.attr} is not on the list of allowed steps")
            plane = self.value(n.args[0], loc)
            if not isinstance(plane, str) or plane not in PLANES:
                raise Refused("it draws on an unknown plane")
            return W(plane, origin=self.coords(kw["origin"], 3)) if kw else W(plane)
        if f.attr not in STEPS:
            raise Refused(f"{f.attr} is not on the list of allowed steps")
        part = self.value(f.value, loc)
        if not isinstance(part, W):
            raise Refused(f"{f.attr} is used on something that is not a part")
        low, high, keys = STEPS[f.attr]
        args = [self.value(a, loc) for a in n.args]
        if not low <= len(args) <= high or set(kw) - keys:
            raise Refused(f"{f.attr} is used in a way that is not on the list")
        if f.attr in ("faces", "edges"):
            if any(not isinstance(a, str) or a not in SELECT for a in args):
                raise Refused(f"{f.attr} picks something that is not on the list")
        elif f.attr in ("cut", "union"):
            if not isinstance(args[0], W):
                raise Refused(f"{f.attr} needs a second part")
        elif f.attr == "translate":
            args = [self.coords(args[0], 3)]
        elif f.attr in ("pushPoints", "polyline"):
            if not isinstance(args[0], list) or not args[0]:
                raise Refused("it places no holes")
            args = [[self.coords(p, 2) for p in args[0]]]
        else:
            args = [self.number(a) for a in args]
            free = {"extrude": (0,), "slot2D": (2,), "polarArray": (1,)}.get(f.attr, ())  # may be zero or negative
            if any(a <= 0 for i, a in enumerate(args) if i not in free):
                raise Refused(f"{f.attr} has a size of zero or less")
            if f.attr == "polarArray" and not (isinstance(args[3], int) and args[3] <= MAX_POINTS):
                raise Refused("it places too many holes")
        if "origin" in kw:
            kw["origin"] = self.coords(kw["origin"], 3)
        if any(not isinstance(kw[k], bool) for k in kw if k != "origin"):
            raise Refused("a setting is not true or false")
        return getattr(part, f.attr)(*args, **kw)


def solid(code):
    """The part as one shape. Raises Refused, or whatever the geometry kernel raises."""
    import cadquery as cq
    res = Builder(cq).run(code)
    shape = cq.Compound.makeCompound([x for x in res.vals() if isinstance(x, cq.Shape)])
    parts = shape.Solids()
    if not parts:
        raise Refused("it draws something, but not a solid part")
    s = parts[0]
    for x in parts[1:]:
        s = s.fuse(x)
    if not s.isValid() or s.Volume() <= 0:
        raise Refused("the part it describes is not a valid solid")
    return s


def worker(folder):
    """Child process: program on stdin, part.step and part.glb in the folder, a line of JSON on stdout."""
    import contextlib
    import os
    code = sys.stdin.read()
    with contextlib.redirect_stdout(sys.stderr):
        import cadquery as cq
        if sys.platform == "linux":
            import resource
            resource.setrlimit(resource.RLIMIT_CPU, (40, 40))
            resource.setrlimit(resource.RLIMIT_AS, (6 << 30, 6 << 30))
        try:
            s = solid(code)
            b = s.BoundingBox()
            cq.exporters.export(cq.Workplane(obj=s), os.path.join(folder, "part.step"))
            cq.Assembly().add(cq.Workplane(obj=s), color=cq.Color(0.957, 0.478, 0.208)).export(os.path.join(folder, "part.glb"), tolerance=0.05, angularTolerance=0.1)
            out = {"ok": True, "size": [round(b.xlen, 2), round(b.ylen, 2), round(b.zlen, 2)], "volume": s.Volume()}
        except Refused as e:
            out = {"ok": False, "why": str(e)}
        except Exception as e:
            out = {"ok": False, "why": f"the geometry step failed ({type(e).__name__})"}
    print(json.dumps(out))


def build(code, folder, timeout=45):
    """{"ok": True, "size": [x, y, z], "volume": mm3} with the files in the folder, or {"ok": False, "why": ...}"""
    try:
        p = subprocess.run([sys.executable, __file__, str(folder)], input=code, capture_output=True, text=True, timeout=timeout)
        return json.loads(p.stdout.strip().splitlines()[-1])
    except subprocess.TimeoutExpired:
        return {"ok": False, "why": "building the part took too long"}
    except (IndexError, ValueError):
        return {"ok": False, "why": "the geometry step crashed"}


if __name__ == "__main__":
    worker(sys.argv[1])
