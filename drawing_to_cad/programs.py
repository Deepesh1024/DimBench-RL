"""The CadQuery program a model should write for each sheet. It copies printed sizes and leaves the arithmetic to Python.

    python programs.py     writes codes_target.jsonl for the test set, to check that every target builds the right part
"""
import json

ASK = ("Write a CadQuery program that builds the part in this drawing. Sizes are in mm. For a milled block, length is along X, "
       "width along Y, height along Z, with a corner at the origin. For a turned part, the axis is X and the left end is at X = 0. "
       "Drill tapped holes at the drill diameter. Put the solid in a variable called result. Reply with the code only.")


def n(v):
    return f"{v:g}"


def program(x):
    p, o = x["part"]["p"], ["import cadquery as cq"]
    if x["family"] == "block":
        L, W, H = n(p["L"]), n(p["W"]), n(p["H"])
        o.append(f'result = cq.Workplane("XY").box({L}, {W}, {H}, centered=False)')
        if p["chamfer"]:
            o.append(f'result = result.edges("|Z").{"fillet" if x["round"] else "chamfer"}({n(p["chamfer"])})')
        for g in x["part"]["holes"]:
            xs, ys = sorted({q[0] for q in g["centres"]}), sorted({q[1] for q in g["centres"]})
            a = f"{n(xs[0])} + {n(xs[1] - xs[0])} * i" if len(xs) > 1 else n(xs[0])
            b = f"{n(ys[0])} + {n(ys[1] - ys[0])} * j" if len(ys) > 1 else n(ys[0])
            loops = (f" for i in range({len(xs)})" if len(xs) > 1 else "") + (f" for j in range({len(ys)})" if len(ys) > 1 else "")
            d, z = n(g["dia"]), f", {n(g['depth'])}" if g["depth"] else ""
            hole = (f"cboreHole({d}, {n(g['cbore'][0])}, {n(g['cbore'][1])}{z})" if g["cbore"] else
                    f"cskHole({d}, {n(g['csink'])}, 90{z})" if g["csink"] else f"hole({d}{z})")
            o.append(f'result = result.faces(">Z").workplane(origin=(0, 0, 0)).pushPoints([({a}, {b}){loops}]).{hole}')
        if p["pocket"]:
            x0, y0, l, w, d = map(n, p["pocket"])
            o.append(f'result = result.cut(cq.Workplane("XY").box({l}, {w}, {d}, centered=False).translate(({x0}, {y0}, {H} - {d})))')
    else:
        for k, (d, l) in enumerate(zip(p["dias"], p["lens"])):
            o.append(f'result = {"cq.Workplane(" + chr(34) + "YZ" + chr(34) + ")" if k == 0 else "result.faces(" + chr(34) + ">X" + chr(34) + ").workplane()"}.circle({n(d)} / 2).extrude({n(l)})')
        if p["chamfer"]:
            o.append(f'result = result.faces("<X or >X").edges().chamfer({n(p["chamfer"])})')
        if p["groove"]:
            k, gx, w, gd = p["groove"]
            o.append(f'result = result.cut(cq.Workplane("YZ", origin=({n(gx)}, 0, 0)).circle({n(p["dias"][k])}).circle({n(gd)} / 2).extrude({n(w)}))')
        if p["cross"]:
            _, cx, cd = p["cross"]
            o.append(f'result = result.cut(cq.Workplane("XZ", origin=({n(cx)}, 0, 0)).circle({n(cd)} / 2).extrude(100, both=True))')
    return "\n".join(o)


if __name__ == "__main__":
    items = [json.loads(x) for x in open("tests/set1/items.jsonl")]
    open("codes_target.jsonl", "w").write("".join(json.dumps({"id": x["id"], "text": program(x)}) + "\n" for x in items))
    print(program(items[0]), "\n\n" + program(items[5]))
