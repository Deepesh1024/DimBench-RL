"""Draw the README charts in docs/assets/ from the numbers in the results files: python make_charts.py docs/assets"""
import sys
out = sys.argv[1]
BG, FG, MUTED, GRID = "#0d1117", "#e6edf3", "#8b949e", "#21262d"
C = {"4B untrained": "#484f58", "8B untrained": "#8b949e", "4B + GRPO": "#7c3aed"}
FONT = 'font-family="-apple-system,Segoe UI,Helvetica,Arial,sans-serif"'

def esc(s): return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

def grouped(path, title, sub, groups, note, xmax=100, unit="%"):
    x0, x1 = 250, 760; bh, gap, gpad = 16, 3, 20
    h_groups = sum(len(v) * (bh + gap) + gpad for _, v in groups)
    top = 104; H = top + h_groups + 56
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="820" height="{H}" viewBox="0 0 820 {H}" {FONT}>',
         f'<rect width="820" height="{H}" rx="12" fill="{BG}"/>',
         f'<text x="24" y="34" fill="{FG}" font-size="18" font-weight="600">{esc(title)}</text>',
         f'<text x="24" y="56" fill="{MUTED}" font-size="13">{esc(sub)}</text>']
    lx = 250
    for name, col in C.items():
        s.append(f'<rect x="{lx}" y="72" width="12" height="12" rx="2" fill="{col}"/><text x="{lx+18}" y="82" fill="{FG}" font-size="12">{name}</text>')
        lx += 150
    ybot = top + h_groups - gpad + 6
    for t in range(0, xmax + 1, xmax // 4):
        x = x0 + (x1 - x0) * t / xmax
        s.append(f'<line x1="{x:.1f}" y1="{top-6}" x2="{x:.1f}" y2="{ybot}" stroke="{GRID}"/>')
        s.append(f'<text x="{x:.1f}" y="{ybot+16}" fill="{MUTED}" font-size="11" text-anchor="middle">{t}{unit}</text>')
    y = top
    for label, bars in groups:
        gh = len(bars) * (bh + gap) - gap
        lines = label.split("\n")
        for i, ln in enumerate(lines):
            yy = y + gh / 2 + 5 + (i - (len(lines) - 1) / 2) * 15
            s.append(f'<text x="{x0-12}" y="{yy:.1f}" fill="{FG if i == 0 else MUTED}" font-size="{13 if i == 0 else 11.5}" text-anchor="end">{esc(ln)}</text>')
        best = max(v for _, v in bars)
        for name, v in bars:
            w = (x1 - x0) * v / xmax
            bold = ' font-weight="700"' if v == best else ""
            s.append(f'<rect x="{x0}" y="{y}" width="{w:.1f}" height="{bh}" rx="3" fill="{C[name]}"/>')
            s.append(f'<text x="{x0+w+6:.1f}" y="{y+12.5}" fill="{FG}" font-size="12"{bold}>{v:.1f}{unit}</text>')
            y += bh + gap
        y += gpad - gap
    s.append(f'<text x="24" y="{H-16}" fill="{MUTED}" font-size="11.5">{esc(note)}</text></svg>')
    open(path, "w").write("\n".join(s))

grouped(f"{out}/small-beats-big.svg",
        "A 4B trained with GRPO against an untrained 8B",
        "Qwen3-VL, held-out drawings. The 8B still wins where the drawing style was never trained on.",
        [("2D plates\ntraining style", [("4B untrained", 70.0), ("8B untrained", 71.4), ("4B + GRPO", 81.6)]),
         ("2D plates\nunseen style", [("4B untrained", 45.2), ("8B untrained", 59.0), ("4B + GRPO", 51.6)]),
         ("Quotation drawings\ntest", [("4B untrained", 79.6), ("8B untrained", 82.0), ("4B + GRPO", 90.0)]),
         ("Quotation drawings\nhard (unseen style, family)", [("4B untrained", 64.7), ("8B untrained", 71.8), ("4B + GRPO", 72.3)]),
         ("Real drawings\n35 questions", [("4B untrained", 81.7), ("8B untrained", 80.9), ("4B + GRPO", 87.7)])],
        "Plates: exact answers, 500 items per split. Quotation and real drawings: partial credit per field. One seed per run.")

# invented title values chart
H = 330; x0, x1, xmax = 250, 740, 53
s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="820" height="{H}" viewBox="0 0 820 {H}" {FONT}>',
     f'<rect width="820" height="{H}" rx="12" fill="{BG}"/>',
     f'<text x="24" y="34" fill="{FG}" font-size="18" font-weight="600">Inventing values that are not on the drawing</text>',
     f'<text x="24" y="56" fill="{MUTED}" font-size="13">Real drawings: title-block fields left empty on the sheet that the model filled in anyway (of 53)</text>',
     f'<rect x="250" y="72" width="12" height="12" rx="2" fill="#484f58"/><text x="268" y="82" fill="{FG}" font-size="12">original question</text>',
     f'<rect x="400" y="72" width="12" height="12" rx="2" fill="#a78bfa"/><text x="418" y="82" fill="{FG}" font-size="12">question asks for null</text>']
rows = [("Qwen3-VL-4B, untrained", 33, 12), ("Qwen3-VL-8B, untrained", 41, 8), ("4B + GRPO, run 1", 32, 11), ("4B + GRPO, run 2 (trains null)", None, 4)]
y = 102
for t in (0, 10, 20, 30, 40, 50):
    x = x0 + (x1 - x0) * t / xmax
    s.append(f'<line x1="{x:.1f}" y1="96" x2="{x:.1f}" y2="{102+4*46-4}" stroke="{GRID}"/><text x="{x:.1f}" y="{102+4*46+12}" fill="{MUTED}" font-size="11" text-anchor="middle">{t}</text>')
for name, a, b in rows:
    last = b == 4
    s.append(f'<text x="{x0-12}" y="{y+22}" fill="{FG}" font-size="13" text-anchor="end"{" font-weight=\"700\"" if last else ""}>{esc(name)}</text>')
    if a is not None:
        w = (x1 - x0) * a / xmax
        s.append(f'<rect x="{x0}" y="{y}" width="{w:.1f}" height="16" rx="3" fill="#484f58"/><text x="{x0+w+6:.1f}" y="{y+12.5}" fill="{FG}" font-size="12">{a}</text>')
    w = (x1 - x0) * b / xmax
    col = "#7c3aed" if last else "#a78bfa"
    s.append(f'<rect x="{x0}" y="{y+19}" width="{w:.1f}" height="16" rx="3" fill="{col}"/><text x="{x0+w+6:.1f}" y="{y+31.5}" fill="{FG}" font-size="12"{" font-weight=\"700\"" if last else ""}>{b}</text>')
    y += 46
s.append(f'<text x="24" y="{H-16}" fill="{MUTED}" font-size="11.5">Asking for null does most of the work; training on blank fields and decoy text takes it from 11-12 down to 4.</text></svg>')
open(f"{out}/invented-fields.svg", "w").write("\n".join(s))
