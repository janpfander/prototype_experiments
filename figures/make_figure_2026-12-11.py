import sys
out = sys.argv[1]
W, H = 1400, 1100
LX, C1, C2, CW = 20, 250, 830, 550   # label col, forecast col, persona col, col width
GREY, ORANGE, DARK = "#eeeeee", "#fde3c0", "#ffffff"
els = []
def rect(x, y, w, h, fill, stroke="#999999", sw=1.5):
    els.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
def text(x, y, lines, size=22, weight="normal", anchor="start", fill="#111111", lh=1.3):
    for i, l in enumerate(lines):
        w = weight if not l.startswith("*") else "bold"
        l = l.lstrip("*")
        els.append(f'<text x="{x}" y="{y + i*size*lh:.0f}" font-size="{size}" font-weight="{w}" text-anchor="{anchor}" fill="{fill}">{l}</text>')
def box(x, y, w, h, lines, fill, stroke="#999999", sw=1.5, size=22):
    rect(x, y, w, h, fill, stroke, sw)
    text(x + 16, y + 32, lines, size)
def step(y, h, n, lines):
    els.append(f'<circle cx="{LX+24}" cy="{y+26}" r="20" fill="#333333"/>')
    text(LX + 24, y + 34, [str(n)], 22, "bold", "middle", "#ffffff")
    text(LX + 56, y + 34, lines, 22, "bold")
    els.append(f'<line x1="{LX}" y1="{y+h+14}" x2="{W-20}" y2="{y+h+14}" stroke="#cccccc" stroke-width="1"/>')

text(C1 + CW/2, 44, ["Forecast prototype"], 30, "bold", "middle")
text(C2 + CW/2, 44, ["Persona prototype"], 30, "bold", "middle")

y = 70; h = 300
step(y, h, 1, ["What the", "model is told"])
box(C1, y, CW, 200, ["*Role: forecaster of the study's results",
                    "The megastudy: its design and sample",
                    "The two introduction texts",
                    "The three control texts",
                    "One intervention text, in full",
                    "The 13 outcomes with items and scales"], GREY)
box(C2, y, CW, 200, ["*Role: the person who answers",
                    "A person: six demographic answers of a",
                    "respondent of the General Social Survey 2024",
                    "The two introduction texts",
                    "One text, in full (intervention or control)",
                    "The 44 survey items with their scales"], GREY)
box(C1, y + 216, C2 + CW - C1, 84, ["*Factor: effect information", "none  ·  general  ·  outcome-specific (the same text in both prototypes)"], ORANGE, "#d98b1f", 2.5)

y += h + 30; h = 184
step(y, h, 2, ["The model"])
box(C1, y, C2 + CW - C1, 84, ["*Factor: model", "five open-weight models, the same in both prototypes"], ORANGE, "#d98b1f", 2.5)
box(C1, y + 100, CW, 84, ["*Factor: reasoning", "off  ·  on"], ORANGE, "#d98b1f", 2.5)
box(C2, y + 100, CW, 84, ["Reasoning", "off"], GREY)

y += h + 30; h = 84
step(y, h, 3, ["What the", "model returns"])
box(C1, y, CW, 84, ["*The 13 effects of the intervention,", "as differences to the control group"], DARK, "#111111", 4)
box(C2, y, CW, 84, ["*This person's answers", "to the 44 items"], DARK, "#111111", 4)

y += h + 30; h = 114
step(y, h, 4, ["From answers", "to a predicted", "effect"])
box(C1, y, CW, 114, ["One call for each of the 16 interventions", "12 answers to the same prompt", "Predicted effect = their median"], GREY)
box(C2, y, CW, 114, ["1,000 persons in each of the 17 conditions", "Predicted effect = mean answer in an", "intervention minus mean answer in control"], GREY)

y += h + 30; h = 84
step(y, h, 5, ["Score"])
box(C1, y, C2 + CW - C1, 84, ["208 predicted effects (16 interventions × 13 outcomes), compared with the effects",
                             "in the human sample: correlation (order of effects) and error (size of effects)"], GREY)

y += h + 40
rect(C1, y, 44, 30, DARK, "#111111", 4); text(C1 + 56, y + 23, ["defines the kind of pipeline"], 20)
rect(C1 + 370, y, 44, 30, GREY); text(C1 + 426, y + 23, ["fixed at the teams' most common choice"], 20)
rect(C1 + 850, y, 44, 30, ORANGE, "#d98b1f", 2.5); text(C1 + 906, y + 23, ["factor that we vary"], 20)

svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Helvetica, Arial, sans-serif"><rect width="{W}" height="{H}" fill="#ffffff"/>' + "".join(els) + "</svg>"
open(out, "w", encoding="utf8").write(svg)
