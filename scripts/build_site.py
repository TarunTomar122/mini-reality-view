"""Build the live project page: docs/index.html (GitHub Pages serves /docs).

Owner, 1 Dec: the page is ONLY the news, newest first, paginated back to day 1, with a "Currently trying" card on top
and filters by approach (image model / video model / splatting / other). Pictures and videos wherever they make sense.
Inputs:
  scripts/site_news.json  list of {when, text, tags[], img?, video?}   (img / video paths are relative to docs/)
  scripts/site_now.json   {title, text, img?, tags[]}                   (the "Currently trying" card)
usage: python3 scripts/build_site.py
"""
import html, json, os, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = lambda *a: os.path.join(ROOT, *a)
MON = {"Nov": 11, "Dec": 12, "Jan": 1}
TAGS = [("all", "Everything"), ("image", "Image model"), ("video", "Video model"), ("splat", "Splatting"), ("other", "Other")]


def key(w):
    m = re.match(r"\s*(\d+)\s+(\w{3}),?\s*(\d+):(\d+)", w)
    return (MON.get(m.group(2), 0), int(m.group(1)), int(m.group(3)), int(m.group(4))) if m else (0, 0, 0, 0)


news = json.load(open(P("scripts", "site_news.json")))
news.sort(key=lambda x: key(x["when"]), reverse=True)
for x in news:
    for k in ("img", "video"):
        if x.get(k) and not os.path.exists(P("docs", x[k])):
            x.pop(k)
now = json.load(open(P("scripts", "site_now.json"))) if os.path.exists(P("scripts", "site_now.json")) else None
if now and now.get("img") and not os.path.exists(P("docs", now["img"])):
    now.pop("img")
first = min((key(x["when"]) for x in news), default=(11, 24, 0, 0))
# ---- "How the pipeline works" (diagram + numbered stages; each stage states its input and output) ----
# Specs follow scripts/path3_mesh_control.py (Stage 1) and scripts/path3_mesh_s2.py (Stage 2). Keep them in sync.
STAGES = [
    {"k": "cams", "n": "In", "name": "Six surround cameras",
     "what": "Six calibrated nuScenes cameras at 10 Hz. Only the current and earlier frames are used, and nothing but "
             "cameras: no LiDAR, no HD map, no CAN bus.",
     "in": "One nuScenes drive", "out": "6 RGB camera images per tick <i>t</i>"},
    {"k": "det", "n": "1A", "name": "3D detection &amp; causal tracking",
     "what": "BEVFormer (R101-DCN, fixed rig calibration, CAN bus zeroed) predicts metric 3D boxes standing on the ground "
             "(<i>z</i>&nbsp;=&nbsp;0). A forward-only Hungarian tracker in the ego frame lightly smooths them "
             "(0.85/0.15 position blend, 0.80 yaw blend, one-tick hold when a track misses a single frame at eval).",
     "in": "6 camera images at tick <i>t</i>",
     "out": "Smoothed ego-frame 3D poses &amp; sizes (cars, trucks, buses, pedestrians, bikes, cones, barriers)"},
    {"k": "road", "n": "1B", "name": "Road surface projection",
     "what": "SegFormer-B5 keeps only the Cityscapes <i>road</i> class, and fixed calibrated homographies paint it onto "
             "the <i>z</i>&nbsp;=&nbsp;0 ground up to 30&nbsp;m, so buildings and walls never smear into ghosts.",
     "in": "6 camera images at tick <i>t</i>",
     "out": "Partial chase-view road canvas with the real crosswalks and lane lines"},
    {"k": "mesh", "n": "1C", "name": "Ego-local 3D mesh render (MetaDrive / Panda3D)",
     "what": "Places real MetaDrive 3D models and our red car over the road canvas and green hills. On its own it already "
             "beats Model A zero-shot on 5 held-out official nuScenes val drives (Car F1 0.492 vs 0.460, 3 of 5 wins); "
             "what is left is grass gaps around our car and beyond 30&nbsp;m.",
     "in": "Tracked 3D poses + projected road canvas",
     "out": "512×288 raw mesh image <b>X</b> + soft foreground matte <b>M</b> "
            "(0 = locked traffic and our car, 255 = editable road, grass, sky)"},
    {"k": "vace", "n": "2A", "name": "Hybrid VACE road polish (training now)",
     "what": "Wan&nbsp;2.1 VACE-1.3B with a rank-16 LoRA on both <code>blocks</code> and <code>vace_blocks</code> reads "
             "the locked meshes next to the partial road paint, 17 frames at a time (24 denoising steps), and paints "
             "continuous MetaDrive asphalt, lane lines, crosswalks, shadows and horizon.",
     "in": "17 frames packed as native 96-channel VACE latents "
           "<code>[E(X·(1−M)), E(X·M), prepare_masks(M)]</code>",
     "out": "17-frame polished chase video <b>G</b>"},
    {"k": "comp", "n": "2B", "name": "Exact foreground composite → chase view",
     "what": "A fixed per-pixel blend after decoding: <b>M</b>&nbsp;=&nbsp;0 copies the raw mesh <b>X</b> exactly, "
             "<b>M</b>&nbsp;=&nbsp;255 takes VACE's <b>G</b>, and edge pixels in between are alpha-blended. Cars and "
             "pedestrians physically cannot melt or disappear.",
     "in": "Raw mesh <b>X</b>, matte <b>M</b>, polished video <b>G</b>",
     "out": "Final 512×288, 10 fps chase view (top 32 sky rows cropped to 512×256 for the unchanged scorer)"},
]
STAGES.append({"k": "out", "n": "Out", "name": "Chase view", "what": STAGES[-1]["out"] + ".",
               "in": "Composite of <b>X</b>, <b>M</b> and <b>G</b>", "out": "512×288 chase view; its 512×256 crop goes to the unchanged signed scorer"})


def svg_node(k, cls, x, y, w, h, title, subs=()):
    lines = [(title, "")] + [(s, "s") for s in subs]
    y0 = y + h / 2 - (len(lines) - 1) * 10
    text = "".join(f'<text{" class=" + chr(34) + c + chr(34) if c else ""} x="{x + w / 2:g}" y="{y0 + 20 * i:g}">{t}</text>'
                   for i, (t, c) in enumerate(lines))
    name = next(s["name"] for s in STAGES if s["k"] == k)
    return (f'<g class="b" tabindex="0" role="button" aria-label="{re.sub("<[^>]+>", "", name)}" data-k="{k}">'
            f'<rect class="{cls}" x="{x}" y="{y}" width="{w}" height="{h}" rx="4"/>{text}</g>')


def svg(cls, vw, vh, groups, edges, labels, nodes):
    defs = ('<defs><marker id="ah-{0}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            'orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#3f3a35"/></marker></defs>').format(cls)
    g = "".join(f'<rect class="grp" x="{x}" y="{y}" width="{w}" height="{h}" rx="6"/>'
                f'<text class="glbl" x="{tx}" y="{ty}">{t}</text>' for x, y, w, h, tx, ty, t in groups)
    e = "".join(f'<path class="conn{" flow" if f else ""}" d="{d}"{"" if not a else f" marker-end={chr(34)}url(#ah-{cls}){chr(34)}"}/>'
                for d, f, a in edges)
    lab = "".join(f'<text class="elbl" x="{x}" y="{y}" text-anchor="{a}">{t}</text>' for x, y, a, t in labels)
    return (f'<svg class="fig {cls}" viewBox="0 0 {vw} {vh}" role="img" aria-label="Pipeline diagram: six cameras, '
            f'3D detection and tracking, road projection, 3D mesh render, VACE road polish, exact composite, chase view">'
            f'{defs}{g}{e}{lab}{"".join(svg_node(*n) for n in nodes)}</svg>')


S1, S2 = "Stage 1 · every frame, causal", "Stage 2 · 17-frame windows (1.7 s)"
WIDE = svg("wide", 760, 470,
           [(6, 8, 748, 222, 18, 32, S1), (6, 262, 748, 200, 18, 450, S2)],
           [("M142,130 H168", 1, 0), ("M168,130 V84 H194", 0, 1), ("M168,130 V180 H194", 0, 1),
            ("M406,84 H434 V112 H460", 0, 1), ("M406,180 H434 V148 H460", 0, 1),
            ("M520,180 V252 H301 V298", 0, 1), ("M572,180 V298", 0, 1),
            ("M406,350 H460", 0, 1), ("M602,350 H630", 1, 1)],
           [(410, 245, "middle", "X, M · 17 frames"), (580, 245, "start", "X, M (exact)"), (433, 340, "middle", "G")],
           [("cams", "io", 18, 90, 124, 80, "6 cameras", ["nuScenes · 10 Hz"]),
            ("det", "per", 196, 46, 210, 76, "1A · 3D boxes + tracking", ["BEVFormer · causal tracker"]),
            ("road", "per", 196, 142, 210, 76, "1B · road projection", ["SegFormer-B5 → ground, ≤ 30 m"]),
            ("mesh", "ren", 462, 80, 200, 100, "1C · 3D mesh render", ["MetaDrive / Panda3D", "mesh X + matte M"]),
            ("vace", "gen", 196, 300, 210, 100, "2A · VACE road polish", ["Wan 2.1 VACE-1.3B", "rank-16 LoRA · 24 steps"]),
            ("comp", "exa", 462, 300, 140, 100, "2B · composite", ["M = 0 → exact X", "else blend with G"]),
            ("out", "io", 632, 300, 112, 100, "chase view", ["512×288", "10 fps"])])
TALL = svg("tall", 360, 792,
           [(4, 4, 352, 366, 14, 26, S1), (4, 404, 352, 382, 14, 776, S2)],
           [("M180,104 V122", 1, 0), ("M180,122 H93 V138", 0, 1), ("M180,122 H267 V138", 0, 1),
            ("M93,216 V236 H150 V254", 0, 1), ("M267,216 V236 H210 V254", 0, 1),
            ("M130,346 V444", 0, 1), ("M250,346 V588", 0, 1), ("M112,542 V588", 0, 1), ("M180,666 V698", 1, 1)],
           [(138, 392, "start", "X, M · 17 frames"), (258, 470, "start", "X, M (exact)"), (120, 570, "start", "G")],
           [("cams", "io", 110, 40, 140, 64, "6 cameras", ["nuScenes · 10 Hz"]),
            ("det", "per", 12, 140, 162, 76, "1A · detect + track", ["BEVFormer + tracker"]),
            ("road", "per", 186, 140, 162, 76, "1B · road paint", ["SegFormer → ground"]),
            ("mesh", "ren", 90, 256, 180, 90, "1C · 3D mesh render", ["MetaDrive / Panda3D", "mesh X + matte M"]),
            ("vace", "gen", 12, 446, 200, 96, "2A · VACE polish", ["Wan 2.1 VACE-1.3B", "LoRA r16 · 24 steps"]),
            ("comp", "exa", 90, 590, 180, 76, "2B · composite", ["M = 0 → exact X"]),
            ("out", "io", 110, 700, 140, 56, "chase view", ["512×288 · 10 fps"])])
LEGEND = "".join(f'<span><i class="sw {c}"></i>{t}</span>' for c, t in (
    ("io", "camera input / final output"), ("per", "perception, per frame"), ("ren", "3D renderer"),
    ("gen", "video model (learned)"), ("exa", "exact pixel math")))
STEPS = "".join(
    f'<li><span class="num">{s["n"]}</span><div><b>{s["name"]}.</b> {s["what"]}'
    f'<div class="iorow"><span class="k">in</span><span>{s["in"]}</span><span class="k">out</span><span>{s["out"]}</span></div></div></li>'
    for s in STAGES if s["k"] != "out")
HOW = f"""<section class="how" id="how">
<h2 class="sec">How the pipeline works</h2>
<p class="lede">Six car cameras in, a chase view of our car out, in two stages: first rebuild the scene in 3D, then let a video model paint the road around it.</p>
<div class="fig-wrap">{WIDE}{TALL}</div>
<div class="legendrow">{LEGEND}</div>
<div class="insp hint" id="insp" aria-live="polite">Click any block to see what goes in and what comes out.</div>
<ol class="steps">{STEPS}</ol>
<p class="note"><b>Causality, honestly:</b> Stage 1 is strictly frame by frame and causal (each tick sees only its own and earlier camera frames). Stage 2 works on 17-frame windows (1.7&nbsp;s), so inside a window it sees a little ahead and is not frame-by-frame causal.</p>
</section>"""
HOWDATA = {s["k"]: {k: s[k] for k in ("n", "name", "what", "in", "out")} for s in STAGES}
data = json.dumps({"news": news, "now": now, "tags": TAGS, "day0": [first[0], first[1]], "how": HOWDATA}).replace("</", "<\\/")

page = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Mini Reality View</title>
<meta name="description" content="A home-made Tesla Reality View: six car cameras in, a chase view of the car out. Daily lab news.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Crimson+Pro:ital,wght@0,300;0,400;0,600;1,300;1,400&family=Cormorant+Garamond:ital,wght@0,300;0,400;0,600;1,300;1,400&family=JetBrains+Mono:wght@300;400&display=swap">
<style>
:root{
  --bg:#fdfbf7; --ink:#1a1a1a; --muted:#6b6b6b;
  --accent:#8b7355; --accent-light:#b09a7e; --border:#e8e3dc;
  --link:#5d7a8a; --link-hover:#3d5a6a; --panel:#f6f4ef;
  --image:#fbf3c7; --image-b:#d6c262; --video:#d4eaf9; --video-b:#7cb2dc;
  --splat:#dcefd6; --splat-b:#8cc283; --other:#f9e0d5; --other-b:#dba38b;
  --dot:rgba(120,112,100,.28);
  --serif:'Crimson Pro',Georgia,serif; --display:'Cormorant Garamond',Georgia,serif; --mono:'JetBrains Mono',ui-monospace,Menlo,monospace;
}
*{box-sizing:border-box;margin:0;padding:0}
html{-webkit-text-size-adjust:100%}
body{background-color:var(--bg);background-image:radial-gradient(circle at center,var(--dot) 1px,transparent 1.5px);
  background-size:29px 29px;background-position:14px 14px;color:var(--ink);font-family:var(--serif);font-size:18px;line-height:1.75;
  -webkit-font-smoothing:antialiased;-moz-osx-font-smoothing:grayscale}
button{font:inherit;color:inherit;cursor:pointer}
:focus-visible{outline:1px solid var(--link);outline-offset:3px}
a{color:var(--link);text-decoration:none;border-bottom:1px solid rgba(93,122,138,.3)}
a:hover{color:var(--link-hover);border-bottom-color:var(--link-hover)}
.page{max-width:780px;margin:0 auto;padding:2.5rem 1.25rem 4rem}
header.top{text-align:center;margin:3.5rem auto 2.5rem;max-width:680px}
header.top h1{font-family:var(--display);font-weight:300;font-size:2.6rem;letter-spacing:.05em;line-height:1.2;margin-bottom:.5rem}
header.top .byline{font-size:1rem;color:var(--muted);letter-spacing:.02em;font-style:italic}
header.top::after{content:'';display:block;width:60px;height:1px;background:var(--accent-light);opacity:.5;margin:2.2rem auto 0}
.card{background:rgba(253,251,247,.92);border:1px solid var(--border);border-radius:3px;padding:1.4rem 1.5rem 1.5rem;margin:0 0 2.6rem;
  box-shadow:0 1px 0 rgba(0,0,0,.02)}
.card .label{font-family:var(--display);font-style:italic;font-size:1.5rem;color:var(--accent);line-height:1.2;margin-bottom:.6rem;display:flex;align-items:center;gap:.6rem}
.card .label::before{content:'';width:9px;height:9px;border-radius:50%;background:#c0563c;box-shadow:0 0 0 4px rgba(192,86,60,.15);animation:pulse 2.4s ease-in-out infinite}
@keyframes pulse{50%{box-shadow:0 0 0 7px rgba(192,86,60,.05)}}
@media (prefers-reduced-motion:reduce){.card .label::before{animation:none}}
.card p{text-align:justify;hyphens:auto;line-height:1.8}
.filters{display:flex;flex-wrap:wrap;gap:.5rem;justify-content:center;margin:0 0 2rem}
.filters button{background:var(--panel);border:1px solid var(--border);border-radius:999px;padding:.2rem .9rem;font-size:.95rem;line-height:1.6}
.filters button .n{font-family:var(--mono);font-size:.72rem;color:var(--muted);margin-left:.35rem}
.filters button[aria-pressed=true]{background:var(--ink);color:var(--bg);border-color:var(--ink)}
.filters button[aria-pressed=true] .n{color:#d6d1c8}
h2.sec{font-family:var(--display);font-weight:400;font-style:italic;font-size:1.6rem;color:var(--accent);text-align:center;margin:0 0 1.2rem}
.day{font-family:var(--display);font-size:1.25rem;font-weight:600;letter-spacing:.04em;color:var(--ink);margin:2.2rem 0 .8rem;
  display:flex;align-items:center;gap:.8rem}
.day::after{content:'';flex:1;height:1px;background:var(--border)}
.day .dn{font-family:var(--mono);font-weight:300;font-size:.72rem;color:var(--muted);letter-spacing:0}
article{background:rgba(253,251,247,.9);box-shadow:0 0 0 .5rem rgba(253,251,247,.9);margin:0 0 1.9rem}
article .meta{display:flex;align-items:center;gap:.6rem;flex-wrap:wrap;margin-bottom:.25rem}
article time{font-family:var(--mono);font-size:.78rem;font-weight:300;color:var(--muted)}
.tag{font-family:var(--mono);font-size:.68rem;font-weight:400;padding:.05rem .45rem;border-radius:2px;border:1px solid}
.tag.image{background:var(--image);border-color:var(--image-b)} .tag.video{background:var(--video);border-color:var(--video-b)}
.tag.splat{background:var(--splat);border-color:var(--splat-b)} .tag.other{background:var(--other);border-color:var(--other-b)}
article p{text-align:justify;hyphens:auto;line-height:1.8}
figure{margin:.8rem 0 0}
figure img{display:block;width:100%;height:auto;border:1px solid var(--border);border-radius:3px;background:var(--panel)}
.vid{display:inline-block;margin-top:.55rem;font-size:.95rem}
.vid::before{content:'\25B6';font-size:.7em;margin-right:.4rem;color:var(--accent)}
.pager{display:flex;justify-content:center;align-items:center;flex-wrap:wrap;gap:.35rem;margin:2.6rem 0 0}
.pager button{min-width:2.2rem;padding:.15rem .6rem;border:1px solid var(--border);background:var(--panel);border-radius:3px;font-size:.95rem}
.pager button[aria-current=page]{background:var(--ink);color:var(--bg);border-color:var(--ink)}
.pager button:disabled{opacity:.35;cursor:default}
.empty{text-align:center;color:var(--muted);font-style:italic}
footer{text-align:center;color:var(--muted);font-size:.9rem;font-style:italic;margin-top:3.5rem}
dialog{border:0;padding:0;background:transparent;max-width:96vw}
dialog::backdrop{background:rgba(26,26,26,.82)}
dialog img{max-width:96vw;max-height:90vh;display:block;border-radius:3px}
.jump{margin-top:.6rem;font-size:.95rem}
/* how the pipeline works */
.how{margin:0 0 3rem}
.how .lede{text-align:center;color:#3a342d;max-width:640px;margin:0 auto 1.2rem;background:rgba(253,251,247,.9);box-shadow:0 0 0 .5rem rgba(253,251,247,.9)}
.fig-wrap{background:rgba(253,251,247,.92);border:1px solid var(--border);border-radius:3px;padding:.8rem .6rem .4rem}
svg.fig{display:block;width:100%;height:auto;font-family:var(--serif);font-variant-numeric:lining-nums}
svg.fig.tall{display:none;max-width:420px;margin:0 auto}
.b rect{stroke-width:1.6;transition:stroke .25s ease,stroke-width .25s ease}
.b text{font-size:16px;font-weight:600;fill:#2f2c28;text-anchor:middle;dominant-baseline:central;pointer-events:none}
.b text.s{font-size:13.5px;font-weight:400;fill:#6b6258;font-style:italic}
.b{cursor:pointer;outline:none}
.b:hover rect,.b:focus-visible rect{stroke:#9a5b2e}
.b.sel rect{stroke:#9a5b2e;stroke-width:3}
rect.io,.sw.io{fill:var(--splat);background:var(--splat);stroke:var(--splat-b);border-color:var(--splat-b)}
rect.per,.sw.per{fill:var(--image);background:var(--image);stroke:var(--image-b);border-color:var(--image-b)}
rect.ren,.sw.ren{fill:var(--other);background:var(--other);stroke:var(--other-b);border-color:var(--other-b)}
rect.gen,.sw.gen{fill:var(--video);background:var(--video);stroke:var(--video-b);border-color:var(--video-b)}
rect.exa,.sw.exa{fill:#f3f1ec;background:#f3f1ec;stroke:#b8b2a8;border-color:#b8b2a8}
.conn{fill:none;stroke:#3f3a35;stroke-width:1.6}
.conn.flow{stroke:#9a5b2e;stroke-width:2.4;stroke-dasharray:8 6;animation:flow .9s linear infinite}
@keyframes flow{to{stroke-dashoffset:-14}}
@media (prefers-reduced-motion:reduce){.conn.flow{animation:none;stroke-dasharray:none}}
.grp{fill:none;stroke:#8f897f;stroke-width:1.4;stroke-dasharray:2.5 4}
.glbl{font-size:14px;font-style:italic;fill:#5a534b}
.elbl{font-family:var(--mono);font-size:11.5px;fill:#7a4022}
.legendrow{display:flex;flex-wrap:wrap;justify-content:center;gap:.3rem 1.1rem;margin:.7rem 0 0;font-size:.9rem;color:#4a443d;line-height:1.5}
.legendrow span{display:inline-flex;align-items:center;gap:.4rem}
.sw{display:inline-block;width:13px;height:13px;border-radius:2px;border:1.5px solid}
.insp{margin:.9rem 0 1.6rem;padding:.8rem 1rem;border:1px solid var(--border);border-left:3px solid var(--accent-light);border-radius:3px;
  background:rgba(253,251,247,.95);font-size:1rem;line-height:1.65;min-height:5.2em}
.insp.hint{font-style:italic;color:var(--muted);display:flex;align-items:center;justify-content:center;text-align:center;border-left-width:1px}
.insp .t{font-variant-numeric:lining-nums;font-family:var(--display);font-weight:600;font-size:1.15rem;color:#5a4a38;display:block;margin-bottom:.15rem}
.insp .iorow{margin-top:.55rem}
.iorow{display:grid;grid-template-columns:auto 1fr;gap:.15rem .7rem;margin-top:.35rem;font-size:.92rem;line-height:1.5;color:#3a342d}
.iorow .k{font-family:var(--mono);font-size:.7rem;text-transform:uppercase;letter-spacing:.06em;color:var(--accent);padding-top:.2rem}
.iorow .k+span{border-left:1px solid var(--border);padding-left:.7rem}
code{font-family:var(--mono);font-size:.82em;background:var(--panel);padding:0 .25em;border-radius:2px;overflow-wrap:anywhere}
ol.steps{list-style:none;margin:0;padding:0}
ol.steps li{display:grid;grid-template-columns:2.6rem 1fr;gap:.6rem;margin:0 0 1.1rem;background:rgba(253,251,247,.9);box-shadow:0 0 0 .5rem rgba(253,251,247,.9);line-height:1.7}
ol.steps .num{font-variant-numeric:lining-nums;font-family:var(--display);font-weight:600;font-size:1.2rem;color:var(--accent);text-align:right;line-height:1.5}
.how .note{font-size:.95rem;color:#3a342d;border-top:1px solid var(--border);padding-top:.8rem;margin-top:.4rem;background:rgba(253,251,247,.9)}
@media (max-width:600px){svg.fig.wide{display:none} svg.fig.tall{display:block} ol.steps li{grid-template-columns:2.1rem 1fr;gap:.45rem} .fig-wrap{padding:.5rem .3rem .2rem}}
@media (max-width:560px){body{font-size:17px} header.top{margin-top:2rem} header.top h1{font-size:2rem} .card{padding:1.1rem}}
</style>
</head>
<body>
<div class="page">
<header class="top">
  <h1>Mini Reality View</h1>
  <div class="byline">A home-made Tesla Reality View: six car cameras in, a chase view of our car out. Lab news, newest first.</div>
  <div class="jump"><a href="#how">How the pipeline works</a> · <a href="#filters">News</a></div>
</header>
<section class="card" id="now" hidden></section>
__HOW__
<nav class="filters" id="filters" aria-label="Filter by approach"></nav>
<main id="list" aria-live="polite"></main>
<nav class="pager" id="pager" aria-label="Pages"></nav>
<footer>Code: <a href="https://github.com/TarunTomar122/mini-reality-view">github.com/TarunTomar122/mini-reality-view</a></footer>
</div>
<dialog id="zoom"><img alt=""></dialog>
<script>
const D = __DATA__;
const PER = 8, MONTHS = {Nov: 10, Dec: 11, Jan: 0};
const LABEL = Object.fromEntries(D.tags);
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const dayOf = w => w.split(",")[0].trim();
function dayNum(w){ const [d, m] = dayOf(w).split(" "); const t = new Date(2026, MONTHS[m] ?? 10, +d), t0 = new Date(2026, D.day0[0] - 1, D.day0[1]);
  return Math.round((t - t0) / 864e5) + 1; }
function state(){ const h = new URLSearchParams(location.hash.slice(1)); return {f: h.get("f") || "all", p: Math.max(1, +h.get("p") || 1)}; }
function go(f, p){ location.hash = "f=" + f + "&p=" + p; }
function media(x){
  let s = "";
  if (x.img) s += `<figure><img src="${esc(x.img)}" alt="" loading="lazy" data-zoom></figure>`;
  if (x.video) s += `<a class="vid" href="${esc(x.video)}">Watch the video</a>`;
  return s;
}
function renderNow(){
  const n = D.now; if (!n) return; const el = document.getElementById("now");
  el.innerHTML = `<div class="label">${esc(n.title || "Currently trying")}</div><p>${esc(n.text)}</p>${media(n)}`; el.hidden = false;
}
function render(){
  const {f, p} = state();
  const items = D.news.filter(x => f === "all" || (x.tags || []).includes(f));
  document.getElementById("filters").innerHTML = D.tags.map(([k, lab]) => {
    const c = k === "all" ? D.news.length : D.news.filter(x => (x.tags || []).includes(k)).length;
    return `<button type="button" data-f="${k}" aria-pressed="${k === f}">${esc(lab)}<span class="n">${c}</span></button>`; }).join("");
  const pages = Math.max(1, Math.ceil(items.length / PER)), pg = Math.min(p, pages);
  const slice = items.slice((pg - 1) * PER, pg * PER);
  let out = "", lastDay = "";
  for (const x of slice){
    const d = dayOf(x.when);
    if (d !== lastDay){ out += `<div class="day">${esc(d)} <span class="dn">day ${dayNum(x.when)}</span></div>`; lastDay = d; }
    const tags = (x.tags || []).map(t => `<span class="tag ${esc(t)}">${esc(LABEL[t] || t)}</span>`).join("");
    out += `<article><div class="meta"><time>${esc(x.when)} UTC</time>${tags}</div><p>${esc(x.text)}</p>${media(x)}</article>`;
  }
  document.getElementById("list").innerHTML = out || `<p class="empty">Nothing here yet.</p>`;
  let pb = `<button type="button" data-p="${pg - 1}" ${pg <= 1 ? "disabled" : ""} aria-label="Newer">&larr; Newer</button>`;
  for (let i = 1; i <= pages; i++) pb += `<button type="button" data-p="${i}" ${i === pg ? 'aria-current="page"' : ""}>${i}</button>`;
  pb += `<button type="button" data-p="${pg + 1}" ${pg >= pages ? "disabled" : ""} aria-label="Older">Older &rarr;</button>`;
  document.getElementById("pager").innerHTML = pages > 1 ? pb : "";
}
document.getElementById("filters").addEventListener("click", e => { const b = e.target.closest("button[data-f]"); if (b) go(b.dataset.f, 1); });
document.getElementById("pager").addEventListener("click", e => { const b = e.target.closest("button[data-p]"); if (b && !b.disabled){ go(state().f, +b.dataset.p); window.scrollTo({top: document.getElementById("filters").offsetTop - 16}); } });
document.addEventListener("click", e => { const i = e.target.closest("img[data-zoom]"); if (!i) return; const z = document.getElementById("zoom"); z.querySelector("img").src = i.src; z.showModal(); });
document.getElementById("zoom").addEventListener("click", e => e.currentTarget.close());
window.addEventListener("hashchange", render);
const HOWB = document.querySelectorAll("#how .b"), INSP = document.getElementById("insp");
function pick(k){
  HOWB.forEach(g => g.classList.toggle("sel", g.dataset.k === k));
  const s = D.how[k]; INSP.classList.remove("hint");
  INSP.innerHTML = `<span class="t">${s.n === "In" || s.n === "Out" ? "" : s.n + " · "}${s.name}</span>${s.what}` +
    `<div class="iorow"><span class="k">in</span><span>${s.in}</span><span class="k">out</span><span>${s.out}</span></div>`;
}
HOWB.forEach(g => { g.addEventListener("click", () => pick(g.dataset.k));
  g.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " "){ e.preventDefault(); pick(g.dataset.k); } }); });
renderNow(); render();
</script>
</body>
</html>
"""
open(P("docs", "index.html"), "w").write(page.replace("__HOW__", HOW).replace("__DATA__", data))
print(f"wrote docs/index.html: {len(news)} news items, {sum(1 for x in news if x.get('img'))} with pictures, "
      f"{sum(1 for x in news if x.get('video'))} with video; now-card {'on' if now else 'off'}")
