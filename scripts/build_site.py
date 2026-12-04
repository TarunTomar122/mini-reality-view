"""Build the live project page: docs/index.html (GitHub Pages serves /docs).

Owner, 4 Dec: the page is a plain-words research report about our CURRENT method only, end to end, plus what we are
doing now. Old methods live in docs/EXPERIMENTS.md (one link). Inputs:
  scripts/site_template.html  the report itself (sections 1-5 and the footer); edit it when the method changes
  scripts/site_now.json       section 6 "What we're doing now": {updated, intro, items[{title, status, status_text,
                              facts[[big, what]], paras[], img?, caption?, paras2[], img2?, caption2?}]}
                              (text may hold <b> and <a>; paths are relative to docs/)
  scripts/site_news.json      news list {when, text, img?, video?}; the latest 10 show at the bottom as "Updates"
Extra report pictures and video posters come from scripts/make_report_figs.py.
Every local picture / video / poster path is checked; a missing one stops the build.
usage: python3 scripts/build_site.py
"""
import datetime, html, json, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = lambda *a: os.path.join(ROOT, *a)
MON = {"Nov": 11, "Dec": 12, "Jan": 1}
N_UPDATES = 10


def key(w):
    m = re.match(r"\s*(\d+)\s+(\w{3}),?\s*(\d+):(\d+)", w)
    return (MON.get(m.group(2), 0), int(m.group(1)), int(m.group(3)), int(m.group(4))) if m else (0, 0, 0, 0)


def fig(src, caption, wide=True):
    if not src:
        return ""
    cap = f"<figcaption>{caption}</figcaption>" if caption else ""
    cls = ' class="wide"' if wide else ""
    return f'<figure{cls}><img src="{html.escape(src)}" alt="" loading="lazy" data-zoom>{cap}</figure>'


def now_section(now):
    out = [f'  <p>{now["intro"]} <i>(Last updated {html.escape(now["updated"])}.)</i></p>'] if now.get("intro") else []
    for it in now.get("items", []):
        st = (f' <span class="status {html.escape(it.get("status", "work"))}">{html.escape(it["status_text"])}</span>'
              if it.get("status_text") else "")
        facts = "".join(f'<div class="fact"><div class="big">{html.escape(b)}</div><div class="what">{html.escape(w)}</div></div>'
                        for b, w in it.get("facts", []))
        body = [f'<div class="now-item"><h3>{html.escape(it["title"])}{st}</h3>']
        if facts:
            body.append(f'<div class="facts">{facts}</div>')
        body += [f"<p>{p}</p>" for p in it.get("paras", [])]
        body.append(fig(it.get("img"), it.get("caption"), wide=False))
        body += [f"<p>{p}</p>" for p in it.get("paras2", [])]
        body.append(fig(it.get("img2"), it.get("caption2"), wide=False))
        body.append("</div>")
        out.append("  " + "\n  ".join(b for b in body if b))
    return "\n".join(out)


def updates_section(news):
    news = sorted(news, key=lambda x: key(x["when"]), reverse=True)[:N_UPDATES]
    li = []
    for x in news:
        links = []
        if x.get("img") and os.path.exists(P("docs", x["img"])):
            links.append(f'<a href="{html.escape(x["img"])}">picture</a>')
        if x.get("video") and os.path.exists(P("docs", x["video"])):
            links.append(f'<a href="{html.escape(x["video"])}">video</a>')
        m = f' <span class="m">({" · ".join(links)})</span>' if links else ""
        li.append(f'  <li><time>{html.escape(x["when"])} UTC</time>{html.escape(x["text"])}{m}</li>')
    return ('<section id="updates">\n  <h2>Updates</h2>\n  <p>The latest short news, newest first. The full log is in '
            '<a href="https://github.com/TarunTomar122/mini-reality-view/blob/main/PROGRESS.md">PROGRESS.md</a>.</p>\n'
            '  <ul class="updates">\n' + "\n".join(li) + "\n  </ul>\n</section>")


page = open(P("scripts", "site_template.html")).read()
now = json.load(open(P("scripts", "site_now.json")))
news = json.load(open(P("scripts", "site_news.json")))
built = datetime.datetime.now(datetime.timezone.utc).strftime("%-d %b %Y, %H:%M")
page = (page.replace("<!--NOW-->", now_section(now)).replace("<!--UPDATES-->", updates_section(news))
        .replace("<!--BUILT-->", built))

# every local asset must exist
refs = re.findall(r'(?:src|poster|href)="([^"#]+)"', page)
local = [r for r in refs if not re.match(r"[a-z]+:", r)]
missing = sorted({r for r in local if not os.path.exists(P("docs", r))})
if missing:
    sys.exit("missing assets (paths relative to docs/):\n  " + "\n  ".join(missing))
open(P("docs", "index.html"), "w").write(page)
print(f"wrote docs/index.html: {len(set(local))} local assets all present, {min(len(news), N_UPDATES)} updates, "
      f"{len(now.get('items', []))} now-items, built {built} UTC")
