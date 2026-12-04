#!/bin/bash
# Refresh the live page (GitHub Pages, docs/index.html) and push.
#   bash scripts/update_site.sh ["commit message"]
# The page is a plain-words report on the CURRENT method (owner, 4 Dec): the report text is scripts/site_template.html,
# section 6 "What we're doing now" is scripts/site_now.json, the bottom "Updates" list is the latest 10 of
# scripts/site_news.json. Pictures go in docs/figs, videos in docs/videos (report crops/posters: scripts/make_report_figs.py).
set -e
cd "$(dirname "$0")/.."
python3 scripts/build_site.py
git add docs/index.html docs/figs docs/videos docs/site scripts/site_news.json scripts/site_now.json scripts/site_template.html scripts/make_report_figs.py scripts/build_site.py scripts/update_site.sh
git diff --cached --quiet || git commit -q -m "${1:-Live page update}

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push -q && echo SITE_PUSHED
