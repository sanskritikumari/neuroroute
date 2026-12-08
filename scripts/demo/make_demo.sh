#!/usr/bin/env bash
# Re-record docs/media/demo.mp4 and docs/media/demo.gif from the real dashboard (mock mode).
# Needs: playwright (pip install playwright && playwright install chromium) and ffmpeg.
# The cut points come from the scene marks film.py writes (marks_record.json); check the frames after changing scenes.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export DEMO_DIR="${DEMO_DIR:-/tmp/neuroroute-demo}"
mkdir -p "$DEMO_DIR"
cd "$ROOT"
PY="${PYTHON:-python3}"

LLM_PROVIDER=mock SEMANTIC_CACHE_PATH="$DEMO_DIR/sc.sqlite" SEMANTIC_CACHE_EMBEDDER=hash RUNS_LOG="$DEMO_DIR/runs.jsonl" \
  DEMO_ANIMATE=true "$PY" -m streamlit run app.py --server.headless true --server.port 8601 \
  --browser.gatherUsageStats false > "$DEMO_DIR/streamlit.log" 2>&1 &
APP=$!
trap 'kill $APP 2>/dev/null || true' EXIT
sleep 10
rm -f "$DEMO_DIR/sc.sqlite"
"$PY" scripts/demo/film.py stills          # the closing card comes from these stills
kill $APP; sleep 1; rm -f "$DEMO_DIR/sc.sqlite" "$DEMO_DIR/runs.jsonl"
LLM_PROVIDER=mock SEMANTIC_CACHE_PATH="$DEMO_DIR/sc.sqlite" SEMANTIC_CACHE_EMBEDDER=hash RUNS_LOG="$DEMO_DIR/runs.jsonl" \
  DEMO_ANIMATE=true "$PY" -m streamlit run app.py --server.headless true --server.port 8601 \
  --browser.gatherUsageStats false > "$DEMO_DIR/streamlit.log" 2>&1 &
APP=$!
sleep 10
rm -rf "$DEMO_DIR/raw"
"$PY" scripts/demo/film.py record

cd "$DEMO_DIR"
V=$(ls raw/*.webm)
ENC="-c:v libx264 -crf 20 -preset veryfast -pix_fmt yuv420p -r 30 -an"
# cuts from the scene marks: the dashboard part runs from just after the first caption to shortly after the end
# card appears (the screencast trails the page by ~1.8 s); the GIF is the high-risk scene
read -r S2_START S2_END S2_FADE GIF_START < <("$PY" - <<'PYEOF'
import json
m = {x["scene"]: x["t"] for x in json.load(open("marks_record.json"))}
start, end = m.get("landing", m["simple"]) + 1.8, m["end"] + 3.6
print(f"{start:.2f} {end:.2f} {end - start - 0.5:.2f} {3.5 + m['medical'] - start + 2.8:.2f}")
PYEOF
)
# title card | the dashboard (the page-load stretch is cut) | the closing card, held from its still
ffmpeg -v error -y -ss 0 -t 3.5 -i "$V" -vf "scale=1920:1080:flags=lanczos,fps=30,fade=t=out:st=3.1:d=0.4" $ENC s1.tmp.mp4 && mv s1.tmp.mp4 s1.mp4
ffmpeg -v error -y -ss "$S2_START" -to "$S2_END" -i "$V" -vf "scale=1920:1080:flags=lanczos,fps=30,fade=t=in:st=0:d=0.4,fade=t=out:st=$S2_FADE:d=0.5" $ENC s2.tmp.mp4 && mv s2.tmp.mp4 s2.mp4
ffmpeg -v error -y -framerate 30 -i frames/end.jpg -vf "scale=1920:1080:flags=lanczos,format=yuv420p,loop=-1:1,trim=duration=5,fade=t=in:st=0:d=0.4" $ENC s3.tmp.mp4 && mv s3.tmp.mp4 s3.mp4
printf "file 's1.mp4'\nfile 's2.mp4'\nfile 's3.mp4'\n" > list.txt
ffmpeg -v error -y -f concat -safe 0 -i list.txt -c copy -movflags +faststart full.tmp.mp4 && mv full.tmp.mp4 full.mp4
# repository copies: a smaller video, and the high-risk scene as a 10-second GIF
ffmpeg -v error -y -i full.mp4 -c:v libx264 -crf 28 -preset veryfast -pix_fmt yuv420p -movflags +faststart "$ROOT/docs/media/demo.tmp.mp4" \
  && mv "$ROOT/docs/media/demo.tmp.mp4" "$ROOT/docs/media/demo.mp4"
ffmpeg -v error -y -ss "$GIF_START" -t 10 -i full.mp4 -vf "fps=12,scale=960:-1:flags=lanczos,palettegen=max_colors=128:stats_mode=diff" pal.png
ffmpeg -v error -y -ss "$GIF_START" -t 10 -i full.mp4 -i pal.png -lavfi "fps=12,scale=960:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle" \
  -loop 0 "$ROOT/docs/media/demo.tmp.gif" && mv "$ROOT/docs/media/demo.tmp.gif" "$ROOT/docs/media/demo.gif"
echo "wrote docs/media/demo.mp4 and docs/media/demo.gif"
