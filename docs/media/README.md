# Media

* `demo.mp4`: about 90 s walkthrough of the dashboard in mock mode (1920×1080, 30 fps). Scenes: title · the landing
  view · Forced escalation · Company docs with its claim check · Risky medical · Budget-limited with the live route
  label · the escalation question again from the semantic cache · the cost meter · the Pareto chart · the bandit
  regret chart · the 3-command closing card.
* `demo.gif`: the high-risk scene from the walkthrough, 10 s, 960×540, 12 fps.
* `architecture.png`: an earlier diagram, from before the dark theme (ui/theme.py).

The README's logo, hero banner, screenshots and live-router GIF are in [../assets/](../assets/README.md).

Every state in these images uses the colour, icon and label in [../design_system.md](../design_system.md).

All of it is recorded from the real dashboard, driven by a script (no editing of what is on screen):

```bash
pip install playwright && playwright install chromium     # and ffmpeg
scripts/demo/make_demo.sh                                  # starts the app in mock mode, records, cuts, writes here
```

`scripts/demo/film.py stills` takes screenshots of the busiest moments, for checking the framing before a full
recording. Playwright's screencast lags real time by about a second and stops producing frames after the page's
content is replaced, so the closing card is cut in from its still, and the cut points in `make_demo.sh` are set
from the recorded frames, not from the script's own timestamps.
