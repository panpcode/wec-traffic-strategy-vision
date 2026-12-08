# sample-data

Drop clips here (git-ignored). Each clip `X.mp4` gets a sibling `X.sectors.json` (format: `config/sectors.example.json`).

## First clips
| # | Length | Resolution / fps | Why |
|---|--------|------------------|-----|
| 1 | 3-5 min, daylight, includes one clear closing-on-traffic stretch | 1920x1080, native 25/30/50/60 fps (note which) | Baseline: tune duplicate threshold, verify dt, sector map |
| 2 | 3-5 min, night **or** rain | 1920x1080 | Exercises saturated class cues / noisy box widths |

Cut with: `ffmpeg -ss <start> -i in.mp4 -t 240 -c copy clip.mp4` (keeps original frame timing; don't re-encode or change fps).
Write down the camera mounting + approx. horizontal FOV (onboard wide ~ 90-110 deg is a guess until calibrated).
