# Vision HYROX

An open-source proof of concept for applying local computer vision and responsible AI to HYROX movement analysis. The project is intended to grow into a modular platform covering multiple stations and movement standards.

The first implemented detector focuses on side-on wall-ball squat depth. It uses Python, OpenCV and MediaPipe Pose to calibrate to one athlete, estimate the visible hip crease, confirm squat depth, and prevent duplicate counts until the athlete stands tall again. Wall balls are the starting point—not the scope of the repository.

![Python 3.10–3.12](https://img.shields.io/badge/python-3.10%E2%80%933.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Status: beta](https://img.shields.io/badge/status-beta-orange)

> [!IMPORTANT]
> This is an independent coaching and video-review tool. It is not affiliated with, endorsed by, or an official judging system of HYROX. HYROX and related marks belong to their respective owner. A human judge and the current official rulebook take precedence at an event.

## Proof of concept and motivation

This repository is a **proof of concept (POC)** for using computer vision and AI to make HYROX movement assessment more measurable, repeatable and transparent. Wall-ball depth is the first implemented use case.

Wall balls are performed at the eighth station, when athletes are fatigued and judges must assess fast repetitions in real time. HYROX defines a no-rep for squat depth when the hips do not sink below the knees, with the floor judge making the live decision. Recent participant reporting and wider community discussion have raised concerns about inconsistent wall-ball and no-rep calls between athletes, judges and events. These concerns do not mean that judges are acting in bad faith: judging a rapid 3D movement from one viewpoint is difficult, particularly at a busy event. See the [official HYROX no-rep explanation](https://hyroxevents.zendesk.com/hc/en-gb/articles/40248219924509-What-constitutes-a-No-Rep-and-who-makes-the-final-call-on-the-race-floor) and [recent participant reporting](https://www.livemint.com/mint-lounge/wellness/hyrox-india-participants-2026-race-issue-complaints/amp-11784976713014.html) for context.

The positive aim of this POC is consistency—not criticism or replacement of officials. A properly researched and independently validated system could give every athlete the same measurable standard, provide immediate visual feedback, support judges on borderline repetitions, create an auditable record for reviews, and reduce unintentional variation across venues, waves and divisions.

Given the number of athletes who train, travel and pay to compete, this project advocates for HYROX to explore, test and ultimately embrace computer vision and responsible AI-assisted judging across all categories where technology can improve fairness. HYROX already documents the use of digital wall-ball targets that can register reps and no-reps in some settings; computer vision could complement that infrastructure by assessing movement depth. Any competition deployment should be transparent, tested across body types, clothing, skin tones, adaptive athletes, camera positions and lighting conditions, and retain a trained human appeal or override process. The [official 2025/26 rulebook](https://hyrox.com/wp-content/uploads/2025/06/25_26-Singles-Rulebook_en_R1.pdf#page=27) describes the existing digital-target protocol.

This implementation is not ready to determine official results. It evaluates only side-on squat movement, not ball contact, target height, a two-handed throw or every current competition rule. Its purpose is to demonstrate the opportunity, provide a reproducible technical starting point, and encourage constructive discussion about fairer and more consistent judging.

## Features

- Live webcam and recorded-video input
- Automatic standing calibration
- Side-on visible-leg selection
- Body-relative hip-crease estimate based on measured thigh length
- Three-frame median smoothing and two-frame depth confirmation
- Explicit calibration, descent, depth, ascent and standing-reset phases
- Full-body visibility and movement guidance
- Audible rep cue and live annotated skeleton
- Optional annotated MP4 recording
- Optional per-frame CSV diagnostics
- Local-only processing; no upload or cloud service
- Unit tests and GitHub Actions across Python 3.10, 3.11 and 3.12

## Project scope and roadmap

Vision HYROX is designed to support station-specific detectors behind shared video, pose, calibration, logging and review infrastructure.

Current:

- Wall-ball squat-depth calibration, tracking and repetition counting

Potential future modules:

- Burpee broad jump repetition and distance/line validation
- Sandbag lunge knee-contact and step tracking
- Sled push and pull lane/progress analysis
- Farmer's carry and kettlebell boundary checks
- SkiErg and rowing station movement/session analysis
- Multi-station session review and judge-assistance dashboards

These roadmap items are proposals only. They are not implemented or claimed as validated. Each station will require its own rule interpretation, camera placement, data collection, fairness testing and human-review workflow.

## How a rep is counted

The currently implemented wall-ball body counter uses this sequence:

1. Stand upright while calibration completes.
2. Begin descending with measurable hip movement and knee flexion.
3. Reach the estimated hip-crease depth at knee height while the hip and knee angles confirm a deep squat.
4. Hold that depth for two consecutive processed frames.
5. Stand tall and hold briefly to reset before the next repetition.

The target, medicine ball and wall contact are deliberately not evaluated. This keeps the tool focused on side-on squat depth. Consequently, a counted movement is not necessarily a complete competition-valid wall-ball repetition.

## Requirements

- Python 3.10, 3.11 or 3.12
- A webcam or readable video file
- A desktop environment capable of displaying an OpenCV window
- Camera permission for Terminal, Codex, or the application launching Python

MediaPipe `0.10.21`, NumPy 1.x and OpenCV below 4.12 are intentionally bounded for compatible wheels and APIs.

## Installation

Clone and create an isolated environment:

```bash
git clone https://github.com/YOUR-ACCOUNT/vision-hyrox.git
cd vision-hyrox
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Windows activation:

```powershell
.venv\Scripts\Activate.ps1
```

For development tools:

```bash
python -m pip install -r requirements-dev.txt
```

The project can alternatively be installed as a command:

```bash
python -m pip install -e .
vision-hyrox --source 0
```

## Usage

Start the default webcam:

```bash
python app.py --source 0
```

Review a video:

```bash
python app.py --source workout.mp4
```

Record an annotated session and diagnostics:

```bash
python app.py \
  --source 0 \
  --output captures/session.mp4 \
  --diagnostics captures/session.csv \
  --log-level INFO
```

Require the hip-crease proxy to pass an additional 3% of thigh length below the knee:

```bash
python app.py --source 0 --depth-margin 0.03
```

Available options:

```text
--source           Camera index or video path (default: 0)
--depth-margin     Additional depth, 0.0–0.25 of thigh length
--output           Annotated MP4 destination
--diagnostics      Per-frame CSV destination
--log-level        DEBUG, INFO, WARNING or ERROR
```

Controls:

- `R` — reset the count and recalibrate
- `Q` or `Esc` — finish the session

## Camera setup

For the best pose-estimation and HYROX wall-ball depth results:

- Position the camera side-on and approximately hip height.
- Keep the camera fixed and level.
- Include the athlete’s shoulder, hip, knee and ankle throughout the movement.
- Leave space around the body; avoid touching image edges.
- Use bright, even lighting and a contrasting background.
- Keep other people out of the main camera view.
- Stand tall and still until the calibration bar reaches 100%.

The hands may leave the frame without invalidating body tracking. Loose clothing, occlusion and steep camera angles can still shift the estimated hip crease.

## Diagnostics and privacy

The CSV includes frame number, time, state, count, normalised joint positions, angles, thigh length, confidence, depth score and count events. Use it with the matching annotated video when investigating a miss.

All processing is local. Recordings can still identify people and reveal movement patterns. Obtain consent, avoid filming bystanders, strip audio before sharing, and delete captures when no longer required. MP4 and CSV captures are ignored by Git by default.

## Development

Run linting and the full test suite:

```bash
ruff check .
pytest --cov=wallball --cov-report=term-missing
```

Run the lightweight unit suite only:

```bash
pytest -q
```

CI runs linting and tests on every push and pull request for all supported Python versions. See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidance and [SECURITY.md](SECURITY.md) for privacy and vulnerability reporting.

## Architecture

```text
Camera or video
      │
      ▼
MediaPipe side-on pose estimation
      │
      ▼
Normalised joint metrics and confidence checks
      │
      ▼
Calibration + temporal smoothing + body-relative depth
      │
      ▼
Rep state machine → overlay, sound, MP4 and optional CSV
```

- `app.py` owns CLI parsing, I/O, overlays, logging and lifecycle cleanup.
- `wallball/vision.py` is the current wall-ball module's pose adapter.
- `wallball/counter.py` contains the current wall-ball calibration and rep state machine.
- `tests/` covers geometry, validation, calibration, depth and reset behaviour.

## Limitations

- Only one prominent athlete is supported.
- The camera must be broadly side-on.
- 2D pose landmarks are estimates, not anatomical measurements.
- This version does not validate the ball, two-handed release, target height or target contact.
- It should not be used as the sole source for official judging, medical assessment or injury decisions.

## HYROX community and visibility

For official events, rules and community content, follow the official channels:

- [HYROX UK & Ireland — @hyroxuk](https://linktr.ee/hyroxuk)
- [HYROX Global — @hyroxworld](https://www.instagram.com/hyroxworld/)
- [HYROX Global on TikTok — @hyroxworld](https://www.tiktok.com/@hyroxworld)
- [HYROX official YouTube](https://www.youtube.com/@HYROX_OFFICIAL)
- [HYROX official website](https://hyrox.com/)

If sharing a training clip produced with this project, clearly describe it as an unofficial training aid and consider relevant discovery tags such as `#HYROX`, `#HYROXUK`, `#HYROXTraining`, `#WallBalls`, `#FitnessRacing`, `#ComputerVision`, `#OpenCV` and `#Python`. Do not imply endorsement or use official branding as the project’s own identity.

## Licence

Released under the [MIT License](LICENSE).
