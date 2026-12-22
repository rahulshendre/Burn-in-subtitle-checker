# Burn-in Subtitle Checker

Flags moments where the spoken audio and the burned-in subtitles of a video do
not match, so a reviewer can jump straight to the flagged spots instead of
watching the whole file.

Built for PlanetRead's Same Language Subtitling (SLS) content under C4GT DMP
2026, issue [#3](https://github.com/PlanetRead/Burn-in-subtitle-checker/issues/3).
Works on Hindi and Marathi videos today.

## The idea

Reading burned-in subtitle text with OCR is reliable; transcribing this noisy
Indian-language audio from scratch is not. So the tool reads the subtitles
first and treats that text as the known signal, then checks the audio against
it instead of transcribing blind.

| Stage | Package | Output |
|-------|---------|--------|
| 1. Read the subtitles | `subtitle_checker/subtitles/` | subtitle events with on/off times and text |
| 2. Label the audio | `subtitle_checker/audio/` | speech / music / silence regions |
| 3. Match audio to text | `subtitle_checker/match/` | a verdict and reason for each line |
| 4. Report | `subtitle_checker/report/` | a self-contained HTML report for editors |

Each stage reads and writes a JSON artifact, so a stage can be cached, re-run,
or swapped without touching the others. A separate evaluation harness scores the
pipeline against planted errors.

Alongside the mismatch check, the report grades how legible the subtitles are
(by contrast against the picture), suggests fixes for the weakest lines (more
contrast, bigger text) and checks the subtitles against PlanetRead's subtitle
guidelines.

The reports are written for editors, not engineers: plain labels ("Subtitle on
screen", "What the audio says", "Speech with no subtitle"), one Confidence figure
per flag, and counts that add up. A second page lists only the mistakes, each with
a suggested correction.

## Ways to run it

- **Desktop app (Mac and Windows).** A double-click app that opens a page in
  the browser. Paste the Sarvam API key once (it is checked with Sarvam when you
  save it, and the "Change API key" button replaces it later), pick a video and
  the language, run the check, then click "Open report". Failures are explained
  in plain words, and the full error goes to `app.log` in the app's
  `Subtitle Checker` folder (the "Open folder" button shows it). The video stays on
  the computer; only cropped subtitle images and short audio clips go to Sarvam.
  A note appears when almost every line is flagged, because a wrong language
  setting looks like that. On the Mac, Quit from the Dock menu and Cmd-Q close the app.
  - Mac (Apple Silicon): `packaging/macos/build.sh` builds `Subtitle Checker.app`.
  - Windows (64-bit): the `windows` GitHub Actions workflow builds
    `Subtitle-Checker-Setup.exe`, installs it on a Windows runner, checks that
    the installed app starts and serves the current page, and attaches the
    installer to the run. `packaging/windows/build.ps1` does the same build by hand.
  - The packaged app uses port 8000. If another program holds it, the app takes the
    next free port; set `SUBTITLE_CHECKER_PORT` to start the search somewhere else.
- **Command line.**

  ```bash
  export SARVAM_API_KEY=...
  subtitle-checker check --video clip.mp4 --lang hi --ocr sarvam-vision --asr
  subtitle-checker app   # the same local app, started from a terminal
  ```

## Where the code is

The work is built stage by stage, each on its own reviewable branch. The
branches stack in the order below, so the tip branch
[`fix/long-speech-spans`](https://github.com/rahulshendre/Burn-in-subtitle-checker/tree/fix/long-speech-spans)
contains everything.

| # | Branch | What it adds |
|--:|--------|--------------|
| 1 | `feat/package-skeleton` | package layout, JSON artifacts, CLI, CI |
| 2 | `feat/eval-harness` | error injector and scoring harness (the ground truth) |
| 3 | `feat/subtitle-events` | Stage 1: subtitle detection and OCR |
| 4 | `feat/audio-regions` | Stage 2: speech / music / silence and structural checks |
| 5 | `feat/forced-alignment` | Stage 3: forced alignment and Sarvam ASR cross-check |
| 6 | `feat/report` | Stage 4: self-contained HTML editor report |
| 7 | `feat/ocr-junk-filter` | drop OCR junk boxes from logo and chrome leakage |
| 8 | `feat/region-chrome` | drop animated channel logos via region presence |
| 9 | `feat/coverage-metric` | measure how many lines Stage 3 actually verifies |
| 10 | `feat/align-rescue` | verify low-confidence lines that align strongly |
| 11 | `feat/web-ui` | minimal local web UI to browse reports |
| 12 | `feat/sarvam-vision-ocr` | Sarvam Vision as an opt-in higher-quality OCR engine |
| 13 | `feat/matra-defect` | matra-swap error injection and heard-vs-written highlighting |
| 14 | `feat/saaras-v3-asr` | move the Sarvam ASR cross-check to Saaras v3 |
| 15 | `feat/combined-score` | fuse OCR and audio confidence into one per-line score |
| 16 | `feat/legibility-score` | per-line contrast, whole-video legibility grade, time bands |
| 17 | `feat/ocr-describe-guard` | guard against OCR describe-mode and unreadable lines |
| 18 | `feat/legibility-hide-clear` | list only sub-Clear lines as least legible |
| 19 | `feat/guideline-compliance` | check subtitles against the guideline caps |
| 20 | `feat/asr-short-line-floor` | do not flag a mismatch on a line too short to trust |
| 21 | `feat/ocr-strip-logo` | strip a channel logo merged into a Devanagari line |
| 22 | `feat/legibility-recommendations` | actionable "how to improve legibility" tips |
| 23 | `feat/script-check` | check audio against an authored SRT/VTT file, no OCR |
| 24 | `feat/saaras-v4-asr` | move the Sarvam ASR cross-check to Saaras v4 |
| 25 | `feat/mistakes-page` | mistakes-only page and suggested correction per flag |
| 26 | `feat/suggest-missing-text` | transcribe missing-subtitle spans for a best-guess caption |
| 27 | `feat/accuracy-stats` | accuracy numbers in the report, match score on suggestions |
| 28 | `feat/short-line-uncheckable` | mark short low-match lines as uncheckable, merge flicker splits |
| 29 | `feat/marathi` | Marathi: drop image narrations and overlong OCR blocks |
| 30 | `feat/local-app` | desktop app (browser page, key, progress, history), Mac build |
| 31 | `feat/windows-app` | Windows Setup.exe installer, built and tested in CI |
| 32 | `feat/hardening` | time out stuck ffmpeg calls, reject unsupported languages, check ffmpeg, note cloud use, pin matra tests |
| 33 | `feat/usability-fixes` | fixes from a usability review: Open report button, API key check and Change API key, plain error messages, plain-word reports, one confidence number; Mac and Windows apps rebuilt |
| 34 | `fix/user-testing-findings` | fixes from user testing of the Mac app (72 cases): free-port fallback, plain messages for no-sound videos and photos, Hindi file names kept intact, leftovers cleared after quitting, a wrong-language note, Dock Quit and Cmd-Q, Open folder button, Past checks refresh; then fixes from channel clips: the new Sarvam Vision result layout, subtitles placed at the top, credits, promos and sound captions skipped |
| 35 | `fix/long-speech-spans` | split speech over 30 seconds before it goes to Sarvam ASR, so a long stretch with no subtitle does not stop the check (current tip) |

### Why there are so many branches

- The upstream repo has a single commit (a project config file), so all of this reaches
  PlanetRead as pull requests. One pull request with more than 160 commits cannot be reviewed, so the work was
  built as a stack: each branch adds one idea with its tests and sits on the branch before it.
- A problem found on real footage got its own branch instead of a rewrite of an earlier one
  (for example `feat/ocr-strip-logo` and `feat/asr-short-line-floor`), so the history shows
  what was found and why.
- The branches are markers along one history, not 35 versions of the code. The tip,
  `fix/long-speech-spans`, contains everything. There is one small side branch point:
  `feat/guideline-compliance`, `feat/asr-short-line-floor` and `feat/ocr-strip-logo` were
  built side by side and are joined in `feat/legibility-recommendations`.
- Commits are small, about 200 lines or fewer, so each one can be read on its own.
- `demo/rahul-subtitle-mismatch` is not part of the stack. It is the small demo submission
  behind PlanetRead pull request #12.

### Pull request plan

35 pull requests would be too many to review. The plan is nine, in this order. Each is
opened from an existing branch tip against the tip of the one before it (the first against
`main`), so no branch has to be rewritten or deleted. When one is merged, the next is
retargeted to `main`.

| PR | Branches | Tip branch | What the reviewer gets |
|---:|----------|------------|------------------------|
| 1 | 1-2 | `feat/eval-harness` | package layout, artifacts, CLI, CI; the error injector and scoring harness |
| 2 | 3-6 | `feat/report` | the four stages: subtitle detection and OCR, audio regions, forced alignment and ASR cross-check, the HTML report |
| 3 | 7-10 | `feat/align-rescue` | OCR cleanup (junk boxes, channel logos) and measuring how many lines get verified |
| 4 | 11-14 | `feat/saaras-v3-asr` | local web viewer, Sarvam Vision OCR, matra-swap injection, Saaras v3 ASR |
| 5 | 15-18 | `feat/legibility-hide-clear` | one combined score per line, legibility score and grade, guard against unreadable OCR |
| 6 | 19-22 | `feat/legibility-recommendations` | guideline compliance, short-line and logo fixes, legibility tips |
| 7 | 23-28 | `feat/short-line-uncheckable` | SRT check without OCR, Saaras v4, mistakes-only page, suggested text, accuracy numbers |
| 8 | 29-31 | `feat/windows-app` | Marathi, the desktop app, the Windows installer |
| 9 | 32-35 | `fix/long-speech-spans` | hardening, the usability fixes, the user testing and channel clip fixes, the long speech fix |

`feat/saaras-v3-asr` (PR 4) is replaced by `feat/saaras-v4-asr` (PR 7). Both stay so the
history is true; the two could be folded into one pull request when they are opened.

## Development

```bash
git checkout fix/long-speech-spans
pip install -e ".[dev,audio,asr,vision]"
ruff check .
pytest
```

Extras: `audio` (voice activity detection on onnxruntime), `asr` and `vision`
(Sarvam speech and OCR), `ocr` (on-device EasyOCR, pulls in torch), `align`
(forced alignment, pulls in torchaudio). The Sarvam key is read from the
`SARVAM_API_KEY` environment variable only.

## Status

Hindi and Marathi work end to end. 442 tests pass on Windows (CI).
The branches above are meant to be reviewed as PRs in stack order.
