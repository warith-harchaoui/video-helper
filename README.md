# Video Helper

[🇫🇷](https://github.com/warith-harchaoui/video-helper/blob/main/LISEZMOI.md) · [🇬🇧](https://github.com/warith-harchaoui/video-helper/blob/main/README.md)

[![CI](https://github.com/warith-harchaoui/video-helper/actions/workflows/ci.yml/badge.svg)](https://github.com/warith-harchaoui/video-helper/actions/workflows/ci.yml) [![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD%203--Clause-blue.svg)](https://github.com/warith-harchaoui/video-helper/blob/main/LICENSE) [![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](#) [![Local-first](https://img.shields.io/badge/privacy-local--first-2f6f5e.svg)](#the-promise)

`Video Helper` belongs to a collection of libraries called `AI Helpers` developed for building Artificial Intelligence.

[🌍 AI Helpers](https://deraison.ai/ai-helpers)

[![logo](https://raw.githubusercontent.com/warith-harchaoui/video-helper/main/assets/logo.png)](https://deraison.ai/ai-helpers)

Video Helper is a Python library that provides utility functions for processing video files. It includes features like loading, converting, extracting frames as well as working with subtitle formats.

Drop a [⭐️](https://github.com/warith-harchaoui/video-helper) on GitHub if my help deserves it.

## The Promise

**Local-first by design.** video-helper runs entirely on your machine. Everything is processed locally with open-source tooling (ffmpeg): your data is never uploaded to a third-party service, no telemetry, no account, no cloud lock-in. You own the whole pipeline. Part of the [AI Helpers](https://github.com/warith-harchaoui/ai-helpers) suite: sovereignty over your data through local-first Open Source.

## Battle-tested

video-helper follows the same discipline as the rest of the suite.

Every change runs through continuous integration before it reaches `main`; CI stays green, never red on `main`. Each release is tagged with semantic versioning (currently [`v2.12.0`](https://github.com/warith-harchaoui/video-helper/releases)), and that exact tag is what gets published on [PyPI](https://pypi.org/project/video-helper/) — so what you `pip install` matches what was tested.

It builds on [os-helper](https://github.com/warith-harchaoui/os-helper), the suite's shared foundation for logging and file handling. In the other direction, [youtube-helper](https://github.com/warith-harchaoui/youtube-helper) depends on video-helper directly for every clip it hands off for processing.

This is meant to be built on, not experimented with.

## Documentation

[💻 Documentation](https://deraison.ai/ai-helpers/docs/video-helper-doc/)

[🗺️ Landscape](https://github.com/warith-harchaoui/video-helper/blob/main/LANDSCAPE.md)

[📋 Examples](https://github.com/warith-harchaoui/video-helper/blob/main/EXAMPLES.md)

## Features
- **Video validation**: `is_valid_video_file`, extension check plus an `ffmpeg.probe` round-trip.
- **Conversion**: `video_converter`, re-encode, resample fps, resize (aspect-preserving), strip audio.
- **Frame access**: `extract_frames` (generator with time/index range, stabilization, sampling) and `dump_frames` (list → video).
- **Optical flow**: a per-pixel estimate of motion between two frames (`vx`/`vy`, how far each pixel shifted sideways and vertically). `iter_frame_optical_flow` wraps any BGR frame iterator with dense `vx`/`vy`, color or `grayscale=True` (DIS/Farneback free, RAFT via the `[flow]` extra), `extract_optical_flow` is the video-file convenience wrapper (`.mp4` visualization or raw `.npy`), and `resize_flow` is a wavelet-based, discontinuity-preserving flow resize.
- **Temporal crop**: `extract_video_chunk`, `video_duration`.
- **Pipeline primitives**: `black_video`, `compress_video`, `shrink_video`, `image_loop_to_video`, `concat_videos`, `overlay_image`, `extract_audio_track`, `mux_audio_video`, `burn_subtitles`.
- **Montage from stills**: `images_to_video` (a frame pattern, or stills each held for its duration), `slideshow` (cross-fades, slow zoom, delayed narration, timed overlays), `stack_videos` (parts stacked top to bottom or side by side), `mix_audio_tracks` (several tracks, each cut, sped up and placed at its own time).
- **Subtitles**: `srt2vtt` (with companion CSS), `vtt2srt`, `extract_unique_colors`, and the timed-text layer: `Cue`, `parse` (reads WebVTT or SubRip), `write` / `write_vtt` / `write_srt`, `format_timestamp`, `from_centiseconds`, `split_sentences`. That layer imports neither OpenCV nor ffmpeg-python.
- **Face-anchored speaker identity** (`video_helper.faces`, needs the `[faces]` extra). Audio-only diarization tells you a voice cluster exists, but not which on-screen face it belongs to.

  This submodule answers that: it detects faces (YuNet), tracks them across frames, then scores which tracked face's lip motion lines up with a given speaker's audio activity. The technique has a name — **active-speaker detection** (ASD): catching who is actually talking on screen, not just whose voice is on the track.

  The pieces:
  - `FaceDetector` / `FaceRecognizer` — YuNet + SFace, OpenCV's own DNN wrappers, no HuggingFace at runtime;
  - `track_faces` — IoU tracking;
  - `get_engine` — a zero-weight lip-motion proxy, or the accurate Light-ASD PyTorch model;
  - `active_speaker_map` — the harness that ties it together: it samples a handful of short clips instead of decoding the whole recording, growing the sample only for speakers it is not yet sure about.

  The [`faces` module docstring](https://github.com/warith-harchaoui/video-helper/blob/main/video_helper/faces/__init__.py) has the full picture.

## How it works

![How video-helper works: a video in, frames and motion out, without leaving your machine](https://raw.githubusercontent.com/warith-harchaoui/video-helper/main/assets/diagrams/how-it-works.png)

## Installation

**Prerequisites:** **Python 3.10 or later** and **git**, **ffmpeg**, cross-platform:

- 🍎 **macOS** ([Homebrew](https://brew.sh)): `brew install python git ffmpeg`
- 🐧 **Ubuntu/Debian**: `sudo apt update && sudo apt install -y python3 python3-pip git ffmpeg`
- 🪟 **Windows** (PowerShell): `winget install Python.Python.3.12 Git.Git Gyan.FFmpeg`

We recommend using Python environments. Check this link if you're unfamiliar with setting one up: [🥸 Tech tips](https://deraison.ai/4ml/#install).

### From PyPI (recommended)

```bash
# Core video utilities (library + CLI)
pip install video-helper

# Optional surfaces and backends
pip install "video-helper[pyav]"      # PyAV frame backend
pip install "video-helper[api]"       # FastAPI HTTP surface
pip install "video-helper[faces]"     # face-anchored speaker identity (YuNet / SFace / Light-ASD)
pip install "video-helper[flow]"      # RAFT optical flow + wavelet flow resize
pip install "video-helper[torch]"     # destination="torch"
pip install "video-helper[pil]"       # destination="pil"
pip install "video-helper[mcp]"       # MCP tools (pulls [api])
```

### From source (no PyPI)

```bash
git clone https://github.com/warith-harchaoui/video-helper.git
cd video-helper
pip install -e .

# Optional surfaces and backends
pip install -e ".[pyav]"
pip install -e ".[api]"
```

## Quick start

For the full catalog of recipes, see [📋 EXAMPLES.md](https://github.com/warith-harchaoui/video-helper/blob/main/EXAMPLES.md).

Here’s an example of how to use Video Helper to load, convert, and extract frames from a video file. No sample clip ships with the package: ffmpeg, which Video Helper needs anyway, makes a ten-second one with sound.

```bash
ffmpeg -f lavfi -i testsrc=duration=10:size=1920x1080:rate=30 -f lavfi -i sine=duration=10 \
  -shortest -pix_fmt yuv420p example.mp4
```

```python
import os_helper as osh
import video_helper as vh

# Check if the video file is valid
video_file = "example.mp4"
valid = vh.is_valid_video_file(video_file)  # True or False

# Get video dimensions and details
details = vh.video_dimensions(video_file)
print(details)
# {'width': 1920, 'height': 1080, 'duration': 10.0, 'frame_rate': 30.0, 'has_sound': True}

# Convert the video file to a different format. No writer creates its
# destination folder, so os-helper makes it first.
osh.make_directory("video_tests")
output_video = "video_tests/example_converted.mp4"
vh.video_converter(video_file, output_video, frame_rate=30, width=640, without_sound=True)

# The images will never be distorted:
# aspect ratios are kept even for arbitrary width and height thanks to black padding if necessary

# Extract frames from the video

start_instant = 5  # seconds
# it corresponds to start_index = start_instant * frame_rate = 5 * 30 = 150th frame

end_instant = 10  # seconds
# it corresponds to end_index = end_instant * frame_rate = 10 * 30 = 300th frame

frame_step = 5  # take one frame every 5
# which corresponds to 1 frame every 5 / frame_rate = 5 / 30 = 0.17 second

# This means that in the video we take 1 frame every 5 from the 150th to the 300th

# List example
frames = list(
    vh.extract_frames(
        video_file, start_instant=start_instant, end_instant=end_instant, frame_step=frame_step
    )
)

# For loop example
for frame in vh.extract_frames(
    video_file, start_instant=start_instant, end_instant=end_instant, frame_step=frame_step
):
    pass  # Replace with your frame processing logic

# Each frame is a numpy array with shape (height, width, channels)
# with pixel values between 0 and 255.
```

Another example is about subtitles

Convert SRT subtitles to WebVTT with color preservation, starting from a one-cue file:

```bash
cat > subtitles.srt <<'SRT'
1
00:00:00,000 --> 00:00:02,500
<font color="#ffcc00">Hello</font>, world.
SRT
```

```python
import video_helper as vh

srt_file = "subtitles.srt"
vtt_file = "subtitles.vtt"
css_file = "subtitles.css"

vh.srt2vtt(srt_file, vtt_file, css_file)
```

## Multi-surface exposure

Every operation is reachable from four surfaces: the twenty-one CLI
subcommands and the twenty-one HTTP routes mirror each other one-to-one; the
MCP tools are those routes. The lower-level building blocks stay library-only:
`dump_frames`, `iter_frame_optical_flow`, `resize_flow`,
`extract_unique_colors`, `hw_vcodec`, `stack_videos`, `mix_audio_tracks`,
the subtitle `Cue` layer and `video_helper.faces`.

| Surface | Install | Entry point |
| --- | --- | --- |
| Python library | `pip install video-helper` | `import video_helper as vh` |
| CLI | `pip install video-helper` | `video-helper --help` |
| FastAPI HTTP + GUI | `pip install 'video-helper[api]'` | `uvicorn video_helper.api:app` |
| MCP | `pip install 'video-helper[mcp]'` | `video-helper-mcp` (same app + `/mcp`) |

The FastAPI app also serves a **minimal browser GUI** ("video bench") at
`GET /gui` (and `GET /` redirects there): drop a clip, pick one operation,
run it against the same HTTP endpoints, preview input vs output in an
in-browser `<video>` / `<img>` player, and download the result. It is a
single self-contained page (Tailwind via CDN + vanilla JS, no build step)
defined in `video_helper/gui.py`.

```bash
pip install 'video-helper[api]'
uvicorn video_helper.api:app --port 8000
# open http://localhost:8000/gui  (or just http://localhost:8000/)
```

The `Dockerfile` at the repo root ships `.[api,pyav]` by default on
`python:3.11-slim` with `ffmpeg` and `libass`: one `docker build && docker run -p 8000:8000` gives you the HTTP + GUI surfaces immediately.

For the exhaustive catalogue of what triggers each operation (natural-language
phrasings, commands, functions, file types), see
[TRIGGERS.md](https://github.com/warith-harchaoui/video-helper/blob/main/TRIGGERS.md).

The page speaks **French and English**. `GET /gui?lang=fr|en` picks one, a flag in the header toggles between them, and a code no catalogue carries falls back to the default rather than failing.

The English is the source, written in the markup itself. The French lives in [`video_helper/locales/fr/LC_MESSAGES/video_helper.po`](https://github.com/warith-harchaoui/video-helper/blob/main/video_helper/locales/fr/LC_MESSAGES/video_helper.po), a standard `gettext` catalogue read through `os_helper.Catalog` — the loader shared across the suite — so a translator works in the format every translation tool already speaks, on real sentences rather than on key names.

A string the French catalogue has not caught up with renders as readable
English instead of as a key. The mirror image is the risk: reword the English
and its French entry is orphaned, so the tests hand every source string to
`Catalog.problems`, which fails the build rather than letting the page
half-revert. Edit the `.po`, then recompile with
`python -c "import os_helper as osh; osh.compile_catalogs('video_helper/locales')"`.

The parameter labels stay in one language on purpose: each one names the form
field the request actually carries.

See [GUI.md](https://github.com/warith-harchaoui/video-helper/blob/main/GUI.md) for the roadmap toward a richer GUI (Recipe
Canvas, frame-first comparator, batch drop zone: the minimal `/gui` bench
above is the first step).

### Use it as an agent skill

`skills/video-helper/` packages video-helper as a **Claude Skill** *and* an **OpenCode
skill**, so an agent can reach for it on your behalf. See
[`skills/README.md`](https://github.com/warith-harchaoui/video-helper/blob/main/skills/README.md) to install it (symlink into
`~/.claude/skills/` and `~/.opencode/skills/`), and
[`TRIGGERS.md`](https://github.com/warith-harchaoui/video-helper/blob/main/TRIGGERS.md) for the exhaustive trigger catalogue —
`scripts/check_triggers.py` keeps the skill's description in sync with it, and
the test suite fails if a capability stops being named.

## Environment variables

| Variable | Default | Effect |
| --- | --- | --- |
| `VIDEO_HELPER_HOST` / `VIDEO_HELPER_PORT` | `127.0.0.1` / `8002` | Where `video-helper-mcp` binds. |
| `VIDEO_HELPER_MAX_THREADS` | `4` | ffmpeg's `-threads` on the heavy encodes, so several conversions at once do not oversubscribe the cores. |
| `VIDEO_HELPER_FFMPEG_LOCK` | `video_helper_ffmpeg_encode.lock` in the OS temporary directory (`tempfile.gettempdir()`) | File lock that serializes heavy encodes across processes. Every process on the machine must use the same path. |
| `VIDEO_HELPER_RW_TIMEOUT` | `60` (seconds) | How long an ffmpeg socket read may stall on a URL before giving up; `0` turns the timeout off. |
| `VIDEO_HELPER_MODEL_DIR` | `~/.cache/ai-helpers/models` | Where `video_helper.faces` caches its weights. |
| `AI_HELPERS_MODEL_BASE_URL` | the suite's mirror | First source tried for the face weights, before the upstreams. |
| `NH_ASD_DEVICE` | `auto` | Light-ASD device: `cpu`, `cuda`, `mps` or `auto` (CUDA, then MPS, then CPU). |
| `NH_FACES_MAX_HEIGHT` | `720` | Frames are downscaled to this height before face detection. |
| `PYTORCH_ENABLE_MPS_FALLBACK` | set to `1` on import | Lets the few PyTorch ops without an MPS kernel run on CPU; an explicit `0` still wins. |

## API Reference

| Function | Signature | Description |
| --- | --- | --- |
| `is_valid_video_file` | `(video_file: str) -> bool` | True iff the file exists, has a known video extension, and `ffmpeg.probe` finds a video stream. An HTTP(S) URL returns `True` without being fetched; a bad URL fails later, in ffmpeg. |
| `video_dimensions` | `(video_file: str, http_headers: dict \| None = None) -> dict` | Returns `{width, height, duration, frame_rate, has_sound}` via `ffmpeg.probe`. `video_file` accepts a URL; `http_headers` forwards to ffprobe for URLs that need them. |
| `video_duration` | `(input_video: str) -> float` | Duration in seconds (thin wrapper over `video_dimensions`). |
| `video_converter` | `(input_video, output_video=None, frame_rate=None, width=None, height=None, without_sound=False)` | Re-encode with optional fps, resize (aspect-preserving black padding when both width and height are given), and audio stripping. |
| `extract_frames` | `(video_path, start_index=None, end_index=None, start_instant=None, end_instant=None, stabilize=False, frame_step=1, frame_interval=None, frame_indices=None, frame_times=None, backend="auto", hwaccel=None, http_headers=None, output_width=None, output_height=None, pad_color="black", destination="numpy", device="cpu", batch_size=None, layout="image") -> Iterator` | Multi-backend dispatcher (VidGear / PyAV / ffmpeg-pipe). `destination`: `"numpy"` (HWC BGR), `"torch"` (CHW RGB), or `"pil"` (PIL.Image RGB, `size=(W, H)`). `batch_size`+`layout` yields NHWC/NCHW or THWC/CTHW. `frame_indices`/`frame_times` = sparse access via PyAV keyframe-seek. `http_headers` forwards User-Agent/Referer/Cookie to PyAV / ffmpeg-pipe (needed for yt-dlp-resolved YouTube live, members-only, age-gated). `output_width`+`output_height` → exact size with `pad_color`-padded letterbox/pillarbox; one of them alone → aspect-preserving scale. `pad_color="transparent"` is not implemented yet: it raises, since it would need 4-channel BGRA/RGBA output, breaking the `(H, W, 3)` contract on every destination. See [SPEED_ANALYSIS.md](https://github.com/warith-harchaoui/video-helper/blob/main/SPEED_ANALYSIS.md) and [EXAMPLES.md](https://github.com/warith-harchaoui/video-helper/blob/main/EXAMPLES.md#3-frame-access). |
| `dump_frames` | `(frames_list, output_movie, fps=30)` | Write a list of BGR frames (OpenCV convention, same as `extract_frames` yields) to a video file. |
| `extract_video_chunk` | `(input_video, sample_start, sample_end, output_video, *, copy=False)` | Temporal crop from `sample_start` to `sample_end` (seconds). `copy=True` stream-copies instead of re-encoding: fast and lossless, but only frame-accurate when every frame of the input is a keyframe. |
| `black_video` | `(duration, width, height, output_video, frame_rate=30, *, crf=20, preset="medium")` | Generate a silent solid-black video. Odd dimensions are rounded down. |
| `compress_video` | `(input_video, output_video=None, *, target_size_mb=97.0, audio_bitrate="128k", vcodec="libx265", min_video_bitrate_kbps=200, overwrite=True) -> str` | Two-pass ffmpeg encode that solves for the video bitrate needed to hit `target_size_mb` given the source duration, then encodes at that bitrate. Defaults to HEVC (`libx265`) tagged `hvc1` (ffmpeg's default `hev1` tag is not recognized by QuickTime/Apple players) with `+faststart`. Built for "the compressed file that gets embedded in a web video player", not an archival master. Pass `vcodec="hevc_videotoolbox"` on macOS for a large speed win (single-pass hardware HEVC) at a small quality-per-bit cost, or `vcodec="copy"` to skip re-encoding and just remux (plus `+faststart`) when the source is already small enough. |
| `shrink_video` | `(input_video, output_video=None, *, vcodec="auto", min_vmaf=95.0, min_vmaf_p1=90.0, max_ratio=0.85, quality=None, vmaf_windows=4, vmaf_window_seconds=8.0, threads=1, overwrite=True) -> dict` | The opposite contract of `compress_video`: it fixes the quality, not the size. Re-encodes to HEVC (`hvc1`, `+faststart`) and writes the output only when it is at most `max_ratio` of the original's size, scores VMAF ≥ `min_vmaf` (mean) and ≥ `min_vmaf_p1` (1st-percentile frame) against it, and keeps the duration and audio tracks. The quality knob adapts per file. `vcodec="auto"` picks `hevc_videotoolbox` on macOS (fast, ~0.1 core) else `libx265`. Returns a report: `decision` is `"shrunk"` or `"kept"` (with a `reason`: already HEVC, gain too small, fidelity below threshold…). Needs an ffmpeg with `libvmaf`; `vmaf_score` and `has_libvmaf` are exported too. |
| `image_loop_to_video` | `(image, duration, output_video, frame_rate=30, width=None, height=None, *, crf=20, preset="medium")` | Loop a still image into a silent video; optional letterboxing. |
| `images_to_video` | `(images, output_video, frame_rate=30, *, output_frame_rate=None, crf=18, preset="medium", audio=None, audio_bitrate="160k", duration=None)` | `images` is a frame pattern (`"f%04d.png"`, read at `frame_rate`) or a list of `(image, seconds)` pairs. Optional AAC audio from 0, optional cut at `duration`. H.264 `yuv420p`, `+faststart`. |
| `slideshow` | `(slides, output_video, *, transition="fade", transition_duration=0.5, zoom=None, size=None, frame_rate=30, audio=None, audio_delay=0.0, overlays=None, crf=18, preset="slow", audio_bitrate="160k") -> float` | `(image, seconds)` slides joined by `xfade`, each slide entering when the previous one's time is up. `zoom=0.04` adds a slow centred zoom rendered at `size`. The narration starts after `audio_delay`, padded or cut to the video. `overlays` are `(png, start, end, x, y)` shown only inside their window. Returns the length in seconds. |
| `stack_videos` | `(inputs, output_video, *, axis="vertical", frame_rate=30, duration=None, audio=None, crf=18, preset="medium", audio_bitrate="160k") -> float` | Stack videos, still images (looped) and `(image, seconds)` lists with `vstack` or `hstack`. A part that ends early holds its last frame. |
| `mix_audio_tracks` | `(tracks, output_audio, *, duration=None, sample_rate=None)` | Mix `AudioTrack(path, delay=0, start=None, end=None, tempo=1)` entries (or bare paths) without the level drop of `amix`'s default. |
| `concat_videos` | `(input_videos, output_video, reencode=True, frame_rate=None, *, crf=20, preset="medium")` | Concatenate clips end-to-end via the ffmpeg concat demuxer. |
| `overlay_image` | `(input_video, image, output_video, x="0", y="0", scale_width=None, start=None, end=None, *, crf=20, preset="medium")` | Overlay a PNG/JPG (alpha supported); `x` / `y` accept ffmpeg expressions for time-varying motion. `start` / `end` limit it to a time window. |
| `extract_audio_track` | `(input_video, output_audio, sample_rate=44100, channels=2, encoding="pcm_s16le")` | Pull the audio stream out of a video file. |
| `mux_audio_video` | `(input_video, input_audio, output_video, audio_codec="aac", audio_bitrate="192k", shortest=False, delay=None)` | Replace the audio track of a (typically silent) video. `delay` starts the audio later and pads it with silence to the video's length. |
| `burn_subtitles` | `(input_video, subtitles_file, output_video, force_style=None, *, crf=20, preset="medium")` | Burn `.srt` / `.vtt` / `.ass` / `.ssa` into the video frames (requires ffmpeg built with libass). |
| `srt2vtt` | `(srt_file_path, vtt_file_path=None, css_file_path=None)` | Convert SRT → WebVTT, lifting `<font color>` tags into a sidecar CSS file. |
| `extract_unique_colors` | `(srt_file_path: str) -> Set[str]` | Set of unique hex colors found in `<font color>` tags of an SRT. |
| `hw_vcodec` | `(software: str, hardware: str) -> str` | Returns `hardware` (e.g. `"hevc_videotoolbox"`) on macOS when `ffmpeg -encoders` lists it, else `software`. A failed probe falls back to `software` instead of raising. |
| `vtt2srt` | `(vtt_file_path, srt_file_path=None) -> str` | Convert WebVTT → SubRip; a `<v Name>` voice tag becomes a `Name:` prefix. Returns the path written (default: `<stem>.srt` beside the input). |
| `Cue` | `(start, end, text, speaker=None, identifier=None)` | One timed caption. Newlines in `text` are kept: they are where a renderer breaks lines. |
| `parse` | `(text: str) -> list[Cue]` | Read a WebVTT or SubRip document into cues, in time order. |
| `write` | `(cues, output_path=None, *, subtitle_format="", voices=True) -> str` | Render cues as WebVTT or SubRip, the output extension picking the format (`subtitle_format="vtt"`/`"srt"` when there is no path), and write them when a path is given. |
| `write_vtt` / `write_srt` | `(cues, *, voices=True) -> str` / `(cues) -> str` | Render one format to a string. `voices=False` drops the `<v Name>` tags, for a translated subtitle track. |
| `format_timestamp` | `(seconds: float, *, srt=False) -> str` | `HH:MM:SS.mmm` (WebVTT) or `HH:MM:SS,mmm` (SubRip); negative input clamps to zero. |
| `from_centiseconds` | `(value: int) -> float` | whisper.cpp timestamp (10 ms units) → seconds. |
| `split_sentences` | `(text: str) -> list[str]` | One entry per sentence; decimals, initials, ellipses and the bilingual `ABBREVIATIONS` set stay whole. |
| `iter_frame_optical_flow` | `(frames: Iterator[np.ndarray], *, method="dis", dis_preset="fast", raft_variant="small", device="cpu", clip_flow=None, grayscale=False, output_width=None, output_height=None, wavelet="db2") -> Iterator[np.ndarray]` | Wraps any `(H, W, 3)` BGR frame iterator (`extract_frames` output, or a live source like `capture_helper.iter_camera_frames`) and re-yields `(H, W, 5)` float32 arrays (frame + `vx`/`vy` dense flow vs. the previous frame), or `(H, W, 3)` with `grayscale=True` (intensity + flow). `method="dis"`/`"farneback"` need no extra dep; `method="raft"` and `output_width`/`output_height` (wavelet resize via `resize_flow`) need the `[flow]` extra. |
| `extract_optical_flow` | `(input_video, output_path=None, *, method="dis", dis_preset="fast", raft_variant="small", device="cpu", clip_flow=None, start_instant=None, end_instant=None, frame_step=1, frame_interval=None, fps=None, output_width=None, output_height=None, wavelet="db2", overwrite=True) -> str` | File-level convenience wrapper: runs `extract_frames` → `iter_frame_optical_flow` and writes the result. Output kind inferred from `output_path`'s extension: `.npy` (raw `(T, H, W, 2)` float32 flow array) or anything else (default `.mp4`, an HSV-color-wheel visualization video). |
| `resize_flow` | `(flow: np.ndarray, output_width: int, output_height: int, *, wavelet="db2") -> np.ndarray` | Resizes a `(H, W, 2)` `vx`/`vy` flow field via wavelet decomposition instead of plain bilinear/bicubic, avoiding smearing motion discontinuities across the resize, and correctly rescales flow *magnitude* by the spatial resize factor. Needs the `[flow]` extra (`PyWavelets`). |

By default frames are BGR `numpy.ndarray` of shape `(H, W, 3)` with pixel values in `[0, 255]`. See [EXAMPLES.md → Destination](https://github.com/warith-harchaoui/video-helper/blob/main/EXAMPLES.md#destination-numpy-torch-or-pil) for the full shape × colorspace table including torch (CHW/NCHW/CTHW RGB) and PIL (RGB, `size=(W, H)`).

## Author
 - [Warith HARCHAOUI](https://linkedin.com/in/warith-harchaoui)

## Acknowledgements
Special thanks to [Mohamed Chelali](https://mchelali.github.io) and [Bachir Zerroug](https://www.linkedin.com/in/bachirzerroug) for fruitful discussions.

## License

This project is licensed under the BSD-3-Clause License: see the [LICENSE](https://github.com/warith-harchaoui/video-helper/blob/main/LICENSE) file for details.
