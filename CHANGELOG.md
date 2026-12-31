# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [2.13.0] - 2026-12-31

### Changed

- **The library loads on Windows.** `video_helper.main` imported `fcntl` at its top, so its first use on Windows raised `ModuleNotFoundError`. The encode lock now comes from `osh.file_lock`, which takes `msvcrt.locking` where `fcntl` does not exist. A pass that waits for the lock checks it again every 0.2 to 0.6 s.
- **Model checksums, program lookups and the ffmpeg build probes go through os-helper** (`sha256_file`, `which`, `system(log=False)`, `macos`). os-helper 5.1.0 is the new minimum. The command line and the MCP server send warnings to stderr with the name of their module, so standard output keeps the JSON alone. The HTTP API logs a temporary folder it fails to remove.
- **mypy checks `video_helper` in the pre-push gate and in CI.** The package now passes with the table in `pyproject.toml`, which targets Python 3.12 because NumPy 2.5 ships stubs that mypy parses only from that version. The lazy public names of `video_helper` are declared for type checkers too, so `vh.extract_frames` has its real signature. A parameter that defaults to `None` is now typed to accept it, such as `int | None` or `str | None`. `extract_optical_flow` takes its three choices as `Literal` values.

## [2.12.0] - 2026-12-29

### Changed (breaking)

- **The JSON commands print one envelope, `{"ok", "data", "error"}`.** `dimensions`, `shrink` and `extract-frames` move their answer under `data`. A failure sets `ok` to false and puts the exception type and its message in `error`. Read `.data.width` where a script read `.width`.
- **`validate` exits 2 when the probe could not run.** It exits 0 for a readable video and 1 for one that is not, as before. A probe that raised used to exit 1 too, so a script could not tell "not a video" from "ffprobe is missing".

### Added

- **Montage from stills, in one encode.** The new module `video_helper.compose` holds the operations that assemble many inputs into one ffmpeg graph. Each output is H.264 `yuv420p` with `+faststart`, its sound AAC.
  - `images_to_video(images, output_video, frame_rate=30, *, output_frame_rate=None, crf=18, preset="medium", audio=None, audio_bitrate="160k", duration=None)` encodes a frame pattern such as `f%04d.png`, or a list of `(image, seconds)` pairs.
  - `slideshow(slides, output_video, *, transition="fade", transition_duration=0.5, zoom=None, size=None, frame_rate=30, audio=None, audio_delay=0.0, overlays=None, crf=18, preset="slow", audio_bitrate="160k")` joins `(image, seconds)` slides with `xfade`. A slow zoom (`zoom=0.04`) is optional. The narration starts after `audio_delay`, padded with silence or cut to the video. Overlays `(png, start, end, x, y)` show only inside their window. It returns the length in seconds. A transition longer than a slide is refused with a sentence that names the slide.
  - `stack_videos(inputs, output_video, *, axis="vertical", ...)` stacks videos, looped stills and `(image, seconds)` lists with `vstack` or `hstack`; a part that ends early holds its last frame.
  - `mix_audio_tracks(tracks, output_audio, *, duration=None, sample_rate=None)` sums `AudioTrack(path, delay, start, end, tempo)` entries without the level drop of `amix`'s default. audio-helper has no such mix, so it lives here.
  - The concat manifests quote every path, so an apostrophe, a space, an accent or an emoji in a path works. `concat_manifest` is exported for callers that write their own.
- **`video-helper images-to-video` and `video-helper slideshow`**, with the HTTP routes `/images-to-video` and `/slideshow` (MCP tools too). The CLI and the HTTP surface now count twenty-one operations each.
- **`overlay_image(start=, end=)`** limits the overlay to a time window (`enable='between(t,start,end)'`), from the CLI (`--start`, `--end`) and over HTTP too.
- **`mux_audio_video(delay=)`** starts the audio later and pads it with silence to the length of the video (`--delay` on the CLI, `delay` over HTTP).
- **`crf=` and `preset=`** on `black_video`, `image_loop_to_video`, `concat_videos`, `overlay_image` and `burn_subtitles`. The defaults (20, `"medium"`) keep the earlier output.
- **The input file is positional.** `video-helper duration clip.mp4` works as with ffmpeg, on every subcommand that takes one input. `--input` is still accepted, though giving both is a usage error. The examples use the short form.

### Changed

- **Dependencies keep a floor only.** No requirement has an upper bound any more (`os-helper>=4.3.0` instead of `os-helper>=4.3.0,<5`). A cap published on PyPI stays frozen there, so each major of a sibling forced a release of this package before the two would install together.
- **The JSON envelope comes from os-helper.** The command line builds on `os_helper.envelope` from os-helper 4.4.0, which replaces this package's own copy. What it prints stays the same.
- **`video-helper-mcp` listens on port 8002 by default, instead of 8000.** Nine bricks of the suite shared port 8000, so no two of them ran side by side. The suite's Code Mode gateway, one MCP endpoint in front of every running brick, found none of them to reach. `--port` and `VIDEO_HELPER_PORT` choose another port as before.
- **The Windows console fix comes from os-helper.** The cp1252 fix of the previous release now calls os-helper's `console_never_refuses_a_character()` in place of a local copy of that function. os-helper 4.3.0 is the new minimum.
- **os-helper's `Catalog.render_page` draws the GUI page.** `render_gui` delegates to it. The page is identical to the byte, in French, in English and in an unknown language.
- **The MCP (Model Context Protocol) surface runs on FastMCP.** Installing the `[mcp]` extra now pulls `fastmcp` in place of `fastapi-mcp` and its `mcp<2` cap, which clashed with every package needing version 2 of the `mcp` library. Python 3.11 and later get fastmcp 4, built on `mcp` 2.x, while Python 3.10 gets fastmcp 3, which stays on `mcp` 1.x. Every HTTP route is published as a tool at the same `/mcp` path, as before.

### Fixed

- **The quick start runs in an empty folder.** ffmpeg makes the test video (10 s, 1920×1080, 30 frames per second, with sound). A shell heredoc writes the SRT subtitle file, then os-helper creates `video_tests/` before the conversion. A test replays the whole section in an empty folder.
- **`video-helper-mcp` without its extra prints one line.** A missing extra ended in a traceback that buried the install command. The command, `--help` included, now prints that command (`pip install "video-helper[mcp]"`) on one line and exits 1. A library import of the module raises `ImportError` as before.
- **`video_dimensions` reads WebM and Matroska files.** These containers keep the duration on the container, not on the video stream, so `video_dimensions`, `video_duration` and the functions that probe a WebM output raised `KeyError: 'duration'`. One internal probe now serves the ffprobe readers of video-helper. The probe takes the duration from the video stream, else from the container. A frame rate of `0/0` counts as unknown, so the probe falls back on `avg_frame_rate`, then raises a `ValueError` naming the file when the average rate is unknown too. An embedded cover picture no longer counts as a video stream, so an MP3 with its album art is refused like any audio file. `shrink_video` on a file without a video stream raises a `ValueError` naming the file, where it raised a bare `StopIteration`.
- **ffmpeg failures say why.** `str()` of an `ffmpeg.Error` is a fixed text ("see stderr output for detail"). The stderr itself was captured only when the call ran quiet. Each ffmpeg call of video-helper now goes through one runner that captures stderr. A failure raises `video_helper.FfmpegError`, a subclass of `ffmpeg.Error` whose message names the output file and ends on the last 20 lines of ffmpeg's stderr. Existing `except ffmpeg.Error` blocks still catch it. The HTTP API returns that message in the 502 detail. At verbosity 1 and above, ffmpeg's output reaches the log once the call ends, instead of the terminal while it runs.
- **The ffmpeg build is read once per process.** The lists of encoders, hardware decoders and filters came from a new ffmpeg process on each conversion, with no timeout. Each list is now read once, with a 10 s timeout. `burn_subtitles` without ffmpeg on the PATH raises a `RuntimeError` that says so, where it raised `FileNotFoundError`.

## [2.11.0] - 2026-12-07

### Added

- Every command line ends its `--help` on one line, after a blank one: `⭐️ on GitHub: https://github.com/warith-harchaoui/video-helper`. A test checks it for each console script. README.md and LISEZMOI.md carry one invitation to star the repository, right after the paragraph that says what the tool does.

### Fixed

- **`--help` survives a redirected Windows console.** Redirected on Windows (`--help > help.txt`, a CI log), stdout takes the cp1252 code page, which has neither ⭐️ nor →, so the last line of the help killed the command with a `UnicodeEncodeError`. stdout and stderr now print `?` for a character the code page lacks; a test replays the `--help` of each console script on a cp1252 stream.

### Changed

- Every module that logs declares `logger = logging.getLogger(__name__)` at the top and logs through it instead of `osh.info(...)`, so each record carries the module's dotted name rather than `os_helper`, and a CLI that configures its own package logger now sees them. Logging is still configured only in the entry point.
- CODING.md and CONTRIBUTING.md state the logging rule (a module logger, configuration only in the entry point) and the modern typing syntax (`list[dict]`, `str | None`).

## [2.10.0] - 2026-11-18

### Added

- **`shrink_video`: smaller at constant quality, or nothing.** Where
  `compress_video` fixes the size, this fixes the quality: it re-encodes to
  HEVC (`hvc1`, `+faststart`) and writes the output only if it is at most
  `max_ratio` (0.85) of the original, scores VMAF ≥ 95 on average and ≥ 90 on
  the worst 1 % of frames against it, and keeps the duration and the audio
  tracks. The encoder's quality setting adapts per file (one try smaller after
  a pass, one step better after a fail). Light audio is copied, heavy audio
  re-encoded at 96 kbit/s per channel. `vcodec="auto"` takes VideoToolbox on
  macOS, else `libx265`. It returns a report (`"shrunk"` or `"kept"` with a
  `reason`) rather than raising when the gain is not there. Ported from a
  media catalogue where it reclaimed 161.6 GiB over 964 videos.
- **`vmaf_score` and `has_libvmaf`.** VMAF over a few windows spread across the
  file, frames paired by rank: pairing by timestamp slipped one frame after
  a single irregular source timestamp and scored a sound encode near 3.
- **`threads=1` by default** for the VMAF pass, decoding and x265, so a shared
  machine keeps its other cores.
- **`shrink` on every surface**: `video-helper shrink` (prints the report as
  JSON), `POST /shrink` (the video with an `X-Shrink-Report` header, or the
  JSON report alone when the original is kept), its MCP tool, and the `/gui`
  bench. Nineteen operations per surface.

## [2.9.4] - 2026-11-15

### Changed

- **No upper bound on Python any more.** `requires-python` was capped at
  `>=3.10,<3.14` with no recorded reason, which refused every newer Python at install
  time; it is now `>=3.10`. Badges and prerequisites say "Python 3.10 or later".

## [2.9.3] - 2026-11-05

### Fixed

- **`video-helper-mcp --help` started the server instead of answering.** The entry
  point read its bind from `VIDEO_HELPER_HOST` / `VIDEO_HELPER_PORT` and ignored its
  arguments, so `--help` (or any flag) launched uvicorn and never returned. It
  is now a click command: `--help` prints the options and exits, `--host` /
  `--port` set the bind, and with no flag the same environment variables and
  the same `127.0.0.1:8000` default apply as before. A test runs every console
  script with `--help` under a timeout.
- **`TRIGGERS.md` and the skill's `references/triggers.md` had drifted
  apart.** They are one catalogue again, identical at both paths, and
  `scripts/check_triggers.py` (run by the test suite) fails when they differ.
  The catalogue no longer claims every operation is in the
  `/gui` bench (`vtt2srt` and `split-sentences` are not) and names
  `video-helper-mcp` with its extras.

## [2.9.2] - 2026-11-05

### Fixed

- **The ffmpeg encode lock no longer lives at a path written in the code.**
  Without `VIDEO_HELPER_FFMPEG_LOCK`, the lock file was the literal
  `/tmp/video_helper_ffmpeg_encode.lock`. It is now
  `video_helper_ffmpeg_encode.lock` in the directory the OS names for
  temporary files (`tempfile.gettempdir()`), shared by every process of the
  same user; an empty variable falls back to that default too.

### Tests

- `tests/test_no_personal_paths.py` fails on any tracked path that names a
  machine or an account, and on any absolute path hard-coded in the code. The
  tests' own fictitious paths now read `/path/to/...`.

### Documentation

- README / LISEZMOI named `v2.8.0` as the current release, left `vtt2srt`, the
  timed-text layer (`Cue`, `parse`, `write`, …) and `hw_vcodec` out of the API
  reference, listed four of the eight extras, said nothing of the environment
  variables the package reads, and described `is_valid_video_file` without its
  URL short-circuit. All fixed; the variables now have a table.
- TRIGGERS.md had no row for `extract-flow` or the face stack and claimed the
  package runs no model on frames; its skill mirror had also fallen behind on
  `vtt2srt`, `split-sentences` and cue authoring.
- The skill said hardware encoding was always opt-in. `convert` changing only
  the container already encodes on VideoToolbox on macOS.
- EXAMPLES / EXEMPLES: the table of contents missed the three newest subtitle
  sections, `video_converter` was credited with a sample-rate option it does
  not have, the CLI section showed `2.8.0` and skipped `vtt2srt` and
  `split-sentences`. LANDSCAPE / PAYSAGE said GPU decode was auto-detected;
  it is opt-in. GUI.md still counted fourteen verbs.

## [2.9.1] - 2026-11-04

### Fixed

- **The `ffmpeg-pipe` frame backend ended quietly when ffmpeg failed.** An HTTP
  error, a fired `-rw_timeout` or a corrupt input close ffmpeg's stdout exactly
  like the end of the requested range does, and the generator stopped there
  with one log line: a caller got a truncated frame sequence and no way to
  tell it from the whole one. `extract_frames(backend="ffmpeg-pipe")` (and
  `"auto"` when it picks that backend) now raises `RuntimeError` after the
  frames it did deliver, with ffmpeg's exit code and last stderr lines. Same
  defect as podcast-helper 1.6.2.

### Documentation

- The skill's quick examples used positional arguments the CLI refuses
  (`video-helper convert clip.mov clip.mp4`) and a `--subtitles` flag that is
  `--subs`; its Python example unpacked `video_dimensions` (a dict) into three
  names and passed `fps=` to `extract_frames`, which has no such parameter.
  `vtt2srt` and `split-sentences` were missing from the skill's tables and
  CLI reference, `/vtt2srt` and `/split-sentences` from its route list, the
  subtitle layer from its `__all__` list. The face stack was said to fetch
  `light_asd.onnx`; it fetches `light_asd.pth` and runs it in PyTorch.
- README / LISEZMOI claimed every public function was reachable from all four
  surfaces. The eighteen CLI subcommands and the eighteen HTTP routes match one
  to one; the lower-level building blocks are library-only. A new test holds
  the parity and the printed count.

## [2.9.0] - 2026-10-31

### Added

- **`video_helper.subtitles`: the timed-text format layer, read and written
  in one place.** `Cue`, `parse`, `write_vtt`, `write_srt`, `write`,
  `format_timestamp`, `from_centiseconds`, `split_sentences`, `vtt2srt`.

  This package already burned subtitles into frames and already converted
  SubRip to WebVTT, while the reading and writing of the formats themselves
  sat in `sprezzature-audio`, which had consolidated four writers and two
  readers of its own. That consolidation was right and every difference it
  kept is kept here; what was wrong was the address. A caption file is what a
  player shows over a picture, so the package that knows players owns the
  format, and the speech packages ask it instead of each keeping a writer.

  What did **not** move: counting samples while an engine concatenates audio
  is a fact about synthesis, not about subtitles, so `Timeline` and
  `SpeechCue` stay where the voices are.

  Verified against the departing implementations before anything was rewired:
  on the sixteen WebVTT tracks of a real site, reading, re-writing as WebVTT
  and writing as SubRip all came out identical, and the sentence splitter
  agreed on 288 real sentences.

- **`vtt2srt`**, the direction that was missing, as `video-helper vtt2srt`
  and `POST /vtt2srt`. Not the mirror of `srt2vtt`, and the asymmetry is
  deliberate: that one also lifts `<font color>` tags into cue classes and
  writes the stylesheet that binds them, which has no counterpart going the
  other way because SubRip carries its colours inline. It exists because
  every platform that takes a caption upload takes SubRip, and plenty still
  do not take WebVTT: a package that could only convert *towards* WebVTT
  could not deliver a caption file to the places films actually go.

- **`write(cues, "captions.srt")`: the extension picks the format.** A caller
  naming a file has already said what it wants, and making it repeat itself
  in a second argument is how the two come apart.

- **`split_sentences`**, as `video-helper split-sentences` and
  `POST /split-sentences`. A caption is broken at a line width and a line is
  broken out of a sentence, so the splitter belongs beside the writers. The
  two copies it replaces disagreed: one broke `v2.5` into three pieces and
  `Dr. Martin` into two, which puts a caption break mid-phrase. Decimals,
  initials, ellipses and a bilingual abbreviation list are handled, and a
  closing quote that ends a block is no longer a sentence of its own.

### Changed

- **The heavy public names are imported on first use (PEP 562), not at
  package import.** Everything in `main` and `flow` pulls OpenCV, vidgear,
  ffmpeg-python and numpy: about half a second and a hundred megabytes of
  wheels. That is the right price for decoding video and the wrong one for
  writing a caption file, and this package now holds both.

  Measured: `import video_helper.subtitles` went from pulling all four to
  pulling none, 133 ms against 575. Every name stays reachable exactly as
  before, by attribute or by `from video_helper import …`; only the moment of
  the import changes, and `dir()` still lists the lot.

  It matters beyond this package: the subtitle layer moved here *from* a
  speech package, so packages whose whole job is speech now import this one.
  Making them pay for OpenCV to write a `.vtt` would have been a good reason
  to keep a fifth writer.

### Fixed

- **`parse` tolerates a byte-order mark and CRLF endings.** Both arrive
  routinely from Windows subtitle tools, and both used to land inside the
  first cue's identifier, where they are invisible in a diff and fatal to a
  parser.

### Documentation

- **The three document pairs now carry the suite's spine (CODING.md 16-18).**
  `README.md` renames `## Usage` to `## Quick start` and `LISEZMOI.md` renames
  `## Utilisation` to `## Prise en main rapide`, the two words the rest of the
  suite uses. `LANDSCAPE.md` / `PAYSAGE.md` gain `## Sources and as-of date` /
  `## Sources et date de relevé`: every competitor version and release date in
  them was read on 2026-10-27 from that project's own PyPI release metadata, and
  the `decord` rating is now justified by its published wheel list rather than
  by assertion. `EXAMPLES.md` / `EXEMPLES.md` get the language-switch links they
  were missing, `## Mise en place` as the French twin of `## Setup`, numbered
  example sections, a `## Command line` section covering every sub-command, and
  a `## Troubleshooting` / `## Dépannage` section.

- **Every snippet in the examples files was run, and the outputs are the
  measured ones.** Three corrections came out of doing that: the probe example
  claimed a rounded `'duration': 12.34` where the container reports
  `12.333333`; `extract_unique_colors` was printed as a bare `set`, whose
  iteration order Python does not promise, so the documented line was true only
  by luck (it now sorts); and the `http_headers` example called an undefined
  `process(frame)`. The torch-destination performance note still described the
  state of v1.4.1 and promised a v1.5 C++ extension that never shipped — the
  mechanism it describes is unchanged, the version framing is gone. The French
  twin pointed at the English `EXAMPLES.md` in three places.

- **`stabilize=True` drops the tail of the video, and now says so.** VidGear's
  stabilizer smooths over a trailing window (radius 25 by default) that is never
  flushed at end of stream. Measured on a 2 s / 30 fps clip: 60 frames without
  it, 35 with, and stabilized frame *k* is source frame *k+1*. Nothing in the
  documentation mentioned it. `compress_video` also gained the example section
  it never had, despite being in the API table and having its own sub-command.

## [2.8.0] - 2026-10-25

### Changed

- **One command line, built with click; the argparse CLI is gone.** The
  package shipped two CLIs over the same sixteen operations — `video-helper`
  (argparse, 1109 lines) and `video-helper-click` (click, 691 lines) — and a
  flag naming the parsing library describes the implementation, not the
  interface. `video_helper/cli_click.py` is now `video_helper/cli.py`,
  `video_helper/cli_argparse.py` is deleted, and the single console script
  `video-helper` points at it. `video-helper-mcp` is untouched: it starts
  another surface, it is not a command line.

  `click` moves out of the `[cli]` extra into the core `dependencies`, and
  the `[cli]` extra is deleted — the CLI is no longer optional, so its
  dependency cannot be either. The `os-helper` cap widens from `<3` to `<4`
  (os-helper 3.0.0 drops its own CLI the same way).

  **Parity was measured, not assumed.** Before the argparse module was
  deleted, a script walked its subparsers and click's command table and
  compared them flag by flag: 16 subcommands on each side, no flag present on
  one side only, and no default differing except click's `Sentinel.UNSET`
  standing where argparse writes `None` for a `required=True` option. The
  tests that existed twice (once per CLI) collapsed onto the surviving one;
  the assertions that existed *only* on the argparse side — the parsed values
  for `compress`, `extract-flow` and `extract-frames`, not just their help
  text and defaults — were ported rather than dropped, through click's
  `Command.make_context`, which runs the parser and stops before the
  callback.

### Fixed

- **`concat --inputs a.mp4 b.mp4 c.mp4` would have concatenated one clip, not
  three.** The two CLIs agreed on the flag *name* and disagreed on its
  arity: argparse declared `--inputs` with `nargs="+"`, click with
  `multiple=True` (one `--inputs` per file). A flag-name comparison cannot see
  this, and the failure is the bad kind — no error, just a shorter output file
  than asked for. Since the surviving command is named `video-helper`, the
  argparse spelling is the one users already have in their shell history and
  in this module's own usage examples, so `concat` now accepts both: the files
  listed after a single `--inputs` are picked up by a trailing catch-all
  argument (click has no `nargs=-1` for options) and stitched back in order.
  Mixing the two spellings is refused with a usage error instead of silently
  reordered, because click reports the two halves with no record of how they
  interleaved. Covered by a test that asserts the resulting *order*, and
  proven by breaking the merge and watching it go red.

- **`--version` named a command that no longer exists.** The click group
  passed `prog_name="video-helper-click"`, so the surviving CLI would have
  introduced itself under the deleted name. It now prints `video-helper`, and
  answers to `-V` as well as `--version` (`-v` is left free: it reads as
  "verbose" to everyone). The version still comes from the installed
  distribution metadata, since this package exposes no `__version__` — so an
  editable checkout reports whatever was last `pip install`ed.

- **The group's help text described an architecture that is gone.** It read
  "click twin of the argparse CLI. Same subcommands."; it now says what the
  tool does. In the same pass, `chunk --help` stopped printing literal RST
  backticks (click renders a command docstring verbatim), and the dead
  `try: import click / except ImportError: install the [cli] extra` guard was
  removed.

- **The agent skill's CLI reference documented a command line that never
  existed.** `skills/video-helper/references/cli-reference.md` showed
  positional arguments (`video-helper convert IN OUT`) and the flags `--fps`,
  `--no-audio`, `--position`, `--margin`, `--subtitles` and `--font-size`.
  Not one of those is real: every operation takes long flags, and the real
  names are `--input` / `--output`, `--frame-rate`, `--without-sound`,
  `--x` / `--y` / `--scale-width`, `--subs` and `--force-style`. An agent
  following that page would have failed on its first call. Rewritten against
  the actual `-h` output of all sixteen subcommands, output contract included
  (`dimensions` emits JSON, not `W H FPS`). `requirements.txt`, which listed
  no `click` at all, now carries it among the core runtime deps.

### Migration

- `video-helper-click <cmd>` → `video-helper <cmd>`. Every subcommand, flag
  and default is unchanged, so only the program name moves.
- `pip install "video-helper[cli]"` now fails on an unknown extra. Drop the
  extra: `pip install video-helper` installs the CLI and `click` with it.
- `pip install -e ".[cli]"` → `pip install -e .`.

## [2.7.0] - 2026-10-21

### Changed

- **The GUI's strings moved from `locales/i18n.yaml` to a `gettext`
  catalogue.** The English is now the source, written in the markup itself as
  `{{_("…")}}`; the French lives in
  `video_helper/locales/fr/LC_MESSAGES/video_helper.po`, read through the new
  `os_helper.Catalog` (os-helper 2.6.0). One mechanism for the whole suite,
  and a translator now works in the format every translation tool already
  speaks, on real sentences rather than on key names.

  What this buys: a string the French catalogue has not caught up with renders
  as **readable English** instead of as a key like `RUN_BUTTON`. What it costs:
  rewording the English orphans its French entry, and gettext would quietly
  serve the English — so `tests/test_gui_i18n.py` now hands every source
  string to `Catalog.problems`, which names both halves of that fault. Proven
  by doing it: rewording the Run button turned the suite red before this
  shipped.

  The language toggle is no longer translated. Its three parts all mean "the
  other language", which is data rather than copy — a msgid of `/gui?lang=fr`
  translating to `/gui?lang=en` would be nonsense — so they are computed from
  the resolved language instead, and covered by their own test.

### Fixed

- **The compiled catalogue would never have shipped.** The stock Python
  `.gitignore` this repository inherited carries a blanket `*.mo`, where a
  `.mo` is a build artifact. Here it is the file the GUI reads at run time:
  left ignored it would have been absent from the repository, therefore from
  the sdist, therefore from the wheel, and **every string would have rendered
  as English on an installed copy** while looking perfect locally, where the
  file sits on disk either way. Negated for this package's own catalogues, and
  held by a "tracked by git" test — the same bug this suite already shipped
  twice, reached by a third route.

## [2.6.1] - 2026-10-21

### Changed

- **`POST /concat` renames `reencode` to `no_reencode`, and the old name is
  now a 400.** FastAPI **0.147.0** (2026-10-19) changed how omitted boolean
  form fields resolve: they are read as `False` "matching unchecked HTML
  checkboxes", explicitly "including required fields and fields with defaults
  of `True` or `None`" (PR #16523).

  `reencode` was declared `bool = Form(True)`. Every client that left it out
  — including **this package's own GUI**, whose concat panel posts no such
  field and relied on the server default — silently switched to stream-copy
  concatenation. That is the mode that only works when every input already
  shares a codec, profile and timebase; for anything else ffmpeg emits a file
  that plays wrong or not at all. The HTTP surface was quietly producing
  broken video.

  Declaring the field `bool | None = Form(None)` does not escape it — the
  upstream note names that case too. An off-by-default flag is the only shape
  the new semantics cannot invert, so the wire field is now `no_reencode`,
  which also matches the CLI's existing `--reencode/--no-reencode` pair.
  Omitting it still means "re-encode", as documented.

  Sending the retired `reencode` is a **400** naming the replacement, rather
  than being ignored: FastAPI drops unknown form fields, so a client asking
  for `reencode=false` would otherwise have been silently re-encoded instead
  — the opposite of its request.

  MINOR rather than MAJOR deliberately: `concat_videos(..., reencode=)` in
  the Python API is untouched and no default behaviour is reversed; the change
  restores the documented default upstream had inverted. Only HTTP callers
  that named the flag explicitly are affected, and they get a loud error.

## [2.6.0] - 2026-10-21

### Added

- **The video-bench GUI speaks French and English.** Every string it shows now
  comes from `video_helper/locales/i18n.yaml` through `os_helper.Locales`, the
  loader shared across the suite (CODING.md 21.3), instead of being written
  into the markup. `GET /gui?lang=fr|en` picks the language; anything the file
  does not carry — including a mistyped code and the empty default — falls
  back to the declared default locale, so a bad `?lang=` returns a page rather
  than a 500. A flag in the header toggles between the two.

  The template is tokenised (`{{TOKEN}}` in HTML, a `T` object for the
  script), so one piece of markup serves both languages and a translator never
  opens a Python file. The script's strings are injected as JSON rather than
  substituted as text: it is the encoding an apostrophe cannot break out of,
  and French copy is full of them. All sixteen operation descriptions, the
  three optical-flow methods and the two flow output formats are translated;
  the operation names themselves are the API's own and stay.

  `GUI_HTML` still resolves, via a module-level `__getattr__` that renders on
  access — importers that predate this keep working, and the locale file is
  not read by callers that never serve the GUI.

  **The parameter labels stay out of the catalogue on purpose**: `width`,
  `height`, `frame_rate`, `method`, `vcodec`, `target_size_mb` and the rest
  each name the form field the request actually carries, so the wire's own
  spelling is what makes a field checkable against the API documentation.
  `audio format` was the one exception — the field it fills is
  `output_format`, so that label is a description rather than a wire name, and
  it is translated.

  One deliberate simplification: the input hint lost the `<code>` wrappers
  around `black` and `image-loop`. Keeping them would have cut one sentence
  into three fragments, which a translator cannot reorder — the exact failure
  localisation exists to prevent.

### Changed

- **The declared `os-helper` floor rises to 2.4.0**, the version that
  introduced `Locales`. It was `>=2.0.0`, which the GUI can no longer honour:
  a user installing against os-helper 2.0.x would get an `AttributeError` out
  of the `/gui` route. Nothing would have caught it — pip resolves the newest
  os-helper, never the floor. `tests/test_gui_i18n.py` now asserts the floor
  against the feature it needs.

### Fixed

- **A GUI test asserted the default language rather than the page's
  identity.** It looked for the literal `"video bench"`, which is no longer
  what a French default renders. It now asks the locale file what the page is
  called.

### Notes

- The locale file lives **inside** the package, is declared in
  `package-data` (a table this project did not have), and is carved out of
  this repository's blanket `*.yaml` ignore rule — the third member of the
  suite to carry that rule and the third to need the carve-out. Three tests
  hold those three properties; verified the way the sibling defect was found,
  by opening the built wheel and finding the file inside it.

## [2.5.0] - 2026-10-19

### Fixed

- **Reading a remote URL could hang forever.** ffmpeg applies no I/O timeout
  unless asked, so a connection the remote has half-closed is simply waited on:
  the process sits at 0 % CPU holding a socket that will never deliver another
  byte, and only a kill ends it.

  This module is built to read exactly the URLs that behave that way —
  `video_dimensions`, `extract_frames` and the frame-extraction backends all
  accept yt-dlp-resolved `googlevideo.com` links and forward `http_headers` to
  ffmpeg. None of the three network entry points was bounded:

  - `video_dimensions`'s `ffmpeg.probe` call,
  - `_extract_via_ffmpeg_pipe`'s `ffmpeg` subprocess,
  - `_extract_via_pyav`'s `av.open`, whose options go straight to libavformat.

  All three now pass `rw_timeout` (60 s, `VIDEO_HELPER_RW_TIMEOUT` in seconds to
  change it, `0` to opt out). It is a protocol option, so on the CLI path it is
  placed ahead of `-i`. Local paths are untouched: a file on disk cannot stall
  on a socket.

  Found by auditing the suite, where the same root cause had already been fixed
  in `youtube-helper`, `youtube-helper-rs` and `podcast-helper`. A caveat worth
  carrying from that work: `rw_timeout` removes the common case but is not a
  guarantee — a `podcast-helper` run stalled for over four hours with the option
  set. Anything that *must* finish still needs a bound it owns, outside the
  process.

## [2.4.1] - 2026-09-03

### Fixed

- `faces.digest._write_manifest` now writes the `<output>.manifest.json`
  sidecar atomically (temp file + `os.replace`) instead of `open(path, "w")`
  directly — a reader (including a later, separate-process call to
  `load_manifest`) could previously observe a truncated file if the writer
  was killed mid-write.
- **`video_converter` and `compress_video`'s hardware-encode paths now
  serialize across processes, not just threads.** `_HW_ENCODE_SEM` was an
  in-process `threading.Semaphore`, which does nothing when an ffmpeg batch
  spans several separate OS processes (an ingest orchestrator plus one
  subprocess per build) each independently requesting a VideoToolbox
  session. Colliding hardware requests fall back to software passes that
  each spawn `_MAX_THREADS` of their own, oversubscribing the machine
  (observed: load average past 100 on a 12-core box with just two such
  processes active). Replaced with `_ffmpeg_serialize()`, an `flock`-based
  lock file (`VIDEO_HELPER_FFMPEG_LOCK`) held across the hardware attempt
  and its software fallback, in both `video_converter` and
  `compress_video`'s report encode (which previously held no lock at all).

## [2.4.0] - 2026-08-24

### Added

- **Hardware VideoToolbox encode path on macOS** for `video_converter`'s
  cross-container transcode and `compress_video` (new `vcodec=
  "hevc_videotoolbox"` option), a large speed win over the software x264/
  x265 passes on a long source (minutes instead of tens of minutes),
  at a small, acceptable quality-per-bit cost for a web-embedded video —
  not recommended for an archival master. New public `hw_vcodec(software,
  hardware)` probes `ffmpeg -encoders` and returns the hardware codec only
  when the running ffmpeg build actually lists it, falling back to
  *software* on any probe failure, a non-Darwin platform, or an unlisted
  encoder. Both hardware paths retry once on the software codec if the
  encode itself fails (VideoToolbox has a small, machine-dependent cap on
  concurrent hardware sessions).
- **`VIDEO_HELPER_MAX_THREADS`** (default 4): caps ffmpeg's own thread pool
  on the heavy encode paths — ffmpeg's default (0 = auto) claims every core
  it can see, fine for one isolated process but oversubscribes badly under
  concurrent batch conversions.
- **`VIDEO_HELPER_MAX_HW_SESSIONS`** (default 1): an in-process semaphore
  serializing concurrent VideoToolbox hardware encode attempts — several
  threads requesting a hardware session at once can collide and error out,
  each falling back to a software pass that then monopolizes its thread for
  20-30x longer, which is what actually starves a batch job, not the
  collision itself. Does not coordinate across separate OS processes.

### Fixed

- **`compress_video`'s hardware-encode failure path could silently return a
  broken file when called with `overwrite=False`.** On a VideoToolbox
  failure it recurses into itself with `vcodec="libx265"` to retry in
  software — but ffmpeg creates/truncates the output file as part of muxer
  setup before the encode loop runs, so a failed hardware pass can leave a
  partial, invalid file on disk. The recursive call's own
  `if not overwrite and file_exists(output_video)` early-return then saw
  that leftover file and handed it straight back, never running the
  software fallback at all. Now removes the partial output file before
  recursing.

## [2.3.3] - 2026-08-21

### Fixed

- **`faces/sampling.py`**: shot detection called PySceneDetect's deprecated
  `FrameTimecode.get_seconds()`; switched to the `.seconds` property it was
  deprecated in favor of. No behavior change, just silences the warning.
- **`_extract_via_pyav`'s hwaccel fallback**: caught `av.error.ValueError`,
  an attribute that does not exist on PyAV's error module (it roots its
  hierarchy at `FFmpegError`, not the stdlib exception names). Any real
  hwaccel init/open failure raised `AttributeError` from inside the `except`
  clause itself instead of triggering the intended software-decode fallback,
  crashing harder than doing nothing. Now catches `av.error.FFmpegError`.
- **`/extract-frames` and `/extract-flow` API routes**: spooling the upload,
  creating the frames directory, and zipping the result all ran outside the
  `_cleanup_on_error` guard that every other action route uses; a failure at
  any of those steps (not just inside the extraction call) leaked the whole
  temp dir, including the spooled upload, on disk. Both routes now wrap their
  full body in `_cleanup_on_error`, matching the pattern already used
  elsewhere in `api.py`.

## [2.3.2] - 2026-08-17

### Fixed

- **`dump_frames`**: silently swapped red and blue on every frame it wrote —
  an internal `RGB2BGR` conversion treated the input as RGB while every other
  part of video-helper (including `extract_frames`, which `dump_frames` is
  documented as the inverse of) uses BGR uint8. `dump_frames` now writes
  frames as-is, matching its documented contract and the OpenCV convention
  used throughout the library. `extract_optical_flow`'s `.mp4` visualization
  output (the only in-repo caller of `dump_frames`) is updated to match
  (`_flow_to_bgr`, was `_flow_to_rgb`) so its rendered colors are unaffected.
- **`[faces]` extra**: dropped the dead `onnxruntime` dependency — nothing in
  `video_helper.faces` ever imported it. YuNet detection and SFace
  recognition load their `.onnx` weight files through OpenCV's own bundled
  DNN wrappers (`cv2.FaceDetectorYN`, `cv2.FaceRecognizerSF`), and the
  accurate ASD engine (`LightASD`) runs entirely in PyTorch. Also fixed
  docstrings in `faces/__init__.py`, `faces/asd.py`, and
  `scripts/seed_model_mirror.py` that incorrectly claimed the ASD engine ran
  "through ONNX Runtime" (it never did) and that the seeding script should
  produce a `light_asd.onnx` file (the runtime looks for `light_asd.pth`).
- **`compress` CLI/API surfaces**: `compress_video`'s `vcodec="copy"` remux
  escape hatch (no re-encode) was a real, working library feature but
  unreachable from either CLI — both `--vcodec` choices lists only allowed
  `libx265`/`libx264`. The FastAPI `/compress` route accepted `copy` but
  silently accepted *any* string, forwarding invalid values straight to
  ffmpeg instead of a clean 400. Added `"copy"` to both CLI choice lists,
  added the same 400 validation `/extract-flow` already had for
  `output_format`, and documented `vcodec="copy"` in `compress_video`'s
  docstring and the README/LISEZMOI reference tables.
- **`extract-flow` API surface**: `method`, `dis_preset`, and `raft_variant`
  were unconstrained on `POST /extract-flow` (plain `str = Form(...)`)
  though both CLIs already restrict them via `choices=`. Bad values still
  failed correctly (the library itself validates and raises `ValueError`,
  mapped to a 400), but with a generic wrapped message and no OpenAPI enum
  documented for the field. Added the same explicit `if x not in (...):
  raise HTTPException(400, ...)` pattern already used for `output_format`
  and `compress`'s `vcodec`, for a clean, schema-visible error on all three
  fields.
- **`/concat` API route**: clobbered spooled uploads that shared the same
  extension. `_spool()` always wrote to a fixed `upload<ext>` path;
  `concat()` called it once per file then renamed, so a later file with the
  same extension overwrote an earlier one on disk before its own rename
  ever ran. Each upload now writes directly to its position-derived name,
  matching the pattern `/overlay` and `/mux-audio` already use for their
  second upload.
- **`active_speaker_map`'s docstring contradicted its own return contract**:
  it claimed uncertain clusters (margin *and* coverage below threshold) are
  omitted, but the finalize step only ever re-checks coverage; a cluster
  with a lower margin but sufficient coverage is intentionally still
  returned, with its real margin exposed as a caller-facing certainty
  signal rather than an internal filter. Docstring now states the actual,
  intentional behavior; the code was already correct.

### Documentation

- Glossed dense optical flow for a first-time reader in `README.md` /
  `LISEZMOI.md` and `flow.py`'s module docstring; punctuation-dash cleanup
  across the docs and every touched module's opening docstring.

## [2.3.1] - 2026-08-15

### Fixed

- **Packaging**: `pyproject.toml`'s `description` (PyPI `summary` metadata)
  exceeded PyPI's 512-character limit, which rejected the upload outright.
  Trimmed to the same content, more concisely worded.

## [2.3.0] - 2026-08-15

### Added

- **`iter_frame_optical_flow`**: optional generator that wraps any `(H, W, 3)` BGR
  frame iterator — `extract_frames` output, or a live source such as
  `capture_helper.iter_camera_frames`, sharing the same contract — and
  re-yields `(H, W, 5)` float32 arrays (frame + `vx`/`vy` dense flow vs. the
  previous frame), or `(H, W, 3)` (grayscale intensity + flow) with the new
  `grayscale=True`. Three backends: `"dis"` (default) and `"farneback"` need
  no new dependency (opencv-python is already core); `"raft"` is a deep
  RAFT network via torchvision, gated behind the new `[flow]` extra.
- **`extract_optical_flow`**: file-level convenience wrapper (`extract_frames`
  → `iter_frame_optical_flow` → write) with full CLI/API/MCP parity, matching every
  other operation in the suite — `video-helper extract-flow` /
  `video-helper-click extract-flow`, `POST /extract-flow` (auto-published as
  an MCP tool via `fastapi-mcp`, no extra wiring needed). Output kind is
  inferred from the output path's extension: `.npy` (raw `(T, H, W, 2)`
  float32 flow array) or anything else (default `.mp4`, an HSV-color-wheel
  visualization video).
- **`resize_flow`**: resizes a dense-optical-flow field via wavelet
  decomposition (`PyWavelets`, part of the `[flow]` extra) instead of plain
  bilinear/bicubic interpolation, specifically to avoid smearing motion
  discontinuities across a resize, plus correctly rescaling flow *magnitude*
  by the same factor as the spatial resize (a common silent correctness bug
  in naive flow-resizing code). Wired into `iter_frame_optical_flow` and
  `extract_optical_flow` (and their CLI/API surfaces) as an optional
  `output_width`/`output_height` pair.

### Security

- **The HTTP API leaked a temp directory (including the uploaded video) on
  every failed request** to any of the 11 action routes (`/convert`,
  `/compress`, `/chunk`, `/black`, `/image-loop`, `/concat`, `/overlay`,
  `/extract-audio`, `/mux-audio`, `/burn-subs`, `/srt2vtt`): cleanup was
  only ever scheduled via `background.add_task(_cleanup, tmp)` on the
  success path, so a client sending deliberately-invalid input repeatedly
  could exhaust server disk — every failure left its whole temp dir behind
  forever. Fixed with a shared `_cleanup_on_error` context manager that
  reclaims the temp dir immediately on any exception, leaving the
  success-path background cleanup untouched.

### Fixed

- **CLI**: a library exception now prints one clean `Error: ...` line to
  stderr and exits 1, instead of a raw Python traceback, on both CLI
  twins. `video-helper-click`'s console-script entry point now points at a
  new `cli_click.main()` wrapper (was the bare `cli` group).
- **API**: every library exception collapsed into FastAPI's generic 500.
  `AssertionError`/`ValueError` (the library's own input-validation
  failures) now map to 400; anything else (`RuntimeError`, `ImportError`,
  an `ffmpeg.Error`) maps to 502.
- **Tests**: `test_compress_video_rejects_infeasible_target_size` asserted
  stale behavior — `compress_video` was intentionally changed to clamp to
  the floor bitrate with a warning instead of raising (see its own
  `min_video_bitrate_kbps` docstring), but the test still expected an
  `AssertionError`. Updated to assert the actual, intended behavior.

## [2.2.0] - 2026-08-13

### Added

- **`compress_video`**: two-pass ffmpeg encode that solves for the video
  bitrate needed to hit a target file size (HEVC/`libx265` by default,
  tagged `hvc1` for QuickTime/Apple compatibility, `+faststart`). Ships
  with full CLI (`video-helper compress` / `video-helper-click compress`),
  API (`POST /compress`), and GUI parity, matching every other operation
  in the suite.
- `extract_frames`'s `output_width` / `output_height` / `pad_color`
  parameters (previously library-only) are now also exposed on the CLI
  `extract-frames` subcommand and the `/extract-frames` API endpoint.

### Fixed

- PyAV decoder deadlock risk in `_extract_via_pyav`.
- `pad_color='transparent'` error message hardcoded a stale version string.

### Changed

- Added a conda `environment.yaml`; the Dockerfile now installs
  `requirements.txt` as its own cached layer.
- `requirements-dev.txt` is now derived from `pyproject.toml`'s `[dev]`
  extra instead of maintained by hand.

## [2.1.1] - 2026-08-09

### Fixed

- **`video_converter` failed on an extensionless output path** (ffmpeg
  cannot infer a muxer without one); now defaults the container to mp4.

## [2.1.0] - 2026-08-08

### Added

- **MCP surface** (`video_helper.mcp`, `[mcp]` extra, entry point
  `video-helper-mcp`): exposes the existing FastAPI app as MCP tools via
  `fastapi-mcp`, mirroring the pattern already shipped in `standpoint` /
  `vocal-helper` / `md2star` / `os-helper`. Closes the CLI/API/MCP surface
  gap for video-helper flagged in `ai-helpers/.private/do.md` §7.

## [2.0.1] - 2026-08-02

Documentation-only follow-up. The install commands now point at PyPI
(`pip install video-helper`) instead of a pinned git tag, so the rendered PyPI
project page never drifts to an old version.

### Fixed

- README / LISEZMOI / EXAMPLES install commands no longer self-pin to a git tag
  (`@v1.8.0`); they use `pip install video-helper` (and the `[extra]` forms),
  which always resolves to the latest published release.

### Added

- `tests/test_readme_install_pin.py` guards against the stale git self-pin ever
  returning to any Markdown file.

## [2.0.0] - 2026-08-02

### Added

- **GPU/MPS acceleration for Light-ASD.** Active-speaker detection now auto-selects
  a discrete NVIDIA **CUDA** GPU as well as Apple-Silicon **MPS** (was MPS-only),
  falling back to CPU. `NH_ASD_DEVICE=cpu|cuda|mps|auto` overrides; an explicit but
  unavailable backend warns and auto-selects. The CPU-demote-on-forward-error guard
  is unchanged.

### Changed

- **Working-resolution cap for the whole faces pipeline.** Extracted frames are now
  downscaled to a reasonable max height (default 720, `NH_FACES_MAX_HEIGHT` to
  override), preserving aspect ratio and never upscaling, before face detection and
  the ASD mouth-crop pipeline. A 4K recording no longer forces YuNet and Light-ASD
  to chew through needlessly large frames; decode memory and detection/ASD compute
  drop sharply. Detection, tracking, ASD, recognition and the emitted crops all
  share the same reduced, self-consistent coordinate space, so results stay correct.
- Adopt the os-helper 2.0.0 foundation: pin `os-helper>=2.0.0,<3`. The face-model
  mirror already downloads through `osh.download_file`, now on the resumable,
  atomic, integrity-checked 2.x primitive. Major bump because the shared foundation
  crossed a major boundary.
- README / LISEZMOI use absolute github.com / raw.githubusercontent URLs so they
  render on PyPI. CI trimmed to a super-light single-Python blocking gate.

### Fixed

- The 1.9.0 CI was red (vendored Light-ASD code + un-formatted sources + a
  torch-only test). Now green: `_lightasd/` (vendored upstream) is excluded from
  ruff lint/format, the first-party sources are formatted ruff-clean, and the ASD
  device test carries a `torch` `importorskip` so it skips in the light CI env and
  runs locally where the `[faces]` extra is installed.

## [1.9.0] - 2026-08-02

### Added

- **`video_helper.faces` — face-anchored speaker-identity primitives** (install
  with the `[faces]` extra: `onnxruntime` + `scenedetect`; `opencv-python` is
  already core). Reusable, HuggingFace-free, ONNX-portable CV building blocks:
  - `FaceDetector` — YuNet detection + 5 landmarks (`cv2.FaceDetectorYN`).
  - `FaceRecognizer` — SFace 128-d embeddings (`cv2.FaceRecognizerSF`).
  - `track_faces` — IoU/ByteTrack-family tracking into `FaceTrack`s (pure NumPy).
  - `mouth_roi` — lip-centred ROI for the ASD visual stream.
  - **Active Speaker Detection** — `get_engine` / `active_speaker_map`: the
    accurate **LightASD** engine runs the real Light-ASD net (CVPR 2023) in
    PyTorch with an exact `python_speech_features` MFCC front-end (no fragile
    ONNX export), with a weights-free lip-motion proxy fallback. Model weights
    (YuNet / SFace / `light_asd.pth`) are fetched on first use from the shared
    `ai-helpers` model mirror.
  - `get_engine` — an `ASDEngine`: a zero-weight lip-motion proxy (always
    available) or `LightASD` via ONNX Runtime.
  - `active_speaker_map` — the **smart-sampling harness**: PySceneDetect shots +
    speaker-turns + a cheap face census pick a small clip set, heavy ASD runs
    only there and grows until every speaker is covered with certainty.
  - `ensure_model` — sovereign model downloader: fetches from your own mirror
    (`AI_HELPERS_MODEL_BASE_URL`), falling back to OpenCV Zoo GitHub (Apache-2.0);
    never HuggingFace at runtime. `scripts/seed_model_mirror.py` seeds the mirror.

## [1.8.1] - 2026-08-01

### Removed

- **Agent skill dropped from the public repo.** Without an MCP surface,
  the Claude/OpenCode skill (`skills/`) no longer earns its keep as public
  distribution — moved to the gitignored `.private/skills/` (kept locally
  as reference, never published). `TRIGGERS.md` stays public; its
  skill-specific framing and dead `skills/` links are removed.

## [1.8.0] - 2026-08-01

### Removed

- **MCP surface dropped.** `fastapi-mcp`'s latest release (0.4.0) is
  incompatible with the latest `mcp` SDK (`Server.__init__()` signature
  mismatch), breaking CI with no available version pairing to pin around.
  Removed `video_helper/mcp.py`, the `video-helper-mcp` entry point, the
  `mcp` extra, and `fastapi-mcp` from `dev`. The library, both CLIs, the
  FastAPI HTTP surface, and the browser GUI are unaffected — video-helper
  now ships **four** surfaces instead of five. MINOR bump, matching how
  the `decord` backend removal was versioned in 1.4.0.

## [1.7.0] - 2026-07-20

### Added

- **Minimal browser GUI ("video bench")** served by the FastAPI app at
  `GET /gui`, with `GET /` redirecting to it. Drop a clip, pick one of
  the fourteen operations, run it against the existing HTTP endpoints,
  preview input vs output in an in-browser `<video>` / `<img>` /
  `<audio>` player (JSON for the read-only probes), and download the
  result (single file, or a `.zip` for `extract-frames` / `srt2vtt`).
  Self-contained page (Tailwind via CDN + vanilla JS, no build step) in
  the new `video_helper/gui.py` module.
- **Agent skill** (`skills/video-helper/`): a Claude Skill and OpenCode
  skill (`SKILL.md` + `references/{cli-reference,surfaces,triggers}.md`
  + `skills/README.md`) so an agent can discover and drive video-helper
  without a terminal.
- Repo-root **`TRIGGERS.md`** — exhaustive, auditable catalogue of the
  natural-language phrasings, commands, functions, and file types that
  should invoke each operation; referenced from README and LISEZMOI.
- **Local-first privacy badge** and a **The Promise / La promesse**
  section in README / LISEZMOI.

### Changed

- The FastAPI `version` field is now read from installed package
  metadata (`importlib.metadata`) instead of a hard-coded string, which
  had drifted to `1.6.2`; it now always matches `pyproject.toml`.
- README / LISEZMOI "Multi-surface exposure" now documents the shipped
  `/gui` bench (previously only referenced the GUI.md design roadmap).

### Notes

- Public library API is unchanged and fully backward-compatible — no
  function in `video_helper.__all__` was touched (youtube-helper's
  dependency on these names is unaffected). All changes are additive.

## [1.6.5] - 2026-07-15

### Documentation

- Harmonize README/LISEZMOI to the AI Helpers common structure (single
  H1, PyPI + source install paths, refreshed pins to v1.6.5); no code
  changes.

## [1.6.4] - 2026-07-14

### Fixed
- Replace references to the archived `yt-helper` project with
  `youtube-helper` (the extract-frames auth-headers hint and EXAMPLES.md).

## [1.6.3] - 2026-07-14

### Maintenance

- Apply the project coding standards across the package and `tests/`:
  Numpy-style docstrings on every function/class (including private and
  nested helpers), full type annotations with `from __future__ import
  annotations`, and comment density raised above the floor in every
  module. No public API or behavior changes.
- Route library logging through the os-helper logging surface
  (`osh.info/warning/error`) and adopt os-helper path/file utilities
  more widely; pin `os-helper>=1.5.0`.
- Refresh the project logo asset.

## [1.6.2] - 2026-07-08

### Documentation

- Cross-platform Install prerequisites (macOS / Ubuntu / Windows).

## [1.6.1] - 2026-07-07

## [1.5.2] - 2026-06-29

### Added

- `is_valid_video_file(url)` short-circuits to `True` for `http://` /
  `https://` URLs — the only way to validate a remote URL is to spend
  bandwidth fetching it, and ffmpeg surfaces a clear error downstream
  if the URL is bad. Lets yt-dlp-resolved direct URLs (e.g. from
  `youtube_helper.pick_video_stream`) pass through.
- `video_dimensions(...)` accepts a new optional `http_headers` kwarg.
  When the input is a URL, the headers are forwarded to `ffprobe` via
  `-headers` so authenticated streams (YouTube live, members-only,
  age-gated) probe correctly.
- `extract_frames(...)` now passes its `http_headers` argument through
  to the internal `video_dimensions(...)` probe so URL inputs no
  longer 403 on the metadata round-trip before decoding begins.

### Tests

- `tests/test_url_support.py` — 6 unit tests for the URL short-circuit
  and the new `http_headers` parameter. Network-free (the URL paths are
  exercised through behaviour assertions; no actual ffprobe call is
  made against the internet).

## [1.5.1] - 2026-06-29

### Changed

- Establish suite-wide Python coding-style mandate in `CONTRIBUTING.md`:
  numpy-style docstrings on every function and class, module-level
  docstring header (with usage example + author), full type annotations,
  generous explanatory comments.
- `EXAMPLES.md` cookbook present at the repo root and linked from
  README + LISEZMOI.
- `print(...)` in docs (EXAMPLES.md / README / LISEZMOI) is followed by
  a `#`-comment showing the expected output (doctest / REPL style);
  library `.py` code uses `osh.info` / `osh.warning` / `osh.error`
  instead of bare `print`.
- Every `brew install <pkg>` mention is paired with a brew.sh hint when
  not already obvious from context.
- `.gitignore` updated to drop accidental `*config.json` commits while
  keeping `*config.json.example` templates tracked.

## [1.5.1] - 2026-06-29

### Changed

- Convert `pyproject.toml` from `[tool.poetry]` to PEP 621 `[project]`;
  switch build-backend to `setuptools`.
- Drop `setup.py`, `requirements.txt`, `environment.yml`, `poetry.lock`.
- Expand `[project.optional-dependencies]`: `pyav` / `torch` / `pil`
  / `all` / `dev`.
- Add GitHub Actions CI.

## [1.5.0] - 2026-06-28

### Added

- `extract_frames(http_headers=...)`: pass arbitrary HTTP headers
  (User-Agent, Referer, Cookie, etc.) to PyAV / ffmpeg-pipe backends.
- `extract_frames(output_width=, output_height=, pad_color="black")`:
  exact output size with aspect-preserving padding (cv2.resize +
  cv2.copyMakeBorder). Named colors + `#RRGGBB`; transparent raises.

## [1.4.1] - 2026-06-28

### Added

- `destination="numpy" | "torch" | "pil"` conventions documented per
  framework (numpy=BGR HWC/NHWC; torch=RGB CHW/NCHW/CTHW; PIL size=W,H).
- `layout="image" | "video"` parameter for batched yields.

## [1.4.0] - 2026-06-28

### Added

- `extract_frames` multi-backend dispatcher: VidGear / PyAV /
  ffmpeg-pipe. Pattern detection (stabilize / sequential / random)
  → automatic backend choice.

### Removed

- `decord` backend after benchmarks showed it loses to PyAV (~30%)
  on its claimed sparse-access sweet spot.

## [1.3.0] - 2026-06-28

### Added

- Pipeline tests and `EXAMPLES.md`.

### Changed

- Docstring cleanup.

## [1.2.0] - 2026-06-27

Internal version bump.

## [1.1.0] - 2026-06-23

### Changed

- Bump `os-helper` pin to v1.1.0; add Python 3.13 support.

## [1.0.0] - 2026-05-22

First tagged release.
