# video-helper — trigger catalogue

The exhaustive catalogue of what `video-helper` can do and the natural-language
phrasings, commands, functions and file types that should invoke it. It exists
twice, identical: `TRIGGERS.md` at the repo root for people,
`skills/video-helper/references/triggers.md` for agents;
`scripts/check_triggers.py` fails when the two drift apart. The `description:`
in the skill's `SKILL.md` is what a host model actually sees and is capped at
1024 characters; this file carries the full list.

`video-helper` transforms video **files** (and reads/burns subtitle files). It
is local-first and ffmpeg-backed. It does **not** transcribe, download or
colour-grade, and the only models it runs on frames are its own optical flow
(RAFT, `[flow]`) and face-anchored speaker identity (`[faces]`).

## The operations → how to invoke

| Intent | CLI | Library | API |
|--------|-----|---------|-----|
| Validate a video (ext + ffprobe) | `video-helper validate` | `is_valid_video_file` | `POST /validate` |
| Probe dimensions / duration / fps | `video-helper dimensions` | `video_dimensions` | `POST /dimensions` |
| Duration in seconds | `video-helper duration` | `video_duration` | `POST /duration` |
| Re-encode / resize / drop audio | `video-helper convert` | `video_converter` | `POST /convert` |
| Extract a `[start, end]` slice | `video-helper chunk` | `extract_video_chunk` | `POST /chunk` |
| Synthesize a solid-black clip | `video-helper black` | `black_video` | `POST /black` |
| Two-pass compress to a target file size | `video-helper compress` | `compress_video` | `POST /compress` |
| HEVC re-encode kept only if lighter and faithful (VMAF) | `video-helper shrink` | `shrink_video` | `POST /shrink` |
| Loop a still image into a clip | `video-helper image-loop` | `image_loop_to_video` | `POST /image-loop` |
| Concatenate clips head-to-tail | `video-helper concat` | `concat_videos` | `POST /concat` |
| Frames or timed stills → video | `video-helper images-to-video` | `images_to_video` | `POST /images-to-video` |
| Slideshow: cross-fades, slow zoom, narration, timed overlays | `video-helper slideshow` | `slideshow` | `POST /slideshow` |
| Stack videos / stills top to bottom or side by side | library only | `stack_videos` | library only |
| Mix several audio tracks, each at its own time | library only | `mix_audio_tracks` | library only |
| Overlay a still image (watermark) | `video-helper overlay` | `overlay_image` | `POST /overlay` |
| Rip the audio track | `video-helper extract-audio` | `extract_audio_track` | `POST /extract-audio` |
| Mux a new audio track on | `video-helper mux-audio` | `mux_audio_video` | `POST /mux-audio` |
| Burn subtitles into frames | `video-helper burn-subs` | `burn_subtitles` | `POST /burn-subs` |
| SRT → WebVTT (+ CSS) | `video-helper srt2vtt` | `srt2vtt` | `POST /srt2vtt` |
| WebVTT → SRT | `video-helper vtt2srt` | `vtt2srt` | `POST /vtt2srt` |
| Write cues as WebVTT or SRT | — | `write` / `write_vtt` / `write_srt` | — |
| Read a WebVTT or SRT into cues | — | `parse` | — |
| Split prose into sentences | `video-helper split-sentences` | `split_sentences` | `POST /split-sentences` |
| Extract frames as images | `video-helper extract-frames` | `extract_frames` | `POST /extract-frames` |
| Dense optical flow (video or `.npy`) | `video-helper extract-flow` | `extract_optical_flow` / `iter_frame_optical_flow` | `POST /extract-flow` |
| Match a diarized voice to an on-screen face | — | `video_helper.faces.active_speaker_map` | — |

Every operation above with an HTTP route, except `images-to-video`, `slideshow`, `vtt2srt` and
`split-sentences`, is also reachable through the browser GUI at `GET /gui`. The
HTTP API and the GUI need the `[api]` extra; `video-helper-mcp` (the `[mcp]`
extra) serves the same app with the MCP endpoint at `/mcp`, bound to `--host` /
`--port` or `VIDEO_HELPER_HOST` / `VIDEO_HELPER_PORT` (default
`127.0.0.1:8000`).

## Natural-language phrasings that should fire

- **Convert**: "convert this mov to mp4", "resize to 720p", "strip the audio",
  "re-encode / transcode", "change the frame rate".
- **Chunk**: "cut from 10s to 20s", "keep the first minute", "trim / crop".
- **Black**: "make a black / blank clip", "generate a filler / spacer video".
- **Compress**: "shrink this video", "get it under 100 MB", "compress for
  upload / attachment / embedding", "reduce file size".
- **Shrink**: "make it smaller without losing quality", "re-encode to HEVC /
  H.265 if it is worth it", "free disk space on my video library", "VMAF",
  "is this file over-encoded".
- **Image-loop**: "turn this image into a video", "loop this still", "title card".
- **Concat**: "merge / join / stitch these clips", "combine into one".
- **Overlay**: "watermark a logo", "add a badge in the corner".
- **Extract-audio / mux-audio**: "rip the audio", "attach / replace the audio track".
- **Burn-subs / srt2vtt / vtt2srt**: "hardcode the subtitles", "SRT to
  WebVTT", "WebVTT to SRT", "convert the captions", "YouTube wants an SRT".
- **Subtitle authoring**: "write a caption file", "write these cues as SRT",
  "read this VTT", "split this into sentences", "one sentence per caption".
- **Extract-frames**: "sample frames as images", "one frame every N", "keyframes".
- **Extract-flow**: "optical flow", "motion between frames", "flow field as .npy".
- **Faces**: "which face is speaking", "active speaker detection", "match the
  diarized voices to the faces on screen".
- **Probe**: "how long is this", "what resolution / fps", "is this a valid video".
- **Surfaces**: "run the video API server", "expose video-helper over MCP",
  "open the video GUI", "install video-helper".

## File types it accepts

- **Video**: `.mp4 .mkv .mov .webm .avi .m4v .mpeg .mpg .ts .3gp .ogv .flv …`
  (and `http(s)://` URLs for `validate` / `dimensions` / `extract-frames` /
  `extract-flow`).
- **Subtitles**: `.srt .vtt` for `srt2vtt` / `vtt2srt` / `parse`; `.srt .vtt .ass .ssa`
  for `burn-subs`.
- **Stills**: `.png .jpg .jpeg .webp` (for `image-loop` / `overlay`).

## When NOT to use video-helper (SKIP)

- Transcription / caption generation from audio / speech-to-text → use
  `vocal-helper` / a whisper skill (video-helper burns/converts subtitle FILES).
- Downloading a video from YouTube or a URL → use `youtube-helper`.
- NLE / DAW timeline editing, colour grading, keyframed effects, motion graphics.
- Deep-learning inference on frames (classify / detect / track objects):
  video-helper extracts the frames, it does not run such models.
- Audio-only editing with no video in play → use `audio-helper`.

## See also

- the repo's `README.md`: features, install, quick start.
- the repo's `EXAMPLES.md`: runnable recipes.
- the repo's `GUI.md`: the shipped minimal `/gui` bench and the roadmap for a
  richer Recipe-Canvas product.
- the repo's `LANDSCAPE.md`: how video-helper compares with moviepy, PyAV,
  torchvision.io, VidGear, OpenCV, and friends.
