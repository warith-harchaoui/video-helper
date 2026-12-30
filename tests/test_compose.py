"""Montage from stills: images_to_video, slideshow, stack_videos, mix_audio_tracks.

Plus the options added to the single-input writers for the same scripts:
``overlay_image(start=, end=)``, ``mux_audio_video(delay=)`` and ``crf`` /
``preset`` on the encoders.

Every fixture is made by ffmpeg in ``tmp_path``: solid-colour PNGs from the
``color`` source and a sine tone from ``sine``. Results are checked by
reading them back: duration within one frame, size, frame rate, audio
track, plus the colour of sampled frames before, during and after a fade or
inside and outside an overlay's window. Paths carry an apostrophe, a space,
an accent and an emoji, since the concat manifest is where that breaks.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import os_helper as osh
import pytest

import video_helper as vh
from video_helper.compose import (
    AudioTrack,
    _atempo_chain,
    _check_seconds,
    _enable_expression,
    _is_still,
    _manifest_path_line,
    concat_manifest,
)

osh.verbosity(0)

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")

# A path fragment holding every character that has broken a manifest before.
_HARD = "l'été 🎬 x"

RED, GREEN, BLUE, WHITE = (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 255)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _png(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (64, 48)) -> str:
    """Write a solid-colour PNG with ffmpeg and return its path as text."""
    hexa = "0x{:02x}{:02x}{:02x}".format(*color)
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
         f"color=c={hexa}:s={size[0]}x{size[1]}", "-frames:v", "1", str(path)],
        check=True,
    )
    return str(path)


def _tone(path: Path, seconds: float) -> str:
    """Write a 440 Hz mono tone of ``seconds`` with ffmpeg."""
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
         f"sine=frequency=440:duration={seconds}", str(path)],
        check=True,
    )
    return str(path)


def _rgb_at(video: str, t: float, box: tuple[int, int, int, int] | None = None) -> np.ndarray:
    """Mean RGB of the frame shown at ``t`` seconds, over ``box`` = (x, y, w, h)."""
    dims = vh.video_dimensions(video)
    w, h = dims["width"], dims["height"]
    raw = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-i", video, "-ss", f"{t:.3f}", "-frames:v", "1",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True,
    ).stdout
    frame = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3).astype(float)
    if box is not None:
        x, y, bw, bh = box
        frame = frame[y : y + bh, x : x + bw]
    return frame.reshape(-1, 3).mean(axis=0)


def _close(rgb: np.ndarray, color: tuple[int, int, int], tol: float = 40) -> bool:
    """Whether a sampled colour is within ``tol`` of ``color`` on every channel."""
    return bool(np.all(np.abs(rgb - np.array(color)) < tol))


def _peak_db(media: str, start: float, end: float) -> float:
    """Loudest sample, in dBFS, of the audio between ``start`` and ``end``."""
    out = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", media, "-vn", "-af",
         f"atrim={start}:{end},volumedetect", "-f", "null", "-"],
        capture_output=True, text=True, check=True,
    ).stderr
    for line in out.splitlines():
        if "max_volume" in line:
            return float(line.split("max_volume:")[1].split()[0])
    return float("-inf")  # no samples at all: as silent as it gets


def _codecs(video: str) -> dict[str, str]:
    """Map codec_type to ``codec_name:pix_fmt`` for every stream of ``video``."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,codec_name,pix_fmt",
         "-of", "csv=p=0", video],
        capture_output=True, text=True, check=True,
    ).stdout
    found = {}
    for line in out.strip().splitlines():
        parts = line.split(",")
        found[parts[-1] if parts[-1] in ("video", "audio") else parts[1]] = line
    return found


def _faststart(video: str) -> bool:
    """Whether the moov atom comes before mdat (``+faststart`` was applied)."""
    data = Path(video).read_bytes()
    return 0 <= data.find(b"moov") < data.find(b"mdat")


FRAME = 1 / 30  # one frame at the default rate: the tolerance on durations


# ---------------------------------------------------------------------------
# Pure helpers (no ffmpeg)
# ---------------------------------------------------------------------------


def test_manifest_quotes_paths_and_repeats_the_last_still() -> None:
    text = concat_manifest([("/a/l'été 🎬.png", 0.7), ("/b c.png", 1.3)])
    assert text.splitlines() == [
        r"file '/a/l'\''été 🎬.png'",
        "duration 0.700000",
        "file '/b c.png'",
        "duration 1.300000",
        "file '/b c.png'",
    ]


def test_manifest_refuses_a_newline_in_a_path() -> None:
    with pytest.raises(ValueError, match="newline"):
        _manifest_path_line("/a\nb.png")


def test_enable_expression_and_seconds_checks() -> None:
    assert _enable_expression(1, 2.5) == "between(t,1.000,2.500)"
    assert _enable_expression(1, None) == "gte(t,1.000)"
    assert _enable_expression(None, 2) == "lte(t,2.000)"
    assert _enable_expression(None, None) is None
    with pytest.raises(ValueError, match="after its start"):
        _enable_expression(3, 2)
    assert _check_seconds(0, "delay", allow_zero=True) == 0.0
    for bad in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            _check_seconds(bad, "slide 1")


def test_atempo_chain_stays_within_ffmpeg_range() -> None:
    import ffmpeg

    args = " ".join(ffmpeg.get_args(_atempo_chain(ffmpeg.input("a.wav").audio, 5.0).output("o.wav")))
    # 5 = 2 * 2 * 1.25: three instances, none outside [0.5, 2].
    assert args.count("atempo") == 3 and "atempo=1.25" in args
    assert "atempo" not in " ".join(
        ffmpeg.get_args(_atempo_chain(ffmpeg.input("a.wav").audio, 1.0).output("o.wav"))
    )
    with pytest.raises(ValueError):
        _atempo_chain(ffmpeg.input("a.wav").audio, 0)
    assert _is_still("x.PNG") and _is_still("y.jpeg") and not _is_still("z.mp4")


# ---------------------------------------------------------------------------
# images_to_video
# ---------------------------------------------------------------------------


@needs_ffmpeg
def test_images_to_video_from_a_pattern_resampled_with_audio(tmp_path: Path) -> None:
    # 24 frames drawn at 24 fps, delivered at 30 fps with a tone, cut at 0.9 s.
    frames = tmp_path / _HARD
    for i in range(24):
        _png(frames / f"f{i:04d}.png", RED if i < 12 else BLUE)
    out = str(tmp_path / "pattern.mp4")
    vh.images_to_video(str(frames / "f%04d.png"), out, frame_rate=24, output_frame_rate=30,
                       audio=_tone(tmp_path / "tone.wav", 2), duration=0.9)
    dims = vh.video_dimensions(out)
    assert (dims["width"], dims["height"], dims["frame_rate"]) == (64, 48, 30.0)
    assert dims["has_sound"] and abs(dims["duration"] - 0.9) <= FRAME
    assert _close(_rgb_at(out, 0.2), RED) and _close(_rgb_at(out, 0.7), BLUE)
    assert "h264" in _codecs(out)["video"] and "yuv420p" in _codecs(out)["video"]
    assert "aac" in _codecs(out)["audio"] and _faststart(out)


@needs_ffmpeg
def test_images_to_video_from_timed_stills_with_hard_paths(tmp_path: Path) -> None:
    # Non-integer durations, every awkward character in the folder name.
    folder = tmp_path / _HARD
    stills = [(_png(folder / "rouge.png", RED), 0.7), (_png(folder / "bleu.png", BLUE), 1.3)]
    out = str(folder / "sortie é.mp4")
    vh.images_to_video(stills, out)
    dims = vh.video_dimensions(out)
    assert abs(dims["duration"] - 2.0) <= FRAME and dims["frame_rate"] == 30.0
    assert not dims["has_sound"]
    assert _close(_rgb_at(out, 0.3), RED) and _close(_rgb_at(out, 1.5), BLUE)
    assert _close(_rgb_at(out, 1.95), BLUE)  # the last still lasts its full 1.3 s


@needs_ffmpeg
def test_images_to_video_refuses_bad_input(tmp_path: Path) -> None:
    out = str(tmp_path / "x.mp4")
    with pytest.raises(ValueError, match="empty"):
        vh.images_to_video([], out)
    with pytest.raises(FileNotFoundError, match="image 2 not found"):
        vh.images_to_video([(_png(tmp_path / "a.png", RED), 1), (str(tmp_path / "nope.png"), 1)], out)
    with pytest.raises(ValueError, match="not a frame pattern"):
        vh.images_to_video(str(tmp_path / "a.png"), out)
    with pytest.raises(FileNotFoundError, match="no frame found"):
        vh.images_to_video(str(tmp_path / "missing%04d.png"), out)
    with pytest.raises(ValueError, match="> 0"):
        vh.images_to_video([(str(tmp_path / "a.png"), 0)], out)


# ---------------------------------------------------------------------------
# slideshow
# ---------------------------------------------------------------------------


@needs_ffmpeg
def test_slideshow_fades_zooms_delays_narration_and_times_overlays(tmp_path: Path) -> None:
    # The landscape case: xfade, slow zoom, narration delayed then padded, -t total.
    folder = tmp_path / _HARD
    slides = [
        (_png(folder / "1.png", RED, (128, 96)), 1.25),
        (_png(folder / "2.png", GREEN, (128, 96)), 1.5),
        (_png(folder / "3.png", BLUE, (128, 96)), 1.1),
    ]
    badge = _png(folder / "badge 'x'.png", WHITE, (16, 16))
    out = str(folder / "show.mp4")
    total = vh.slideshow(
        slides, out, transition_duration=0.4, zoom=0.04, size=(64, 48),
        audio=_tone(tmp_path / "voice.wav", 1.5), audio_delay=0.5,
        overlays=[(badge, 0.3, 0.8, 0, 0)],
    )
    assert total == pytest.approx(3.85)
    dims = vh.video_dimensions(out)
    assert (dims["width"], dims["height"], dims["frame_rate"]) == (64, 48, 30.0)
    assert dims["has_sound"] and abs(dims["duration"] - 3.85) <= FRAME

    centre = (24, 18, 16, 12)
    # Before, during and after the first fade (it runs from 1.25 to 1.65 s).
    assert _close(_rgb_at(out, 1.0, centre), RED)
    mid = _rgb_at(out, 1.45, centre)
    assert 60 < mid[0] < 200 and 60 < mid[1] < 200  # half red, half green
    assert _close(_rgb_at(out, 2.2, centre), GREEN)
    # The second fade starts at 2.75 s; slide 3 is alone after 3.15 s.
    assert _close(_rgb_at(out, 3.5, centre), BLUE)
    # The overlay is drawn inside its window only.
    corner = (2, 2, 10, 10)
    assert _close(_rgb_at(out, 0.5, corner), WHITE)
    assert _close(_rgb_at(out, 1.0, corner), RED)
    # Narration: silent during the delay, loud after it, silent once it ran out.
    assert _peak_db(out, 0.0, 0.45) < -60
    assert _peak_db(out, 0.6, 1.5) > -20
    assert _peak_db(out, 2.2, 3.8) < -60
    assert "aac" in _codecs(out)["audio"] and _faststart(out)


@needs_ffmpeg
def test_slideshow_portrait_overlays_without_zoom_and_past_the_end(tmp_path: Path) -> None:
    # The portrait case: no zoom, native size, captions limited by enable=between.
    slides = [(_png(tmp_path / "a.png", RED), 0.8), (_png(tmp_path / "b.png", BLUE), 1.2)]
    caption = _png(tmp_path / "cap.png", WHITE, (64, 8))
    out = str(tmp_path / "portrait.mp4")
    # The second caption runs well past the end of the video.
    total = vh.slideshow(slides, out, transition_duration=0.3,
                         overlays=[(caption, 0.1, 0.5, 0, 40), (caption, 1.5, 99, 0, 0)])
    assert total == pytest.approx(2.0)
    dims = vh.video_dimensions(out)
    assert (dims["width"], dims["height"]) == (64, 48) and abs(dims["duration"] - 2.0) <= FRAME
    assert not dims["has_sound"]
    band, top = (0, 40, 64, 8), (0, 0, 64, 8)
    assert _close(_rgb_at(out, 0.3, band), WHITE) and _close(_rgb_at(out, 0.7, band), RED)
    assert _close(_rgb_at(out, 1.2, top), BLUE) and _close(_rgb_at(out, 1.9, top), WHITE)


@needs_ffmpeg
def test_slideshow_single_slide_and_hard_cuts(tmp_path: Path) -> None:
    one = str(tmp_path / "one.mp4")
    assert vh.slideshow([(_png(tmp_path / "a.png", GREEN), 1.37)], one, zoom=0.04) == 1.37
    assert abs(vh.video_duration(one) - 1.37) <= FRAME
    cut = str(tmp_path / "cut.mp4")
    slides = [(str(tmp_path / "a.png"), 0.5), (_png(tmp_path / "b.png", BLUE), 0.5)]
    vh.slideshow(slides, cut, transition=None, transition_duration=5)
    assert abs(vh.video_duration(cut) - 1.0) <= FRAME
    assert _close(_rgb_at(cut, 0.45), GREEN) and _close(_rgb_at(cut, 0.55), BLUE)


@needs_ffmpeg
def test_slideshow_refuses_bad_input(tmp_path: Path) -> None:
    out = str(tmp_path / "x.mp4")
    a = _png(tmp_path / "a.png", RED)
    with pytest.raises(ValueError, match="empty"):
        vh.slideshow([], out)
    with pytest.raises(FileNotFoundError, match="slide 2 not found"):
        vh.slideshow([(a, 1), (str(tmp_path / "gone.png"), 1)], out)
    with pytest.raises(ValueError, match="longer than slide 2"):
        vh.slideshow([(a, 2), (a, 0.4)], out, transition_duration=0.5)
    with pytest.raises(ValueError, match="different sizes"):
        vh.slideshow([(a, 1), (_png(tmp_path / "big.png", RED, (80, 60)), 1)], out)
    with pytest.raises(ValueError, match="after its start"):
        vh.slideshow([(a, 1)], out, overlays=[(a, 0.5, 0.2, 0, 0)])
    with pytest.raises(FileNotFoundError, match="overlay 1 not found"):
        vh.slideshow([(a, 1)], out, overlays=[(str(tmp_path / "no.png"), 0, 1, 0, 0)])
    assert not Path(out).exists()


# ---------------------------------------------------------------------------
# stack_videos and mix_audio_tracks
# ---------------------------------------------------------------------------


@needs_ffmpeg
def test_stack_videos_header_slides_captions_footer(tmp_path: Path) -> None:
    # The X layout: a band on top, timed slides, timed captions, a still footer.
    folder = tmp_path / _HARD
    header = _png(folder / "head.png", WHITE, (64, 16))
    slides = [(_png(folder / "s1.png", RED), 0.6), (_png(folder / "s2.png", BLUE), 0.9)]
    captions = [(_png(folder / "c1.png", GREEN, (64, 8)), 1.0)]
    footer = _png(folder / "foot.png", (0, 0, 0), (64, 16))
    out = str(folder / "stack.mp4")
    total = vh.stack_videos([header, slides, captions, footer], out,
                            audio=_tone(tmp_path / "t.wav", 3), duration=1.8)
    assert total == 1.8
    dims = vh.video_dimensions(out)
    assert (dims["width"], dims["height"], dims["frame_rate"]) == (64, 88, 30.0)
    assert dims["has_sound"] and abs(dims["duration"] - 1.8) <= FRAME
    assert _close(_rgb_at(out, 0.3, (0, 0, 64, 16)), WHITE)
    assert _close(_rgb_at(out, 0.3, (0, 20, 64, 40)), RED)
    # After 1.5 s the slide list is over: its last frame holds.
    assert _close(_rgb_at(out, 1.7, (0, 20, 64, 40)), BLUE)
    assert _close(_rgb_at(out, 1.7, (0, 66, 64, 6)), GREEN)
    assert _close(_rgb_at(out, 1.7, (0, 74, 64, 14)), (0, 0, 0))
    # Default duration: the longest timed part.
    auto = str(tmp_path / "auto.mp4")
    assert vh.stack_videos([slides, footer], auto, axis="vertical") == pytest.approx(1.5)


@needs_ffmpeg
def test_stack_videos_refuses_bad_input(tmp_path: Path) -> None:
    out = str(tmp_path / "x.mp4")
    a = _png(tmp_path / "a.png", RED)
    with pytest.raises(ValueError, match="at least two"):
        vh.stack_videos([a], out, duration=1)
    with pytest.raises(ValueError, match="axis"):
        vh.stack_videos([a, a], out, axis="diagonal", duration=1)
    with pytest.raises(ValueError, match="every part is a still"):
        vh.stack_videos([a, a], out)
    with pytest.raises(ValueError, match="widths"):
        vh.stack_videos([a, _png(tmp_path / "w.png", RED, (80, 48))], out, duration=1)
    side = str(tmp_path / "side.mp4")
    vh.stack_videos([a, _png(tmp_path / "w.png", RED, (80, 48))], side, axis="horizontal",
                    duration=0.5)
    assert vh.video_dimensions(side)["width"] == 144


@needs_ffmpeg
def test_mix_audio_tracks_cuts_speeds_and_places_each_track(tmp_path: Path) -> None:
    tone = _tone(tmp_path / f"{_HARD}.wav", 2)
    out = str(tmp_path / "mix.wav")
    # Two excerpts of one file, the second sped up and placed at 2 s.
    vh.mix_audio_tracks(
        [AudioTrack(tone, delay=0.5, start=0, end=0.5),
         AudioTrack(tone, delay=2.0, start=0.5, end=1.5, tempo=2.0)],
        out, duration=3.0,
    )
    assert _peak_db(out, 0, 0.45) < -60
    assert _peak_db(out, 0.55, 0.95) > -20
    assert _peak_db(out, 1.05, 1.95) < -60
    assert _peak_db(out, 2.05, 2.45) > -20  # 1 s of source at double speed: 0.5 s
    assert _peak_db(out, 2.55, 3.0) < -60
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                            "-of", "csv=p=0", out], capture_output=True, text=True).stdout
    assert abs(float(probe) - 3.0) < 0.01
    # A bare path plays from 0; an empty list and a bad track are refused.
    single = str(tmp_path / "single.wav")
    vh.mix_audio_tracks([tone], single)
    assert _peak_db(single, 0, 0.5) > -20
    with pytest.raises(ValueError, match="empty"):
        vh.mix_audio_tracks([], out)
    with pytest.raises(ValueError, match="end"):
        vh.mix_audio_tracks([AudioTrack(tone, start=1, end=0.5)], out)
    with pytest.raises(FileNotFoundError):
        vh.mix_audio_tracks([str(tmp_path / "none.wav")], out)


# ---------------------------------------------------------------------------
# New options on the single-input writers
# ---------------------------------------------------------------------------


@needs_ffmpeg
def test_overlay_image_window_and_mux_delay(tmp_path: Path) -> None:
    base = str(tmp_path / "base.mp4")
    vh.image_loop_to_video(_png(tmp_path / "r.png", RED), 2.0, base)
    marked = str(tmp_path / f"{_HARD}.mp4")
    vh.overlay_image(base, _png(tmp_path / "w.png", WHITE, (16, 16)), marked, start=0.5, end=1.2)
    corner = (2, 2, 10, 10)
    assert _close(_rgb_at(marked, 0.2, corner), RED)
    assert _close(_rgb_at(marked, 0.8, corner), WHITE)
    assert _close(_rgb_at(marked, 1.6, corner), RED)

    muxed = str(tmp_path / "muxed.mp4")
    vh.mux_audio_video(marked, _tone(tmp_path / "t.wav", 0.8), muxed, delay=0.6)
    assert abs(vh.video_duration(muxed) - 2.0) <= FRAME
    assert _peak_db(muxed, 0, 0.55) < -60 and _peak_db(muxed, 0.7, 1.3) > -20
    assert _peak_db(muxed, 1.5, 2.0) < -60  # padded with silence to the video's end
    with pytest.raises(ValueError, match="re-encode"):
        vh.mux_audio_video(marked, str(tmp_path / "t.wav"), muxed, audio_codec="copy", delay=1)


@needs_ffmpeg
def test_crf_and_preset_reach_the_encoder(tmp_path: Path) -> None:
    # A noisy still so the quality setting changes the size.
    noisy = str(tmp_path / "noise.png")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                    "nullsrc=s=160x120,geq=random(1)*255:128:128", "-frames:v", "1", noisy],
                   check=True)
    fine, coarse = str(tmp_path / "fine.mp4"), str(tmp_path / "coarse.mp4")
    vh.image_loop_to_video(noisy, 1.0, fine, crf=10, preset="ultrafast")
    vh.image_loop_to_video(noisy, 1.0, coarse, crf=45, preset="ultrafast")
    assert Path(fine).stat().st_size > 2 * Path(coarse).stat().st_size



# ---------------------------------------------------------------------------
# CLI and HTTP surfaces
# ---------------------------------------------------------------------------


@needs_ffmpeg
def test_cli_slideshow_and_images_to_video(tmp_path: Path) -> None:
    from click.testing import CliRunner

    from video_helper.cli import cli

    a, b = _png(tmp_path / "a b.png", RED), _png(tmp_path / "b'c.png", BLUE)
    out = str(tmp_path / "cli.mp4")
    result = CliRunner().invoke(cli, ["slideshow", "--slide", a, "0.8", "--slide", b, "1.1",
                                      "--transition-duration", "0.3",
                                      "--overlay", a, "0.1", "0.4", "0", "0", "--output", out])
    assert result.exit_code == 0, result.output
    assert result.output.strip().endswith("1.900")
    assert abs(vh.video_duration(out) - 1.9) <= FRAME
    result = CliRunner().invoke(cli, ["images-to-video", "--image", a, "0.5", "--output", out])
    assert result.exit_code == 0 and abs(vh.video_duration(out) - 0.5) <= FRAME
    result = CliRunner().invoke(cli, ["images-to-video", "--output", out])
    assert result.exit_code == 2 and "either --pattern" in result.output


@needs_ffmpeg
def test_http_slideshow_and_images_to_video(tmp_path: Path) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from video_helper.api import app

    client = TestClient(app)
    a, b = _png(tmp_path / "a.png", RED), _png(tmp_path / "b.png", BLUE)

    def files(*paths: str) -> list:
        return [("files", (Path(p).name, Path(p).read_bytes(), "image/png")) for p in paths]

    reply = client.post("/slideshow", files=files(a, b) + [
        ("overlays", ("o.png", Path(a).read_bytes(), "image/png"))],
        data={"durations": "0.8, 1.2", "transition_duration": "0.3",
              "overlay_windows": "[[0.1, 0.5, 0, 0]]"})
    assert reply.status_code == 200, reply.text
    got = tmp_path / "got.mp4"
    got.write_bytes(reply.content)
    assert abs(vh.video_duration(str(got)) - 2.0) <= FRAME
    reply = client.post("/slideshow", files=files(a, b), data={"durations": "1"})
    assert reply.status_code == 400 and "1 values for 2 files" in reply.text
    reply = client.post("/slideshow", files=files(a, b),
                        data={"durations": "1, 0.2", "transition_duration": "0.5"})
    assert reply.status_code == 400 and "longer than slide 2" in reply.text
    reply = client.post("/images-to-video", files=files(a), data={"durations": "0.7"})
    assert reply.status_code == 200, reply.text
