"""
Video Helper — command-line interface.

The package's single command line: a thin dispatch over the pure functions
in :mod:`video_helper.main`, exposing the whole toolkit as subcommands of
one ``video-helper`` entry point. Built with :mod:`click`, which is a core
dependency — the CLI is not an optional surface.

Subcommands
-----------
- ``validate``      — probe a video file / URL for validity (boolean)
- ``dimensions``    — dump width/height/duration/frame_rate/has_sound as JSON
- ``duration``      — print the duration in seconds of a video
- ``convert``       — re-encode / resize / drop audio
- ``chunk``         — extract a ``[start, end]`` slice
- ``black``         — synthesize a silent solid-black clip
- ``compress``      — two-pass compress to a target file size
- ``shrink``        — HEVC re-encode kept only if lighter and faithful (VMAF)
- ``image-loop``    — loop a still image into a silent clip
- ``concat``        — concatenate several videos head-to-tail
- ``images-to-video``: a frame pattern, or stills each held for its duration, into a video
- ``slideshow``: stills with cross-fades, slow zoom, delayed narration, timed overlays
- ``overlay``       — overlay a still image on a video (watermark / cursor)
- ``extract-audio`` — dump the audio track of a video
- ``mux-audio``     — mux a separate audio track onto a video
- ``burn-subs``     — burn ``.srt`` / ``.vtt`` / ``.ass`` into the frames
- ``srt2vtt``       — SRT → WebVTT with color-preserving CSS
- ``extract-frames``— stream frames to disk (one PNG per sampled frame)
- ``extract-flow``  — dense optical flow: HSV-visualization video or raw ``.npy``

Design notes
------------
- Flags are spelled ``--input`` / ``--output`` / … rather than in the more
  idiomatic click positional style: the HTTP and MCP surfaces name their
  parameters the same way, so one vocabulary covers all of them.
- A library exception is caught by ``main()`` (the console-script entry
  point) and printed as one clean ``Error: ...`` line + exit 1, instead of
  a raw Python traceback.

Usage Example
-------------
>>> #   video-helper validate       --input clip.mp4
>>> #   video-helper dimensions     --input clip.mp4
>>> #   video-helper duration       --input clip.mp4
>>> #   video-helper convert        --input in.mov --output out.mp4 --width 640 --height 480
>>> #   video-helper chunk          --input in.mp4 --start 10 --end 20 --output cut.mp4
>>> #   video-helper black          --duration 3 --width 1920 --height 1080 --output buffer.mp4
>>> #   video-helper image-loop     --image title.png --duration 4 --output title.mp4
>>> #   video-helper concat         --inputs a.mp4 b.mp4 c.mp4 --output final.mp4
>>> #   video-helper images-to-video --pattern 'frames/f%04d.png' --frame-rate 24 --output out.mp4
>>> #   video-helper slideshow      --slide a.png 3 --slide b.png 4.5 --zoom 0.04 --output show.mp4
>>> #   video-helper overlay        --input clip.mp4 --image logo.png --output marked.mp4
>>> #   video-helper extract-audio  --input clip.mp4 --output audio.wav
>>> #   video-helper mux-audio      --input silent.mp4 --audio voice.wav --output final.mp4
>>> #   video-helper burn-subs      --input clip.mp4 --subs subs.srt --output captioned.mp4
>>> #   video-helper srt2vtt        --input subs.srt
>>> #   video-helper extract-frames --input clip.mp4 --output-dir frames/ --frame-step 5
>>> #   video-helper extract-flow   --input clip.mp4 --output clip-flow.mp4 --method dis

Author
------
Warith Harchaoui, Ph.D. — https://linkedin.com/in/warith-harchaoui/
"""

from __future__ import annotations

import functools
import logging
import os
import sys
from collections.abc import Callable
from typing import Any, Literal, TypeVar, cast

import click
import os_helper as osh
from os_helper import envelope

from . import (
    black_video,
    burn_subtitles,
    compress_video,
    concat_videos,
    extract_audio_track,
    extract_frames,
    extract_optical_flow,
    extract_video_chunk,
    image_loop_to_video,
    images_to_video,
    is_valid_video_file,
    mux_audio_video,
    overlay_image,
    shrink_video,
    slideshow,
    split_sentences,
    srt2vtt,
    video_converter,
    video_dimensions,
    video_duration,
    vtt2srt,
)

# ---------------------------------------------------------------------------
# The input, positional or ``--input``
#
# ffmpeg and every Unix tool take the file positionally, so ``video-helper
# dimensions clip.mp4`` is what a newcomer types first. ``--input`` stays, so no
# script written against the earlier spelling breaks.
# ---------------------------------------------------------------------------

F = TypeVar("F", bound=Callable[..., Any])


def _input_file(
    help_: str | None = None, path_type: click.ParamType | None = None
) -> Callable[[F], F]:
    """Take a command's input as ``INPUT`` or as ``--input``, never both.

    Parameters
    ----------
    help_ : str or None
        Help text of the ``--input`` option.
    path_type : click.ParamType or None
        Type of both spellings; ``None`` accepts any string (a path or a URL).

    Returns
    -------
    Callable
        A decorator that adds both spellings and hands the command one
        ``input_`` argument.
    """

    def decorate(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args: Any, input_pos: str | None, input_opt: str | None, **kwargs: Any) -> Any:
            if input_pos and input_opt:
                raise click.UsageError("Give the input once: either INPUT or --input.")
            if not (input_pos or input_opt):
                raise click.UsageError("Missing the input file: pass it as INPUT or --input.")
            return func(*args, input_=input_pos or input_opt, **kwargs)

        wrapper = click.option("--input", "input_opt", default=None, type=path_type, help=help_)(
            wrapper
        )
        wrapper = click.argument("input_pos", metavar="INPUT", required=False, type=path_type)(
            wrapper
        )
        return wrapper  # type: ignore[return-value]

    return decorate


# ---------------------------------------------------------------------------
# Top-level group
#
# ``invoke_without_command=False`` forces the user to name a subcommand;
# ``context_settings`` widens the help output so long option lists stay
# readable on modern terminals.
# ---------------------------------------------------------------------------


class _Group(envelope.Group):
    """The command group: one JSON envelope, one error line (see envelope)."""

    json_by_default = frozenset({"dimensions", "shrink", "extract-frames"})
    # validate answers yes (0) or no (1); a probe that could not run exits 2.
    exit_codes_on_failure = {"validate": 2}


@click.group(
    cls=_Group,
    epilog="⭐️ on GitHub: https://github.com/warith-harchaoui/video-helper",
    context_settings={"help_option_names": ["-h", "--help"], "max_content_width": 100},
)
# ``None`` as the version: the package exposes no ``__version__``, so click
# reads it from the installed distribution metadata via ``package_name``.
# ``-V`` rather than ``-v``, which reads as "verbose" to everyone.
@click.version_option(None, "-V", "--version", package_name="video-helper")
def cli() -> None:
    """Video Helper — validate, convert, cut, compress, assemble, subtitle
    and sample video files, from one command.
    """
    # Nothing to do at the group level — every subcommand carries its
    # own arguments and side effects.


# ---------------------------------------------------------------------------
# validate
# ---------------------------------------------------------------------------


@cli.command()
@_input_file("Path or HTTP(S) URL to a video.")
def validate(input_: str) -> None:
    """Probe a video file / URL for validity (boolean)."""
    ok = is_valid_video_file(input_)
    click.echo("true" if ok else "false")
    # Non-zero exit code when invalid keeps shell short-circuits usable.
    if not ok:
        raise SystemExit(1)


# ---------------------------------------------------------------------------
# dimensions
# ---------------------------------------------------------------------------


def _parse_headers(pairs: tuple[str, ...]) -> dict | None:
    """Turn ``('User-Agent: X', 'Referer: Y')`` into a headers dict (or None)."""
    if not pairs:
        return None
    out: dict = {}
    for p in pairs:
        # Split only on the first ':' — header values may legitimately contain colons.
        if ":" not in p:
            continue
        k, v = p.split(":", 1)
        out[k.strip()] = v.strip()
    return out or None


@cli.command()
@_input_file("Path or HTTP(S) URL to a video.")
@click.option(
    "--header",
    multiple=True,
    help='HTTP header as "Name: value" (repeat --header). Forwarded to ffprobe for URL inputs.',
)
def dimensions(input_: str, header: tuple[str, ...]) -> None:
    """Emit width/height/duration/frame_rate/has_sound as JSON."""
    info = video_dimensions(input_, http_headers=_parse_headers(header))
    envelope.emit(info)


# ---------------------------------------------------------------------------
# duration
# ---------------------------------------------------------------------------


@cli.command()
@_input_file(path_type=click.Path(exists=True))
def duration(input_: str) -> None:
    """Print the duration of a video, in seconds."""
    click.echo(f"{video_duration(input_):.6f}")


# ---------------------------------------------------------------------------
# convert
# ---------------------------------------------------------------------------


@cli.command()
@_input_file(path_type=click.Path(exists=True))
@click.option("--output", required=True, type=click.Path())
@click.option("--frame-rate", "frame_rate", type=int, default=None)
@click.option("--width", type=int, default=None)
@click.option("--height", type=int, default=None)
@click.option(
    "--without-sound", "without_sound", is_flag=True, default=False, help="Drop the audio stream."
)
def convert(
    input_: str,
    output: str,
    frame_rate: int | None,
    width: int | None,
    height: int | None,
    without_sound: bool,
) -> None:
    """Re-encode / resize / drop audio in one pass."""
    video_converter(
        input_video=input_,
        output_video=output,
        frame_rate=frame_rate,
        width=width,
        height=height,
        without_sound=without_sound,
    )
    click.echo(output)


# ---------------------------------------------------------------------------
# chunk
# ---------------------------------------------------------------------------


@cli.command()
@_input_file(path_type=click.Path(exists=True))
@click.option("--start", type=float, required=True)
@click.option("--end", type=float, required=True)
@click.option("--output", required=True, type=click.Path())
def chunk(input_: str, start: float, end: float, output: str) -> None:
    # Plain brackets, not RST: click prints a command docstring verbatim,
    # so ``...`` would reach the user as literal backticks.
    """Extract a [start, end] slice of a video."""
    extract_video_chunk(
        input_video=input_,
        sample_start=start,
        sample_end=end,
        output_video=output,
    )
    click.echo(output)


# ---------------------------------------------------------------------------
# black
# ---------------------------------------------------------------------------


@cli.command()
@click.option("--duration", "duration_", type=float, required=True)
@click.option("--width", type=int, required=True)
@click.option("--height", type=int, required=True)
@click.option("--output", required=True, type=click.Path())
@click.option("--frame-rate", "frame_rate", type=int, default=30, show_default=True)
def black(duration_: float, width: int, height: int, output: str, frame_rate: int) -> None:
    """Synthesize a silent solid-black clip."""
    black_video(
        duration=duration_,
        width=width,
        height=height,
        output_video=output,
        frame_rate=frame_rate,
    )
    click.echo(output)


# ---------------------------------------------------------------------------
# compress
# ---------------------------------------------------------------------------


@cli.command()
@_input_file(path_type=click.Path(exists=True))
@click.option("--output", default=None, type=click.Path())
@click.option(
    "--target-size-mb",
    "target_size_mb",
    type=float,
    default=97.0,
    show_default=True,
)
@click.option("--audio-bitrate", "audio_bitrate", default="128k", show_default=True)
@click.option(
    "--vcodec",
    default="libx265",
    type=click.Choice(["libx265", "libx264", "copy"]),
    show_default=True,
    help="Video codec, or 'copy' to remux without re-encoding.",
)
@click.option(
    "--min-video-bitrate-kbps",
    "min_video_bitrate_kbps",
    type=int,
    default=200,
    show_default=True,
)
@click.option(
    "--no-overwrite",
    "no_overwrite",
    is_flag=True,
    default=False,
    help="Skip re-encoding if the output already exists.",
)
def compress(
    input_: str,
    output: str | None,
    target_size_mb: float,
    audio_bitrate: str,
    vcodec: str,
    min_video_bitrate_kbps: int,
    no_overwrite: bool,
) -> None:
    """Two-pass compress a video to a target file size (HEVC by default)."""
    result = compress_video(
        input_video=input_,
        output_video=output,
        target_size_mb=target_size_mb,
        audio_bitrate=audio_bitrate,
        vcodec=vcodec,
        min_video_bitrate_kbps=min_video_bitrate_kbps,
        overwrite=not no_overwrite,
    )
    click.echo(result)


# ---------------------------------------------------------------------------
# shrink
# ---------------------------------------------------------------------------


@cli.command()
@_input_file(path_type=click.Path(exists=True))
@click.option("--output", default=None, type=click.Path())
@click.option(
    "--vcodec",
    default="auto",
    type=click.Choice(["auto", "hevc_videotoolbox", "libx265"]),
    show_default=True,
    help="'auto': VideoToolbox on macOS when available, else libx265.",
)
@click.option("--min-vmaf", "min_vmaf", type=float, default=95.0, show_default=True)
@click.option("--min-vmaf-p1", "min_vmaf_p1", type=float, default=90.0, show_default=True)
@click.option(
    "--max-ratio",
    "max_ratio",
    type=float,
    default=0.85,
    show_default=True,
    help="Keep the original unless the output is at most this fraction of its size.",
)
@click.option(
    "--quality",
    type=int,
    default=None,
    help="Starting q:v (VideoToolbox) or CRF (x265). Default: calibrated per encoder and height.",
)
@click.option(
    "--vmaf-windows",
    "vmaf_windows",
    type=int,
    default=4,
    show_default=True,
    help="Windows scored per attempt; 0 scores the whole file.",
)
@click.option(
    "--vmaf-window-seconds", "vmaf_window_seconds", type=float, default=8.0, show_default=True
)
@click.option(
    "--threads", type=int, default=1, show_default=True, help="CPU threads per ffmpeg call."
)
@click.option(
    "--no-overwrite",
    "no_overwrite",
    is_flag=True,
    default=False,
    help="Do nothing if the output already exists.",
)
def shrink(
    input_: str,
    output: str | None,
    vcodec: str,
    min_vmaf: float,
    min_vmaf_p1: float,
    max_ratio: float,
    quality: int | None,
    vmaf_windows: int,
    vmaf_window_seconds: float,
    threads: int,
    no_overwrite: bool,
) -> None:
    """Re-encode to HEVC only if lighter and faithful (VMAF-gated); print the report as JSON."""
    report = shrink_video(
        input_video=input_,
        output_video=output,
        vcodec=vcodec,
        min_vmaf=min_vmaf,
        min_vmaf_p1=min_vmaf_p1,
        max_ratio=max_ratio,
        quality=quality,
        vmaf_windows=vmaf_windows,
        vmaf_window_seconds=vmaf_window_seconds,
        threads=threads,
        overwrite=not no_overwrite,
    )
    envelope.emit(report)


# ---------------------------------------------------------------------------
# image-loop
# ---------------------------------------------------------------------------


@cli.command("image-loop")
@click.option("--image", required=True, type=click.Path(exists=True))
@click.option("--duration", "duration_", type=float, required=True)
@click.option("--output", required=True, type=click.Path())
@click.option("--frame-rate", "frame_rate", type=int, default=30, show_default=True)
@click.option("--width", type=int, default=None)
@click.option("--height", type=int, default=None)
def image_loop(
    image: str,
    duration_: float,
    output: str,
    frame_rate: int,
    width: int | None,
    height: int | None,
) -> None:
    """Loop a still image into a silent video."""
    image_loop_to_video(
        image=image,
        duration=duration_,
        output_video=output,
        frame_rate=frame_rate,
        width=width,
        height=height,
    )
    click.echo(output)


# ---------------------------------------------------------------------------
# concat
# ---------------------------------------------------------------------------


def _ordered_inputs(flagged: tuple[str, ...], trailing: tuple[str, ...]) -> list[str]:
    """Merge the two halves of ``concat --inputs`` back into playback order.

    Concatenation order is the whole point of the command, and click reports
    the ``--inputs`` occurrences and the trailing files as two separate
    tuples with no record of how they interleaved. One ``--inputs`` followed
    by its files is unambiguous; so is one ``--inputs`` per file. Mixing both
    spellings is not, so it is refused rather than silently reordered.
    """
    if not trailing:
        return list(flagged)
    if len(flagged) == 1:
        return [flagged[0], *trailing]
    raise click.UsageError(
        "Ambiguous --inputs order: list every video after a single --inputs, "
        "or repeat --inputs once per video, but do not mix the two."
    )


@cli.command()
@click.option(
    "--inputs",
    required=True,
    multiple=True,
    type=click.Path(exists=True),
    help="Videos, in order. Repeat --inputs, or list them after one --inputs.",
)
# The trailing catch-all exists so `--inputs a.mp4 b.mp4 c.mp4` keeps working.
# click has no `nargs=-1` for options (only for arguments), while the argparse
# CLI this command line replaced declared `--inputs` with `nargs="+"`. Without
# this, that documented spelling would stop at the first file and concatenate
# one video instead of three -- a wrong output file, not an error, which is the
# worst way to break. click hands the remaining files to this argument, and
# `_ordered_inputs` stitches the two halves back together.
@click.argument("trailing_inputs", nargs=-1, type=click.Path(exists=True))
@click.option("--output", required=True, type=click.Path())
@click.option("--reencode/--no-reencode", default=True, show_default=True)
@click.option("--frame-rate", "frame_rate", type=int, default=None)
def concat(
    inputs: tuple[str, ...],
    trailing_inputs: tuple[str, ...],
    output: str,
    reencode: bool,
    frame_rate: int | None,
) -> None:
    """Concatenate several videos head-to-tail."""
    concat_videos(
        input_videos=_ordered_inputs(inputs, trailing_inputs),
        output_video=output,
        reencode=reencode,
        frame_rate=frame_rate,
    )
    click.echo(output)


# ---------------------------------------------------------------------------
# images-to-video
# ---------------------------------------------------------------------------


@cli.command("images-to-video")
@click.option(
    "--pattern",
    default=None,
    help="Frames on disk as a printf pattern, e.g. 'frames/f%04d.png'.",
)
@click.option(
    "--image",
    "images",
    multiple=True,
    type=(click.Path(exists=True), float),
    help="IMAGE SECONDS: one still and how long it shows. Repeat in order.",
)
@click.option("--output", required=True, type=click.Path())
@click.option("--frame-rate", "frame_rate", type=float, default=30, show_default=True)
@click.option("--output-frame-rate", "output_frame_rate", type=float, default=None)
@click.option("--audio", type=click.Path(exists=True), default=None)
@click.option("--duration", "duration_", type=float, default=None)
@click.option("--crf", type=int, default=18, show_default=True)
@click.option("--preset", default="medium", show_default=True)
def images_to_video_cmd(
    pattern: str | None,
    images: tuple[tuple[str, float], ...],
    output: str,
    frame_rate: float,
    output_frame_rate: float | None,
    audio: str | None,
    duration_: float | None,
    crf: int,
    preset: str,
) -> None:
    """Encode a frame pattern, or stills each held for its duration, into a video."""
    # Exactly one source: a pattern or a list of timed stills.
    if bool(pattern) == bool(images):
        raise click.UsageError("Give either --pattern or one --image IMAGE SECONDS per still.")
    images_to_video(
        pattern if pattern else list(images),
        output,
        frame_rate=frame_rate,
        output_frame_rate=output_frame_rate,
        crf=crf,
        preset=preset,
        audio=audio,
        duration=duration_,
    )
    click.echo(output)


# ---------------------------------------------------------------------------
# slideshow
# ---------------------------------------------------------------------------


@cli.command("slideshow")
@click.option(
    "--slide",
    "slides",
    multiple=True,
    required=True,
    type=(click.Path(exists=True), float),
    help="IMAGE SECONDS: one slide and how long it stays. Repeat in order.",
)
@click.option("--output", required=True, type=click.Path())
@click.option("--transition", default="fade", show_default=True, help="xfade name, or 'none'.")
@click.option("--transition-duration", "transition_duration", type=float, default=0.5)
@click.option("--zoom", type=float, default=None, help="Slow zoom gained per slide, e.g. 0.04.")
@click.option("--width", type=int, default=None)
@click.option("--height", type=int, default=None)
@click.option("--frame-rate", "frame_rate", type=float, default=30, show_default=True)
@click.option("--audio", type=click.Path(exists=True), default=None)
@click.option("--audio-delay", "audio_delay", type=float, default=0.0, show_default=True)
@click.option(
    "--overlay",
    "overlays",
    multiple=True,
    type=(click.Path(exists=True), float, float, str, str),
    help="PNG START END X Y: an overlay shown between START and END. Repeatable.",
)
@click.option("--crf", type=int, default=18, show_default=True)
@click.option("--preset", default="slow", show_default=True)
@click.option("--audio-bitrate", "audio_bitrate", default="160k", show_default=True)
def slideshow_cmd(
    slides: tuple[tuple[str, float], ...],
    output: str,
    transition: str,
    transition_duration: float,
    zoom: float | None,
    width: int | None,
    height: int | None,
    frame_rate: float,
    audio: str | None,
    audio_delay: float,
    overlays: tuple[tuple[str, float, float, str, str], ...],
    crf: int,
    preset: str,
    audio_bitrate: str,
) -> None:
    """Render stills as a slideshow: cross-fades, slow zoom, narration, overlays."""
    # A size is all or nothing: one side alone cannot letterbox.
    if (width is None) != (height is None):
        raise click.UsageError("Give both --width and --height, or neither.")
    total = slideshow(
        list(slides),
        output,
        transition=transition,
        transition_duration=transition_duration,
        zoom=zoom,
        size=(width, height) if width is not None and height is not None else None,
        frame_rate=frame_rate,
        audio=audio,
        audio_delay=audio_delay,
        overlays=list(overlays),
        crf=crf,
        preset=preset,
        audio_bitrate=audio_bitrate,
    )
    click.echo(f"{output}\t{total:.3f}")


# ---------------------------------------------------------------------------
# overlay
# ---------------------------------------------------------------------------


@cli.command()
@_input_file(path_type=click.Path(exists=True))
@click.option("--image", required=True, type=click.Path(exists=True))
@click.option("--output", required=True, type=click.Path())
@click.option("--x", default="0", show_default=True)
@click.option("--y", default="0", show_default=True)
@click.option("--scale-width", "scale_width", type=int, default=None)
@click.option("--start", type=float, default=None, help="Show the image from this second.")
@click.option("--end", type=float, default=None, help="Hide the image after this second.")
def overlay(
    input_: str,
    image: str,
    output: str,
    x: str,
    y: str,
    scale_width: int | None,
    start: float | None,
    end: float | None,
) -> None:
    """Overlay a still image on a video."""
    overlay_image(
        input_video=input_,
        image=image,
        output_video=output,
        x=x,
        y=y,
        scale_width=scale_width,
        start=start,
        end=end,
    )
    click.echo(output)


# ---------------------------------------------------------------------------
# extract-audio
# ---------------------------------------------------------------------------


@cli.command("extract-audio")
@_input_file(path_type=click.Path(exists=True))
@click.option("--output", required=True, type=click.Path())
@click.option("--sample-rate", "sample_rate", type=int, default=44100, show_default=True)
@click.option("--channels", type=int, default=2, show_default=True)
@click.option("--encoding", default="pcm_s16le", show_default=True)
def extract_audio(input_: str, output: str, sample_rate: int, channels: int, encoding: str) -> None:
    """Dump the audio track of a video."""
    extract_audio_track(
        input_video=input_,
        output_audio=output,
        sample_rate=sample_rate,
        channels=channels,
        encoding=encoding,
    )
    click.echo(output)


# ---------------------------------------------------------------------------
# mux-audio
# ---------------------------------------------------------------------------


@cli.command("mux-audio")
@_input_file(path_type=click.Path(exists=True))
@click.option("--audio", required=True, type=click.Path(exists=True))
@click.option("--output", required=True, type=click.Path())
@click.option("--audio-codec", "audio_codec", default="aac", show_default=True)
@click.option("--audio-bitrate", "audio_bitrate", default="192k", show_default=True)
@click.option("--shortest", is_flag=True, default=False)
@click.option(
    "--delay",
    type=float,
    default=None,
    help="Start the audio this many seconds in, padded to the video's length.",
)
def mux_audio(
    input_: str,
    audio: str,
    output: str,
    audio_codec: str,
    audio_bitrate: str,
    shortest: bool,
    delay: float | None,
) -> None:
    """Mux a separate audio track onto a video."""
    mux_audio_video(
        input_video=input_,
        input_audio=audio,
        output_video=output,
        audio_codec=audio_codec,
        audio_bitrate=audio_bitrate,
        shortest=shortest,
        delay=delay,
    )
    click.echo(output)


# ---------------------------------------------------------------------------
# burn-subs
# ---------------------------------------------------------------------------


@cli.command("burn-subs")
@_input_file(path_type=click.Path(exists=True))
@click.option("--subs", required=True, type=click.Path(exists=True))
@click.option("--output", required=True, type=click.Path())
@click.option("--force-style", "force_style", default=None, help="ASS-style override.")
def burn_subs(input_: str, subs: str, output: str, force_style: str | None) -> None:
    """Burn subtitles (.srt / .vtt / .ass) into the video frames."""
    burn_subtitles(
        input_video=input_,
        subtitles_file=subs,
        output_video=output,
        force_style=force_style,
    )
    click.echo(output)


# ---------------------------------------------------------------------------
# srt2vtt
# ---------------------------------------------------------------------------


@cli.command("srt2vtt")
@_input_file(path_type=click.Path(exists=True))
@click.option(
    "--output", type=click.Path(), default=None, help="Output .vtt (default: sibling of input)."
)
@click.option(
    "--css", type=click.Path(), default=None, help="Output .css (default: sibling of input)."
)
def srt2vtt_cmd(input_: str, output: str | None, css: str | None) -> None:
    """Convert an SRT to WebVTT + companion CSS."""
    srt2vtt(srt_file_path=input_, vtt_file_path=output, css_file_path=css)
    if output:
        click.echo(output)
    else:
        stem, _ = os.path.splitext(input_)
        click.echo(stem + ".vtt")


# ---------------------------------------------------------------------------
# vtt2srt
# ---------------------------------------------------------------------------


@cli.command("vtt2srt")
@_input_file(path_type=click.Path(exists=True))
@click.option(
    "--output", type=click.Path(), default=None, help="Output .srt (default: sibling of input)."
)
def vtt2srt_cmd(input_: str, output: str | None) -> None:
    """Convert a WebVTT to SubRip.

    Not the mirror of srt2vtt: that one also lifts font colours into cue
    classes and writes the stylesheet. Going this way, a voice tag becomes
    the "Name:" prefix players render. Every platform that takes a caption
    upload takes SubRip; plenty still do not take WebVTT.
    """
    click.echo(vtt2srt(vtt_file_path=input_, srt_file_path=output))


# ---------------------------------------------------------------------------
# split-sentences
# ---------------------------------------------------------------------------


@cli.command("split-sentences")
@click.option("--text", default=None, help="Prose to split. Omitted, the text is read from stdin.")
def split_sentences_cmd(text: str | None) -> None:
    """Split prose into one sentence per line.

    The unit a caption line is cut out of, and the unit a read-along
    follows. Handles decimals, initials and a bilingual abbreviation list,
    so "Dr. Martin" and "v2.5" stay whole.
    """
    # `sys.stdin` rather than `click.get_text_stream`, which Click 9 removes.
    source = text if text is not None else sys.stdin.read()
    for sentence in split_sentences(source):
        click.echo(sentence)


# ---------------------------------------------------------------------------
# extract-frames
# ---------------------------------------------------------------------------


@cli.command("extract-frames")
@_input_file()
@click.option("--output-dir", "output_dir", required=True, type=click.Path())
@click.option("--frame-step", "frame_step", type=int, default=1, show_default=True)
@click.option("--frame-interval", "frame_interval", type=float, default=None)
@click.option("--start", type=float, default=None, help="Start instant in seconds.")
@click.option("--end", type=float, default=None, help="End instant in seconds.")
@click.option(
    "--backend",
    default="auto",
    type=click.Choice(["auto", "vidgear", "pyav", "ffmpeg-pipe"]),
    show_default=True,
)
@click.option("--width", "width", type=int, default=None, help="Scale-fit target width in pixels.")
@click.option(
    "--height", "height", type=int, default=None, help="Scale-fit target height in pixels."
)
@click.option(
    "--pad-color",
    "pad_color",
    default="black",
    show_default=True,
    help="Padding color when --width/--height don't match the source aspect "
    "ratio: a common name (default 'black') or '#RRGGBB'.",
)
def extract_frames_cmd(
    input_: str,
    output_dir: str,
    frame_step: int,
    frame_interval: float | None,
    start: float | None,
    end: float | None,
    backend: str,
    width: int | None,
    height: int | None,
    pad_color: str,
) -> None:
    """Stream frames to disk as one PNG per sampled frame."""
    import cv2  # noqa: WPS433 — deferred so `--help` stays cheap

    osh.make_directory(output_dir)
    written: list[str] = []
    for i, frame in enumerate(
        extract_frames(
            video_path=input_,
            frame_step=frame_step,
            frame_interval=frame_interval,
            start_instant=start,
            end_instant=end,
            backend=backend,
            output_width=width,
            output_height=height,
            pad_color=pad_color,
        )
    ):
        path = os.path.join(output_dir, f"frame_{i:09d}.png")
        cv2.imwrite(path, frame)
        written.append(path)
    envelope.emit({"frames": written, "count": len(written)})


# ---------------------------------------------------------------------------
# extract-flow
# ---------------------------------------------------------------------------


@cli.command("extract-flow")
@_input_file()
@click.option(
    "--output",
    default=None,
    type=click.Path(),
    help="Output path (default: <input>-flow.mp4). '.npy' writes the raw "
    "(T, H, W, 2) float32 flow array instead of a visualization video.",
)
@click.option(
    "--method",
    default="dis",
    type=click.Choice(["dis", "farneback", "raft"]),
    show_default=True,
    help="Optical-flow backend. 'raft' needs the [flow] extra.",
)
@click.option(
    "--dis-preset",
    "dis_preset",
    default="fast",
    type=click.Choice(["ultrafast", "fast", "medium"]),
    show_default=True,
    help="Speed/quality preset for --method dis.",
)
@click.option(
    "--raft-variant",
    "raft_variant",
    default="small",
    type=click.Choice(["small", "large"]),
    show_default=True,
    help="RAFT network variant for --method raft.",
)
@click.option(
    "--device",
    default="cpu",
    show_default=True,
    help="Torch device for --method raft: cpu/mps/cuda/auto.",
)
@click.option(
    "--clip-flow",
    "clip_flow",
    type=float,
    default=None,
    help="Symmetric pixel clip for outlier suppression (default: no clipping).",
)
@click.option("--start", type=float, default=None, help="Start instant in seconds.")
@click.option("--end", type=float, default=None, help="End instant in seconds.")
@click.option("--frame-step", "frame_step", type=int, default=1, show_default=True)
@click.option(
    "--frame-interval",
    "frame_interval",
    type=float,
    default=None,
    help="Sampling period in seconds (mutually exclusive with --frame-step).",
)
@click.option(
    "--fps",
    type=float,
    default=None,
    help="Frame rate for the visualization video output (default: source frame "
    "rate / --frame-step). Ignored for '.npy' output.",
)
@click.option(
    "--output-width",
    "output_width",
    type=int,
    default=None,
    help="Resize the flow field to this width (needs --output-height too). "
    "Wavelet-based, discontinuity-aware — needs the [flow] extra.",
)
@click.option(
    "--output-height",
    "output_height",
    type=int,
    default=None,
    help="Resize the flow field to this height (needs --output-width too).",
)
@click.option(
    "--wavelet",
    default="db2",
    show_default=True,
    help="PyWavelets wavelet name for --output-width/--output-height resizing.",
)
@click.option(
    "--no-overwrite",
    "no_overwrite",
    is_flag=True,
    default=False,
    help="Skip recomputing if the output already exists.",
)
def extract_flow_cmd(
    input_: str,
    output: str | None,
    method: str,
    dis_preset: str,
    raft_variant: str,
    device: str,
    clip_flow: float | None,
    start: float | None,
    end: float | None,
    frame_step: int,
    frame_interval: float | None,
    fps: float | None,
    output_width: int | None,
    output_height: int | None,
    wavelet: str,
    no_overwrite: bool,
) -> None:
    """Dense optical flow: HSV-visualization video (default) or raw '.npy'."""
    result = extract_optical_flow(
        input_video=input_,
        output_path=output,
        # click.Choice has already limited these three to the Literal values.
        method=cast("Literal['dis', 'farneback', 'raft']", method),
        dis_preset=cast("Literal['ultrafast', 'fast', 'medium']", dis_preset),
        raft_variant=cast("Literal['small', 'large']", raft_variant),
        device=device,
        clip_flow=clip_flow,
        start_instant=start,
        end_instant=end,
        frame_step=frame_step,
        frame_interval=frame_interval,
        fps=fps,
        output_width=output_width,
        output_height=output_height,
        wavelet=wavelet,
        overwrite=not no_overwrite,
    )
    click.echo(result)


def main() -> None:
    """Console entry point (``video-helper``).

    Click's own dispatch only special-cases ``ClickException``/``Abort``
    (and a broken pipe); a plain library exception (e.g. from
    ``video_converter()``) would otherwise propagate as a raw Python
    traceback instead of a clean CLI error. This wraps the whole invocation
    and translates that last case into a one-line stderr message + exit 1
    — click's own control flow (usage errors, ``--help``, an explicit
    ``sys.exit(1)`` in a subcommand) already raises ``SystemExit``, a
    ``BaseException`` this does not catch, so it passes through untouched.
    """
    osh.console_never_refuses_a_character()
    # Warnings go to stderr with their logger name; stdout carries the result
    # (often a JSON envelope) and nothing else. INFO progress stays quiet.
    osh.init_logging(level=logging.WARNING, stdout=False)
    try:
        cli()
    except Exception as exc:  # noqa: BLE001 — last resort: see docstring
        click.echo(f"Error: {exc}", err=True)
        sys.exit(1)


if __name__ == "__main__":  # pragma: no cover
    main()
