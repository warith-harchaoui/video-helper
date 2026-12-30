"""
video_helper.compose
====================

Montage primitives built from still images: a frame sequence or a list of
timed stills turned into a video, a narrated slideshow with cross-fades and
timed overlays, a vertical or horizontal stack of several streams, plus a
mix of several audio tracks each placed at its own time.

Module summary
--------------
``main`` holds the single-input transforms (convert, cut, overlay one image,
mux one audio track). This module holds the operations that assemble many
inputs into one ffmpeg graph, so a montage costs one encode instead of a
chain of intermediate files. Every function here writes H.264 ``yuv420p``
with ``+faststart`` (playable while it downloads, which social platforms
expect) and AAC audio when there is sound.

Timed stills go through ffmpeg's concat demuxer with a written manifest. Each
path in it is single-quoted with inner quotes escaped, the way
:func:`video_helper.concat_videos` writes its own manifest, so an apostrophe,
a space, an accent or an emoji in a path does no harm.

Usage example
-------------
>>> import video_helper as vh
>>> vh.slideshow([("a.png", 3.0), ("b.png", 4.5)], "show.mp4",
...              transition_duration=0.5, zoom=0.04, size=(1080, 1080),
...              audio="voice.wav", audio_delay=1.0)  # doctest: +SKIP
7.5

Author
------
Warith Harchaoui, Ph.D., https://linkedin.com/in/warith-harchaoui/
"""

from __future__ import annotations

import logging
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass

import ffmpeg
import os_helper as osh

from .main import _refuse_output_over_input, _run, is_valid_video_file, video_duration

logger = logging.getLogger(__name__)

#: A still shown for a number of seconds: ``(image_path, seconds)``.
TimedStill = tuple[str, float]

#: A timed overlay: ``(png_path, start_seconds, end_seconds, x, y)``. ``x`` and
#: ``y`` are pixel offsets or ffmpeg overlay expressions such as ``"W-w-10"``.
TimedOverlay = tuple[str, float, float, "int | str", "int | str"]

# Extensions read as a still image rather than a video. A still is looped for
# the whole output, a video is held on its last frame once it ends.
_STILL_EXTENSIONS: frozenset[str] = frozenset({"png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"})

# atempo accepts a factor in [0.5, 2.0] per instance (ffmpeg's documented
# range), so a larger change is a chain of several instances.
_ATEMPO_MIN: float = 0.5
_ATEMPO_MAX: float = 2.0


@dataclass(frozen=True)
class AudioTrack:
    """One audio source placed on the timeline of :func:`mix_audio_tracks`.

    Parameters
    ----------
    path : str
        The audio (or video with sound) file to read.
    delay : float
        Seconds of silence before the track starts in the mix.
    start, end : float or None
        Keep only ``[start, end]`` of the source, in source seconds, before
        any tempo change. ``None`` means the beginning or the end of the file.
    tempo : float
        Playback speed factor applied after the cut (``1.1`` is ten percent
        faster). Pitch is kept, as ffmpeg's ``atempo`` does.
    """

    path: str
    delay: float = 0.0
    start: float | None = None
    end: float | None = None
    tempo: float = 1.0


# ---------------------------------------------------------------------------
# Validation and shared helpers
# ---------------------------------------------------------------------------


def _check_file(path: str, what: str) -> str:
    """Return ``path`` made absolute, or raise when the file is missing.

    Parameters
    ----------
    path : str
        The file to check.
    what : str
        What the file is for, named in the error (``"slide 3"``).

    Returns
    -------
    str
        The absolute path.

    Raises
    ------
    FileNotFoundError
        When ``path`` is not an existing file.

    Examples
    --------
    >>> _check_file("/nonexistent.png", "slide 1")
    Traceback (most recent call last):
    FileNotFoundError: slide 1 not found: /nonexistent.png
    """
    # os.fspath accepts pathlib.Path as well as str, which callers often pass.
    path = os.fspath(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{what} not found: {path}")
    return os.path.abspath(path)


def _check_seconds(value: float, what: str, *, allow_zero: bool = False) -> float:
    """Return ``value`` as a float after checking it is a usable duration.

    Parameters
    ----------
    value : float
        The number of seconds to check.
    what : str
        Its name in the error message.
    allow_zero : bool
        Accept ``0`` (a delay may be zero, a slide may not).

    Returns
    -------
    float
        ``float(value)``.

    Raises
    ------
    ValueError
        When the value is not finite, negative, or zero while zero is refused.

    Examples
    --------
    >>> _check_seconds(2, "slide 1")
    2.0
    >>> _check_seconds(0, "delay", allow_zero=True)
    0.0
    """
    seconds = float(value)
    # NaN and infinity would reach ffmpeg as text it cannot parse.
    if not math.isfinite(seconds):
        raise ValueError(f"{what} must be a finite number of seconds, got {value!r}")
    if seconds < 0 or (seconds == 0 and not allow_zero):
        bound = ">= 0" if allow_zero else "> 0"
        raise ValueError(f"{what} must be {bound} seconds, got {value!r}")
    return seconds


def _check_timed_stills(stills: Sequence[TimedStill], what: str) -> list[TimedStill]:
    """Validate a list of ``(image, seconds)`` pairs.

    Parameters
    ----------
    stills : sequence of (str, float)
        The pairs to check.
    what : str
        The noun used in errors (``"slide"``, ``"image"``).

    Returns
    -------
    list of (str, float)
        The pairs with absolute paths and float durations.

    Raises
    ------
    ValueError
        On an empty list, a malformed pair or a bad duration.
    FileNotFoundError
        When an image is missing.

    Examples
    --------
    >>> _check_timed_stills([], "slide")
    Traceback (most recent call last):
    ValueError: no slide given: the list is empty
    """
    if len(stills) == 0:
        raise ValueError(f"no {what} given: the list is empty")
    checked: list[TimedStill] = []
    # Number the items from 1 in messages: that is how a person counts slides.
    for index, item in enumerate(stills, 1):
        if isinstance(item, (str, bytes)) or len(item) != 2:
            raise ValueError(f"{what} {index} must be an (image, seconds) pair, got {item!r}")
        image, seconds = item
        checked.append(
            (
                _check_file(image, f"{what} {index}"),
                _check_seconds(seconds, f"duration of {what} {index}"),
            )
        )
    return checked


def _manifest_path_line(path: str) -> str:
    """Return one ``file '...'`` line of a concat manifest, quoted for ffmpeg.

    The concat demuxer reads single-quoted strings in which a quote is written
    ``'\\''`` (close, escaped quote, reopen), the shell convention. Spaces,
    accents and emoji need nothing more. A newline cannot be quoted at all,
    so a path holding one is refused.

    Parameters
    ----------
    path : str
        An absolute file path.

    Returns
    -------
    str
        The manifest line, newline included.

    Raises
    ------
    ValueError
        When the path contains a newline.

    Examples
    --------
    >>> _manifest_path_line("/tmp/it's.png")
    "file '/tmp/it'\\\\''s.png'\\n"
    """
    if "\n" in path or "\r" in path:
        raise ValueError(f"a path holding a newline cannot go in an ffmpeg manifest: {path!r}")
    quoted = path.replace("'", r"'\''")
    return f"file '{quoted}'\n"


def concat_manifest(stills: Sequence[TimedStill]) -> str:
    """Write the concat-demuxer manifest that shows each still for its duration.

    The last image is listed a second time without a duration: the demuxer
    otherwise ignores the duration of the final entry, which would cut the
    last still to a single frame.

    Parameters
    ----------
    stills : sequence of (str, float)
        Validated ``(absolute_path, seconds)`` pairs.

    Returns
    -------
    str
        The manifest text.

    Examples
    --------
    >>> print(concat_manifest([("/a.png", 1.5), ("/b.png", 2.0)]), end="")
    file '/a.png'
    duration 1.500000
    file '/b.png'
    duration 2.000000
    file '/b.png'
    """
    lines = [_manifest_path_line(path) + f"duration {seconds:.6f}\n" for path, seconds in stills]
    # Repeat the last file so its duration is honoured (see the docstring).
    lines.append(_manifest_path_line(stills[-1][0]))
    return "".join(lines)


def _timed_stills_input(
    stills: Sequence[TimedStill], folder: str, name: str
) -> ffmpeg.nodes.FilterableStream:
    """Write a manifest for ``stills`` in ``folder`` and open it as an input.

    Parameters
    ----------
    stills : sequence of (str, float)
        Validated pairs.
    folder : str
        A temporary folder that outlives the ffmpeg run.
    name : str
        Manifest file name, unique within ``folder``.

    Returns
    -------
    ffmpeg.nodes.FilterableStream
        The video stream of the concat input.
    """
    manifest = os.path.join(folder, name)
    # UTF-8 explicitly: the demuxer reads bytes; the platform default
    # encoding would mangle an accent or an emoji on some systems.
    with open(manifest, "w", encoding="utf-8") as fh:
        fh.write(concat_manifest(stills))
    # safe=0 because the manifest holds absolute paths.
    return ffmpeg.input(manifest, f="concat", safe=0).video


def _h264_kwargs(crf: int, preset: str) -> dict:
    """Return the video encoding settings shared by every writer of this module.

    Parameters
    ----------
    crf : int
        x264 constant rate factor (lower is better, 18 is near transparent).
    preset : str
        x264 preset (``"medium"``, ``"slow"``, ...).

    Returns
    -------
    dict
        ffmpeg-python output keyword arguments.

    Examples
    --------
    >>> _h264_kwargs(18, "slow")["movflags"]
    '+faststart'
    """
    return {
        "vcodec": "libx264",
        "preset": preset,
        "crf": crf,
        "pix_fmt": "yuv420p",
        # The index goes to the front of the file so playback starts before
        # the download ends.
        "movflags": "+faststart",
    }


def _image_size(path: str) -> tuple[int, int]:
    """Read the ``(width, height)`` of an image or video with ffprobe.

    Parameters
    ----------
    path : str
        The file to probe.

    Returns
    -------
    tuple of int
        ``(width, height)`` of its first video stream.

    Raises
    ------
    ValueError
        When the file has no video stream ffprobe can read.
    """
    try:
        streams = ffmpeg.probe(path)["streams"]
    except ffmpeg.Error as exc:
        raise ValueError(f"ffprobe cannot read {path}") from exc
    # A PNG or a JPEG reads as one video stream; take the first one there is.
    for stream in streams:
        if stream.get("codec_type") == "video":
            return int(stream["width"]), int(stream["height"])
    raise ValueError(f"{path} has no picture ffprobe can read")


def _seconds_text(seconds: float) -> str:
    """Format seconds the way the filter graphs here write them (millisecond text).

    Parameters
    ----------
    seconds : float
        A duration or a time.

    Returns
    -------
    str
        The value with three decimals.

    Examples
    --------
    >>> _seconds_text(1.23456)
    '1.235'
    """
    return f"{seconds:.3f}"


def _enable_expression(start: float | None, end: float | None) -> str | None:
    """Return the ``enable`` expression that limits a filter to ``[start, end]``.

    Parameters
    ----------
    start, end : float or None
        Bounds in output seconds; ``None`` leaves that side open.

    Returns
    -------
    str or None
        ``between(t,a,b)``, ``gte(t,a)``, ``lte(t,b)``, or ``None`` when both
        sides are open.

    Raises
    ------
    ValueError
        When ``end`` is not after ``start`` or a bound is negative.

    Examples
    --------
    >>> _enable_expression(1, 2.5)
    'between(t,1.000,2.500)'
    >>> _enable_expression(None, None) is None
    True
    """
    if start is not None:
        start = _check_seconds(start, "overlay start", allow_zero=True)
    if end is not None:
        end = _check_seconds(end, "overlay end", allow_zero=True)
    # An empty or reversed window would silently show nothing.
    if start is not None and end is not None and end <= start:
        raise ValueError(f"overlay end ({end}) must come after its start ({start})")
    if start is not None and end is not None:
        return f"between(t,{_seconds_text(start)},{_seconds_text(end)})"
    if start is not None:
        return f"gte(t,{_seconds_text(start)})"
    if end is not None:
        return f"lte(t,{_seconds_text(end)})"
    return None


def _atempo_chain(stream: ffmpeg.nodes.FilterableStream, tempo: float):
    """Apply a tempo factor as a chain of ``atempo`` filters within ffmpeg's range.

    Parameters
    ----------
    stream : ffmpeg.nodes.FilterableStream
        An audio stream.
    tempo : float
        The overall speed factor, strictly positive.

    Returns
    -------
    ffmpeg.nodes.FilterableStream
        The stream after the chain (unchanged when ``tempo == 1``).

    Raises
    ------
    ValueError
        When ``tempo`` is not a positive finite number.
    """
    if not math.isfinite(tempo) or tempo <= 0:
        raise ValueError(f"tempo must be a positive number, got {tempo!r}")
    remaining = float(tempo)
    # Peel off full-range steps until what is left fits in one instance.
    while remaining > _ATEMPO_MAX:
        stream = stream.filter("atempo", _ATEMPO_MAX)
        remaining /= _ATEMPO_MAX
    while remaining < _ATEMPO_MIN:
        stream = stream.filter("atempo", _ATEMPO_MIN)
        remaining /= _ATEMPO_MIN
    if remaining != 1.0:
        stream = stream.filter("atempo", remaining)
    return stream


def _delayed(stream: ffmpeg.nodes.FilterableStream, delay: float):
    """Shift an audio stream later by ``delay`` seconds on every channel.

    Parameters
    ----------
    stream : ffmpeg.nodes.FilterableStream
        An audio stream.
    delay : float
        Seconds, ``>= 0``. Rounded to the millisecond, the unit of ``adelay``.

    Returns
    -------
    ffmpeg.nodes.FilterableStream
        The delayed stream, or ``stream`` itself for a zero delay.
    """
    milliseconds = int(round(delay * 1000))
    if milliseconds <= 0:
        return stream
    # all=1 applies the one delay to every channel instead of the first only.
    return stream.filter("adelay", str(milliseconds), all=1)


# ---------------------------------------------------------------------------
# images_to_video
# ---------------------------------------------------------------------------


def _check_pattern(pattern: str) -> str:
    """Check that an image-sequence pattern names at least its first frame.

    Parameters
    ----------
    pattern : str
        A printf pattern such as ``frames/f%04d.png``.

    Returns
    -------
    str
        The pattern made absolute.

    Raises
    ------
    ValueError
        When the string holds no ``%d``-style field.
    FileNotFoundError
        When neither frame 0 nor frame 1 exists.
    """
    pattern = os.fspath(pattern)
    try:
        first, second = pattern % 0, pattern % 1
    except TypeError as exc:
        raise ValueError(
            f"{pattern!r} is not a frame pattern such as 'f%04d.png'; "
            "pass a list of (image, seconds) pairs for single images"
        ) from exc
    # ffmpeg's image2 demuxer starts at 0 or 1; accept either.
    if not (os.path.isfile(first) or os.path.isfile(second)):
        raise FileNotFoundError(f"no frame found for pattern {pattern} (looked for {first})")
    return os.path.abspath(pattern)


def images_to_video(
    images: str | Sequence[TimedStill],
    output_video: str,
    frame_rate: float = 30,
    *,
    output_frame_rate: float | None = None,
    crf: int = 18,
    preset: str = "medium",
    audio: str | None = None,
    audio_bitrate: str = "160k",
    duration: float | None = None,
) -> None:
    """Encode a frame sequence, or images each held for its duration, into a video.

    Parameters
    ----------
    images : str or sequence of (str, float)
        Either a printf pattern naming frames on disk (``"f%04d.png"``), read
        at ``frame_rate``, or a list of ``(image, seconds)`` pairs.
    output_video : str
        The ``.mp4`` to write.
    frame_rate : float
        For a pattern, the rate the frames were drawn at. For pairs, the
        output frame rate.
    output_frame_rate : float, optional
        Resample the output to this rate (a 24 fps drawing delivered at
        30 fps). Defaults to ``frame_rate``.
    crf : int
        x264 quality (default 18).
    preset : str
        x264 preset (default ``"medium"``, the libx264 default).
    audio : str, optional
        An audio file muxed as AAC, starting at 0.
    audio_bitrate : str
        AAC bitrate (default ``"160k"``).
    duration : float, optional
        Cut the output at this many seconds. Pairs default to the sum of
        their durations; a pattern defaults to its frame count.

    Raises
    ------
    ValueError
        On an empty list, a bad duration, or a string that is not a pattern.
    FileNotFoundError
        When an image, the first frame of the pattern or the audio is missing.

    Examples
    --------
    >>> images_to_video("frames/f%04d.png", "out.mp4", frame_rate=24,
    ...                 output_frame_rate=30, audio="voice.wav",
    ...                 duration=12.5)  # doctest: +SKIP
    >>> images_to_video([("title.png", 2.0), ("end.png", 1.25)], "cards.mp4")  # doctest: +SKIP
    """
    out_rate = output_frame_rate or frame_rate
    _check_seconds(out_rate, "frame rate")
    if duration is not None:
        duration = _check_seconds(duration, "duration")
    audio_path = _check_file(audio, "audio") if audio is not None else None

    with osh.temporary_folder() as folder:
        # A string is a frame pattern, anything else a list of timed stills.
        if isinstance(images, (str, os.PathLike)):
            pattern = _check_pattern(images)
            _refuse_output_over_input(output_video, [audio_path or ""])
            video = ffmpeg.input(pattern, framerate=frame_rate).video
        else:
            stills = _check_timed_stills(images, "image")
            _refuse_output_over_input(output_video, [p for p, _ in stills] + [audio_path or ""])
            # The manifest's last entry repeats the final image, so the total
            # is cut explicitly rather than left to the demuxer.
            if duration is None:
                duration = sum(seconds for _, seconds in stills)
            video = _timed_stills_input(stills, folder, "stills.txt")
        # fps turns the demuxer's variable timing into constant frames.
        video = video.filter("fps", out_rate)

        out_kwargs = _h264_kwargs(crf, preset)
        out_kwargs["r"] = out_rate
        if duration is not None:
            out_kwargs["t"] = _seconds_text(duration)
        streams = [video]
        if audio_path is not None:
            streams.append(ffmpeg.input(audio_path).audio)
            out_kwargs.update({"acodec": "aac", "audio_bitrate": audio_bitrate})
        else:
            out_kwargs["an"] = None
        _run(ffmpeg.output(*streams, output_video, **out_kwargs))

    assert is_valid_video_file(output_video), f"Failed to write images_to_video:\n\t{output_video}"


# ---------------------------------------------------------------------------
# slideshow
# ---------------------------------------------------------------------------


def _check_overlays(overlays: Sequence[TimedOverlay]) -> list[TimedOverlay]:
    """Validate ``(png, start, end, x, y)`` overlays.

    Parameters
    ----------
    overlays : sequence of tuple
        The overlays to check.

    Returns
    -------
    list of tuple
        The overlays with absolute paths and float times.

    Raises
    ------
    ValueError
        On a malformed tuple or a window that ends before it starts.
    FileNotFoundError
        When an overlay image is missing.
    """
    checked: list[TimedOverlay] = []
    for index, item in enumerate(overlays, 1):
        if isinstance(item, (str, bytes)) or len(item) != 5:
            raise ValueError(f"overlay {index} must be (png, start, end, x, y), got {item!r}")
        png, start, end, x, y = item
        # Reuse the enable-expression check: it refuses a reversed window.
        _enable_expression(start, end)
        checked.append((_check_file(png, f"overlay {index}"), float(start), float(end), x, y))
    return checked


def _slide_stream(
    path: str,
    seconds: float,
    frame_rate: float,
    zoom: float | None,
    size: tuple[int, int] | None,
):
    """Open one slide as a looped still and shape it for the cross-fades.

    Parameters
    ----------
    path : str
        The slide image.
    seconds : float
        How long this input lasts (its display time plus the fade that
        overlaps the next slide).
    frame_rate : float
        Output frame rate.
    zoom : float or None
        Total zoom over the slide (``0.04`` goes from 1 to 1.04), centred.
    size : tuple of int or None
        Output ``(width, height)``.

    Returns
    -------
    ffmpeg.nodes.FilterableStream
        The slide's video stream in ``yuv420p``.
    """
    stream = ffmpeg.input(path, loop=1, framerate=frame_rate, t=_seconds_text(seconds)).video
    if zoom:
        if size is None:
            raise ValueError("a zoom needs the output size")
        # zoompan on a large still rendered smaller keeps the slow zoom free of
        # the one-pixel jitter it shows at native size.
        frames = int(seconds * frame_rate)
        width, height = size
        stream = stream.filter(
            "zoompan",
            z=f"1+{zoom}*on/{frames}",
            x="iw/2-(iw/zoom/2)",
            y="ih/2-(ih/zoom/2)",
            d=1,
            s=f"{width}x{height}",
            fps=frame_rate,
        ).filter("format", "yuv420p")
        return stream
    if size:
        # Letterbox into the requested frame without distorting the slide.
        width, height = size
        stream = stream.filter(
            "scale", width, height, force_original_aspect_ratio="decrease"
        ).filter("pad", width, height, "(ow-iw)/2", "(oh-ih)/2", color="black")
    # xfade refuses inputs whose pixel format or aspect ratio differ.
    return stream.filter("format", "yuv420p").filter("setsar", 1)


def slideshow(
    slides: Sequence[TimedStill],
    output_video: str,
    *,
    transition: str | None = "fade",
    transition_duration: float = 0.5,
    zoom: float | None = None,
    size: tuple[int, int] | None = None,
    frame_rate: float = 30,
    audio: str | None = None,
    audio_delay: float = 0.0,
    overlays: Sequence[TimedOverlay] | None = None,
    crf: int = 18,
    preset: str = "slow",
    audio_bitrate: str = "160k",
) -> float:
    """Render stills as a slideshow with cross-fades, a slow zoom, narration and overlays.

    Slide ``k`` is on screen for its own duration; the transition into the
    next slide starts when that duration ends, so slide ``k + 1`` appears at
    the sum of the durations before it and the video lasts the sum of all
    durations. Each input is extended by ``transition_duration`` so the fade
    has frames of both slides to blend.

    Parameters
    ----------
    slides : sequence of (str, float)
        ``(image, seconds)`` pairs, in order.
    output_video : str
        The ``.mp4`` to write.
    transition : str or None
        An ffmpeg ``xfade`` transition (``"fade"``, ``"wipeleft"``,
        ``"slideup"``...). ``None`` or ``"none"`` cuts from slide to slide.
    transition_duration : float
        Seconds of each transition (default 0.5). It may not exceed any
        slide's duration.
    zoom : float, optional
        A slow centred zoom over each slide, as the total zoom gained
        (``0.04`` goes from 1 to 1.04). Rendered at ``size``.
    size : tuple of int, optional
        Output ``(width, height)``. With ``zoom`` it defaults to the first
        slide's size; without, slides are letterboxed to it, or used as they
        are when it is ``None`` (they must then share one size).
    frame_rate : float
        Output frame rate (default 30).
    audio : str, optional
        A narration track, AAC in the output.
    audio_delay : float
        Seconds of silence before the narration starts (default 0). The
        narration is padded with silence, or cut, to the video's length.
    overlays : sequence of (str, float, float, x, y), optional
        PNG overlays, each shown only between its start and end (output
        seconds) at position ``(x, y)``, drawn in list order.
    crf : int
        x264 quality (default 18).
    preset : str
        x264 preset (default ``"slow"``).
    audio_bitrate : str
        AAC bitrate (default ``"160k"``).

    Returns
    -------
    float
        The length of the video in seconds.

    Raises
    ------
    ValueError
        On an empty list, a bad duration, a transition longer than a slide,
        slides of different sizes with no ``size``, or a malformed overlay.
    FileNotFoundError
        When a slide, an overlay or the audio is missing.

    Examples
    --------
    >>> slideshow([("s1.jpg", 4.2), ("s2.jpg", 6.0)], "show.mp4",
    ...           zoom=0.04, size=(1080, 1080), audio="narration.wav",
    ...           audio_delay=1.0)  # doctest: +SKIP
    10.2
    """
    # Validate everything before ffmpeg runs, so a mistake reads as a sentence.
    stills = _check_timed_stills(slides, "slide")
    checked_overlays = _check_overlays(overlays or [])
    audio_path = _check_file(audio, "audio") if audio is not None else None
    audio_delay = _check_seconds(audio_delay, "audio_delay", allow_zero=True)
    _check_seconds(frame_rate, "frame rate")
    if transition in (None, "", "none"):
        transition = None
    fade = _check_seconds(transition_duration, "transition_duration", allow_zero=True)
    if transition is None:
        fade = 0.0
    # A fade longer than a slide would overlap the next one: refuse it.
    if fade > 0 and len(stills) > 1:
        for index, (_, seconds) in enumerate(stills, 1):
            if fade > seconds:
                raise ValueError(
                    f"transition_duration ({fade} s) is longer than slide {index} "
                    f"({seconds} s); shorten the transition or lengthen the slide"
                )
    sources = [p for p, _ in stills] + [o[0] for o in checked_overlays] + [audio_path or ""]
    _refuse_output_over_input(output_video, sources)

    # The frame size: given, or read from the first slide for the zoom.
    if size is not None:
        size = (int(size[0]), int(size[1]))
    elif zoom:
        size = _image_size(stills[0][0])
    else:
        sizes = {_image_size(path) for path, _ in stills}
        if len(sizes) > 1:
            raise ValueError(
                f"slides have different sizes {sorted(sizes)}; pass size=(width, height)"
            )

    # Slide starts are the running sum of the durations before each one.
    starts: list[float] = []
    clock = 0.0
    for _, seconds in stills:
        starts.append(clock)
        clock += seconds
    total = clock

    # Every slide but the last lasts one fade longer, the overlap with the next.
    streams = []
    for index, (path, seconds) in enumerate(stills):
        extra = fade if index < len(stills) - 1 else 0.0
        streams.append(_slide_stream(path, seconds + extra, frame_rate, zoom, size))

    # Chain the slides: xfade at each slide's start, or a plain concat.
    if transition is None:
        video = streams[0] if len(streams) == 1 else ffmpeg.concat(*streams, v=1, a=0)
    else:
        video = streams[0]
        for index in range(1, len(streams)):
            video = ffmpeg.filter(
                [video, streams[index]],
                "xfade",
                transition=transition,
                duration=fade,
                offset=_seconds_text(starts[index]),
            )

    # Overlays come after the fades, so they sit on top of every transition.
    for png, start, end, x, y in checked_overlays:
        if start >= total:
            logger.warning(f"overlay {png} starts at {start} s, after the video ends ({total} s)")
        video = ffmpeg.overlay(
            video, ffmpeg.input(png), x=x, y=y, enable=_enable_expression(start, end)
        )

    out_kwargs = _h264_kwargs(crf, preset)
    out_kwargs["t"] = _seconds_text(total)
    outputs = [video]
    if audio_path is not None:
        # Delay, pad with silence, then cut: the track always spans the video.
        narration = _delayed(ffmpeg.input(audio_path).audio, audio_delay)
        narration = narration.filter("apad").filter("atrim", 0, _seconds_text(total))
        outputs.append(narration)
        out_kwargs.update({"acodec": "aac", "audio_bitrate": audio_bitrate})
    else:
        out_kwargs["an"] = None
    _run(ffmpeg.output(*outputs, output_video, **out_kwargs))

    assert is_valid_video_file(output_video), f"Failed to write slideshow:\n\t{output_video}"
    return total


# ---------------------------------------------------------------------------
# stack_videos
# ---------------------------------------------------------------------------


def _is_still(path: str) -> bool:
    """Tell whether a path names a still image by its extension.

    Parameters
    ----------
    path : str
        A file path.

    Returns
    -------
    bool
        ``True`` for PNG, JPEG, WebP, BMP and TIFF.

    Examples
    --------
    >>> _is_still("footer.PNG"), _is_still("clip.mp4")
    (True, False)
    """
    return os.path.splitext(path)[1].lstrip(".").lower() in _STILL_EXTENSIONS


def stack_videos(
    inputs: Sequence[str | Sequence[TimedStill]],
    output_video: str,
    *,
    axis: str = "vertical",
    frame_rate: float = 30,
    duration: float | None = None,
    audio: str | None = None,
    crf: int = 18,
    preset: str = "medium",
    audio_bitrate: str = "160k",
) -> float:
    """Stack several streams top to bottom (or left to right) into one video.

    Each part is a video, a still image (looped for the whole output, a
    header or a footer), or a list of ``(image, seconds)`` pairs (slides,
    caption bands). A video or a timed list that ends early holds its last
    frame until the output ends.

    Parameters
    ----------
    inputs : sequence
        At least two parts, first on top (or on the left).
    output_video : str
        The ``.mp4`` to write.
    axis : {"vertical", "horizontal"}
        ``"vertical"`` stacks with ``vstack`` (equal widths required),
        ``"horizontal"`` with ``hstack`` (equal heights required).
    frame_rate : float
        Output frame rate (default 30).
    duration : float, optional
        Length of the output. Defaults to the longest video or timed list;
        required when every part is a still.
    audio : str, optional
        An audio file muxed as AAC from 0, cut at ``duration``
        (:func:`mix_audio_tracks` builds one from several tracks).
    crf : int
        x264 quality (default 18).
    preset : str
        x264 preset (default ``"medium"``).
    audio_bitrate : str
        AAC bitrate (default ``"160k"``).

    Returns
    -------
    float
        The length of the video in seconds.

    Raises
    ------
    ValueError
        On fewer than two parts, an unknown axis, parts whose widths (or
        heights) differ, or only stills with no ``duration``.
    FileNotFoundError
        When a part or the audio is missing.

    Examples
    --------
    >>> stack_videos(["header.png", [("s1.png", 3.0), ("s2.png", 2.5)],
    ...               "captions.mp4", "footer.png"], "stacked.mp4")  # doctest: +SKIP
    5.5
    """
    if axis not in ("vertical", "horizontal"):
        raise ValueError(f"axis must be 'vertical' or 'horizontal', got {axis!r}")
    if len(inputs) < 2:
        raise ValueError(f"stack_videos needs at least two parts, got {len(inputs)}")
    _check_seconds(frame_rate, "frame rate")
    audio_path = _check_file(audio, "audio") if audio is not None else None

    # Normalise each part to ("still" | "video" | "timed", payload, first file).
    parts: list[tuple[str, str | Sequence[TimedStill], str]] = []
    lengths: list[float] = []
    for index, part in enumerate(inputs, 1):
        if isinstance(part, (str, os.PathLike)):
            path = _check_file(part, f"part {index}")
            if _is_still(path):
                parts.append(("still", path, path))
            else:
                parts.append(("video", path, path))
                lengths.append(video_duration(path))
        else:
            stills = _check_timed_stills(part, f"image of part {index}")
            parts.append(("timed", stills, stills[0][0]))
            lengths.append(sum(seconds for _, seconds in stills))
    sources = [p for _, _, p in parts] + [audio_path or ""]
    _refuse_output_over_input(output_video, sources)

    if duration is not None:
        duration = _check_seconds(duration, "duration")
    elif lengths:
        duration = max(lengths)
    else:
        raise ValueError("every part is a still image: pass duration=")

    # vstack needs one width, hstack one height: say which part is off.
    sizes = [_image_size(first) for _, _, first in parts]
    side = 0 if axis == "vertical" else 1
    if len({s[side] for s in sizes}) > 1:
        what = "widths" if axis == "vertical" else "heights"
        raise ValueError(f"parts must share their {what} to stack {axis}ly, got sizes {sizes}")

    with osh.temporary_folder() as folder:
        streams = []
        for index, (kind, payload, _) in enumerate(parts):
            if kind == "still":
                # loop=1 repeats the image forever; -t ends the output.
                stream = ffmpeg.input(payload, loop=1, framerate=frame_rate).video
                stream = stream.filter("fps", frame_rate)
            else:
                if isinstance(payload, str):  # kind == "video"
                    stream = ffmpeg.input(payload).video
                else:
                    stream = _timed_stills_input(payload, folder, f"part-{index}.txt")
                # stop=-1 clones the last frame without end: a short part
                # holds still instead of ending the stack.
                stream = stream.filter("fps", frame_rate).filter("tpad", stop=-1, stop_mode="clone")
            streams.append(stream.filter("setsar", 1))

        stacker = "vstack" if axis == "vertical" else "hstack"
        video = ffmpeg.filter(streams, stacker, inputs=len(streams)).filter("format", "yuv420p")

        out_kwargs = _h264_kwargs(crf, preset)
        out_kwargs.update({"r": frame_rate, "t": _seconds_text(duration)})
        outputs = [video]
        if audio_path is not None:
            outputs.append(ffmpeg.input(audio_path).audio)
            out_kwargs.update({"acodec": "aac", "audio_bitrate": audio_bitrate})
        else:
            out_kwargs["an"] = None
        _run(ffmpeg.output(*outputs, output_video, **out_kwargs))

    assert is_valid_video_file(output_video), f"Failed to write stack_videos:\n\t{output_video}"
    return duration


# ---------------------------------------------------------------------------
# mix_audio_tracks
# ---------------------------------------------------------------------------


def _check_track(track: AudioTrack | str, index: int) -> AudioTrack:
    """Validate one track of a mix, turning a bare path into a track.

    Parameters
    ----------
    track : AudioTrack or str
        The track, or a path played from 0.
    index : int
        Its 1-based position, for errors.

    Returns
    -------
    AudioTrack
        A new track with an absolute path.

    Raises
    ------
    ValueError
        On a negative delay, a bad cut or a bad tempo.
    FileNotFoundError
        When the file is missing.
    """
    if isinstance(track, (str, os.PathLike)):
        track = AudioTrack(path=os.fspath(track))
    path = _check_file(track.path, f"audio track {index}")
    _check_seconds(track.delay, f"delay of audio track {index}", allow_zero=True)
    if track.start is not None:
        _check_seconds(track.start, f"start of audio track {index}", allow_zero=True)
    if track.end is not None:
        _check_seconds(track.end, f"end of audio track {index}")
    if track.start is not None and track.end is not None and track.end <= track.start:
        raise ValueError(f"audio track {index}: end ({track.end}) must come after start")
    if not math.isfinite(track.tempo) or track.tempo <= 0:
        raise ValueError(f"audio track {index}: tempo must be positive, got {track.tempo!r}")
    # A new object: the caller's track stays as it was.
    return AudioTrack(path, track.delay, track.start, track.end, track.tempo)


def mix_audio_tracks(
    tracks: Sequence[AudioTrack | str],
    output_audio: str,
    *,
    duration: float | None = None,
    sample_rate: int | None = None,
) -> None:
    """Mix several audio tracks, each cut, sped up and placed at its own time.

    The tracks are summed without the level drop ``amix`` applies by default
    (``normalize=0``), so sentences placed one after the other keep their
    loudness.

    Parameters
    ----------
    tracks : sequence of AudioTrack or str
        The tracks. A bare path is played whole from 0.
    output_audio : str
        The file to write; its extension picks the codec (``.wav`` writes PCM).
    duration : float, optional
        Pad with silence or cut the mix to this length. Defaults to the end of
        the last track.
    sample_rate : int, optional
        Resample the mix (default: ffmpeg's choice, the inputs' rate).

    Raises
    ------
    ValueError
        On an empty list or a bad track setting.
    FileNotFoundError
        When a track's file is missing.

    Examples
    --------
    >>> mix_audio_tracks([AudioTrack("voice.wav", delay=0.6, start=0, end=4.2, tempo=1.1),
    ...                   AudioTrack("voice.wav", delay=7.0, start=4.5, end=9.0, tempo=1.1)],
    ...                  "mix.wav")  # doctest: +SKIP
    """
    if len(tracks) == 0:
        raise ValueError("no audio track given: the list is empty")
    checked = [_check_track(track, index) for index, track in enumerate(tracks, 1)]
    _refuse_output_over_input(output_audio, [t.path for t in checked])
    if duration is not None:
        duration = _check_seconds(duration, "duration")

    # One input per track: the same file may feed several tracks.
    streams = []
    for track in checked:
        stream = ffmpeg.input(track.path).audio
        if track.start is not None or track.end is not None:
            cut = {}
            if track.start is not None:
                cut["start"] = track.start
            if track.end is not None:
                cut["end"] = track.end
            # asetpts restarts the clock at 0 so the delay counts from there.
            stream = stream.filter("atrim", **cut).filter("asetpts", "PTS-STARTPTS")
        stream = _atempo_chain(stream, track.tempo)
        streams.append(_delayed(stream, track.delay))

    if len(streams) == 1:
        mixed = streams[0]
    else:
        mixed = ffmpeg.filter(streams, "amix", inputs=len(streams), normalize=0)
    out_kwargs: dict = {}
    if duration is not None:
        # apad makes the stream endless; -t then fixes the exact length.
        mixed = mixed.filter("apad")
        out_kwargs["t"] = _seconds_text(duration)
    if sample_rate:
        out_kwargs["ar"] = sample_rate
    _run(ffmpeg.output(mixed, output_audio, **out_kwargs))
    osh.checkfile(output_audio, msg=f"Failed to write mix_audio_tracks: {output_audio}")
