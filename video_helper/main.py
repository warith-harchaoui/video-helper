"""
video_helper.main
=================

Implementation module for ``video_helper``: frame extraction across
three backends (VidGear / PyAV / ffmpeg-pipe), file-level conversion,
sparse / range / interval indexing, hwaccel routing, scale-fit-and-pad,
multi-destination yields (numpy / torch / pil), and small ffmpeg-shelled
helpers (chunk extraction, concatenation, subtitle burn-in, …).

Usage Example
-------------
>>> from video_helper.main import extract_frames, video_dimensions
>>> info = video_dimensions("clip.mp4")
>>> for frame in extract_frames("clip.mp4", frame_step=5):
...     # frame.shape == (H, W, 3), BGR uint8
...     pass

The public surface is re-exported from ``video_helper`` (the package
``__init__``); prefer ``import video_helper as vh`` and call
``vh.extract_frames(...)`` instead of touching this module directly.

Author
------
Warith Harchaoui, Ph.D. — https://linkedin.com/in/warith-harchaoui/
"""

# ``from __future__ import annotations`` makes every annotation a string at
# runtime (PEP 563). It lets us reference forward / optional types (e.g.
# ``torch.Tensor``, ``av.VideoFrame``) in signatures without importing the
# heavy optional dependency at module import time — the annotation is only
# evaluated by tooling, never executed.
from __future__ import annotations

import contextlib
import fcntl
import functools
import json
import logging
import os
import platform
import re
import shutil
import subprocess
import tempfile
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING

import cv2
import ffmpeg
import numpy as np
import os_helper as osh
from vidgear.gears import VideoGear

# ``torch`` is an *optional* extra: import it only for type-checking so the
# ``torch.device`` / ``torch.Tensor`` annotations resolve for tooling, while
# runtime import stays lazy (inside the functions that need it).
if TYPE_CHECKING:  # pragma: no cover — types only, never executed at runtime
    import av
    import torch

logger = logging.getLogger(__name__)

# Logging goes through os-helper (``osh.info/warning/error/debug``), the shared
# logging surface for the AI Helpers suite. It respects ``osh.verbosity(...)``
# so the embedding application controls output from one place — no bare
# ``print`` and no per-module stdlib logger (rule 6).

# File extensions we accept as "video". Kept as a plain list (not a set) so
# error messages can show a stable, human-ordered list; membership tests are
# case-normalized at the call site.
video_extensions: list[str] = [
    "mp4",
    "avi",
    "mov",
    "wmv",
    "flv",
    "mkv",
    "webm",
    "mpeg",
    "mpg",
    "m4v",
    "3gp",
    "ogv",
    "mxf",
    "ts",
    "vob",
    "m2ts",
    "mts",
    "rm",
    "asf",
]


def extract_unique_colors(srt_file_path: str) -> set[str]:
    """
    Extract all unique hex color codes from an SRT file.

    Parameters
    ----------
    srt_file_path : str
        Path to the input .srt file.

    Returns
    -------
    set[str]
        A set of unique hex color codes found in the .srt file.

    Usage
    -----
    >>> srt_file = "subtitles.srt"
    >>> unique_colors = extract_unique_colors(srt_file)
    >>> print(unique_colors)
    {'#FF0000', '#00FF00', '#0000FF'}
    """
    color_tag_pattern = re.compile(r'<font color="(#\w{6})">', re.IGNORECASE)
    unique_colors = set()

    with open(srt_file_path, encoding="utf-8") as srt_file:
        for line in srt_file:
            # Find all occurrences of <font color="#RRGGBB">
            matches = color_tag_pattern.findall(line)
            # Add all found hex colors to the set (uppercase to avoid duplicates)
            unique_colors.update([match.upper() for match in matches])

    return unique_colors


def _generate_css_from_colors(color_codes: set[str], css_file_path: str) -> None:
    """
    Generate a CSS file with styles for each unique color code.

    Parameters
    ----------
    color_codes : set[str]
        A set of unique hex color codes.
    css_file_path : str
        Path to save the generated CSS file.

    Usage
    -----
    >>> unique_colors = {'#FF0000', '#00FF00', '#0000FF'}
    >>> css_file = "styles.css"
    >>> _generate_css_from_colors(unique_colors, css_file)
    """
    with open(css_file_path, "w", encoding="utf-8") as css_file:
        for color in color_codes:
            # Strip the '#' from the color code for the class name and use the hex code for styling
            class_name = color.replace("#", "").lower()
            css_file.write(f"::cue(.{class_name}) {{ color: {color}; }}\n")

    logger.info(f"CSS file generated: {css_file_path}")


def srt2vtt(
    srt_file_path: str, vtt_file_path: str | None = None, css_file_path: str | None = None
) -> None:
    """
    Convert an SRT subtitle file to WebVTT, preserving font colors and emitting a companion CSS file.

    Any ``<font color="#RRGGBB">…</font>`` tag in the SRT is rewritten as a
    WebVTT ``<c.<hex_lowercase>>…</c>`` cue class, and a stylesheet binding
    each class to its color is written next to the VTT.

    Parameters
    ----------
    srt_file_path : str
        Path to the input .srt file.
    vtt_file_path : str, optional
        Path to the output .vtt file. Defaults to ``<srt_stem>.vtt`` next
        to the input.
    css_file_path : str, optional
        Path to the output .css file. Defaults to ``<srt_stem>.css`` next
        to the input.

    Examples
    --------
    >>> srt2vtt("subtitles.srt")
    >>> srt2vtt("subtitles.srt", "out.vtt", "out.css")
    """
    unique_colors = extract_unique_colors(srt_file_path)

    folder, stem, _ = osh.folder_name_ext(srt_file_path)
    if vtt_file_path is None or osh.emptystring(vtt_file_path):
        vtt_file_path = osh.join([folder, stem + ".vtt"])
    if css_file_path is None or osh.emptystring(css_file_path):
        css_file_path = osh.join([folder, stem + ".css"])

    _generate_css_from_colors(unique_colors, css_file_path)

    def convert_color_tags(line: str) -> str:
        """Rewrite ``<font color="#RRGGBB">…</font>`` as ``<c.rrggbb>…</c>``."""
        color_tag_pattern = re.compile(r'<font color="(#\w{6})">(.*?)<\/font>', re.IGNORECASE)

        def replace_color(match: re.Match) -> str:
            """Turn one regex match of a ``<font color>`` tag into a VTT ``<c>``.

            Parameters
            ----------
            match : re.Match
                Match with group 1 = ``#RRGGBB`` color, group 2 = inner text.

            Returns
            -------
            str
                ``<c.rrggbb>text</c>`` — the WebVTT class-cue equivalent, with
                the color used as a lowercase CSS class name (see the sidecar
                CSS produced by ``_generate_css_from_colors``).
            """
            # Normalize the hex to uppercase for the human-facing value, but
            # derive the CSS class name in lowercase without the leading '#'.
            color_code = match.group(1).upper()
            text = match.group(2)
            class_name = color_code.replace("#", "").lower()
            return f"<c.{class_name}>{text}</c>"

        return color_tag_pattern.sub(replace_color, line)

    with open(srt_file_path, encoding="utf-8") as srt_file:
        lines = srt_file.readlines()

    with open(vtt_file_path, "w", encoding="utf-8") as vtt_file:
        vtt_file.write("WEBVTT\n\n")
        for line in lines:
            line = convert_color_tags(line)
            # WebVTT uses '.' for the fractional separator in timecodes; SRT uses ','.
            if "-->" in line:
                line = line.replace(",", ".")
            vtt_file.write(line)

    logger.info(f"WebVTT saved: {vtt_file_path}")


def _refuse_output_over_input(output_path: str | None, inputs: list[str]) -> None:
    """Refuse a destination that is also one of the sources.

    Every writer here hands ffmpeg ``overwrite_output=True``, so pointing the
    destination at a source truncates that source while ffmpeg is still reading
    it. Two of them did it **without raising at all**: measured on disk,
    ``extract_video_chunk(v, 0.2, 0.8, v)`` replaced a 41 781-byte video with a
    10 604-byte fragment of itself, and ``concat_videos([v, w], v)`` overwrote
    `v`, both returning normally. The caller is told nothing and the original is
    gone.

    The remaining writers happened to fail with an opaque ffmpeg error instead,
    leaving the input intact by luck rather than by design. They are guarded too,
    so the answer is the same sentence everywhere and so a later refactor cannot
    turn their luck into the silent case.

    Paths go through :func:`os_helper.relative2absolute_path`, so ``v.mp4``,
    ``./v.mp4`` and ``sub/../v.mp4`` are recognised as one file.

    Parameters
    ----------
    output_path : str or None
        The destination about to be written; None means not yet derived.
    inputs : list of str
        Every path this operation reads.

    Raises
    ------
    ValueError
        When the destination resolves to one of the inputs.

    Examples
    --------
    >>> _refuse_output_over_input("out.mp4", ["a.mp4", "b.mp4"]) is None
    True
    >>> _refuse_output_over_input("a.mp4", ["a.mp4"])
    Traceback (most recent call last):
    ValueError: a.mp4 is both an input and the output; refusing to overwrite a source file
    """
    if osh.emptystring(output_path):
        # Not yet settled: the caller left the destination to the function,
        # which derives it from the input's name. `compress_video` is the one
        # writer here that allows it, and calling this guard before that
        # derivation is how it should be called -- the derived name is checked
        # on the second call, once it exists.
        return
    target = osh.relative2absolute_path(output_path)
    for source in inputs:
        if source and osh.relative2absolute_path(source) == target:
            raise ValueError(
                f"{source} is both an input and the output; refusing to overwrite a source file"
            )


class FfmpegError(ffmpeg.Error):
    """An ffmpeg or ffprobe failure whose message carries ffmpeg's own reason.

    ``str(ffmpeg.Error)`` is a fixed text ("see stderr output for detail"), so a
    caller, a log line or an HTTP answer lost the reason. This subclass keeps
    ``stdout`` and ``stderr`` as ffmpeg-python fills them, hence every
    ``except ffmpeg.Error`` still catches it, while ``str()`` names what ffmpeg
    was doing and ends on the last lines of its stderr.

    Parameters
    ----------
    cmd : str
        ``"ffmpeg"`` or ``"ffprobe"``.
    stdout, stderr : bytes or None
        The captured streams, as ffmpeg-python hands them over.
    what : str
        What the call was doing, such as ``"ffmpeg could not write out.mp4"``.
    tail_lines : int
        How many trailing stderr lines the message keeps.
    """

    def __init__(
        self,
        cmd: str,
        stdout: bytes | None,
        stderr: bytes | None,
        *,
        what: str,
        tail_lines: int = 20,
    ) -> None:
        super().__init__(cmd, stdout, stderr)
        text = (stderr or b"").decode("utf-8", errors="replace")
        # Progress lines end in \r: keep only what follows the last one on each line.
        lines = [ln.rsplit("\r", 1)[-1].rstrip() for ln in text.splitlines()]
        tail = "\n".join([ln for ln in lines if ln][-tail_lines:])
        self.args = (f"{what}:\n{tail}" if tail else f"{what} (ffmpeg wrote nothing on stderr)",)


def _run(stream, *, overwrite_output: bool = True) -> None:
    """Run one ffmpeg-python graph, always capturing stderr.

    Every ffmpeg call of this module goes through here. On failure it raises
    :class:`FfmpegError` with the tail of ffmpeg's stderr in the message. On
    success, at ``osh.verbosity() >= 1``, the captured stderr goes to the log
    at INFO, where an uncaptured run used to print it live.

    Parameters
    ----------
    stream : ffmpeg.nodes.OutputStream
        The graph to run.
    overwrite_output : bool
        Pass ``-y`` to ffmpeg.

    Raises
    ------
    FfmpegError
        ffmpeg exited with a non-zero status.
    """
    args = ffmpeg.get_args(stream)  # without -y or global flags, the output file comes last
    target = args[-1] if args else "-"
    # The build banner would fill the tail the message keeps.
    stream = stream.global_args("-hide_banner")
    what = "ffmpeg failed" if target in ("-", os.devnull) else f"ffmpeg could not write {target}"
    try:
        _, err = stream.run(overwrite_output=overwrite_output, capture_stderr=True)
    except ffmpeg.Error as exc:
        raise FfmpegError("ffmpeg", exc.stdout, exc.stderr, what=what) from exc
    if err and osh.verbosity() >= 1:
        logger.info(err.decode("utf-8", errors="replace"))


def _rate(text: str | None) -> float | None:
    """``"30000/1001"`` → 29.97; ``"0/0"``, ``"25/0"``, empty or malformed → None."""
    if not text:
        return None
    num, _, den = str(text).partition("/")
    try:
        value = float(num) / float(den or 1)
    except (ValueError, ZeroDivisionError):
        return None
    return value if value > 0 else None


def _probe_video(video_file: str, http_headers: dict | None = None) -> dict:
    """The one ffprobe reading behind every reader of this module.

    Parameters
    ----------
    video_file : str
        Local path or HTTP / HTTPS URL. A URL gets the read timeout of
        :func:`_rw_timeout_us` and the ``http_headers``.
    http_headers : dict[str, str], optional
        Headers forwarded to ffprobe for a URL; ignored for a local path.

    Returns
    -------
    dict
        ``streams`` and ``format`` (ffprobe's raw lists), ``video`` (the first
        video stream that is not an embedded cover picture), ``width``,
        ``height``, ``duration`` (the stream's, else the container's, else
        None: WebM and Matroska keep it on the container only), ``frame_rate``
        (``r_frame_rate``, else ``avg_frame_rate``, else None when both read
        ``0/0``), ``vcodec`` and ``has_sound``.

    Raises
    ------
    FileNotFoundError
        A local path that does not exist.
    FfmpegError
        ffprobe could not read the file; the message carries its stderr.
    ValueError
        No video stream, with the file named and the audio-only case told apart.
    """
    is_url = video_file.startswith(("http://", "https://"))
    if not is_url:
        osh.checkfile(video_file, msg=f"Video file not found: {video_file}")

    probe_kwargs: dict = {}
    if is_url:
        # Bound the read before anything else: an unbounded probe of a stalled
        # URL never returns. See _rw_timeout_us.
        timeout_us = _rw_timeout_us()
        if timeout_us > 0:
            probe_kwargs["rw_timeout"] = timeout_us
        if http_headers:
            # ffmpeg expects a single CRLF-separated string before -i.
            probe_kwargs["headers"] = (
                "\r\n".join(f"{k}: {v}" for k, v in http_headers.items()) + "\r\n"
            )
    try:
        probe = ffmpeg.probe(video_file, **probe_kwargs)
    except ffmpeg.Error as exc:
        raise FfmpegError(
            "ffprobe", exc.stdout, exc.stderr, what=f"ffprobe could not read {video_file}"
        ) from exc

    streams = probe.get("streams") or []
    fmt = probe.get("format") or {}
    video = next(
        (
            s
            for s in streams
            if s.get("codec_type") == "video"
            and not (s.get("disposition") or {}).get("attached_pic")
        ),
        None,
    )
    has_sound = any(s.get("codec_type") == "audio" for s in streams)
    if video is None:
        # A file with no video stream is almost always a caller reaching for
        # the wrong half of a deliberate split -- audio belongs to
        # audio-helper -- rather than a corrupt input. Name the other half.
        # An embedded cover picture does not count as a video stream.
        what = "it is audio-only" if has_sound else "it has no decodable video stream"
        raise ValueError(
            f"{video_file}: {what}, and video-helper requires a video stream. "
            "For an audio file use audio_helper.get_audio_duration or "
            "audio_helper.load_audio."
        )
    duration = None
    for raw in (video.get("duration"), fmt.get("duration")):
        if raw is None:
            continue
        try:
            duration = float(raw)
        except (TypeError, ValueError):
            continue
        break
    return {
        "streams": streams,
        "format": fmt,
        "video": video,
        "width": int(video.get("width") or 0),
        "height": int(video.get("height") or 0),
        "duration": duration,
        "frame_rate": _rate(video.get("r_frame_rate")) or _rate(video.get("avg_frame_rate")),
        "vcodec": video.get("codec_name"),
        "has_sound": has_sound,
    }


def is_valid_video_file(video_file: str) -> bool:
    """
    Check that ``video_file`` exists, has a known video extension, and contains a video stream.

    Combines an extension check (against :data:`video_extensions`) with an
    ``ffprobe`` invocation so both a fake ``.mp4`` (no video stream) and a
    real video renamed to ``.xyz`` are rejected.

    HTTP / HTTPS URLs short-circuit to ``True``: the only way to truly
    validate a remote URL is to spend bandwidth fetching part of the
    stream, and ffmpeg will surface a clear error downstream if the URL
    is bad. Callers passing a yt-dlp-resolved direct URL (with
    ``http_headers``) wouldn't even get past this gate otherwise.

    Parameters
    ----------
    video_file : str
        Path to the input video file, or an HTTP / HTTPS URL.

    Returns
    -------
    bool
        True iff the file exists, ffprobe finds at least one video stream,
        and the extension is in :data:`video_extensions` — OR
        ``video_file`` is an HTTP / HTTPS URL.
    """
    # HTTP / HTTPS URLs are trusted: ffprobe / ffmpeg-on-pipe surface a
    # clear error later if the URL is invalid, and there is no way to
    # cheaply verify a remote stream's contents without downloading.
    if video_file.startswith(("http://", "https://")):
        return True

    if not osh.file_exists(video_file):
        logger.info(f"Video file not found: {video_file}")
        return False

    try:
        _probe_video(video_file)
        valid = True
    except Exception:
        valid = False

    _, _, ext = osh.folder_name_ext(video_file)
    if ext.lower() not in video_extensions:
        valid = False

    logger.info(f"Video file {video_file} is {'valid' if valid else 'invalid'}")
    return valid


def video_dimensions(video_file: str, http_headers: dict | None = None) -> dict:
    """
    Get the dimensions of a video file (or URL) using ``ffmpeg-python``.

    Returned keys: ``width``, ``height``, ``duration``, ``frame_rate``,
    ``has_sound``.

    Parameters
    ----------
    video_file : str
        Path to the input video file, OR an HTTP / HTTPS URL (e.g. a
        yt-dlp-resolved direct media URL).
    http_headers : dict[str, str], optional
        HTTP headers (User-Agent, Referer, Cookie, …) forwarded to
        ffprobe via ``-headers``. Required when ``video_file`` is a URL
        that needs specific headers — e.g. yt-dlp-resolved YouTube live,
        members-only, age-gated content. Ignored when ``video_file`` is
        a local path.

    Returns
    -------
    dict
        ``{"width": int, "height": int, "duration": float,
        "frame_rate": float, "has_sound": bool}``.

    Examples
    --------
    >>> d = video_dimensions("video.mp4")
    >>> print(d)
    {'width': 1920, 'height': 1080, 'duration': 10.0, 'frame_rate': 30.0, 'has_sound': True}

    Notes
    -----
    Reads through :func:`_probe_video`, the one ffprobe reading of the
    module. The duration comes from the video stream, else from the
    container (WebM and Matroska keep it there only). The frame rate is
    ``r_frame_rate``, else ``avg_frame_rate`` when the first reads ``0/0``.
    An embedded cover picture is not taken for the video stream.
    ``http_headers`` are passed through ffprobe's ``-headers`` flag so
    URL-protected streams probe correctly.

    Raises
    ------
    ValueError
        If the file carries no video stream (an audio file, most often, cover
        picture or not), states no duration or no frame rate. Audio is
        audio-helper's half of the split; see ``audio_helper.get_audio_duration``.
    FfmpegError
        If ffprobe cannot read the file; the message carries its stderr.
    """
    p = _probe_video(video_file, http_headers)
    if p["duration"] is None:
        raise ValueError(
            f"{video_file}: neither the video stream nor the container states a duration"
        )
    if p["frame_rate"] is None:
        raise ValueError(
            f"{video_file}: unknown frame rate (r_frame_rate and avg_frame_rate both read "
            f"{p['video'].get('r_frame_rate')!r} / {p['video'].get('avg_frame_rate')!r})"
        )
    d = {
        "width": p["width"],
        "height": p["height"],
        "duration": p["duration"],
        "frame_rate": p["frame_rate"],
        "has_sound": p["has_sound"],
    }
    return d


# Caps ffmpeg's own thread pool for the heavy encode paths below (video_converter's
# cross-container transcode, compress_video's hardware and software passes). ffmpeg's
# default (0 = auto) claims every core it can see, which is fine for one isolated process
# but oversubscribes badly the moment two or three of these run at once (a batch job's
# concurrent conversions) — and was observed, on this machine, coinciding with otherwise
# unexplained single-process VideoToolbox session failures under load. 4 leaves headroom
# for whatever else is running (the OS, other batch workers) instead of a single ffmpeg
# call claiming the whole machine. Overridable via VIDEO_HELPER_MAX_THREADS.
_MAX_THREADS = int(os.environ.get("VIDEO_HELPER_MAX_THREADS", "4"))

# Serializes the heavy encode paths (video_converter's transcode, compress_video's report
# encode — both the hardware attempt AND its software fallback) to exactly one at a time,
# system-wide. The machine has one hardware encoder; several callers each requesting a
# VideoToolbox session at once collide and error out, and the resulting software fallback then
# monopolizes a thread for 20-30x longer — which is what actually starves a batch, not the
# original failure. Worse, if the fallback DOES get scheduled for several files concurrently,
# each libx264/libx265 pass spawns _MAX_THREADS of its own, oversubscribing the machine's cores
# and collapsing overall throughput (observed: load average climbing past 100 on a 12-core
# machine running an ingest batch alongside a build's report encode — two separate OS processes,
# each innocently running its own conversion). A plain threading.Semaphore only serializes
# callers inside one Python process; an ffmpeg batch is routinely spread across several
# processes (a download-orchestrator process plus one `notes-helper build` subprocess per item),
# so the lock has to be a real OS-level file lock, not in-memory. Overridable via
# VIDEO_HELPER_FFMPEG_LOCK (path) — same path must be used by every process for the lock to mean
# anything, so change it only if every caller on the machine is updated together. The default
# sits in the OS temporary directory (``tempfile.gettempdir()``), shared by every process of
# the same user, rather than a path written in the code.
_FFMPEG_LOCK_PATH = os.environ.get("VIDEO_HELPER_FFMPEG_LOCK") or os.path.join(
    tempfile.gettempdir(), "video_helper_ffmpeg_encode.lock"
)


@contextlib.contextmanager
def _ffmpeg_serialize() -> Iterator[None]:
    """Hold the system-wide encode lock for the duration of one hardware-or-software ffmpeg pass.

    Blocks until every other process (and every other thread in this one) currently inside this
    context manager has released it — see :data:`_FFMPEG_LOCK_PATH`'s docstring for why a
    cross-process lock, not a semaphore, is required here.
    """
    os.makedirs(os.path.dirname(_FFMPEG_LOCK_PATH) or ".", exist_ok=True)
    with open(_FFMPEG_LOCK_PATH, "a+") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


@functools.cache
def _ffmpeg_listing(flag: str) -> str:
    """What ``ffmpeg -hide_banner <flag>`` prints, read once per process.

    ``flag`` is ``-encoders``, ``-hwaccels`` or ``-filters``: facts about the
    local ffmpeg build, which do not change while the process runs. The answer
    is cached, so a batch of conversions spawns ffmpeg once per question
    instead of once per file. The spawn has a 10 s timeout. A missing ffmpeg,
    a timeout or any spawn failure reads as an empty listing, so each caller
    falls back on its software path.

    Parameters
    ----------
    flag : str
        The listing option passed to ffmpeg.

    Returns
    -------
    str
        ffmpeg's stdout, or ``""``.
    """
    if shutil.which("ffmpeg") is None:
        return ""
    try:
        return subprocess.run(
            ["ffmpeg", "-hide_banner", flag],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def hw_vcodec(software: str, hardware: str) -> str:
    """*hardware* on macOS when the ffmpeg build actually lists that encoder, else *software*.

    ``ffmpeg -encoders`` lists VideoToolbox encoders (``h264_videotoolbox``,
    ``hevc_videotoolbox``, …) separately from the ``-hwaccels`` decode-only list
    :func:`_resolve_hwaccel` checks, so this probes encoder availability directly rather than
    reusing that helper. VideoToolbox trades a little quality-per-bit for a large speed win —
    worth it any time software would otherwise serialize a whole video's worth of CPU-bound
    encoding (a cross-container transcode, a target-size compression pass) before the caller can
    move on. Falls back to *software* whenever the probe itself fails, the platform isn't
    Darwin, or the named hardware encoder is unlisted, so a probe hiccup degrades to the slower,
    always-available path rather than raising.
    """
    if platform.system().lower() != "darwin":
        return software
    return hardware if hardware in _ffmpeg_listing("-encoders") else software


def _transcode_vcodec() -> str:
    """H.264 encoder for a cross-container transcode — hardware on macOS when available.

    Thin wrapper over :func:`hw_vcodec` — kept as a separate name at this call site since
    :func:`video_converter` exists to make an incompatible container playable/muxable, not to
    produce an archival master (:func:`compress_video`, the actual size/quality-targeted output,
    makes its own hardware-vs-software choice via the same underlying probe).
    """
    return hw_vcodec("libx264", "h264_videotoolbox")


def video_converter(
    input_video: str,
    output_video: str | None = None,
    frame_rate: int | None = None,
    width: int | None = None,
    height: int | None = None,
    without_sound: bool = False,
) -> None:
    """
    Convert a video file to a new format with specified options.

    Parameters
    ----------
    input_video : str
        Path to the input video file.
    output_video : str
        Path to the output video file.
    frame_rate : int, optional
        Frame rate of the output video file.
    width : int, optional
        Width of the output video file. If only width is specified, aspect ratio is maintained. If width is odd, it is reduced by 1 (ffmpeg reasons).
    height : int, optional
        Height of the output video file. If only height is specified, aspect ratio is maintained. If height is odd, it is reduced by 1 (ffmpeg reasons).
    without_sound : bool, optional
        Remove audio from the output video file.

    Notes
    -----
    - The output video file will be in the same format as the input, unless an output file with a different format is specified.

    Examples
    --------
    >>> video_converter("input.mp4", "output.mp4", frame_rate=30, width=640, height=480)
    >>> video_converter("input.mp4", "output.mp4", without_sound=True)
    """
    logger.info(f"Converting video file:\n\t{input_video}\ninto\n\t{output_video}")

    # Check if the input video file exists and is valid
    assert is_valid_video_file(input_video), f"Input video file not okay:\n\t{input_video}"

    # Extract folder and file extension details
    fi, bi, input_ext = osh.folder_name_ext(input_video)
    if output_video is None or osh.emptystring(output_video):
        output_video = osh.join(fi, bi + "-converted" + "." + input_ext)

    fo, bo, output_ext = osh.folder_name_ext(output_video)
    if osh.emptystring(output_ext):
        # A caller-supplied output_video with no extension leaves ffmpeg unable
        # to infer a muxer. Default to mp4, the one container every downstream
        # tool in the suite can always read back.
        output_ext = "mp4"
        output_video = osh.join(fo, bo + "." + output_ext)

    # If no conversion is required, just copy the streams — but only when
    # the container does not change. Cross-container stream copy (e.g.
    # WebM/VP8 into .mp4) is rejected by ffmpeg because most codecs are
    # not muxable in every container. In that case we transcode to
    # H.264/AAC, which is the lingua franca every MP4-class container
    # accepts — on hardware (VideoToolbox) when available, since a long
    # source (a downloaded hour-plus recording) can otherwise spend tens of
    # minutes of CPU on a software x264 pass before anything downstream even
    # starts (observed: 3 concurrent ~1.5-2h downloads each burning 50-70+
    # CPU-minutes on this exact step, see _transcode_vcodec's docstring).
    if not frame_rate and not width and not height and not without_sound:
        if input_ext.lower() == output_ext.lower():
            _run(ffmpeg.input(input_video).output(output_video, vcodec="copy", acodec="copy"))
        else:
            vcodec = _transcode_vcodec()
            with _ffmpeg_serialize():
                try:
                    _run(
                        ffmpeg.input(input_video).output(
                            output_video,
                            vcodec=vcodec,
                            acodec="aac",
                            pix_fmt="yuv420p",
                            threads=_MAX_THREADS,
                        )
                    )
                except ffmpeg.Error:
                    # VideoToolbox has a small, machine-dependent cap on concurrent hardware
                    # encode sessions, so a genuine encoder error can still happen even serialized
                    # — one retry on plain libx264, still holding the lock, costs a slower pass
                    # for just this file rather than failing the whole ingest or letting some
                    # OTHER process's encode pile onto this thread's software fallback.
                    if vcodec == "libx264":
                        raise
                    logger.warning(
                        f"  video_converter: hardware encode ({vcodec}) failed, retrying on libx264"
                    )
                    _run(
                        ffmpeg.input(input_video).output(
                            output_video,
                            vcodec="libx264",
                            acodec="aac",
                            pix_fmt="yuv420p",
                            threads=_MAX_THREADS,
                        )
                    )
        assert is_valid_video_file(output_video), f"Failed to convert video file:\n\t{output_video}"
        logger.info(f"Video file converted successfully:\n{output_video}")
        return

    # Ensure width and height are even
    if width and width % 2 != 0:
        width -= 1
    if height and height % 2 != 0:
        height -= 1

    # Use temporary files for conversion if needed
    with (
        osh.temporary_filename(suffix=".mp4", mode="wb") as temp_input,
        osh.temporary_filename(suffix=".mp4", mode="wb") as temp_output,
    ):
        # Normalize the input into an .mp4 container before the filter
        # pass. Codec-copy only works when source codecs are already
        # MP4-compatible (h264 + aac); for VP8/VP9/Opus/etc. we must
        # transcode, otherwise ffmpeg refuses the cross-container mux.
        if input_ext.lower() != "mp4":
            transcode_kwargs = {"vcodec": "libx264", "pix_fmt": "yuv420p", "threads": _MAX_THREADS}
            if without_sound:
                transcode_kwargs["an"] = None
            else:
                transcode_kwargs["acodec"] = "aac"
            _run(ffmpeg.input(input_video).output(temp_input, **transcode_kwargs))
        else:
            osh.copyfile(input_video, temp_input)  # Direct copy if already MP4

        stream = ffmpeg.input(temp_input)

        # Dictionary to store ffmpeg options
        ffmpeg_options: dict[str, object] = {}

        # Set the frame rate if specified
        if frame_rate:
            ffmpeg_options["r"] = frame_rate

        # Apply video scaling and padding if needed
        if width and height:
            ffmpeg_options["vf"] = (
                f"scale='min({width},iw*{height}/ih):min({height},ih*{width}/iw)',pad='{width}:{height}:(ow-iw)/2:(oh-ih)/2:black'"
            )
        elif width:
            ffmpeg_options["vf"] = f"scale={width}:-1"  # Maintain aspect ratio
        elif height:
            ffmpeg_options["vf"] = f"scale=-1:{height}"  # Maintain aspect ratio

        # Remove audio if specified
        if without_sound:
            ffmpeg_options["an"] = None  # Disable audio stream

        # Perform the conversion with the specified options
        stream = stream.output(temp_output, **ffmpeg_options)
        _run(stream)

        # If the output format is not MP4, perform final conversion
        if output_ext.lower() != "mp4":
            _run(ffmpeg.input(temp_output).output(output_video, vcodec="copy", acodec="copy"))
        else:
            osh.copyfile(temp_output, output_video)  # Copy to final output if MP4

    # Validate the final output video
    assert is_valid_video_file(output_video), (
        f"Failed to convert video file:\n\t{input_video}\ninto\n\t{output_video}"
    )

    # Retrieve video properties for validation
    d = video_dimensions(output_video)

    # Validate frame rate
    if frame_rate:
        error = round(100 * np.abs(d["frame_rate"] - frame_rate) / frame_rate)
        assert error < 2, (
            f"Failed to set frame rate for video file ({d['frame_rate']} vs {frame_rate}, error = {error}%):\n\t{output_video}"
        )

    # Validate width and height
    if width:
        assert d["width"] == width, f"Failed to set width for video file:\n\t{output_video}"
    if height:
        assert d["height"] == height, f"Failed to set height for video file:\n\t{output_video}"

    # Validate sound removal
    if without_sound:
        assert not d["has_sound"], f"Failed to remove audio from video file:\n\t{output_video}"

    logger.info(f"Video file converted successfully:\n\t{output_video}")


# ──────────────────────────────────────────────────────────────────────────
#  Backend dispatcher for ``extract_frames``
#
#  Three backends with distinct sweet spots, picked automatically (override
#  via the ``backend=`` kwarg). See SPEED_ANALYSIS.md for the empirical
#  evidence behind the routing rules.
#
#  - ``vidgear``      → fastest path for **full sequential decode** on
#                       macOS (OpenCV+AVFoundation + worker thread); the
#                       only backend that supports ``stabilize=True``.
#                       Decodes from t=0 with no real seek, so it pays a
#                       large tax on windowed / sparse reads.
#  - ``pyav``         → fastest for **windowed sequential** and **sparse**
#                       (frame_indices / frame_times) thanks to keyframe
#                       seek. Default for everything that isn't a full
#                       sequential read. Honors ``hwaccel``.
#  - ``ffmpeg-pipe``  → ffmpeg subprocess fallback (true ``-ss``/``-to``
#                       seek). Used only when PyAV isn't installed.
#
#  History: a decord backend was prototyped in v1.4 but removed before
#  release — empirical benchmarks (see SPEED_ANALYSIS.md) showed PyAV
#  beating decord by ~30% on its own sweet-spot (sparse access) while
#  avoiding decord's ffmpeg@4 source-build install pain.
#
#  All backends yield BGR uint8 ndarrays of shape (H, W, 3) for backward
#  compatibility with the OpenCV / VidGear convention.
# ──────────────────────────────────────────────────────────────────────────


_BACKENDS = ("auto", "vidgear", "pyav", "ffmpeg-pipe")


def _resolve_hwaccel(hwaccel: str | None) -> str | None:
    """Translate ``hwaccel="auto"`` into a concrete value supported by the
    locally-installed ffmpeg, or None when no acceleration is available.

    A value of ``None`` (Python None) disables hwaccel — this is the
    default for ``extract_frames`` because the SPEED_ANALYSIS benchmark
    showed VideoToolbox hurting every scenario on a 426×426 H.264 clip
    (the format-conversion overhead eats the decode win on small frames).
    Worth re-evaluating on 4K HEVC content.

    Any explicit string is returned as-is so the caller can opt into
    something exotic without fighting the heuristic.
    """
    if hwaccel != "auto":
        return hwaccel
    supported = _ffmpeg_listing("-hwaccels")
    system = platform.system().lower()
    if system == "darwin" and "videotoolbox" in supported:
        return "videotoolbox"
    if "cuda" in supported and shutil.which("nvidia-smi") is not None:
        return "cuda"
    if "qsv" in supported:
        return "qsv"
    return None


def _have_pyav() -> bool:
    """Return whether the optional ``pyav`` extra is importable.

    Returns
    -------
    bool
        ``True`` when ``import av`` succeeds, ``False`` otherwise. Used by the
        backend dispatcher to decide whether the PyAV path is available.
    """
    # Import-probe (same strategy as ``_have_torch`` / ``_have_pil``): a bare
    # import is the most reliable availability signal and stays cheap.
    try:
        import av  # noqa: F401

        return True
    except ImportError:
        return False


def _choose_backend(
    backend: str,
    stabilize: bool,
    sparse: bool,
    full_sequential: bool,
) -> str:
    """Resolve ``backend="auto"`` against installed packages and call shape.

    Routing rules (when ``backend="auto"``):

    - ``stabilize=True``                  → vidgear (forced; only one that supports it)
    - sparse access (indices / times)     → pyav if installed, else vidgear (range+filter fallback)
    - full sequential (start=0, end=total)→ vidgear (4× faster than PyAV on macOS — see SPEED_ANALYSIS.md)
    - windowed sequential                 → pyav if installed, else ffmpeg-pipe if ffmpeg on PATH, else vidgear
    """
    if backend not in _BACKENDS:
        raise ValueError(f"Unknown backend {backend!r}; expected one of {_BACKENDS}")
    if stabilize:
        if backend not in ("auto", "vidgear"):
            raise ValueError(
                f"stabilize=True requires the vidgear backend; got backend={backend!r}"
            )
        return "vidgear"
    if backend != "auto":
        return backend

    if sparse:
        # Sparse access: PyAV's keyframe-seek + PTS filter is the fastest
        # option we ship (see SPEED_ANALYSIS.md). VidGear's no-seek loop
        # is a last-resort fallback when PyAV is missing.
        return "pyav" if _have_pyav() else "vidgear"

    if full_sequential:
        # Full sequential reads: VidGear (OpenCV+AVFoundation + worker
        # thread) beats PyAV by 4× on macOS. No reason to give that up.
        return "vidgear"

    # Windowed sequential: PyAV's keyframe seek wins. ffmpeg-pipe is a
    # backup when PyAV is missing; VidGear last because it has no real seek.
    if _have_pyav():
        return "pyav"
    if shutil.which("ffmpeg") is not None:
        return "ffmpeg-pipe"
    return "vidgear"


def _resolve_indices(
    duration: float,
    frame_rate: float,
    start_index: int | None,
    end_index: int | None,
    start_instant: float | None,
    end_instant: float | None,
    frame_step: int,
    frame_interval: float | None,
    frame_indices: Sequence[int] | None,
    frame_times: Sequence[float] | None,
) -> tuple[list[int] | None, int, int, int, bool]:
    """Normalize the public range/sparse API into a single representation.

    Returns
    -------
    indices : list[int] | None
        Concrete indices when sparse access was requested, else None.
    start_index, end_index : int
        Inclusive bounds when sequential access was requested.
    frame_step : int
        Sampling stride (>=1).
    sparse : bool
        True iff the caller specified ``frame_indices`` / ``frame_times``.
    """
    total = int(duration * frame_rate)

    if frame_times is not None:
        frame_indices = [int(round(t * frame_rate)) for t in frame_times]
    if frame_indices is not None:
        indices = sorted({int(i) for i in frame_indices if 0 <= int(i) < total})
        return indices, 0, total - 1, 1, True

    if start_instant is not None:
        start_index = int(start_instant * frame_rate)
    if end_instant is not None:
        end_index = int(end_instant * frame_rate)
    if start_index is None:
        start_index = 0
    if end_index is None:
        end_index = total
    if frame_interval is not None:
        frame_step = max(1, int(frame_interval * frame_rate))
    frame_step = max(1, int(frame_step))

    assert 0 <= start_index <= end_index <= total, (
        f"Invalid frame range:\n\t{start_index} "
        f"({osh.time2str(1.0 * start_index / frame_rate)}) to {end_index} "
        f"({osh.time2str(1.0 * end_index / frame_rate)}).\n"
        f"It should be within 0 to {total} (for {osh.time2str(duration)} "
        f"at {frame_rate} fps)"
    )
    return None, start_index, end_index, frame_step, False


def _extract_via_vidgear(
    video_path: str,
    start_index: int,
    end_index: int,
    frame_step: int,
    stabilize: bool,
) -> Iterator[np.ndarray]:
    """Decode-everything-and-filter loop on top of VidGear / OpenCV.

    Only path that supports software stabilization. Decodes from frame 0
    even when ``start_index > 0`` (no real seek) — accept this cost when
    stabilization is required or when faster backends aren't installed.
    """
    stream = VideoGear(source=video_path, stabilize=stabilize).start()
    current_index = 0
    try:
        while True:
            frame = stream.read()
            if frame is None:
                break
            if current_index < start_index:
                current_index += 1
                continue
            if current_index <= end_index and (current_index - start_index) % frame_step == 0:
                yield frame
            if current_index > end_index:
                break
            current_index += 1
    finally:
        stream.stop()


def _join_http_headers(http_headers: dict | None) -> str | None:
    """ffmpeg / PyAV want a single CRLF-separated header string."""
    if not http_headers:
        return None
    return "\r\n".join(f"{k}: {v}" for k, v in http_headers.items()) + "\r\n"


def _is_network_source(video_path: str) -> bool:
    """True when ffmpeg will read ``video_path`` over a socket, not from disk."""
    return str(video_path).lower().startswith(("http://", "https://"))


def _rw_timeout_us() -> int:
    """Microseconds an ffmpeg socket read may stall before it gives up.

    ffmpeg applies no I/O timeout unless asked, so a connection the remote has
    half-closed is waited on forever: the process sits at 0 % CPU holding a
    socket that will never deliver another byte, and only a kill ends it. The
    resolved media URLs this module is built to read -- yt-dlp-resolved
    ``googlevideo.com`` and friends -- are exactly the ones that go quiet.

    60 s is far past any healthy stall while still bounded. Set
    ``VIDEO_HELPER_RW_TIMEOUT`` (seconds) to change it, ``0`` to opt out.
    """
    raw = os.environ.get("VIDEO_HELPER_RW_TIMEOUT", "").strip()
    seconds = 60.0
    if raw:
        try:
            seconds = max(0.0, float(raw))
        except ValueError:
            seconds = 60.0
    return int(seconds * 1_000_000)


def _parse_pad_color(pad_color: str) -> tuple[int, int, int]:
    """Parse opaque ``pad_color`` into a BGR uint8 tuple.

    Accepted values:
    - common names: ``"black"`` / ``"white"`` / ``"red"`` / ``"green"`` / ``"blue"``
    - hex: ``"#RRGGBB"``
    - ``"transparent"`` → :class:`ValueError` (would require 4-channel
      BGRA output, breaking the ``(H, W, 3)`` contract; not implemented).
    """
    name = pad_color.lower().strip()
    if name == "transparent":
        raise ValueError(
            "pad_color='transparent' is not supported: it would require "
            "4-channel BGRA / RGBA output, breaking the (H, W, 3) contract "
            "on every destination."
        )
    named = {
        "black": (0, 0, 0),
        "white": (255, 255, 255),
        "red": (0, 0, 255),  # BGR
        "green": (0, 255, 0),
        "blue": (255, 0, 0),  # BGR
        "yellow": (0, 255, 255),
        "cyan": (255, 255, 0),
        "magenta": (255, 0, 255),
        "gray": (128, 128, 128),
        "grey": (128, 128, 128),
    }
    if name in named:
        return named[name]
    if name.startswith("#") and len(name) == 7:
        try:
            r = int(name[1:3], 16)
            g = int(name[3:5], 16)
            b = int(name[5:7], 16)
            return (b, g, r)
        except ValueError:
            pass
    raise ValueError(
        f"Unknown pad_color {pad_color!r}; expected one of "
        f"{sorted(named)} / '#RRGGBB' ('transparent' is not supported)"
    )


def _apply_output_transform(
    frame: np.ndarray,
    output_width: int | None,
    output_height: int | None,
    pad_color_bgr: tuple[int, int, int],
) -> np.ndarray:
    """Resize a BGR frame to (``output_width``, ``output_height``).

    Behavior:
    - Both dimensions set → scale-fit (preserve aspect ratio) then pad
      with ``pad_color_bgr`` so the output is exactly the requested size.
    - Only one dimension set → scale to that dimension preserving aspect
      ratio (the other dimension is derived; no pad).
    - Neither set → return frame unchanged.

    Uses ``cv2.INTER_AREA`` when downscaling (sharper for downsizing)
    and ``cv2.INTER_LINEAR`` when upscaling (cheap, no ringing).
    """
    if output_width is None and output_height is None:
        return frame

    h, w = frame.shape[:2]

    if output_width is not None and output_height is not None:
        scale = min(output_width / w, output_height / h)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        scaled = cv2.resize(frame, (new_w, new_h), interpolation=interp)
        pad_top = (output_height - new_h) // 2
        pad_bottom = output_height - new_h - pad_top
        pad_left = (output_width - new_w) // 2
        pad_right = output_width - new_w - pad_left
        return cv2.copyMakeBorder(
            scaled,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            cv2.BORDER_CONSTANT,
            value=list(pad_color_bgr),
        )

    if output_width is not None:
        scale = output_width / w
        new_h = max(1, int(round(h * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        return cv2.resize(frame, (output_width, new_h), interpolation=interp)

    # Only the height is set: both-None returned at the top.
    if output_height is None:
        return frame
    scale = output_height / h
    new_w = max(1, int(round(w * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(frame, (new_w, output_height), interpolation=interp)


def _extract_via_pyav(
    video_path: str,
    start_index: int,
    end_index: int,
    frame_step: int,
    sparse_indices: Sequence[int] | None,
    frame_rate: float,
    hwaccel: str | None,
    http_headers: dict | None = None,
) -> Iterator[np.ndarray]:
    """PyAV-based decode with keyframe seek and optional hardware accel.

    Notes
    -----
    PyAV's ``container.seek`` accepts an offset in ``AV_TIME_BASE`` units
    (microseconds) when no ``stream`` is passed. We rely on that and
    recover the exact frame index from ``frame.pts * stream.time_base``,
    so a coarse keyframe seek is fine — we just drop everything before the
    requested index.

    Hardware acceleration is wired through ``av.codec.hwaccel.HWAccel``
    (not the format-context ``options=`` kwarg, which is silently ignored
    for hwaccel — that bug existed in v1.4.0-dev and inflated all
    ``hwaccel="auto"`` cells in SPEED_ANALYSIS.md to be no-ops).
    """
    import av  # lazy

    # HTTP headers (User-Agent / Referer / Cookie / Authorization) are
    # fed to libavformat via the AVFormatContext options dict — that's
    # the right place for them (unlike hwaccel, which the same kwarg
    # silently ignores; see _extract_via_pyav notes above).
    open_options: dict | None = None
    headers_str = _join_http_headers(http_headers)
    if headers_str:
        open_options = {"headers": headers_str}
    # PyAV forwards these straight to libavformat, so the same protocol-level
    # bound applies. See _rw_timeout_us.
    if _is_network_source(video_path):
        timeout_us = _rw_timeout_us()
        if timeout_us > 0:
            open_options = {**(open_options or {}), "rw_timeout": str(timeout_us)}

    if hwaccel:
        try:
            hw = av.codec.hwaccel.HWAccel(device_type=hwaccel)
            container = (
                av.open(video_path, hwaccel=hw, options=open_options)
                if open_options
                else av.open(video_path, hwaccel=hw)
            )
        # ``av.error.ValueError`` does not exist (PyAV's error hierarchy roots
        # at ``FFmpegError``, not the stdlib exception names) — catching it
        # would raise AttributeError instead of falling back, defeating the
        # graceful-degradation this except clause exists for.
        except (av.error.FFmpegError, ValueError) as exc:
            logger.warning(
                "PyAV hwaccel=%r unavailable (%s); falling back to software decode",
                hwaccel,
                exc,
            )
            container = (
                av.open(video_path, options=open_options) if open_options else av.open(video_path)
            )
    else:
        container = (
            av.open(video_path, options=open_options) if open_options else av.open(video_path)
        )
    try:
        stream = container.streams.video[0]
        # Deliberately NOT stream.thread_type = "AUTO": this function seeks then breaks the
        # decode loop early once it has the wanted frame(s) (both the sparse-indices and the
        # sequential-range path below), and closing a multithreaded libavcodec context that
        # was never fully drained is a known PyAV/FFmpeg deadlock — container.close() can hang
        # forever joining decoder threads still holding in-flight frames. Sampling call sites
        # (smart face sampling, seek-heavy by design) gain little from frame-threading anyway
        # since most of the video is skipped via seek, not decoded.

        def _seek_to_seconds(seconds: float) -> None:
            """Seek the container to the keyframe at-or-before ``seconds``.

            Parameters
            ----------
            seconds : float
                Target position in seconds (clamped to >= 0).
            """
            # AV_TIME_BASE is 1 µs; convert seconds → microseconds. ``backward``
            # lands on the nearest preceding keyframe so decoding stays valid.
            offset_us = max(0, int(seconds * 1_000_000))
            container.seek(offset_us, any_frame=False, backward=True)

        def _index_of(frame: av.VideoFrame) -> int:
            """Map a decoded frame's PTS to its integer frame index.

            Parameters
            ----------
            frame : av.VideoFrame
                Decoded PyAV frame.

            Returns
            -------
            int
                Zero-based frame index, or ``-1`` when the frame carries no PTS
                (rare, but possible on some malformed streams).
            """
            # No presentation timestamp → we cannot place the frame; signal -1
            # so the caller skips it rather than mis-indexing the stream.
            if frame.pts is None:
                return -1
            # PTS is in stream time-base units; scale to seconds then to a
            # frame index at the stream's frame rate.
            if stream.time_base is None:
                return -1
            return int(round(float(frame.pts * stream.time_base) * frame_rate))

        if sparse_indices is not None and len(sparse_indices) > 0:
            wanted = sorted(set(sparse_indices))
            wanted_set = set(wanted)
            _seek_to_seconds(wanted[0] / frame_rate)
            for frame in container.decode(stream):
                index = _index_of(frame)
                if index in wanted_set:
                    yield frame.to_ndarray(format="bgr24")
                    wanted_set.discard(index)
                    if not wanted_set:
                        break
            return

        # Sequential range: seek to a keyframe at-or-before start_index,
        # then PTS-filter to the exact bounds.
        if start_index > 0:
            _seek_to_seconds(start_index / frame_rate)
        for frame in container.decode(stream):
            index = _index_of(frame)
            if index < start_index:
                continue
            if index > end_index:
                break
            if (index - start_index) % frame_step == 0:
                yield frame.to_ndarray(format="bgr24")
    finally:
        container.close()


def _extract_via_ffmpeg_pipe(
    video_path: str,
    start_index: int,
    end_index: int,
    frame_step: int,
    frame_rate: float,
    width: int,
    height: int,
    hwaccel: str | None,
    http_headers: dict | None = None,
) -> Iterator[np.ndarray]:
    """ffmpeg subprocess with -ss/-to true seek and raw bgr24 over a pipe.

    Sequential only (no sparse). Useful when PyAV is unavailable but
    ffmpeg is. Hwaccel is honored when supported by the local build.
    HTTP headers (``http_headers``) are passed via ``-headers`` and
    placed before ``-i`` so they reach the input demuxer.

    Raises ``RuntimeError`` (after the frames already delivered) when ffmpeg
    exits non-zero, so a failed read is never mistaken for the end of the range.
    """
    start_s = start_index / frame_rate
    end_s = (end_index + 1) / frame_rate
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin"]
    if hwaccel:
        cmd += ["-hwaccel", hwaccel]
    headers_str = _join_http_headers(http_headers)
    if headers_str:
        cmd += ["-headers", headers_str]
    # Protocol option, so it must precede -i. See _rw_timeout_us.
    if _is_network_source(video_path):
        timeout_us = _rw_timeout_us()
        if timeout_us > 0:
            cmd += ["-rw_timeout", str(timeout_us)]
    cmd += ["-ss", f"{start_s:.6f}", "-to", f"{end_s:.6f}", "-i", video_path]
    if frame_step > 1:
        # Sample every Nth frame after the seek.
        cmd += ["-vf", f"select=not(mod(n\\,{frame_step}))", "-vsync", "vfr"]
    cmd += ["-f", "rawvideo", "-pix_fmt", "bgr24", "-"]

    frame_size = width * height * 3
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    # Both pipes exist because Popen was asked for them; the locals tell the checker.
    if proc.stdout is None or proc.stderr is None:
        raise RuntimeError("ffmpeg pipes were not created")
    stdout, stderr = proc.stdout, proc.stderr
    delivered = 0
    try:
        while True:
            raw = stdout.read(frame_size)
            if not raw or len(raw) < frame_size:
                break
            yield np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3)).copy()
            delivered += 1
        # stdout closed on its own. That is the end of the range only if ffmpeg
        # says so: an HTTP error, a fired -rw_timeout or a corrupt input close
        # the pipe exactly the same way, and a caller must not take a truncated
        # frame sequence for the whole one.
        proc.wait()
        if proc.returncode != 0:
            err = stderr.read().decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"ffmpeg exited with code {proc.returncode} after {delivered} frame(s) "
                f"of {video_path!r}: {err[-800:] or '(no stderr)'}"
            )
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        # Drain stderr for diagnostics.
        err = stderr.read().decode("utf-8", errors="replace").strip()
        if err and proc.returncode not in (0, None):
            logger.warning("ffmpeg stderr: %s", err)


# ──────────────────────────────────────────────────────────────────────────
#  Destination converter — yields frames in the user's preferred form
#  with the **conventional** colorspace and axis layout for that framework.
#
#  Shapes & colorspaces (the cheat sheet)
#  ----------------------------------------
#  Notation: N = batch size, T = time (frames in a video), C = channels
#  (always 3), H = height, W = width.
#
#  destination="numpy"  (OpenCV-compatible: BGR uint8, channels last)
#  ┌──────────┬─────────────┬────────────────────────┐
#  │ layout   │ batch_size  │ shape (BGR uint8)      │
#  ├──────────┼─────────────┼────────────────────────┤
#  │  any     │   None      │ (H, W, 3)       HWC    │
#  │  image   │   N         │ (N, H, W, 3)    NHWC   │
#  │  video   │   N         │ (N, H, W, 3)    THWC   │  (same memory as NHWC; T == N)
#  └──────────┴─────────────┴────────────────────────┘
#
#  destination="torch"  (PyTorch-conventional: RGB uint8, channels first)
#  ┌──────────┬─────────────┬────────────────────────┐
#  │ layout   │ batch_size  │ shape (RGB uint8)      │
#  ├──────────┼─────────────┼────────────────────────┤
#  │  any     │   None      │ (3, H, W)       CHW    │
#  │  image   │   N         │ (N, 3, H, W)    NCHW   │  (batch of independent images)
#  │  video   │   N         │ (3, N, H, W)    CTHW   │  (single video clip, T == N)
#  └──────────┴─────────────┴────────────────────────┘
#
#  destination="pil"  (PIL/Pillow convention: RGB, size = (W, H), no batch)
#  Each yield is a single ``PIL.Image.Image`` with ``mode="RGB"`` and
#  ``size = (W, H)``. ``batch_size`` is not supported (Pillow has no
#  batched image type); ``layout`` is ignored. Pillow is imported lazily.
#  Use this destination for code that calls PIL/Pillow methods (filters,
#  paste, draw, …); otherwise numpy or torch are cheaper.
#
#  Notes:
#  - ``layout`` only matters when ``batch_size`` is set (for numpy/torch).
#    Without batching, each yield is a single frame (HWC numpy / CHW
#    torch / PIL image) regardless.
#  - For numpy the layout choice is purely *semantic* (NHWC and THWC
#    share the same memory). For torch it's a real permutation
#    (NCHW vs CTHW differ in axis order).
#  - The BGR→RGB conversion for torch happens via ``tensor.flip(-1)``
#    on the channel axis (cheap, view-style until ``.contiguous()``).
#  - When ``destination`` is ``"torch"`` / ``"pil"``, the corresponding
#    library is imported lazily — video-helper itself does NOT take torch
#    or Pillow as a dependency. Install via the ``[torch]`` / ``[pil]``
#    extras (or bring your own).
# ──────────────────────────────────────────────────────────────────────────


def _have_torch() -> bool:
    """Return whether the optional ``torch`` extra is importable.

    Returns
    -------
    bool
        ``True`` when ``import torch`` succeeds, ``False`` otherwise. Used to
        gate ``destination="torch"`` without hard-depending on torch.
    """
    # Probe by import: cheaper and more reliable than inspecting metadata,
    # and it also catches broken installs (present but not importable).
    try:
        import torch  # noqa: F401

        return True
    except ImportError:
        return False


def _have_pil() -> bool:
    """Return whether the optional ``pillow`` extra is importable.

    Returns
    -------
    bool
        ``True`` when ``import PIL.Image`` succeeds, ``False`` otherwise. Gates
        ``destination="pil"``.
    """
    # Same import-probe strategy as ``_have_torch`` — keep the two in sync.
    try:
        import PIL.Image  # noqa: F401

        return True
    except ImportError:
        return False


def _resolve_torch_device(device: str) -> torch.device:
    """Translate ``device`` ("auto" / "cpu" / "mps" / "cuda") into a torch.device.

    "auto" → cuda if available, else mps if available, else cpu.

    Parameters
    ----------
    device : str
        Requested device string, or ``"auto"`` for best-available.

    Returns
    -------
    torch.device
        Concrete torch device object.
    """
    import torch  # lazy — only imported when a torch destination is requested

    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


def _bgr_hwc_to_torch_chw_rgb(np_frame: np.ndarray, device: torch.device) -> torch.Tensor:
    """Convert one numpy HWC BGR uint8 frame to a torch CHW RGB uint8 tensor.

    Parameters
    ----------
    np_frame : numpy.ndarray
        Single frame ``(H, W, 3)``, BGR uint8 (OpenCV convention).
    device : torch.device
        Destination device for the resulting tensor.

    Returns
    -------
    torch.Tensor
        Tensor ``(3, H, W)``, RGB uint8, on ``device``.
    """
    import torch  # lazy

    # flip(-1): reverse the channel axis (BGR → RGB).
    # permute(2, 0, 1): HWC → CHW.
    # contiguous(): force a single copy so downstream ops don't trip on a
    # non-contiguous tensor; the .to(device) call below would do its own
    # copy anyway, so this is essentially free.
    return torch.from_numpy(np_frame).flip(-1).permute(2, 0, 1).contiguous().to(device)


def _bgr_to_torch_image_batch(np_batch_nhwc: np.ndarray, device: torch.device) -> torch.Tensor:
    """Convert numpy NHWC BGR uint8 batch → torch NCHW RGB uint8 on device.

    Parameters
    ----------
    np_batch_nhwc : numpy.ndarray
        Batch ``(N, H, W, 3)``, BGR uint8.
    device : torch.device
        Destination device.

    Returns
    -------
    torch.Tensor
        Tensor ``(N, 3, H, W)``, RGB uint8, on ``device``.
    """
    import torch

    return (
        torch.from_numpy(np_batch_nhwc)
        .flip(-1)  # NHWC BGR → NHWC RGB
        .permute(0, 3, 1, 2)  # NHWC → NCHW
        .contiguous()
        .to(device)
    )


def _bgr_to_torch_video_clip(np_clip_thwc: np.ndarray, device: torch.device) -> torch.Tensor:
    """Convert numpy THWC BGR uint8 clip → torch CTHW RGB uint8 on device.

    Parameters
    ----------
    np_clip_thwc : numpy.ndarray
        Clip ``(T, H, W, 3)``, BGR uint8.
    device : torch.device
        Destination device.

    Returns
    -------
    torch.Tensor
        Tensor ``(3, T, H, W)`` (CTHW), RGB uint8, on ``device``.
    """
    import torch

    return (
        torch.from_numpy(np_clip_thwc)
        .flip(-1)  # THWC BGR → THWC RGB
        .permute(3, 0, 1, 2)  # THWC → CTHW
        .contiguous()
        .to(device)
    )


def _to_destination(
    np_frames: Iterator[np.ndarray],
    destination: str,
    device: str,
    batch_size: int | None,
    layout: str,
) -> Iterator[object]:
    """Convert/batch the upstream numpy-frame iterator into the requested destination.

    See the cheat-sheet at the top of this section for shapes / colorspaces.

    Parameters
    ----------
    np_frames : Iterator[numpy.ndarray]
        Upstream HWC BGR uint8 frames.
    destination : str
        One of ``"numpy"``, ``"torch"``, ``"pil"``.
    device : str
        Torch device string (only used when ``destination == "torch"``).
    batch_size : int or None
        Batch size for stacked yields, or ``None`` for one item at a time.
    layout : str
        ``"image"`` (per-frame / NCHW) or ``"video"`` (clip / CTHW) batching.

    Yields
    ------
    object
        numpy arrays, torch tensors, or PIL images depending on
        ``destination`` — the concrete type is documented in the section
        cheat-sheet above (kept as ``object`` here because the yield type is
        genuinely destination-dependent).
    """
    if destination not in ("numpy", "torch", "pil"):
        raise ValueError(
            f"Unknown destination {destination!r}; expected 'numpy', 'torch', or 'pil'"
        )
    if destination == "pil" and batch_size is not None:
        raise ValueError(
            "destination='pil' does not support batch_size — Pillow has no "
            "batched image type. Iterate per-frame, or use destination='numpy' "
            "/ 'torch' for batched tensors."
        )
    if layout not in ("image", "video"):
        raise ValueError(f"Unknown layout {layout!r}; expected 'image' or 'video'")
    if batch_size is not None and batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    # ------------ destination="numpy" -----------------------------------
    if destination == "numpy":
        if batch_size is None:
            # HWC BGR uint8 — pass-through, no copy.
            yield from np_frames
            return
        # NHWC == THWC for numpy (only the semantic name differs); we stack
        # along axis 0 regardless of layout.
        batch: list = []
        for frame in np_frames:
            batch.append(frame)
            if len(batch) == batch_size:
                yield np.stack(batch, axis=0)
                batch = []
        if batch:
            yield np.stack(batch, axis=0)
        return

    # ------------ destination="pil" -------------------------------------
    if destination == "pil":
        if not _have_pil():
            raise ImportError(
                "destination='pil' requires Pillow. Install with: "
                "pip install 'video-helper[pil]' (or bring your own PIL)"
            )
        from PIL import Image  # lazy

        for frame in np_frames:
            # Flip BGR → RGB before handing to PIL (which is RGB-native).
            yield Image.fromarray(frame[:, :, ::-1])
        return

    # ------------ destination="torch" -----------------------------------
    if not _have_torch():
        raise ImportError(
            "destination='torch' requires PyTorch. Install with: pip install 'video-helper[torch]' "
            "(or bring your own torch)"
        )

    dev = _resolve_torch_device(device)

    if batch_size is None:
        # CHW RGB uint8 per yielded frame. layout is irrelevant here
        # (each yield is a single frame, no time / batch axis).
        for frame in np_frames:
            yield _bgr_hwc_to_torch_chw_rgb(frame, dev)
        return

    # Batched: layout chooses the axis convention.
    batch = []
    for frame in np_frames:
        batch.append(frame)
        if len(batch) == batch_size:
            stacked = np.stack(batch, axis=0)  # NHWC == THWC, BGR
            if layout == "image":
                yield _bgr_to_torch_image_batch(stacked, dev)  # NCHW RGB
            else:  # "video"
                yield _bgr_to_torch_video_clip(stacked, dev)  # CTHW RGB
            batch = []
    if batch:
        stacked = np.stack(batch, axis=0)
        if layout == "image":
            yield _bgr_to_torch_image_batch(stacked, dev)
        else:
            yield _bgr_to_torch_video_clip(stacked, dev)


def extract_frames(
    video_path: str,
    start_index: int | None = None,
    end_index: int | None = None,
    start_instant: float | None = None,
    end_instant: float | None = None,
    stabilize: bool = False,
    frame_step: int = 1,
    frame_interval: float | None = None,
    frame_indices: Sequence[int] | None = None,
    frame_times: Sequence[float] | None = None,
    backend: str = "auto",
    hwaccel: str | None = None,
    http_headers: dict | None = None,
    output_width: int | None = None,
    output_height: int | None = None,
    pad_color: str = "black",
    destination: str = "numpy",
    device: str = "cpu",
    batch_size: int | None = None,
    layout: str = "image",
) -> Iterator:
    """
    Extract frames from a video, dispatching to the best available backend.

    The function picks a backend automatically based on the requested
    access pattern and what's installed locally; pass ``backend=...`` to
    override. Frames are yielded in the user's preferred form via
    ``destination`` (numpy array or torch tensor on a chosen device),
    optionally **batched** to amortize the host→device transfer.

    Backends
    --------
    - ``vidgear`` — OpenCV+VidGear with a producer thread. **Fastest path
      for full sequential decode** up to ~720p on macOS (uses
      AVFoundation under the hood) and the **only backend that supports**
      ``stabilize=True``. Decodes from t=0 with no real seek.
    - ``pyav`` — direct ffmpeg libav bindings. **Best default for
      windowed sequential, sparse reads, and any "torch on GPU"
      destination** thanks to keyframe seek + hwaccel support.
    - ``ffmpeg-pipe`` — ffmpeg subprocess fallback. Useful when PyAV
      isn't installed. Sequential only; honors ``hwaccel``.

    Parameters
    ----------
    video_path : str
        Path to the input video file.
    start_index, end_index : int, optional
        Inclusive frame-index bounds. If None, defaults to start-of-file
        and end-of-file respectively.
    start_instant, end_instant : float, optional
        Same bounds expressed in seconds. When provided, they override the
        index form.
    stabilize : bool, optional
        If True, runs VidGear's software stabilizer. Forces ``backend="vidgear"``.
    frame_step : int, optional
        Sampling stride within the range (every Nth frame). Defaults to 1.
    frame_interval : float, optional
        Sampling period in seconds. Overrides ``frame_step`` when given.
    frame_indices : list[int], optional
        Explicit set of frame indices to read (sparse / random access).
        When provided, range parameters are ignored.
    frame_times : list[float], optional
        Same as ``frame_indices`` but in seconds; converted internally.
    backend : str, optional
        ``"auto"`` (default), ``"vidgear"``, ``"pyav"``, or ``"ffmpeg-pipe"``.
    hwaccel : str, optional
        Hardware-accelerated decoder. Default ``None``. Pass ``"auto"`` to
        enable platform-appropriate accel (``"videotoolbox"`` on macOS,
        ``"cuda"`` on Linux+NVIDIA), or an explicit value. Honored only
        by ``pyav`` and ``ffmpeg-pipe``. For ``destination="torch"``
        with a GPU device, ``"auto"`` is enabled by default since the
        wall-time penalty observed on numpy-destination cells doesn't
        apply (the frames go through one numpy stack and then host→device
        in one shot — see SPEED_ANALYSIS.md).
    http_headers : dict[str, str], optional
        HTTP headers forwarded to the underlying decoder. Required for
        URLs that need a specific ``User-Agent`` / ``Referer`` / ``Cookie``
        / ``Authorization`` — e.g. yt-dlp-resolved YouTube live streams,
        members-only / age-gated content, Vimeo private videos, Twitch.
        Joined into ffmpeg's ``-headers`` CRLF string under the hood.
        Honored by ``pyav`` and ``ffmpeg-pipe``; the ``vidgear`` backend
        logs a warning and ignores them (OpenCV's HTTP layer doesn't
        surface headers cleanly).
    output_width, output_height : int, optional
        Exact output frame size in pixels. Behavior:

        - **Both** set → scale-fit (aspect-preserving) then pad with
          ``pad_color`` so the output is exactly ``output_width × output_height``.
          Typical for ML pipelines that need a fixed input shape.
        - **Only one** set → scale to that dimension preserving aspect
          ratio; the other dimension is derived. No padding.
        - **Neither** set (default) → frame keeps its native dimensions.

        The transform runs in numpy via ``cv2.resize`` + ``cv2.copyMakeBorder``
        post-decode. Same behavior across all backends (vidgear / pyav /
        ffmpeg-pipe).
    pad_color : str, optional
        Padding color when scale-fit-and-pad applies (i.e. both
        ``output_width`` and ``output_height`` are set, and the source's
        aspect ratio differs from the target). Accepts:

        - common names: ``"black"`` (default), ``"white"``, ``"red"``,
          ``"green"``, ``"blue"``, ``"yellow"``, ``"cyan"``, ``"magenta"``,
          ``"gray"`` / ``"grey"``
        - ``"#RRGGBB"`` hex
        - ``"transparent"`` raises ``ValueError``: it would require
          4-channel BGRA output, breaking the ``(H, W, 3)`` contract; not
          implemented.
    destination : str, optional
        Where frames land. Default ``"numpy"``.

        - ``"numpy"`` — **BGR uint8** ``np.ndarray`` in OpenCV's
          channels-last layout.
        - ``"torch"`` — **RGB uint8** ``torch.Tensor`` in PyTorch's
          channels-first layout. PyTorch imported lazily.
        - ``"pil"`` — ``PIL.Image.Image`` (mode ``"RGB"``, ``size=(W, H)``
          per Pillow convention). Pillow imported lazily.
          ``batch_size`` not supported (Pillow has no batched type).

        See the layout table for exact shapes.
    device : str, optional
        Target device when ``destination="torch"``. ``"cpu"`` (default),
        ``"mps"`` (Apple Silicon), ``"cuda"`` (NVIDIA), or ``"auto"``
        (cuda > mps > cpu). Ignored when ``destination="numpy"``.
    batch_size : int, optional
        If provided, yield a batched tensor / array per batch instead of
        one frame at a time. The last batch may be smaller. Strongly
        recommended with ``destination="torch"`` + GPU device: one
        host→device transfer per batch instead of one per frame
        (typical 5-20× win).
    layout : str, optional
        Axis convention for **batched** yields (ignored when
        ``batch_size`` is None and for ``destination="pil"``).
        ``"image"`` (default) — each batch is a stack of independent
        images; ``"video"`` — each batch is a video clip with a time
        axis.

        Concrete shapes per (destination, layout, batch_size):

        ============ ============== ============= ===========================================
        destination  layout         batch_size    yield
        ============ ============== ============= ===========================================
        ``"numpy"``  any            None          ``(H, W, 3)``      HWC, BGR uint8
        ``"numpy"``  ``"image"``    N             ``(N, H, W, 3)``   NHWC, BGR uint8
        ``"numpy"``  ``"video"``    N             ``(N, H, W, 3)``   THWC, BGR uint8 (same mem; T == N)
        ``"torch"``  any            None          ``(3, H, W)``      CHW, RGB uint8
        ``"torch"``  ``"image"``    N             ``(N, 3, H, W)``   NCHW, RGB uint8 (batch of images)
        ``"torch"``  ``"video"``    N             ``(3, N, H, W)``   CTHW, RGB uint8 (video clip; T == N)
        ``"pil"``    n/a            **forbidden** ``PIL.Image``      mode=``"RGB"``, size=``(W, H)``
        ============ ============== ============= ===========================================

    Yields
    ------
    numpy.ndarray
        Successive frames as ``(H, W, 3)`` BGR uint8 arrays — same
        convention as OpenCV and the previous VidGear-only implementation.

    Examples
    --------
    >>> # Sequential time range — dispatcher picks PyAV (windowed)
    >>> for frame in extract_frames("clip.mp4", start_instant=10, end_instant=20, frame_step=5):
    ...     process(frame)

    >>> # Sparse access at specific times — routed to PyAV
    >>> list(extract_frames("clip.mp4", frame_times=[1.5, 12.0, 47.0]))

    >>> # Stream as torch tensors on Apple Silicon, batched for one transfer per 32 frames
    >>> for batch in extract_frames("clip.mp4",
    ...                             destination="torch", device="mps", batch_size=32):
    ...     # batch.shape == (N, H, W, 3); N == 32 for all but the last batch
    ...     model(batch)
    """
    assert is_valid_video_file(video_path), f"Video file not okay:\n\t{video_path}"

    # Pass http_headers through to the ffprobe call when the input is a
    # URL — yt-dlp-resolved YouTube live / members-only / age-gated
    # streams need the matching User-Agent / Cookie set, otherwise the
    # probe 403s before we even get to decode.
    d = video_dimensions(video_path, http_headers=http_headers)
    duration = d["duration"]
    frame_rate = d["frame_rate"]
    width = d["width"]
    height = d["height"]
    total_frames = int(duration * frame_rate)

    indices, s_idx, e_idx, step, sparse = _resolve_indices(
        duration=duration,
        frame_rate=frame_rate,
        start_index=start_index,
        end_index=end_index,
        start_instant=start_instant,
        end_instant=end_instant,
        frame_step=frame_step,
        frame_interval=frame_interval,
        frame_indices=frame_indices,
        frame_times=frame_times,
    )

    # "Full sequential" = start at 0, end at (or past) the last frame,
    # step 1 — the regime where VidGear's threaded AVFoundation pipeline
    # beats PyAV by ~4× at ≤720p on macOS (see SPEED_ANALYSIS.md). PyAV
    # catches up and wins at 1080p+; we keep the rule simple here.
    full_sequential = not sparse and s_idx == 0 and e_idx >= total_frames - 1 and step == 1

    # For destination="torch" with a GPU device, PyAV is the right backend
    # (only one with hwaccel, and the dispatcher should never pick vidgear
    # for a GPU-destined pipeline since vidgear can't be hardware-accelerated).
    torch_gpu = destination == "torch" and device in ("mps", "cuda", "auto")
    if torch_gpu and backend == "auto":
        backend = "pyav"
        if hwaccel is None:
            # For the torch+GPU destination, hwaccel auto-enables: the
            # per-frame numpy materialisation is unavoidable today, but
            # the batched torch path makes the offloaded decode worth it.
            hwaccel = "auto"

    chosen = _choose_backend(
        backend=backend,
        stabilize=stabilize,
        sparse=sparse,
        full_sequential=full_sequential,
    )
    resolved_hwaccel = _resolve_hwaccel(hwaccel) if chosen in ("pyav", "ffmpeg-pipe") else None

    logger.debug(
        "extract_frames: backend=%s hwaccel=%s sparse=%s full_seq=%s range=[%s,%s] step=%s "
        "destination=%s device=%s batch_size=%s",
        chosen,
        resolved_hwaccel,
        sparse,
        full_sequential,
        s_idx,
        e_idx,
        step,
        destination,
        device,
        batch_size,
    )

    if chosen == "vidgear":
        if http_headers:
            logger.warning(
                "vidgear backend ignores http_headers — OpenCV doesn't surface "
                "them cleanly. Auth-protected URLs (YouTube live, members-only, "
                "age-gated content from youtube-helper) will likely 403. Use "
                "backend='pyav' or 'ffmpeg-pipe' for those."
            )
        np_iter = _extract_via_vidgear(video_path, s_idx, e_idx, step, stabilize)
    elif chosen == "pyav":
        if not _have_pyav():
            raise ImportError(
                "backend='pyav' requires PyAV. Install with: pip install 'video-helper[pyav]'"
            )
        np_iter = _extract_via_pyav(
            video_path,
            s_idx,
            e_idx,
            step,
            indices,
            frame_rate,
            resolved_hwaccel,
            http_headers=http_headers,
        )
    elif chosen == "ffmpeg-pipe":
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("backend='ffmpeg-pipe' requires ffmpeg on PATH")
        if sparse:
            raise ValueError(
                "backend='ffmpeg-pipe' does not support sparse access; use backend='pyav' instead."
            )
        np_iter = _extract_via_ffmpeg_pipe(
            video_path,
            s_idx,
            e_idx,
            step,
            frame_rate,
            width,
            height,
            resolved_hwaccel,
            http_headers=http_headers,
        )
    else:
        raise AssertionError(f"unreachable backend {chosen!r}")

    # Optional resize + pad pass — validate early so we fail fast.
    if output_width is not None or output_height is not None:
        if output_width is not None and output_width <= 0:
            raise ValueError(f"output_width must be > 0, got {output_width}")
        if output_height is not None and output_height <= 0:
            raise ValueError(f"output_height must be > 0, got {output_height}")
        pad_bgr = _parse_pad_color(pad_color)

        def _resize_pad_iter(src: Iterator[np.ndarray]) -> Iterator[np.ndarray]:
            """Apply the scale-fit-and-pad transform to every upstream frame.

            Parameters
            ----------
            src : Iterator[numpy.ndarray]
                Upstream BGR uint8 frames.

            Yields
            ------
            numpy.ndarray
                Each frame resized into ``output_width`` × ``output_height``
                with aspect-preserving padding (color ``pad_bgr``).
            """
            # Wrap lazily so the resize/pad cost is paid frame-by-frame during
            # iteration, never up front for the whole clip.
            for frame in src:
                yield _apply_output_transform(frame, output_width, output_height, pad_bgr)

        np_iter = _resize_pad_iter(np_iter)

    # Final stage: convert/batch into the requested destination form.
    # The fast-path destination="numpy" + batch_size=None is a no-op
    # pass-through (no extra copy, no stacking).
    yield from _to_destination(np_iter, destination, device, batch_size, layout)


def dump_frames(frames_list: list[np.ndarray], output_movie: str, fps: int = 30) -> None:
    """
    Save a list of frames to a video file — the inverse of :func:`extract_frames`.

    Parameters
    ----------
    frames_list : list[np.ndarray]
        Frames as ``(H, W, 3)`` **BGR uint8** numpy arrays — the OpenCV
        convention used throughout video-helper, identical to what
        :func:`extract_frames` (``destination="numpy"``) yields. Passing
        RGB frames here writes a video with red and blue swapped.
    output_movie : str
        Path to the output video file.
    fps : int, optional
        Frame rate of the output video file. Defaults to 30.

    Usage
    -----
    >>> frames = [frame1, frame2, frame3]  # BGR uint8, e.g. from extract_frames
    >>> dump_frames(frames, "output.mp4")
    """
    assert len(frames_list) > 0, "No frames to dump!"

    height, width, channels = frames_list[0].shape
    assert all(frame.shape == (height, width, channels) for frame in frames_list), (
        "Frames do not have consistent dimensions!"
    )

    _, _, output_ext = osh.folder_name_ext(output_movie)

    with osh.temporary_folder() as temp_folder:
        try:
            frame_pattern = osh.join([temp_folder, "frame_%09d.png"])
            for i, frame in enumerate(frames_list):
                frame_path = frame_pattern % i
                # cv2.imwrite expects BGR natively — no color conversion needed,
                # frames_list is already BGR per this function's documented contract.
                cv2.imwrite(frame_path, frame)

            temp_movie = osh.join([temp_folder, "temp_movie.mp4"])
            _run(ffmpeg.input(frame_pattern, framerate=fps).output(temp_movie))

            if output_ext.lower() != "mp4":
                _run(ffmpeg.input(temp_movie).output(output_movie, vcodec="copy", acodec="copy"))
            else:
                osh.copyfile(temp_movie, output_movie)

        except Exception as e:
            # Chain the original exception (``from e``) so the traceback keeps
            # the ffmpeg-level cause instead of masking it (ruff B904).
            raise Exception(f"Error occurred while dumping frames to video: {e}") from e

    logger.info(f"Video saved successfully: {output_movie}")


def to_editing_intermediate(input_video: str, output_video: str, *, gop: int = 1) -> None:
    """Transcode to an edit-friendly, all-keyframe intermediate.

    A trim (``extract_video_chunk(..., copy=True)``) or a concatenation
    (``concat_videos(..., reencode=False)``) done with a plain stream copy is only
    frame-accurate and safe when every cut point lands on a keyframe — an ordinary
    delivery-encoded video has keyframes seconds apart (a GOP), so a stream-copy
    cut anywhere else either snaps to the nearest keyframe or, worse, starts a
    fragment ffmpeg cannot decode standalone. Re-encoding on *every* trim avoids
    that but pays a fresh lossy generation each time and is slow.

    This function pays the lossy re-encode exactly **once**, into a format where
    ``gop=1`` makes every video frame its own keyframe (nothing to snap to — any
    timestamp is a valid, exact, losslessly-copyable cut point) and PCM audio
    (``pcm_s16le``) removes the audio-side equivalent (compressed audio frames,
    e.g. AAC, span multiple samples and have the same cut-alignment problem PCM
    does not). Everything downstream — arbitrarily many trims and concatenations —
    is then pure, lossless, fast stream copy. Follow with one final encode to the
    actual delivery codec (the intermediate is large and not meant to be kept).

    Parameters
    ----------
    input_video : str
        Path to the source video.
    output_video : str
        Path to write the intermediate to (``.mp4`` recommended; H.264-in-MP4
        tolerates ``gop=1`` fine, unlike some containers).
    gop : int, optional
        Keyframe interval in frames (default ``1`` — every frame a keyframe).
        Larger than 1 trades some of the cut-safety back for a smaller
        intermediate; ``1`` is the only value that guarantees an exact cut at
        *any* timestamp.

    Examples
    --------
    >>> to_editing_intermediate("meeting.mp4", "meeting.edit.mp4")  # doctest: +SKIP
    """
    assert is_valid_video_file(input_video), f"Video file not okay:\n\t{input_video}"
    _run(
        ffmpeg.input(input_video).output(
            output_video,
            vcodec="libx264",
            pix_fmt="yuv420p",
            g=gop,
            keyint_min=gop,
            sc_threshold=0,  # disable scene-cut-triggered extra keyframes changing the interval
            preset="ultrafast",  # speed over compression — this file is a throwaway intermediate
            acodec="pcm_s16le",  # uncompressed: every sample is independently cuttable, like gop=1
        )
    )
    assert is_valid_video_file(output_video), f"Failed to write intermediate:\n\t{output_video}"
    logger.info(f"Editing intermediate written: {output_video}")


def extract_video_chunk(
    input_video: str,
    sample_start: float,
    sample_end: float,
    output_video: str,
    *,
    copy: bool = False,
) -> None:
    """
    Extract a chunk of video from the specified start to end time and save it to a new file.

    Parameters
    ----------
    input_video : str
        Path to the input video file.
    sample_start : float
        Start time in seconds for the extraction.
    sample_end : float
        End time in seconds for the extraction.
    output_video : str
        Path to save the extracted video chunk.
    copy : bool, optional
        Stream-copy the cut instead of re-encoding (default ``False``, the safe
        choice for an arbitrary input). Fast and lossless, but only
        frame-accurate when every frame of ``input_video`` is already a keyframe
        — i.e. ``input_video`` came from :func:`to_editing_intermediate`. On an
        ordinary delivery-encoded input, ``copy=True`` silently snaps the cut to
        the nearest keyframe instead of the exact requested timestamp.

    Usage
    -----
    >>> extract_video_chunk("input.mp4", 10.0, 20.0, "output_chunk.mp4")
    >>> extract_video_chunk("intermediate.mp4", 10.0, 20.0, "chunk.mp4", copy=True)
    """
    _refuse_output_over_input(output_video, [input_video])
    assert is_valid_video_file(input_video), f"Video file not okay:\n\t{input_video}"
    metadata = video_dimensions(input_video)
    duration = metadata["duration"]
    assert sample_end > sample_start and duration >= sample_end and duration > sample_start, (
        f"Temporal crop is inconsistent (start: {sample_start}, end: {sample_end}, duration: {duration})"
    )

    if copy:
        # Pure stream copy: no re-encode, no intermediate normalization pass needed
        # (the caller is expected to hand us an already-uniform, all-keyframe file).
        _run(
            ffmpeg.input(input_video, ss=sample_start, to=sample_end).output(output_video, c="copy")
        )
        if not is_valid_video_file(output_video):
            raise RuntimeError(
                f"Video could not be cropped (original: {input_video}, "
                f"start: {sample_start}, end: {sample_end}, duration: {duration})"
            )
        logger.info(f"Video chunk extracted (stream copy): {output_video}")
        return

    _, _, input_ext = osh.folder_name_ext(input_video)
    _, _, output_ext = osh.folder_name_ext(output_video)

    with (
        osh.temporary_filename(suffix=".mp4", mode="wb") as temp_input,
        osh.temporary_filename(suffix=".mp4", mode="wb") as temp_output,
    ):
        # Normalize the input into an .mp4 container before the temporal
        # cut. Codec-copy only works when source codecs are already
        # MP4-compatible (h264 + aac); for arbitrary inputs we transcode
        # to H.264/AAC, which every MP4-class container accepts.
        if input_ext.lower() != "mp4":
            _run(
                ffmpeg.input(input_video).output(
                    temp_input,
                    vcodec="libx264",
                    acodec="aac",
                    pix_fmt="yuv420p",
                )
            )
        else:
            osh.copyfile(input_video, temp_input)  # Direct copy if already MP4

        # Actually do the temporal selection
        _run(ffmpeg.input(temp_input, ss=sample_start, to=sample_end).output(temp_output))

        # If the output format is not MP4, perform final conversion
        if output_ext.lower() != "mp4":
            _run(ffmpeg.input(temp_output).output(output_video, vcodec="copy", acodec="copy"))
        else:
            osh.copyfile(temp_output, output_video)  # Copy to final output if MP4

    if is_valid_video_file(output_video):
        logger.info(f"Video chunk extracted successfully:\n\t{output_video}")
    else:
        raise RuntimeError(
            f"Video could not be cropped (original: {input_video}, "
            f"start: {sample_start}, end: {sample_end}, duration: {duration})"
        )


# ──────────────────────────────────────────────────────────────────────────
#  Pipeline helpers — composition primitives shared by video editors that
#  need to glue clips, generate stand-ins (solid color, looped still),
#  overlay graphics with time-varying expressions, burn subtitles, mux a
#  voice track, or read a duration without re-implementing ffprobe glue.
# ──────────────────────────────────────────────────────────────────────────


def video_duration(input_video: str) -> float:
    """
    Return the duration (seconds) of a video file.

    Parameters
    ----------
    input_video : str
        Path to the input video file.

    Returns
    -------
    float
        Duration in seconds.

    Notes
    -----
    Mirror of ``audio_helper.get_audio_duration`` for the video side.
    Uses ``video_dimensions`` under the hood, which already calls
    ``ffmpeg.probe`` — kept as a top-level convenience so callers don't
    have to remember the dict key.

    Examples
    --------
    >>> video_duration("clip.mp4")
    12.34
    """
    osh.checkfile(input_video, msg=f"Video file not found: {input_video}")
    return float(video_dimensions(input_video)["duration"])


def compress_video(
    input_video: str,
    output_video: str | None = None,
    *,
    target_size_mb: float = 97.0,
    audio_bitrate: str = "128k",
    vcodec: str = "libx265",
    min_video_bitrate_kbps: int = 200,
    overwrite: bool = True,
) -> str:
    """
    Compress a video to a target file size via two-pass encoding.

    Solves for the video bitrate that makes video + audio together fit inside
    ``target_size_mb``, given the source duration, then runs a standard ffmpeg
    two-pass encode at that bitrate. Defaults to HEVC (``libx265``), tagged
    ``hvc1`` (ffmpeg's default HEVC tag, ``hev1``, is not recognized by
    QuickTime / Apple players), and moves the moov atom to the front of the
    file (``+faststart``) so playback can start before the download finishes.
    Built for "the compressed file that gets embedded in a web video player",
    not an archival master.

    Parameters
    ----------
    input_video : str
        Path to the source video.
    output_video : str, optional
        Path to write the compressed video to. Defaults to
        ``<input>-compressed.mp4`` next to the source.
    target_size_mb : float, optional
        Target output file size in megabytes (default 97 — comfortably under
        the 100 MB caps common on chat apps and code-hosting attachments).
    audio_bitrate : str, optional
        Audio bitrate passed to the AAC encoder, ffmpeg syntax (default
        ``"128k"``). Subtracted from the size budget before solving for the
        video bitrate.
    vcodec : str, optional
        Video codec (default ``"libx265"`` — HEVC compresses noticeably
        better than H.264 at the same target size). Pass ``"libx264"`` for
        maximum legacy-player compatibility at a larger file for the same
        quality; the ``hvc1`` tag is only applied when encoding HEVC. Pass
        ``"hevc_videotoolbox"`` on Apple Silicon for a large speed win
        (single-pass hardware HEVC, minutes instead of tens of minutes on a
        long source) at a small quality-per-bit cost versus ``"libx265"`` —
        fine for a web-embedded report video, not recommended for an
        archival master. Pass ``"copy"`` to skip re-encoding entirely
        (plain remux, no bitrate solving) when the source is already an
        acceptable size.
    min_video_bitrate_kbps : int, optional
        Floor on the solved video bitrate (default 200) — guards against a
        near-zero bitrate when a long source is squeezed into a small target
        size, which would otherwise silently produce an unwatchable file
        instead of a clear error.
    overwrite : bool, optional
        Overwrite ``output_video`` if it already exists (default True); when
        False and the file already exists, that path is returned as-is with
        no re-encode.

    Returns
    -------
    str
        Path to the compressed video (``output_video``).

    Raises
    ------
    AssertionError
        If ``input_video`` is not a valid video file.
    ffmpeg.Error
        If either encoding pass fails.

    Examples
    --------
    >>> compress_video("meeting.mp4", "meeting-compressed.mp4", target_size_mb=97)
    'meeting-compressed.mp4'
    """
    _refuse_output_over_input(output_video, [input_video])
    logger.info(f"Compressing video file (target {target_size_mb} MB):\n\t{input_video}")
    assert is_valid_video_file(input_video), f"Input video file not okay:\n\t{input_video}"

    fi, bi, input_ext = osh.folder_name_ext(input_video)
    if output_video is None or osh.emptystring(output_video):
        output_video = osh.join(fi, bi + "-compressed.mp4")
    fo, bo, output_ext = osh.folder_name_ext(output_video)
    if osh.emptystring(output_ext):
        output_video = osh.join(fo, bo + ".mp4")
    # Re-checked now that the name exists: the first call above saw `None`
    # when the caller left it to us, and `<input>-compressed.mp4` is derived
    # from the input, so it is exactly the place a collision could appear.
    _refuse_output_over_input(output_video, [input_video])

    if not overwrite and osh.file_exists(output_video):
        logger.info(f"Compressed video already exists, skipping:\n\t{output_video}")
        return output_video

    if vcodec == "copy":
        # Escape hatch for a caller that does not want re-encoding at all (source is
        # already an acceptable size, or re-encoding artifacts are unwanted) — a plain
        # remux, no bitrate math, no two-pass. Still gets +faststart, so the file plays
        # from the start on the same surface (web player) this function is built for.
        _run(
            ffmpeg.input(input_video).output(
                output_video, **{"c": "copy", "movflags": "+faststart"}
            )
        )
        assert is_valid_video_file(output_video), f"Failed to remux video file:\n\t{output_video}"
        logger.info(f"Video file remuxed (no re-encode):\n\t{output_video}")
        return output_video

    duration = video_duration(input_video)
    assert duration > 0, f"Cannot compress a zero-duration video:\n\t{input_video}"

    audio_kbps = float(audio_bitrate.lower().rstrip("k"))
    total_kbps_budget = (target_size_mb * 1024 * 1024 * 8) / duration / 1000
    video_kbps = round(total_kbps_budget - audio_kbps)
    if video_kbps < min_video_bitrate_kbps:
        # A caller-supplied target_size_mb pairs a fixed budget with a variable-length
        # source: fine for a fixed-length surface (a 5-minute demo clip), but a target
        # sized for a short recording can go negative on a multi-hour one — audio alone
        # already exceeds the budget. This must never be a hard failure: a report build
        # embedding this video (the original motivating caller) would lose everything
        # generated up to this point over a video-compression nicety. Clamp to the floor
        # instead and accept the output runs over target_size_mb.
        logger.warning(
            f"compress_video: target {target_size_mb} MB over {osh.time2str(duration)} would "
            f"need {video_kbps} kbps for video — below the {min_video_bitrate_kbps} kbps floor. "
            f"Using the floor instead; the output will exceed {target_size_mb} MB."
        )
        video_kbps = min_video_bitrate_kbps

    if vcodec == "hevc_videotoolbox":
        # VideoToolbox is Apple Silicon's hardware HEVC encoder — a large speed win over
        # libx265 (observed: minutes instead of tens of minutes on an hour-plus source) at
        # a small, acceptable quality-per-bit cost for a web-embedded report video (not an
        # archival master, the same standard compress_video already holds itself to).
        # It does NOT consume the two-pass log the libavcodec software encoders use
        # (that mechanism is specific to x264/x265's own rate-control), so this is a
        # single-pass CBR-ish encode instead: `-maxrate`/`-bufsize` bound the peak so the
        # output stays close to target_size_mb without the precision a true two-pass log
        # gives libx265 — acceptable slack for a size CAP that already has headroom
        # built in (target_size_mb=97 under common 100 MB upload limits).
        hw_kwargs = {
            "c:v": vcodec,
            "b:v": f"{video_kbps}k",
            "maxrate": f"{video_kbps}k",
            "bufsize": f"{video_kbps * 2}k",
            "tag:v": "hvc1",
            "threads": _MAX_THREADS,
            "c:a": "aac",
            "b:a": audio_bitrate,
            "movflags": "+faststart",
        }
        try:
            with _ffmpeg_serialize():
                _run(ffmpeg.input(input_video).output(output_video, **hw_kwargs))
        except ffmpeg.Error:
            # Same small, machine-dependent cap on concurrent VideoToolbox sessions as
            # video_converter's hardware path (see its matching comment, also
            # _ffmpeg_serialize-gated) — fall back to the software 2-pass path below for just
            # this file instead of losing the report video. The recursive call re-enters this
            # function with vcodec="libx265", which takes the software branch further down —
            # that branch holds its own _ffmpeg_serialize() around both encode passes.
            logger.warning(
                "compress_video: hardware encode (hevc_videotoolbox) failed, retrying on libx265"
            )
            # ffmpeg creates/truncates output_video as part of muxer setup before the
            # encode loop runs, so a failed hardware pass can still leave a partial,
            # invalid file on disk. Without removing it first, the recursive call
            # below would hit its own `if not overwrite and file_exists(output_video)`
            # early-return (when the caller passed overwrite=False) and silently hand
            # back that broken file instead of ever running the software fallback.
            osh.remove_files([output_video])
            return compress_video(
                input_video,
                output_video,
                target_size_mb=target_size_mb,
                audio_bitrate=audio_bitrate,
                vcodec="libx265",
                min_video_bitrate_kbps=min_video_bitrate_kbps,
                overwrite=overwrite,
            )
        assert is_valid_video_file(output_video), (
            f"Failed to compress video file:\n\t{output_video}"
        )
        logger.info(
            f"Video file compressed successfully (hardware, single-pass):\n\t{output_video}"
        )
        return output_video

    # Real ffmpeg CLI flags only: ffmpeg-python's kwargs pass straight through to
    # `-{key} {value}` with no name translation (see `convert_kwargs_to_cmd_line_args`
    # in the ffmpeg-python package), so e.g. a plausible-looking `video_bitrate=`
    # kwarg is a silent no-op — ffmpeg rejects "-video_bitrate" outright. Bitrate
    # must be the real flag names, `b:v` / `b:a`.
    common = {"c:v": vcodec, "b:v": f"{video_kbps}k", "threads": _MAX_THREADS}

    with osh.temporary_folder(prefix="video_helper-2pass-") as passdir:
        passlog = osh.join(passdir, "pass")

        pass1_kwargs = dict(common)
        pass1_kwargs.update({"pass": 1, "passlogfile": passlog, "an": None, "f": "null"})

        pass2_kwargs = dict(common)
        pass2_kwargs.update(
            {
                "pass": 2,
                "passlogfile": passlog,
                "c:a": "aac",
                "b:a": audio_bitrate,
                "movflags": "+faststart",
            }
        )
        if vcodec == "libx265":
            # Without this, ffmpeg tags HEVC output "hev1", which QuickTime and
            # other Apple players refuse to play back (silently show a black frame).
            pass2_kwargs["tag:v"] = "hvc1"

        # Both passes of one file's software encode are one indivisible unit of work — hold the
        # lock across both rather than release-and-reacquire between them, so another process's
        # file can't wedge itself between pass 1 and pass 2 of this one.
        with _ffmpeg_serialize():
            _run(ffmpeg.input(input_video).output(os.devnull, **pass1_kwargs))
            _run(ffmpeg.input(input_video).output(output_video, **pass2_kwargs))

    assert is_valid_video_file(output_video), f"Failed to compress video file:\n\t{output_video}"
    logger.info(f"Video file compressed successfully:\n\t{output_video}")
    return output_video


# ---------------------------------------------------------------------------
# shrink_video: quality-gated HEVC re-encode (VMAF), the opposite contract of
# compress_video. compress_video fixes the SIZE and accepts whatever quality
# fits in it; shrink_video fixes the QUALITY and accepts whatever size it
# reaches, or keeps the original when that size is not worth a second
# generation. Ported from media_pipeline's catalogue shrinker, where it reclaimed
# 161.6 GiB over 964 videos (402 replaced) on 2026-11-15 to 2026-11-17.
# ---------------------------------------------------------------------------

# Encoders shrink_video knows how to drive. Each one has its own quality knob,
# its own direction ("better" = higher q for VideoToolbox, lower CRF for x265),
# a step, a start, and a bound past which climbing is pointless.
_SHRINK_ENCODERS: dict[str, dict] = {
    # Calibrated on six extracts (480p to 2160p) on 2026-11-15: q65 reaches
    # VMAF 95 at 1080p and above, smaller pictures need a higher q (a 480p file
    # passed at q74 only), hence the per-height offsets.
    "hevc_videotoolbox": {
        "knob": "q:v",
        "start": 65,
        "step": 3,
        "better": +1,
        "limit": 80,
        "offsets": ((576, 6), (720, 3)),
    },
    # x265 medium CRF 22 gave 0.56x the size at VMAF 97.3 on the same extracts;
    # starting at 24 leaves room for the "one try at a smaller file" step.
    "libx265": {
        "knob": "crf",
        "start": 24,
        "step": 2,
        "better": -1,
        "limit": 14,
        "offsets": (),
    },
}
# Already in a codec at least as efficient as HEVC: re-encoding only adds loss.
_SHRINK_MODERN_CODECS = {"hevc", "av1", "vp9"}
# Light audio is stream-copied (no generation loss); heavier audio is
# re-encoded at a rate that is transparent for AAC.
_SHRINK_AUDIO_COPYABLE = {"aac", "mp3"}
_SHRINK_AUDIO_KEEP_KBPS_PER_CH = 112
_SHRINK_AUDIO_TARGET_KBPS_PER_CH = 96
# A 1st-percentile frame this low means the two pictures do not correspond
# (misalignment, broken decode), not a quality any encoder setting could reach.
_VMAF_INCOHERENT = 50.0


def has_libvmaf() -> bool:
    """Whether the local ffmpeg build ships the ``libvmaf`` filter.

    :func:`shrink_video` and :func:`vmaf_score` need it. Homebrew's ffmpeg and
    the BtbN static GPL builds have it; some distribution packages do not.

    Returns
    -------
    bool
        ``True`` when ``ffmpeg -filters`` lists ``libvmaf``.

    Examples
    --------
    >>> isinstance(has_libvmaf(), bool)
    True
    """
    return re.search(r"\blibvmaf\b", _ffmpeg_listing("-filters")) is not None


def _vmaf_windows(
    duration: float, windows: int, window_seconds: float
) -> list[tuple[float, float]]:
    """``(start, length)`` of the VMAF windows, spread evenly over *duration*.

    Scoring a whole file costs about twice its duration in CPU; a few windows
    see the beginning, the middle and the end for a fraction of that. A short
    file is scored whole.

    Parameters
    ----------
    duration : float
        Length of the video, in seconds.
    windows : int
        Number of windows; ``0`` or less scores the whole file.
    window_seconds : float
        Length of each window, in seconds.

    Returns
    -------
    list of (float, float)
        Start and length of each window, in seconds.

    Examples
    --------
    >>> _vmaf_windows(20.0, 4, 8.0)
    [(0.0, 20.0)]
    >>> [round(s) for s, _ in _vmaf_windows(800.0, 4, 8.0)]
    [96, 296, 496, 696]
    """
    if windows <= 0 or duration <= windows * window_seconds * 1.25:
        return [(0.0, duration)]
    step = duration / windows
    return [(step * (i + 0.5) - window_seconds / 2, window_seconds) for i in range(windows)]


def vmaf_score(
    distorted_video: str,
    reference_video: str,
    *,
    windows: int = 4,
    window_seconds: float = 8.0,
    threads: int = 1,
) -> dict:
    """VMAF of *distorted_video* against *reference_video*, over a few windows.

    Both sides are seeked to the same instant, then frames are paired by
    **rank**, not by timestamp: timestamp pairing slips by one frame after a
    single irregular source timestamp and scores a sound encode near 3 (seen
    on a real catalogue file, 97.6 once paired by rank). This assumes the
    distorted file keeps every frame of the reference one for one, which is
    what a re-encode with ``fps_mode=passthrough`` does. Above 1080p both
    sides are scaled to 1080p, the viewing condition the default VMAF model
    was trained for.

    Parameters
    ----------
    distorted_video : str
        The re-encoded file.
    reference_video : str
        The original it is judged against.
    windows : int, optional
        Number of windows spread over the file (default 4); ``0`` scores the
        whole file.
    window_seconds : float, optional
        Length of each window, in seconds (default 8).
    threads : int, optional
        CPU threads for decoding, filtering and libvmaf (default 1: VMAF is
        the only CPU-heavy step of a hardware re-encode, and a shared machine
        should not lose all its cores to it).

    Returns
    -------
    dict
        ``vmaf`` (mean over the scored frames), ``vmaf_p1`` (1st-percentile
        frame, which catches one scene that fell apart while the mean stays
        high) and ``frames`` (how many frames were scored).

    Raises
    ------
    ValueError
        If both paths name the same file.
    RuntimeError
        If ffmpeg has no ``libvmaf`` filter, or scored no frame.
    ffmpeg.Error
        If the scoring pass fails.

    Examples
    --------
    >>> vmaf_score("small.mp4", "original.mp4")  # doctest: +SKIP
    {'vmaf': 96.25, 'vmaf_p1': 90.78, 'frames': 800}
    """
    if osh.relative2absolute_path(distorted_video) == osh.relative2absolute_path(reference_video):
        # Also a hard limit of ffmpeg-python: two identical input nodes collapse
        # into one, and the graph then fails with an opaque "split" error.
        raise ValueError(f"{distorted_video} is compared with itself; VMAF needs two files")
    if not has_libvmaf():
        raise RuntimeError("this ffmpeg build has no libvmaf filter; VMAF cannot be computed")
    info = video_dimensions(reference_video)
    duration = float(info["duration"])
    # VideoToolbox decode only: it hands frames back to system memory on its own,
    # where a CUDA / QSV decode would need an explicit download in the graph.
    hwaccel = "videotoolbox" if _resolve_hwaccel("auto") == "videotoolbox" else None

    def _prepared(path: str, start: float, length: float) -> ffmpeg.nodes.FilterableStream:
        """One side of the comparison: seeked, scaled to 1080p at most, timestamped by rank."""
        kwargs = {"ss": f"{start:.3f}", "t": f"{length:.3f}", "threads": threads}
        if hwaccel:
            kwargs["hwaccel"] = hwaccel
        v = ffmpeg.input(path, **kwargs).video
        if int(info["height"]) > 1080:
            v = v.filter("scale", -2, 1080, flags="bicubic")
        # settb + setpts=N*...: synthetic, strictly increasing timestamps from
        # the frame rank, identical on both sides.
        return v.filter("format", "yuv420p").filter("settb", "AVTB").filter("setpts", "N*40000")

    scores: list[float] = []
    with osh.temporary_folder(prefix="video_helper-vmaf-") as tmp:
        log = osh.join(tmp, "vmaf.json")
        for start, length in _vmaf_windows(duration, windows, window_seconds):
            osh.remove_files([log])
            _run(
                ffmpeg.filter(
                    [
                        _prepared(distorted_video, start, length),
                        _prepared(reference_video, start, length),
                    ],
                    "libvmaf",
                    n_threads=threads,
                    log_fmt="json",
                    log_path=log,
                )
                .output("-", f="null")
                .global_args("-filter_threads", str(threads)),
                overwrite_output=False,
            )
            with open(log, encoding="utf-8") as fh:
                scores += [f["metrics"]["vmaf"] for f in json.load(fh)["frames"]]
    if not scores:
        raise RuntimeError(f"VMAF scored no frame:\n\t{distorted_video}")
    scores.sort()
    return {
        "vmaf": round(sum(scores) / len(scores), 2),
        "vmaf_p1": round(scores[len(scores) // 100], 2),
        "frames": len(scores),
    }


def _shrink_probe(path: str) -> dict:
    """The facts :func:`shrink_video` decides on, from one ``ffmpeg.probe``.

    Parameters
    ----------
    path : str
        Video file.

    Returns
    -------
    dict
        ``size`` (bytes), ``duration`` (s), ``vcodec``, ``width``, ``height``
        and ``audio``, a list of ``(codec, channels, kbps)``. An embedded cover
        picture is not taken for the video stream.

    Raises
    ------
    ValueError
        No video stream, with the file named (see :func:`_probe_video`).
    """
    p = _probe_video(path)
    streams = p["streams"]
    return {
        "size": os.path.getsize(path),
        # The container's duration first: the size over it is the bitrate a
        # player sees, audio included. _probe_video's own falls back on it.
        "duration": float(p["format"].get("duration") or p["duration"] or 0.0),
        "vcodec": p["vcodec"],
        "width": p["width"],
        "height": p["height"],
        "audio": [
            (s.get("codec_name"), int(s.get("channels") or 2), int(s.get("bit_rate") or 0) // 1000)
            for s in streams
            if s.get("codec_type") == "audio"
        ],
    }


def _shrink_audio_kwargs(audio: list[tuple[str, int, int]], aac_encoder: str) -> dict:
    """Per-track audio options: copy when already light, else AAC at a transparent rate.

    Parameters
    ----------
    audio : list of (str, int, int)
        Codec, channel count and kbps of each audio track, from :func:`_shrink_probe`.
    aac_encoder : str
        ``"aac_at"`` (Apple's encoder) when available, else ``"aac"``.

    Returns
    -------
    dict
        ffmpeg-python output kwargs (``c:a:N``, and ``b:a:N`` when re-encoding).

    Examples
    --------
    >>> _shrink_audio_kwargs([("aac", 2, 128)], "aac")
    {'c:a:0': 'copy'}
    >>> _shrink_audio_kwargs([("aac", 2, 480)], "aac")
    {'c:a:0': 'aac', 'b:a:0': '192k'}
    """
    kwargs: dict[str, str] = {}
    for i, (codec, channels, kbps) in enumerate(audio):
        if codec in _SHRINK_AUDIO_COPYABLE and kbps <= _SHRINK_AUDIO_KEEP_KBPS_PER_CH * channels:
            kwargs[f"c:a:{i}"] = "copy"
        else:
            kwargs[f"c:a:{i}"] = aac_encoder
            kwargs[f"b:a:{i}"] = f"{_SHRINK_AUDIO_TARGET_KBPS_PER_CH * min(channels, 6)}k"
    return kwargs


def _shrink_start(vcodec: str, quality: int | None, height: int) -> int:
    """Starting value of the encoder's quality knob for a picture *height* pixels high.

    Parameters
    ----------
    vcodec : str
        A key of :data:`_SHRINK_ENCODERS`.
    quality : int or None
        Caller's starting value; ``None`` uses the calibrated default.
    height : int
        The picture's short side, in pixels.

    Returns
    -------
    int
        The knob value to try first.

    Examples
    --------
    >>> [_shrink_start("hevc_videotoolbox", None, h) for h in (480, 720, 1080)]
    [71, 68, 65]
    >>> _shrink_start("libx265", None, 480)
    24
    """
    spec = _SHRINK_ENCODERS[vcodec]
    base = spec["start"] if quality is None else quality
    for limit, offset in spec["offsets"]:
        if height <= limit:
            return base + offset
    return base


def _shrink_encode(
    input_video: str,
    output_video: str,
    info: dict,
    vcodec: str,
    value: int,
    threads: int,
) -> None:
    """One HEVC encode of *input_video* at knob *value*, every frame and audio track kept.

    VideoToolbox decodes on the media engine too, frames staying on it all the
    way to the encoder (measured 7.3x realtime at 1080p on about 0.1 core); if
    the hardware decoder refuses the source, the encode is retried with a
    software decode. Output is 8-bit Main, tagged ``hvc1`` (the only HEVC tag
    Safari and QuickTime accept), with ``+faststart``.

    Raises
    ------
    ffmpeg.Error
        If the encode fails.
    """
    spec = _SHRINK_ENCODERS[vcodec]
    out_kwargs = {
        "map_metadata": 0,
        # Timestamps untouched (variable frame rate kept), one output frame per
        # input frame: vmaf_score pairs frames by rank and relies on it.
        "fps_mode": "passthrough",
        "c:v": vcodec,
        spec["knob"]: value,
        "profile:v": "main",
        "tag:v": "hvc1",
        "movflags": "+faststart",
        **_shrink_audio_kwargs(info["audio"], hw_vcodec("aac", "aac_at")),
    }
    if vcodec == "libx265":
        out_kwargs.update({"preset": "medium", "x265-params": f"pools={threads}:log-level=error"})

    def _encode(in_kwargs: dict, extra: dict) -> None:
        """Map the picture and every audio track, then encode under the system-wide lock."""
        src = ffmpeg.input(input_video, threads=threads, **in_kwargs)
        # The real picture only ("V": an embedded cover is also a video stream).
        streams = [src["V:0"]] + ([src["a"]] if info["audio"] else [])
        with _ffmpeg_serialize():
            _run(ffmpeg.output(*streams, output_video, **out_kwargs, **extra))

    if vcodec == "hevc_videotoolbox":
        try:
            _encode({"hwaccel": "videotoolbox", "hwaccel_output_format": "videotoolbox_vld"}, {})
            return
        except ffmpeg.Error:
            logger.info("shrink_video: hardware decode refused, retrying with a software decode")
            osh.remove_files([output_video])
            _encode({}, {"pix_fmt": "nv12"})
            return
    _encode({}, {"pix_fmt": "yuv420p"})


def shrink_video(
    input_video: str,
    output_video: str | None = None,
    *,
    vcodec: str = "auto",
    min_vmaf: float = 95.0,
    min_vmaf_p1: float = 90.0,
    max_ratio: float = 0.85,
    quality: int | None = None,
    vmaf_windows: int = 4,
    vmaf_window_seconds: float = 8.0,
    threads: int = 1,
    overwrite: bool = True,
) -> dict:
    """Re-encode a video to HEVC only if the result is both lighter and faithful.

    Where :func:`compress_video` fixes the size and takes whatever quality fits
    in it, this fixes the quality and keeps the original when the gain is not
    worth a second lossy generation. Every attempt passes three gates:

    1. **Fidelity**: VMAF against the original (:func:`vmaf_score`), mean
       ``>= min_vmaf`` and 1st-percentile frame ``>= min_vmaf_p1``.
    2. **Gain**: output at most ``max_ratio`` of the original's size.
    3. **Integrity**: readable, same duration (within 0.5 s), same number of
       audio tracks.

    The encoder's quality knob adapts per file: after a first-try pass it
    makes one try at a smaller file, after a failure it climbs one step at a
    time until fidelity holds, the gain is gone, or the knob's bound. Hardware
    encoders only beat H.264 on over-encoded sources (sources at 0.02-0.12
    bit/pixel came out 0.9-2x their size at VMAF 95), so ``"kept"`` is a
    normal answer, not a failure.

    The output is written only when every gate passes. Replacing the original
    in place is left to the caller (write next to it, then ``os.replace``):
    like every writer here, this refuses an output that is also the input.

    Parameters
    ----------
    input_video : str
        Path to the source video.
    output_video : str, optional
        Where to write the result (``.mp4``, ``.m4v`` or ``.mov``: the ``hvc1``
        tag needs an ISO-BMFF container). Defaults to ``<input>-shrunk.mp4``.
    vcodec : str, optional
        ``"auto"`` (default): ``hevc_videotoolbox`` on macOS when available
        (about 7x realtime on 0.1 core), else ``libx265`` (smaller files at the
        same VMAF, but CPU-bound: 0.05x realtime on a loaded machine).
    min_vmaf : float, optional
        Minimum mean VMAF (default 95).
    min_vmaf_p1 : float, optional
        Minimum 1st-percentile frame VMAF (default 90).
    max_ratio : float, optional
        Maximum output/original size ratio (default 0.85).
    quality : int, optional
        Starting value of the quality knob (``q:v`` for VideoToolbox, higher is
        better; ``crf`` for x265, lower is better). Default: calibrated per
        encoder and picture height.
    vmaf_windows : int, optional
        Windows scored per attempt (default 4); ``0`` scores the whole file,
        about twice its duration in CPU.
    vmaf_window_seconds : float, optional
        Length of each window, in seconds (default 8).
    threads : int, optional
        CPU threads per ffmpeg call (default 1). The hardware encode barely
        uses the CPU; this bounds the VMAF pass, decoding and x265.
    overwrite : bool, optional
        When False and ``output_video`` exists, return at once with decision
        ``"exists"`` (default True).

    Returns
    -------
    dict
        ``decision``: ``"shrunk"`` (output written), ``"kept"`` (nothing
        written; ``reason`` says why) or ``"exists"``. Also ``output`` (path
        or None), ``vcodec``, ``old_size``, and for the attempt that decided:
        ``new_size``, ``ratio``, ``vmaf``, ``vmaf_p1``, ``quality``.

    Raises
    ------
    AssertionError
        If ``input_video`` is not a valid video file.
    ValueError
        If ``output_video`` is the input or not an ISO-BMFF container, or
        ``vcodec`` is unknown.
    RuntimeError
        If the local ffmpeg has no ``libvmaf`` filter.

    Examples
    --------
    >>> report = shrink_video("talk.mp4", "talk-hevc.mp4")  # doctest: +SKIP
    >>> report["decision"], report["ratio"], report["vmaf"]  # doctest: +SKIP
    ('shrunk', 0.146, 96.25)
    """
    _refuse_output_over_input(output_video, [input_video])
    assert is_valid_video_file(input_video), f"Input video file not okay:\n\t{input_video}"
    if vcodec == "auto":
        vcodec = hw_vcodec("libx265", "hevc_videotoolbox")
    if vcodec not in _SHRINK_ENCODERS:
        raise ValueError(
            f"vcodec must be 'auto' or one of {sorted(_SHRINK_ENCODERS)}, got {vcodec!r}"
        )
    if not has_libvmaf():
        raise RuntimeError("this ffmpeg build has no libvmaf filter; shrink_video needs it")

    fi, bi, _ = osh.folder_name_ext(input_video)
    if output_video is None or osh.emptystring(output_video):
        output_video = osh.join(fi, bi + "-shrunk.mp4")
    _, _, output_ext = osh.folder_name_ext(output_video)
    if output_ext.lower().lstrip(".") not in ("mp4", "m4v", "mov"):
        raise ValueError(f"shrink_video writes .mp4, .m4v or .mov, got {output_video!r}")
    _refuse_output_over_input(output_video, [input_video])

    info = _shrink_probe(input_video)
    report: dict = {"output": None, "vcodec": vcodec, "old_size": info["size"]}
    if not overwrite and osh.file_exists(output_video):
        return {**report, "decision": "exists", "output": output_video}
    if info["vcodec"] in _SHRINK_MODERN_CODECS:
        return {**report, "decision": "kept", "reason": f"already {info['vcodec']}"}

    logger.info(f"Shrinking video file ({vcodec}, VMAF >= {min_vmaf}):\n\t{input_video}")
    spec = _SHRINK_ENCODERS[vcodec]
    better, step = spec["better"], spec["step"]
    value = _shrink_start(vcodec, quality, min(info["width"], info["height"]))
    direction = 0  # 0: first try, -1: trying smaller after a pass, +1: climbing after a fail
    kept: dict | None = None
    last: dict = {}
    with osh.temporary_folder(prefix="video_helper-shrink-") as tmp:
        attempt_path = osh.join(tmp, "attempt.mp4")
        best_path = osh.join(tmp, "best.mp4")
        while (value - spec["limit"]) * better <= 0 and value > 0:
            osh.remove_files([attempt_path])
            try:
                _shrink_encode(input_video, attempt_path, info, vcodec, value, threads)
            except ffmpeg.Error:
                last = {"reason": "encode failed", "quality": value}
                break
            new = _shrink_probe(attempt_path)
            if abs(new["duration"] - info["duration"]) > 0.5 or len(new["audio"]) != len(
                info["audio"]
            ):
                last = {"reason": "output failed integrity check", "quality": value}
                break
            ratio = round(new["size"] / info["size"], 3)
            if ratio > max_ratio:
                # A better setting would only be bigger: stop climbing.
                last = {"reason": "gain too small", "quality": value, "ratio": ratio}
                break
            score = vmaf_score(
                attempt_path,
                input_video,
                windows=vmaf_windows,
                window_seconds=vmaf_window_seconds,
                threads=threads,
            )
            attempt = {
                "quality": value,
                "new_size": new["size"],
                "ratio": ratio,
                "vmaf": score["vmaf"],
                "vmaf_p1": score["vmaf_p1"],
            }
            if score["vmaf_p1"] < _VMAF_INCOHERENT:
                # Not a quality any setting could reach: the frames do not correspond.
                last = {"reason": "VMAF incoherent", **attempt}
                break
            if score["vmaf"] >= min_vmaf and score["vmaf_p1"] >= min_vmaf_p1:
                os.replace(attempt_path, best_path)
                kept = attempt
                if direction == 0:
                    value, direction = value - better * step, -1  # one try at a smaller file
                    continue
                break
            last = {"reason": "fidelity below threshold", **attempt}
            if direction == -1:
                break  # the smaller try failed: keep the one that passed
            value, direction = value + better * step, +1
        if kept is None:
            logger.info(f"shrink_video kept the original ({last.get('reason')}):\n\t{input_video}")
            return {**report, "decision": "kept", **last}
        os.makedirs(osh.folder_name_ext(osh.relative2absolute_path(output_video))[0], exist_ok=True)
        shutil.move(best_path, output_video)
    logger.info(
        f"Video file shrunk to {kept['ratio']:.0%} at VMAF {kept['vmaf']}:\n\t{output_video}"
    )
    return {**report, "decision": "shrunk", "output": output_video, **kept}


def black_video(
    duration: float,
    width: int,
    height: int,
    output_video: str,
    frame_rate: int = 30,
    *,
    crf: int = 20,
    preset: str = "medium",
) -> None:
    """
    Generate a silent solid-black video of ``duration`` seconds.

    Parameters
    ----------
    duration : float
        Output duration in seconds.
    width : int
        Output frame width in pixels (rounded down to even — H.264 yuv420p
        requires even dimensions).
    height : int
        Output frame height in pixels (rounded down to even).
    output_video : str
        Path to the output video file (.mp4 recommended).
    frame_rate : int, optional
        Output frame rate (default 30).
    crf : int, optional
        x264 quality, lower is better (default 20).
    preset : str, optional
        x264 preset (default ``"medium"``).

    Notes
    -----
    Useful as a "buffer" / breathing clip between two visuals in a montage,
    or as a placeholder when an asset is missing. Encoded as H.264 yuv420p
    with no audio track.

    Examples
    --------
    >>> black_video(0.5, 1920, 1080, "buffer.mp4")
    """
    assert duration > 0, f"black_video duration must be > 0, got {duration}"
    assert width > 0 and height > 0, f"black_video needs positive dims, got {width}x{height}"
    # H.264 with yuv420p requires even width/height; drop the last odd pixel
    # rather than fail the encode on a user-supplied odd dimension.
    if width % 2:
        width -= 1
    if height % 2:
        height -= 1

    _run(
        ffmpeg.input(
            f"color=c=black:s={width}x{height}:r={frame_rate}", f="lavfi", t=duration
        ).output(output_video, vcodec="libx264", pix_fmt="yuv420p", preset=preset, crf=crf, an=None)
    )
    assert is_valid_video_file(output_video), f"Failed to write black_video:\n\t{output_video}"


def image_loop_to_video(
    image: str,
    duration: float,
    output_video: str,
    frame_rate: int = 30,
    width: int | None = None,
    height: int | None = None,
    *,
    crf: int = 20,
    preset: str = "medium",
) -> None:
    """
    Loop a still image for ``duration`` seconds into a silent video.

    Parameters
    ----------
    image : str
        Path to the input still (PNG, JPG, …).
    duration : float
        Output duration in seconds.
    output_video : str
        Path to the output video file (.mp4 recommended).
    frame_rate : int, optional
        Output frame rate (default 30).
    width, height : int, optional
        If both provided, the image is letterboxed (scale + pad with black)
        to the target viewport. Width and height are rounded down to even.
    crf : int, optional
        x264 quality, lower is better (default 20).
    preset : str, optional
        x264 preset (default ``"medium"``).

    Notes
    -----
    Common in title cards, screenshot scenes, slide-style montages.
    Encoded as H.264 yuv420p with no audio track.

    Examples
    --------
    >>> image_loop_to_video("title.png", 3.0, "title.mp4",
    ...                     width=1920, height=1080)
    """
    osh.checkfile(image, msg=f"Image not found: {image}")
    assert duration > 0, f"image_loop_to_video duration must be > 0, got {duration}"

    stream = ffmpeg.input(image, loop=1, framerate=frame_rate, t=duration)
    out_kwargs = {
        "vcodec": "libx264",
        "pix_fmt": "yuv420p",
        "preset": preset,
        "crf": crf,
        "an": None,
        "t": duration,
    }
    # H.264 with yuv420p needs even dimensions; nudge any odd target down by
    # one pixel so the encoder never rejects the requested size.
    if width and height:
        if width % 2:
            width -= 1
        if height % 2:
            height -= 1
        out_kwargs["vf"] = (
            f"scale='min({width},iw*{height}/ih):min({height},ih*{width}/iw)',"
            f"pad='{width}:{height}:(ow-iw)/2:(oh-ih)/2:black',"
            f"format=yuv420p,fps={frame_rate}"
        )
    elif width:
        if width % 2:
            width -= 1
        out_kwargs["vf"] = f"scale={width}:-1,format=yuv420p,fps={frame_rate}"
    elif height:
        if height % 2:
            height -= 1
        out_kwargs["vf"] = f"scale=-1:{height},format=yuv420p,fps={frame_rate}"
    else:
        out_kwargs["vf"] = f"format=yuv420p,fps={frame_rate}"

    _run(stream.output(output_video, **out_kwargs))
    assert is_valid_video_file(output_video), (
        f"Failed to write image_loop_to_video:\n\t{output_video}"
    )


def concat_videos(
    input_videos: list[str],
    output_video: str,
    reencode: bool = True,
    frame_rate: int | None = None,
    *,
    crf: int = 20,
    preset: str = "medium",
) -> None:
    """
    Concatenate ``input_videos`` end-to-end into ``output_video``.

    Parameters
    ----------
    input_videos : list[str]
        Ordered list of input video paths.
    output_video : str
        Path to the output video file (.mp4 recommended).
    reencode : bool, optional
        Whether to re-encode (libx264). Default ``True`` — strongly
        recommended when the inputs come from different sources, since
        the concat demuxer's stream-copy path requires identical codec,
        timebase, frame rate and resolution; mismatched inputs produce
        audio/video drift or hard ffmpeg errors. Set ``False`` only when
        the inputs are guaranteed bit-identical containers.
    frame_rate : int, optional
        Force this output frame rate (only used when ``reencode=True``).
    crf : int, optional
        x264 quality when re-encoding, lower is better (default 20).
    preset : str, optional
        x264 preset when re-encoding (default ``"medium"``).

    Notes
    -----
    Uses the ffmpeg ``concat`` *demuxer* (text manifest) which is the
    only correct way to concatenate variable-length clips end-to-end
    without re-timing artefacts. The temporary manifest is written to a
    process-temp file and removed automatically.

    Examples
    --------
    >>> concat_videos(["intro.mp4", "body.mp4", "outro.mp4"], "final.mp4")
    """
    _refuse_output_over_input(output_video, input_videos)
    assert len(input_videos) > 0, "concat_videos: empty input list"
    for v in input_videos:
        osh.checkfile(v, msg=f"Input video not found: {v}")

    with osh.temporary_filename(suffix=".txt", mode="w") as manifest:
        with open(manifest, "w") as fh:
            for v in input_videos:
                # ffmpeg concat demuxer: single-quote the path, escape inner quotes
                p = os.path.abspath(v).replace("'", r"'\''")
                fh.write(f"file '{p}'\n")

        stream = ffmpeg.input(manifest, format="concat", safe=0)
        out_kwargs = {}
        if reencode:
            out_kwargs.update(
                {
                    "vcodec": "libx264",
                    "pix_fmt": "yuv420p",
                    "preset": preset,
                    "crf": crf,
                    "acodec": "aac",
                }
            )
            if frame_rate:
                out_kwargs["r"] = frame_rate
        else:
            out_kwargs.update({"vcodec": "copy", "acodec": "copy"})

        _run(stream.output(output_video, **out_kwargs))

    assert is_valid_video_file(output_video), f"Failed to write concat_videos:\n\t{output_video}"


def overlay_image(
    input_video: str,
    image: str,
    output_video: str,
    x: str = "0",
    y: str = "0",
    scale_width: int | None = None,
    start: float | None = None,
    end: float | None = None,
    *,
    crf: int = 20,
    preset: str = "medium",
) -> None:
    """
    Overlay a still image (PNG with alpha works) on top of a video.

    Parameters
    ----------
    input_video : str
        Path to the base video.
    image : str
        Path to the overlay image (PNG with alpha is the typical case —
        cursors, watermarks, logos).
    output_video : str
        Path to the output video file (.mp4 recommended).
    x, y : str, optional
        Overlay positions. Plain integers (``"10"``) place the image
        statically; ffmpeg overlay expressions (``"if(lt(t,1.0),0,100)"``,
        ``"W/2-w/2"``, …) move the overlay over time. Default ``"0"``,
        ``"0"`` (top-left).
    scale_width : int, optional
        If provided, scale the overlay to this width keeping aspect ratio
        — useful for cursor PNGs that come at a different size than the
        target frame.
    start, end : float, optional
        Show the overlay only from ``start`` to ``end`` seconds (ffmpeg's
        ``enable='between(t,start,end)'``). Either side may stay open;
        both ``None`` (the default) shows it for the whole video.
    crf : int, optional
        x264 quality, lower is better (default 20).
    preset : str, optional
        x264 preset (default ``"medium"``).

    Notes
    -----
    Time-varying expressions are evaluated per-frame
    (``eval=frame``) so animations stay smooth at any framerate. The
    underlying video stream is re-encoded (libx264) and the original
    audio track, if any, is preserved.

    Examples
    --------
    >>> overlay_image("clip.mp4", "cursor.png", "out.mp4",
    ...               x="if(lt(t,2),100,400)", y="200",
    ...               scale_width=24)
    >>> overlay_image("clip.mp4", "badge.png", "out.mp4", start=1.0, end=3.5)
    """
    # Imported here: compose imports this module, so a top-level import loops.
    from .compose import _enable_expression

    _refuse_output_over_input(output_video, [input_video, image])
    osh.checkfile(input_video, msg=f"Input video not found: {input_video}")
    osh.checkfile(image, msg=f"Overlay image not found: {image}")

    in_v = ffmpeg.input(input_video)
    in_img = ffmpeg.input(image)
    if scale_width:
        in_img = in_img.filter("scale", scale_width, -1)
    # An optional time window: the overlay is drawn only while it is open.
    window = _enable_expression(start, end)
    overlay_kwargs = {"x": x, "y": y, "eval": "frame", "format": "auto"}
    if window is not None:
        overlay_kwargs["enable"] = window
    overlaid = ffmpeg.overlay(in_v.video, in_img, **overlay_kwargs)

    out_kwargs = {"vcodec": "libx264", "pix_fmt": "yuv420p", "preset": preset, "crf": crf}
    # Preserve the original audio stream if present (probe lazily).
    has_audio = video_dimensions(input_video).get("has_sound", False)
    if has_audio:
        out = ffmpeg.output(overlaid, in_v.audio, output_video, acodec="copy", **out_kwargs)
    else:
        out = ffmpeg.output(overlaid, output_video, an=None, **out_kwargs)
    _run(out)
    assert is_valid_video_file(output_video), f"Failed to write overlay_image:\n\t{output_video}"


def extract_audio_track(
    input_video: str,
    output_audio: str,
    sample_rate: int = 44100,
    channels: int = 2,
    encoding: str = "pcm_s16le",
) -> None:
    """
    Extract the audio track of a video file into a standalone audio file.

    Parameters
    ----------
    input_video : str
        Path to the input video file (any container ffmpeg can read).
    output_audio : str
        Path to the output audio file. The extension picks the container;
        ``.wav`` pairs naturally with ``encoding="pcm_s16le"`` for a
        lossless extract.
    sample_rate : int, optional
        Output sample rate in Hz (default 44100).
    channels : int, optional
        Output channel count (default 2 — stereo). Use ``1`` for mono.
    encoding : str, optional
        Audio codec (default ``"pcm_s16le"``). For non-WAV outputs use
        a codec compatible with the container (e.g. ``"aac"`` for .m4a,
        ``"libmp3lame"`` for .mp3).

    Notes
    -----
    Source-of-truth companion to ``audio_helper.sound_converter`` for the
    case where the *input* is a video — ``sound_converter`` rejects
    video extensions in its input-validation pass, hence the dedicated
    function here. Drops the video stream (``-vn``) and re-encodes only
    the audio.

    Examples
    --------
    >>> extract_audio_track("interview.mp4", "interview.wav")
    >>> extract_audio_track("clip.mov", "clip.mp3",
    ...                     encoding="libmp3lame", sample_rate=22050)
    """
    _refuse_output_over_input(output_audio, [input_video])
    osh.checkfile(input_video, msg=f"Input video not found: {input_video}")
    assert is_valid_video_file(input_video), f"Invalid input video file: {input_video}"

    _run(
        ffmpeg.input(input_video).output(
            output_audio,
            vn=None,  # drop the video stream
            ac=channels,
            ar=sample_rate,
            acodec=encoding,
        )
    )

    osh.checkfile(
        output_audio,
        msg=f"Failed to extract audio: {output_audio}",
    )


def mux_audio_video(
    input_video: str,
    input_audio: str,
    output_video: str,
    audio_codec: str = "aac",
    audio_bitrate: str = "192k",
    shortest: bool = False,
    delay: float | None = None,
) -> None:
    """
    Mux a separate audio track onto a (typically silent) video.

    Parameters
    ----------
    input_video : str
        Path to the video file. Any existing audio track is replaced.
    input_audio : str
        Path to the audio file (WAV, MP3, AAC, …).
    output_video : str
        Path to the output video file (.mp4 recommended).
    audio_codec : str, optional
        Audio codec for the output stream (default ``"aac"``). Use
        ``"copy"`` if the input audio is already in a container-compatible
        codec.
    audio_bitrate : str, optional
        Audio bitrate when re-encoding (default ``"192k"``); ignored when
        ``audio_codec="copy"``.
    shortest : bool, optional
        If ``True``, the output stops when the shorter of the two streams
        ends. If ``False`` (default), the output keeps the video length and
        the audio is padded with silence (or truncated) by the muxer.
    delay : float, optional
        Start the audio this many seconds after the video starts. The track
        is then padded with silence, or cut, to the exact length of the
        video. Needs a re-encode, so ``audio_codec="copy"`` is refused.

    Notes
    -----
    Video stream is copied — no re-encoding — so the muxing is fast and
    lossless on the video side. Use this after assembling a silent
    ``visuals.mp4`` and a separate ``narration.wav`` track.

    Examples
    --------
    >>> mux_audio_video("silent.mp4", "voice.wav", "final.mp4")
    >>> mux_audio_video("silent.mp4", "voice.wav", "final.mp4", delay=1.0)
    """
    _refuse_output_over_input(output_video, [input_video, input_audio])
    osh.checkfile(input_video, msg=f"Input video not found: {input_video}")
    osh.checkfile(input_audio, msg=f"Input audio not found: {input_audio}")

    # A delay goes through audio filters, which a stream copy cannot carry.
    if delay is not None and audio_codec == "copy":
        raise ValueError("mux_audio_video: delay needs a re-encode, not audio_codec='copy'")

    in_v = ffmpeg.input(input_video)
    in_a = ffmpeg.input(input_audio)
    audio = in_a.audio
    out_kwargs: dict[str, str | None] = {"vcodec": "copy", "acodec": audio_codec}
    if delay is not None:
        # Imported here: compose imports this module, so a top-level import loops.
        from .compose import _check_seconds, _delayed, _seconds_text

        _check_seconds(delay, "delay", allow_zero=True)
        # Delay, then pad with endless silence: -t at the video's length ends
        # the output exactly with the picture.
        audio = _delayed(audio, delay).filter("apad")
        out_kwargs["t"] = _seconds_text(video_duration(input_video))
    if audio_codec != "copy":
        out_kwargs["audio_bitrate"] = audio_bitrate
    if shortest:
        out_kwargs["shortest"] = None
    _run(ffmpeg.output(in_v.video, audio, output_video, **out_kwargs))
    assert is_valid_video_file(output_video), f"Failed to write mux_audio_video:\n\t{output_video}"


def burn_subtitles(
    input_video: str,
    subtitles_file: str,
    output_video: str,
    force_style: str | None = None,
    *,
    crf: int = 20,
    preset: str = "medium",
) -> None:
    """
    Burn subtitles from an .srt / .vtt / .ass file into the video frames.

    Parameters
    ----------
    input_video : str
        Path to the input video file.
    subtitles_file : str
        Path to a subtitles file in one of the formats libass understands:

        * **.srt** — plain SubRip. Renders in the libass default style;
          ``<font color="…">`` tags are honored.
        * **.vtt** — WebVTT. Cue-class colors (``<c.red>…</c>``) and any
          inline ``::cue`` rules from a ``STYLE`` block are honored.
          The companion ``srt2vtt()`` writes both pieces in one shot.
        * **.ass** / **.ssa** — Advanced SubStation Alpha. All
          per-cue formatting (font, color, outline, position) is
          honored as authored.

    output_video : str
        Path to the output video file (.mp4 recommended).
    force_style : str, optional
        ASS-style override forwarded to the ``subtitles`` filter's
        ``force_style`` argument — e.g.
        ``"FontName=Helvetica,FontSize=24,PrimaryColour=&H00FFFFFF&"``.
        Useful for SRT (which has no native styling) or to override a
        global property of a VTT/ASS file without editing it. Per-cue
        colors from VTT/ASS still win against ``force_style`` keys they
        explicitly set.
    crf : int, optional
        x264 quality, lower is better (default 20).
    preset : str, optional
        x264 preset (default ``"medium"``).

    Notes
    -----
    A single backend (libass through ffmpeg's ``subtitles`` filter)
    handles all three formats, so there is no need for separate
    ``burn_srt`` / ``burn_vtt`` / ``burn_ass`` functions. The filter
    mounts the file by path; we escape ``:`` to ``\\:`` and ``'`` to
    ``\\'`` so absolute paths on macOS / Windows behave. Video is
    re-encoded (the filter rewrites every frame), audio is copied if
    present.

    Examples
    --------
    Plain SRT, default style:

    >>> burn_subtitles("clip.mp4", "subs.srt", "captioned.mp4")

    Colored WebVTT (cue classes carry their own colors):

    >>> burn_subtitles("clip.mp4", "subs.vtt", "captioned.mp4")

    Force a font + size on top of any source format:

    >>> burn_subtitles("clip.mp4", "subs.vtt", "captioned.mp4",
    ...                force_style="FontName=Helvetica,FontSize=28,Outline=2")
    """
    _refuse_output_over_input(output_video, [input_video, subtitles_file])
    osh.checkfile(input_video, msg=f"Input video not found: {input_video}")
    osh.checkfile(subtitles_file, msg=f"Subtitles file not found: {subtitles_file}")

    # Check the obvious user error first (wrong file format) so callers on a
    # libass-less ffmpeg still get a clear ValueError on a bogus path instead
    # of the generic "libass missing" RuntimeError.
    _, _, ext = osh.folder_name_ext(subtitles_file)
    if ext.lower() not in {"srt", "vtt", "ass", "ssa"}:
        raise ValueError(
            f"burn_subtitles only accepts .srt / .vtt / .ass / .ssa "
            f"(got .{ext}). For other formats, convert first — e.g. "
            f"srt2vtt() in this same module."
        )

    # The `subtitles` filter is provided by libass — ffmpeg builds without
    # `--enable-libass` (some Homebrew formulae, minimal docker images, …)
    # silently lack it and produce a cryptic "Error parsing filterchain".
    # Fail fast with an actionable error instead.
    _filters = _ffmpeg_listing("-filters")
    if not _filters:
        raise RuntimeError("ffmpeg listed no filter: it is missing from PATH or did not answer")
    if "subtitles" not in _filters:
        raise RuntimeError(
            "ffmpeg has no `subtitles` filter (libass missing). Rebuild "
            "ffmpeg with `--enable-libass`, or on macOS: "
            "`brew uninstall ffmpeg && brew install ffmpeg --HEAD` "
            "(homebrew-core's bottle ships without libass on some archs)."
        )

    # Escape special chars for the subtitles filter — colons mainly, also
    # backslashes and single quotes. Order matters: backslash first.
    subs_abs = os.path.abspath(subtitles_file)
    subs_esc = subs_abs.replace("\\", "\\\\").replace(":", r"\:").replace("'", r"\'")

    vf = f"subtitles='{subs_esc}'"
    if not osh.emptystring(force_style):
        vf += f":force_style='{force_style}'"

    in_stream = ffmpeg.input(input_video)
    has_audio = video_dimensions(input_video).get("has_sound", False)
    out_kwargs = {
        "vcodec": "libx264",
        "pix_fmt": "yuv420p",
        "preset": preset,
        "crf": crf,
        "vf": vf,
    }
    if has_audio:
        out_kwargs["acodec"] = "copy"
    else:
        out_kwargs["an"] = None
    _run(in_stream.output(output_video, **out_kwargs))
    assert is_valid_video_file(output_video), f"Failed to write burn_subtitles:\n\t{output_video}"
