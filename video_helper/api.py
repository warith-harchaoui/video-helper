"""
Video Helper — FastAPI HTTP surface.

Exposes every public function in :mod:`video_helper.main` as an HTTP
endpoint so `video-helper` can be dropped behind any reverse proxy and
consumed by other services. Kept intentionally minimal:

- Multipart uploads for video inputs (``UploadFile``), streamed straight
  to a temporary file so large clips don't blow up memory.
- ``FileResponse`` for single-file outputs (``/convert``, ``/chunk`` …).
- ZIP-encoded ``StreamingResponse`` for multi-file outputs
  (``/extract-frames`` → PNG frames zipped) so the client gets one download
  per call.
- ``BackgroundTasks`` cleans temp files after the response has been
  streamed: no leftover garbage on disk after a request.

Install the extra to get the runtime dependencies::

    pip install 'video-helper[api]'

Then run the app with any ASGI server::

    uvicorn video_helper.api:app --host 0.0.0.0 --port 8000

Usage Example
-------------
>>> # Start the server:
>>> #   uvicorn video_helper.api:app --reload
>>> # Get a file's dimensions (JSON):
>>> #   curl -F 'file=@clip.mp4' http://localhost:8000/dimensions
>>> # Cut a slice:
>>> #   curl -F 'file=@clip.mp4' -F 'start=10' -F 'end=20' \\
>>> #        -o cut.mp4 http://localhost:8000/chunk
>>> # Extract PNG frames as a ZIP:
>>> #   curl -F 'file=@clip.mp4' -F 'frame_step=5' \\
>>> #        -o frames.zip http://localhost:8000/extract-frames
>>> # Dense optical flow as an HSV-visualization mp4:
>>> #   curl -F 'file=@clip.mp4' -F 'method=dis' \\
>>> #        -o flow.mp4 http://localhost:8000/extract-flow
>>> # Full OpenAPI docs at http://localhost:8000/docs

Author
------
Warith Harchaoui, Ph.D. — https://linkedin.com/in/warith-harchaoui/
"""

from __future__ import annotations

import io
import json
import logging
import shutil
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version
from pathlib import Path
from typing import Literal, cast

import os_helper as osh

try:
    from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
    from fastapi.responses import (
        FileResponse,
        HTMLResponse,
        JSONResponse,
        RedirectResponse,
        StreamingResponse,
    )
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "The FastAPI HTTP surface requires the [api] extra. "
        "Install with: pip install 'video-helper[api]'"
    ) from exc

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

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App factory + shared plumbing
# ---------------------------------------------------------------------------


def _resolve_version() -> str:
    """Return the installed ``video-helper`` version, or a dev fallback.

    Reading the version from installed package metadata keeps the FastAPI
    ``version`` field in lock-step with ``pyproject.toml`` — a hard-coded
    string here drifted from the real version in the past (it sat at
    ``1.6.2`` while the package had moved on).

    Returns
    -------
    str
        The distribution version (e.g. ``"1.7.0"``), or ``"0+unknown"``
        when the package is not installed (running straight from a source
        checkout without an editable install).
    """
    # importlib.metadata raises PackageNotFoundError when the dist is not
    # installed; degrade gracefully rather than crashing app construction.
    try:
        return _pkg_version("video-helper")
    except PackageNotFoundError:  # pragma: no cover — source-only checkout
        return "0+unknown"


app = FastAPI(
    title="Video Helper API",
    description=(
        "HTTP surface for the video-helper utilities: validate, dimensions, "
        "duration, convert, chunk, black-video, image-loop, images-to-video, "
        "slideshow, concat, overlay, "
        "extract-audio, mux-audio, burn-subtitles, srt2vtt, vtt2srt, "
        "split-sentences, extract-frames, extract-flow. "
        "A minimal browser 'bench' is served at GET /gui (GET / redirects there)."
    ),
    version=_resolve_version(),
    docs_url="/docs",
    redoc_url="/redoc",
)


@app.exception_handler(AssertionError)
@app.exception_handler(ValueError)
async def _client_input_error_handler(_request, exc: Exception) -> JSONResponse:
    """Map a library input-validation failure to HTTP 400.

    ``video_helper.main`` validates almost everything via bare ``assert``
    (``assert is_valid_video_file(...)``, temporal-crop bounds, ...) or
    ``ValueError`` (``pad_color``, ``backend``, ``output_width``/``height``
    ...). Left uncaught, both surfaced as FastAPI's generic 500 —
    indistinguishable from an actual server bug. Both are ordinary
    client-input problems: 400.
    """
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(Exception)
async def _upstream_error_handler(_request, exc: Exception) -> JSONResponse:
    """Map any other library exception to HTTP 502.

    Covers ``RuntimeError`` (e.g. a failed crop/convert/compress),
    ``ImportError`` (an optional backend extra not installed), and
    ``ffmpeg.Error`` (the underlying ``ffmpeg`` process itself failed; its
    subclass ``FfmpegError`` puts the tail of ffmpeg's stderr in ``str(exc)``,
    so the detail tells the client why) —
    none of these are the API server's own bug, but they're not the
    caller's malformed input either, so 502 (upstream failure) fits better
    than 500 or a blanket 400.
    """
    return JSONResponse(status_code=502, content={"detail": str(exc)})


def _status_for(exc: Exception) -> int:
    """Same classification as the two handlers above, for routes that must
    clean up a temp dir on failure and so cannot just let the exception
    propagate to the global handlers (see ``extract_frames_route`` /
    ``extract_flow_route``)."""
    return 400 if isinstance(exc, (AssertionError, ValueError)) else 502


def _spool(upload: UploadFile, dest_dir: Path, suffix_hint: str | None = None) -> Path:
    """
    Persist an ``UploadFile`` to a temp path on disk.

    We copy the stream instead of holding the bytes in memory so a
    multi-hundred-MB clip does not OOM the worker. The file inherits
    the caller's suffix when available so ffmpeg picks the right
    demuxer.

    Parameters
    ----------
    upload : UploadFile
        The FastAPI upload object.
    dest_dir : Path
        Temp directory that will hold the spooled file.
    suffix_hint : str, optional
        Extension override (with or without the leading dot). Falls back
        to the client-provided filename's suffix.

    Returns
    -------
    Path
        Path to the spooled file on disk.
    """
    ext = suffix_hint or (Path(upload.filename or "").suffix or ".bin")
    if not ext.startswith("."):
        ext = "." + ext
    out = dest_dir / (f"upload{ext}")
    with out.open("wb") as fp:
        shutil.copyfileobj(upload.file, fp)
    return out


def _cleanup(*paths: str | Path) -> None:
    """Best-effort cleanup — never let a tidy-up failure kill a response.

    Parameters
    ----------
    *paths : str or pathlib.Path
        Files and/or directories to remove. Missing entries are ignored. A
        failure is logged as a warning, never raised, so a failed cleanup
        cannot break the HTTP response that scheduled it (run as a
        ``BackgroundTask``).
    """
    for p in paths:
        path = str(p)
        try:
            if osh.dir_exists(path):
                osh.remove_directory(path)
            else:
                osh.remove_files([path])
        except Exception as exc:  # noqa: BLE001 — a leftover temp dir must not replace the response
            logger.warning("Could not remove %s: %s", path, exc)


def _new_tmpdir() -> Path:
    """Create a request-scoped temp directory under the system temp root."""
    return Path(osh.make_temporary_directory(prefix="video-helper-"))


@contextmanager
def _cleanup_on_error(tmp: Path) -> Iterator[None]:
    """Delete ``tmp`` immediately if the wrapped block raises.

    Every action route below schedules ``background.add_task(_cleanup, tmp)``
    on the *success* path only, since the response body (a ``FileResponse``/
    ``StreamingResponse``) still needs to read from ``tmp`` after the route
    function returns — an unconditional ``finally: _cleanup(tmp)`` would
    delete the output file out from under the response. But that left every
    failure path (bad input, a failed ffmpeg pass, ...) leaking the whole
    temp dir — including the uploaded video — forever: a disk-exhaustion
    vector on an HTTP-facing endpoint, trivially triggered by repeated
    malformed requests. This re-adds that cleanup for the failure path only,
    leaving the success path's ``background.add_task`` untouched.
    """
    try:
        yield
    except Exception:
        _cleanup(tmp)
        raise


def _reject_retired_flag(old: str, new: str, sent: str | None) -> None:
    """
    Fail loudly when a client sends a form flag that checkbox semantics retired.

    FastAPI 0.147.0 made an omitted ``bool`` form field evaluate to ``False``
    ("matching unchecked HTML checkboxes", PR #16523) regardless of the
    declared default. An on-by-default flag such as the old ``reencode=True``
    therefore inverted for every client that simply left it out, so the flag
    was renamed to its off-by-default form -- which matches both the new
    semantics and the CLI's own ``--no-reencode`` spelling.

    The rename on its own would be worse than the bug it fixes: FastAPI
    ignores unknown form fields, so a client still sending the old name would
    be silently switched to the opposite behaviour. This turns that silent
    flip into a 400 the caller cannot miss.

    Parameters
    ----------
    old : str
        The retired field name, spelled as a stale client would still send it.
    new : str
        The field name that replaced it.
    sent : str or None
        The raw value received for ``old``; ``None`` when absent, which is the
        expected case for an up-to-date client.

    Raises
    ------
    HTTPException
        With status 400 when ``sent`` is anything other than ``None``.
    """
    if sent is None:
        return
    raise HTTPException(
        status_code=400,
        detail=(
            f"The `{old}` form field was retired in favour of `{new}`. "
            "FastAPI 0.147 reads an omitted boolean form field as False "
            f"(unchecked-checkbox semantics), which silently inverted `{old}`, "
            f"so the flag is now expressed off-by-default: send `{new}=true` "
            f"for what used to be `{old}=false`, and omit it otherwise."
        ),
    )


def _zip_folder(folder: Path) -> io.BytesIO:
    """Bundle ``folder``'s contents into an in-memory ZIP for streaming."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in folder.rglob("*"):
            if p.is_file():
                zf.write(p, arcname=p.relative_to(folder))
    buf.seek(0)
    return buf


# ---------------------------------------------------------------------------
# Meta
# ---------------------------------------------------------------------------


@app.get("/health", tags=["meta"])
def health() -> dict:
    """Simple liveness probe — no dependency check, just proves the app is up."""
    return {"status": "ok"}


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    """Redirect the bare root to the GUI so opening the server just works."""
    # A human hitting http://host:port/ almost always wants the bench, not a
    # 404. Machines use the documented endpoints directly, so this is safe.
    return RedirectResponse(url="/gui")


@app.get("/gui", response_class=HTMLResponse, tags=["meta"])
def gui(lang: str = "") -> HTMLResponse:
    """Serve the self-contained single-page 'video bench' GUI.

    The page (defined in :mod:`video_helper.gui`) is a build-step-free
    HTML + Tailwind-CDN + vanilla-JS client that calls the very same
    ``/convert`` / ``/chunk`` / ``/extract-frames`` / … endpoints defined
    below. It adds no server-side logic — it is purely a friendlier front
    door to the API: upload a clip, run one operation, preview the result
    in an in-browser ``<video>`` / ``<img>`` player, and download it.

    Parameters
    ----------
    lang : str, optional
        Wanted page language, e.g. ``fr`` or ``en``. An unknown or absent
        value falls back to the locale file's default rather than failing, so
        a mistyped ``?lang=`` returns a page instead of a 500.

    Returns
    -------
    HTMLResponse
        The complete HTML document (status 200, ``text/html``).
    """
    # Import here so the (large) template and its locale file are only read
    # when the route is actually hit, and importing the API module stays cheap.
    from .gui import render_gui

    return HTMLResponse(content=render_gui(lang))


# ---------------------------------------------------------------------------
# Read routes
# ---------------------------------------------------------------------------


@app.post("/validate", tags=["reads"])
def validate(file: UploadFile = File(...)) -> JSONResponse:
    """Probe an uploaded video for validity (ffprobe + extension check)."""
    tmp = _new_tmpdir()
    try:
        src = _spool(file, tmp)
        ok = is_valid_video_file(str(src))
    finally:
        _cleanup(tmp)
    return JSONResponse({"valid": bool(ok)})


@app.post("/dimensions", tags=["reads"])
def dimensions(file: UploadFile = File(...)) -> JSONResponse:
    """Return width/height/duration/frame_rate/has_sound for the upload."""
    tmp = _new_tmpdir()
    try:
        src = _spool(file, tmp)
        info = video_dimensions(str(src))
    finally:
        _cleanup(tmp)
    return JSONResponse(info)


@app.post("/duration", tags=["reads"])
def duration(file: UploadFile = File(...)) -> JSONResponse:
    """Return the duration in seconds of the uploaded video."""
    tmp = _new_tmpdir()
    try:
        src = _spool(file, tmp)
        seconds = video_duration(str(src))
    finally:
        _cleanup(tmp)
    return JSONResponse({"duration_seconds": float(seconds)})


# ---------------------------------------------------------------------------
# Action routes
# ---------------------------------------------------------------------------


@app.post("/convert", tags=["actions"])
def convert(
    background: BackgroundTasks,
    file: UploadFile = File(...),
    output_format: str = Form("mp4", description="Target container extension."),
    frame_rate: int | None = Form(None),
    width: int | None = Form(None),
    height: int | None = Form(None),
    without_sound: bool = Form(False),
) -> FileResponse:
    """Re-encode / resize / drop-audio the uploaded video."""
    # Spool the upload to a real file: ffmpeg-based helpers need a seekable
    # path on disk, not an in-memory stream. ``lstrip('.')`` tolerates callers
    # passing either "mp4" or ".mp4" as the target container.
    tmp = _new_tmpdir()
    with _cleanup_on_error(tmp):
        src = _spool(file, tmp)
        dst = tmp / f"converted.{output_format.lstrip('.')}"
        video_converter(
            input_video=str(src),
            output_video=str(dst),
            frame_rate=frame_rate,
            width=width,
            height=height,
            without_sound=without_sound,
        )
    # Delete the temp dir only *after* the response has been streamed — a
    # BackgroundTask runs post-response, so ``dst`` is still readable now.
    background.add_task(_cleanup, tmp)
    # Generic octet-stream: the client already knows the format it asked for,
    # and this avoids guessing a MIME type per container.
    return FileResponse(str(dst), filename=dst.name, media_type="application/octet-stream")


@app.post("/compress", tags=["actions"])
def compress(
    background: BackgroundTasks,
    file: UploadFile = File(...),
    target_size_mb: float = Form(97.0),
    audio_bitrate: str = Form("128k"),
    vcodec: str = Form("libx265"),
    min_video_bitrate_kbps: int = Form(200),
) -> FileResponse:
    """Two-pass compress the uploaded video to a target file size (HEVC by default)."""
    if vcodec not in ("libx265", "libx264", "copy"):
        raise HTTPException(
            status_code=400,
            detail=f"vcodec must be 'libx265', 'libx264', or 'copy', got {vcodec!r}",
        )
    tmp = _new_tmpdir()
    with _cleanup_on_error(tmp):
        src = _spool(file, tmp)
        dst = tmp / "compressed.mp4"
        compress_video(
            input_video=str(src),
            output_video=str(dst),
            target_size_mb=target_size_mb,
            audio_bitrate=audio_bitrate,
            vcodec=vcodec,
            min_video_bitrate_kbps=min_video_bitrate_kbps,
            overwrite=True,
        )
    background.add_task(_cleanup, tmp)
    return FileResponse(str(dst), filename=dst.name, media_type="application/octet-stream")


@app.post("/shrink", tags=["actions"], response_model=None)
def shrink(
    background: BackgroundTasks,
    file: UploadFile = File(...),
    vcodec: str = Form("auto"),
    min_vmaf: float = Form(95.0),
    min_vmaf_p1: float = Form(90.0),
    max_ratio: float = Form(0.85),
    quality: int | None = Form(None),
    vmaf_windows: int = Form(4),
    vmaf_window_seconds: float = Form(8.0),
    threads: int = Form(1),
) -> FileResponse | JSONResponse:
    """Re-encode the upload to HEVC only if lighter and faithful (VMAF-gated).

    Answers with the HEVC file when it passed every gate, and with the JSON
    report alone when the original is kept (``decision: "kept"`` and a
    ``reason``). Either way the report rides in the ``X-Shrink-Report`` header.
    """
    if vcodec not in ("auto", "hevc_videotoolbox", "libx265"):
        raise HTTPException(
            status_code=400,
            detail=f"vcodec must be 'auto', 'hevc_videotoolbox', or 'libx265', got {vcodec!r}",
        )
    tmp = _new_tmpdir()
    with _cleanup_on_error(tmp):
        src = _spool(file, tmp)
        dst = tmp / "shrunk.mp4"
        report = shrink_video(
            input_video=str(src),
            output_video=str(dst),
            vcodec=vcodec,
            min_vmaf=min_vmaf,
            min_vmaf_p1=min_vmaf_p1,
            max_ratio=max_ratio,
            quality=quality,
            vmaf_windows=vmaf_windows,
            vmaf_window_seconds=vmaf_window_seconds,
            threads=threads,
            overwrite=True,
        )
    # The server's temp path means nothing to the client.
    report = {k: v for k, v in report.items() if k != "output"}
    header = {"X-Shrink-Report": json.dumps(report)}
    background.add_task(_cleanup, tmp)
    if report["decision"] != "shrunk":
        return JSONResponse(report, headers=header)
    return FileResponse(
        str(dst), filename=dst.name, media_type="application/octet-stream", headers=header
    )


@app.post("/chunk", tags=["actions"])
def chunk(
    background: BackgroundTasks,
    file: UploadFile = File(...),
    start: float = Form(...),
    end: float = Form(...),
    output_format: str = Form("mp4"),
) -> FileResponse:
    """Extract a ``[start, end]`` slice from the uploaded video."""
    # Same spool-to-disk pattern as /convert (ffmpeg needs a seekable file).
    tmp = _new_tmpdir()
    with _cleanup_on_error(tmp):
        src = _spool(file, tmp)
        dst = tmp / f"chunk.{output_format.lstrip('.')}"
        extract_video_chunk(
            input_video=str(src),
            sample_start=start,
            sample_end=end,
            output_video=str(dst),
        )
    background.add_task(_cleanup, tmp)
    return FileResponse(str(dst), filename=dst.name, media_type="application/octet-stream")


@app.post("/black", tags=["actions"])
def black(
    background: BackgroundTasks,
    duration_seconds: float = Form(..., alias="duration"),
    width: int = Form(...),
    height: int = Form(...),
    frame_rate: int = Form(30),
    output_format: str = Form("mp4"),
) -> FileResponse:
    """Synthesize a silent solid-black clip."""
    # No upload to spool here — the clip is generated from parameters only.
    # ``duration`` is aliased so the wire field stays "duration" while the
    # Python name avoids shadowing the builtin sense of the word.
    tmp = _new_tmpdir()
    dst = tmp / f"black.{output_format.lstrip('.')}"
    with _cleanup_on_error(tmp):
        black_video(
            duration=duration_seconds,
            width=width,
            height=height,
            output_video=str(dst),
            frame_rate=frame_rate,
        )
    background.add_task(_cleanup, tmp)
    return FileResponse(str(dst), filename=dst.name, media_type="application/octet-stream")


@app.post("/image-loop", tags=["actions"])
def image_loop(
    background: BackgroundTasks,
    image: UploadFile = File(...),
    duration_seconds: float = Form(..., alias="duration"),
    frame_rate: int = Form(30),
    width: int | None = Form(None),
    height: int | None = Form(None),
    output_format: str = Form("mp4"),
) -> FileResponse:
    """Loop a still image for ``duration`` seconds into a silent video."""
    # Preserve the image's real extension (falling back to .png) so ffmpeg
    # picks the right image demuxer for the still.
    tmp = _new_tmpdir()
    with _cleanup_on_error(tmp):
        img = _spool(image, tmp, suffix_hint=Path(image.filename or "").suffix or ".png")
        dst = tmp / f"loop.{output_format.lstrip('.')}"
        image_loop_to_video(
            image=str(img),
            duration=duration_seconds,
            output_video=str(dst),
            frame_rate=frame_rate,
            width=width,
            height=height,
        )
    background.add_task(_cleanup, tmp)
    return FileResponse(str(dst), filename=dst.name, media_type="application/octet-stream")


@app.post("/concat", tags=["actions"])
def concat(
    background: BackgroundTasks,
    files: list[UploadFile] = File(...),
    no_reencode: bool = Form(
        False,
        description=(
            "Concatenate by stream copy instead of re-encoding. Mirrors the "
            "CLI's --no-reencode; omit it to re-encode, which stays the "
            "default and is what makes inputs with differing codecs join "
            "cleanly."
        ),
    ),
    # Declared, not hidden: `include_in_schema` is only honoured for query,
    # path and header parameters, so a Form field cannot be kept out of the
    # generated body model. Declaring it is also the only public way to see
    # that a stale client sent it -- hence `deprecated`, which is the signal
    # OpenAPI actually has for "present, but do not use".
    reencode: str | None = Form(
        None,
        description="Retired -- send `no_reencode` instead.",
        deprecated=True,
    ),
    frame_rate: int | None = Form(None),
    output_format: str = Form("mp4"),
) -> FileResponse:
    """Concatenate multiple uploaded videos head-to-tail."""
    _reject_retired_flag("reencode", "no_reencode", reencode)
    if len(files) < 2:
        raise HTTPException(status_code=400, detail="concat needs at least 2 files")
    tmp = _new_tmpdir()
    with _cleanup_on_error(tmp):
        # Spool each upload straight to a position-derived unique name — FastAPI
        # preserves multipart part ordering. _spool() always writes to the same
        # fixed "upload<ext>" path, so calling it once per file here (then
        # renaming) would let each later file clobber the earlier ones on disk
        # before the rename ever runs; write directly instead, like /overlay and
        # /mux-audio do for their second upload.
        srcs: list[str] = []
        for i, f in enumerate(files):
            ext = Path(f.filename or "").suffix or ".mp4"
            dest = tmp / f"input_{i:03d}{ext}"
            with dest.open("wb") as fp:
                shutil.copyfileobj(f.file, fp)
            srcs.append(str(dest))
        dst = tmp / f"concat.{output_format.lstrip('.')}"
        concat_videos(
            input_videos=srcs,
            output_video=str(dst),
            reencode=not no_reencode,
            frame_rate=frame_rate,
        )
    background.add_task(_cleanup, tmp)
    return FileResponse(str(dst), filename=dst.name, media_type="application/octet-stream")


def _spool_many(
    uploads: list[UploadFile], dest_dir: Path, stem: str, default_ext: str
) -> list[str]:
    """Write several uploads to distinct, position-numbered files.

    ``_spool`` always writes to one fixed name, so several uploads through it
    would overwrite each other; each one gets ``<stem>_<index><ext>`` here.

    Parameters
    ----------
    uploads : list of UploadFile
        The uploads, in the order the client sent them.
    dest_dir : Path
        The request's temp directory.
    stem : str
        File name prefix (``"slide"``, ``"overlay"``).
    default_ext : str
        Extension used when the client gave a name without one.

    Returns
    -------
    list of str
        The written paths, in upload order.
    """
    paths: list[str] = []
    for index, upload in enumerate(uploads):
        ext = Path(upload.filename or "").suffix or default_ext
        dest = dest_dir / f"{stem}_{index:03d}{ext}"
        with dest.open("wb") as fp:
            shutil.copyfileobj(upload.file, fp)
        paths.append(str(dest))
    return paths


def _parse_seconds_list(text: str, expected: int, what: str) -> list[float]:
    """Parse ``"3, 4.5, 2"`` into floats and check there is one per file.

    Parameters
    ----------
    text : str
        Comma-separated seconds.
    expected : int
        How many values the uploads call for.
    what : str
        The field name, for the error.

    Returns
    -------
    list of float
        The parsed values.

    Raises
    ------
    HTTPException
        400 when a value is not a number or the count is off.
    """
    try:
        values = [float(part) for part in text.split(",") if part.strip()]
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"{what}: not a list of numbers") from exc
    if len(values) != expected:
        raise HTTPException(
            status_code=400,
            detail=f"{what}: {len(values)} values for {expected} files",
        )
    return values


@app.post("/images-to-video", tags=["actions"])
def images_to_video_route(
    background: BackgroundTasks,
    files: list[UploadFile] = File(...),
    durations: str = Form(..., description="Seconds per image, comma-separated, in order."),
    audio: UploadFile | None = File(None),
    frame_rate: float = Form(30),
    duration_seconds: float | None = Form(None, alias="duration"),
    crf: int = Form(18),
    preset: str = Form("medium"),
    output_format: str = Form("mp4"),
) -> FileResponse:
    """Encode uploaded stills, each held for its duration, into a video."""
    tmp = _new_tmpdir()
    with _cleanup_on_error(tmp):
        seconds = _parse_seconds_list(durations, len(files), "durations")
        images = _spool_many(files, tmp, "image", ".png")
        track = _spool_many([audio], tmp, "audio", ".wav")[0] if audio is not None else None
        dst = tmp / f"images.{output_format.lstrip('.')}"
        images_to_video(
            list(zip(images, seconds, strict=True)),
            str(dst),
            frame_rate=frame_rate,
            crf=crf,
            preset=preset,
            audio=track,
            duration=duration_seconds,
        )
    background.add_task(_cleanup, tmp)
    return FileResponse(str(dst), filename=dst.name, media_type="application/octet-stream")


@app.post("/slideshow", tags=["actions"])
def slideshow_route(
    background: BackgroundTasks,
    files: list[UploadFile] = File(...),
    durations: str = Form(..., description="Seconds per slide, comma-separated, in order."),
    audio: UploadFile | None = File(None),
    overlays: list[UploadFile] | None = File(None),
    overlay_windows: str | None = Form(
        None,
        description='JSON list of [start, end, x, y], one per overlay upload: "[[1, 3, 0, 900]]".',
    ),
    transition: str = Form("fade"),
    transition_duration: float = Form(0.5),
    zoom: float | None = Form(None),
    width: int | None = Form(None),
    height: int | None = Form(None),
    frame_rate: float = Form(30),
    audio_delay: float = Form(0.0),
    crf: int = Form(18),
    preset: str = Form("slow"),
    audio_bitrate: str = Form("160k"),
    output_format: str = Form("mp4"),
) -> FileResponse:
    """Render uploaded slides with cross-fades, slow zoom, narration and timed overlays."""
    tmp = _new_tmpdir()
    with _cleanup_on_error(tmp):
        seconds = _parse_seconds_list(durations, len(files), "durations")
        slides = list(zip(_spool_many(files, tmp, "slide", ".png"), seconds, strict=True))
        # Overlay files and their windows travel separately; pair them by position.
        overlay_files = _spool_many(overlays or [], tmp, "overlay", ".png")
        windows = json.loads(overlay_windows) if overlay_windows else []
        if len(windows) != len(overlay_files):
            raise HTTPException(
                status_code=400,
                detail=f"overlay_windows: {len(windows)} windows for {len(overlay_files)} overlays",
            )
        # json.loads gives Any: the cast states the (png, start, end, x, y) shape.
        timed = [
            cast(tuple[str, float, float, int | str, int | str], (png, *window))
            for png, window in zip(overlay_files, windows, strict=True)
        ]
        track = _spool_many([audio], tmp, "audio", ".wav")[0] if audio is not None else None
        dst = tmp / f"slideshow.{output_format.lstrip('.')}"
        slideshow(
            slides,
            str(dst),
            transition=transition,
            transition_duration=transition_duration,
            zoom=zoom,
            size=(width, height) if width and height else None,
            frame_rate=frame_rate,
            audio=track,
            audio_delay=audio_delay,
            overlays=timed,
            crf=crf,
            preset=preset,
            audio_bitrate=audio_bitrate,
        )
    background.add_task(_cleanup, tmp)
    return FileResponse(str(dst), filename=dst.name, media_type="application/octet-stream")


@app.post("/overlay", tags=["actions"])
def overlay(
    background: BackgroundTasks,
    file: UploadFile = File(...),
    image: UploadFile = File(...),
    x: str = Form("0"),
    y: str = Form("0"),
    scale_width: int | None = Form(None),
    start: float | None = Form(None),
    end: float | None = Form(None),
    output_format: str = Form("mp4"),
) -> FileResponse:
    """Overlay a still image on the uploaded video, optionally only between start and end."""
    tmp = _new_tmpdir()
    with _cleanup_on_error(tmp):
        src = _spool(file, tmp, suffix_hint=Path(file.filename or "").suffix or ".mp4")
        # ``x`` / ``y`` are strings, not ints, on purpose: they may be ffmpeg
        # overlay expressions (e.g. "main_w-overlay_w-10"), not just pixel offsets.
        # Second upload needs a different filename — spool manually so it doesn't
        # overwrite the video spooled above.
        img = tmp / (f"overlay{Path(image.filename or '').suffix or '.png'}")
        with img.open("wb") as fp:
            shutil.copyfileobj(image.file, fp)
        dst = tmp / f"overlaid.{output_format.lstrip('.')}"
        overlay_image(
            input_video=str(src),
            image=str(img),
            output_video=str(dst),
            x=x,
            y=y,
            scale_width=scale_width,
            start=start,
            end=end,
        )
    background.add_task(_cleanup, tmp)
    return FileResponse(str(dst), filename=dst.name, media_type="application/octet-stream")


@app.post("/extract-audio", tags=["actions"])
def extract_audio(
    background: BackgroundTasks,
    file: UploadFile = File(...),
    output_format: str = Form("wav"),
    sample_rate: int = Form(44100),
    channels: int = Form(2),
    encoding: str = Form("pcm_s16le"),
) -> FileResponse:
    """Dump the audio track of the uploaded video."""
    # Default output_format is "wav" here (not "mp4") since the payload is
    # audio; the container extension still drives the encoder choice.
    tmp = _new_tmpdir()
    with _cleanup_on_error(tmp):
        src = _spool(file, tmp)
        dst = tmp / f"audio.{output_format.lstrip('.')}"
        extract_audio_track(
            input_video=str(src),
            output_audio=str(dst),
            sample_rate=sample_rate,
            channels=channels,
            encoding=encoding,
        )
    background.add_task(_cleanup, tmp)
    return FileResponse(str(dst), filename=dst.name, media_type="application/octet-stream")


@app.post("/mux-audio", tags=["actions"])
def mux_audio(
    background: BackgroundTasks,
    file: UploadFile = File(...),
    audio: UploadFile = File(...),
    audio_codec: str = Form("aac"),
    audio_bitrate: str = Form("192k"),
    shortest: bool = Form(False),
    delay: float | None = Form(None),
    output_format: str = Form("mp4"),
) -> FileResponse:
    """Mux a separate audio track onto the uploaded video, optionally delayed."""
    tmp = _new_tmpdir()
    with _cleanup_on_error(tmp):
        src = _spool(file, tmp, suffix_hint=Path(file.filename or "").suffix or ".mp4")
        # Second upload must not reuse ``_spool``'s fixed "upload" name or it would
        # clobber the video; spool it manually under a distinct "audio_track" name.
        a = tmp / (f"audio_track{Path(audio.filename or '').suffix or '.wav'}")
        with a.open("wb") as fp:
            shutil.copyfileobj(audio.file, fp)
        dst = tmp / f"muxed.{output_format.lstrip('.')}"
        mux_audio_video(
            input_video=str(src),
            input_audio=str(a),
            output_video=str(dst),
            audio_codec=audio_codec,
            audio_bitrate=audio_bitrate,
            shortest=shortest,
            delay=delay,
        )
    background.add_task(_cleanup, tmp)
    return FileResponse(str(dst), filename=dst.name, media_type="application/octet-stream")


@app.post("/burn-subs", tags=["actions"])
def burn_subs(
    background: BackgroundTasks,
    file: UploadFile = File(...),
    subs: UploadFile = File(...),
    force_style: str | None = Form(None),
    output_format: str = Form("mp4"),
) -> FileResponse:
    """Burn subtitles into the frames of the uploaded video."""
    tmp = _new_tmpdir()
    with _cleanup_on_error(tmp):
        src = _spool(file, tmp, suffix_hint=Path(file.filename or "").suffix or ".mp4")
        # Keep the subtitle file's real extension (.srt/.vtt/.ass) — libass selects
        # the parser from it, so a wrong suffix would silently drop the captions.
        s = tmp / (f"subs{Path(subs.filename or '').suffix or '.srt'}")
        with s.open("wb") as fp:
            shutil.copyfileobj(subs.file, fp)
        dst = tmp / f"captioned.{output_format.lstrip('.')}"
        burn_subtitles(
            input_video=str(src),
            subtitles_file=str(s),
            output_video=str(dst),
            force_style=force_style,
        )
    background.add_task(_cleanup, tmp)
    return FileResponse(str(dst), filename=dst.name, media_type="application/octet-stream")


@app.post("/srt2vtt", tags=["actions"])
def srt2vtt_route(
    background: BackgroundTasks,
    file: UploadFile = File(...),
) -> StreamingResponse:
    """Convert an uploaded SRT to WebVTT + companion CSS; response is a ZIP."""
    # Force the ``.srt`` suffix regardless of the uploaded filename so the
    # converter always treats the input as SubRip.
    tmp = _new_tmpdir()
    with _cleanup_on_error(tmp):
        src = _spool(file, tmp, suffix_hint=".srt")
        out_vtt = tmp / "output.vtt"
        out_css = tmp / "output.css"
        srt2vtt(
            srt_file_path=str(src),
            vtt_file_path=str(out_vtt),
            css_file_path=str(out_css),
        )
        # Pack the two sibling files into a ZIP so the client gets both in one shot.
        pack_dir = tmp / "pack"
        pack_dir.mkdir()
        shutil.copy(out_vtt, pack_dir / out_vtt.name)
        shutil.copy(out_css, pack_dir / out_css.name)
        buf = _zip_folder(pack_dir)
    background.add_task(_cleanup, tmp)
    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="srt2vtt.zip"'},
    )


@app.post("/vtt2srt", tags=["actions"])
def vtt2srt_route(
    background: BackgroundTasks,
    file: UploadFile = File(...),
) -> FileResponse:
    """Convert an uploaded WebVTT to SubRip.

    One file back rather than a ZIP, unlike ``/srt2vtt``: there is no
    stylesheet going this way, because SubRip carries its colours inline.
    """
    tmp = _new_tmpdir()
    with _cleanup_on_error(tmp):
        src = _spool(file, tmp, suffix_hint=".vtt")
        out = tmp / "output.srt"
        vtt2srt(vtt_file_path=str(src), srt_file_path=str(out))
    background.add_task(_cleanup, tmp)
    return FileResponse(str(out), filename="output.srt", media_type="text/plain")


@app.post("/split-sentences", tags=["reads"])
def split_sentences_route(text: str = Form(...)) -> JSONResponse:
    """Split prose into sentences: the unit a caption line is cut out of.

    Pure, like every other read here: the text arrives in the request and
    nothing touches the disk.
    """
    return JSONResponse({"sentences": split_sentences(text)})


@app.post("/extract-frames", tags=["actions"])
def extract_frames_route(
    background: BackgroundTasks,
    file: UploadFile = File(...),
    frame_step: int = Form(1),
    frame_interval: float | None = Form(None),
    start: float | None = Form(None),
    end: float | None = Form(None),
    backend: str = Form("auto"),
    output_width: int | None = Form(None),
    output_height: int | None = Form(None),
    pad_color: str = Form("black"),
) -> StreamingResponse:
    """Extract frames as PNGs; response is a ZIP archive."""
    # cv2 import is deferred to request time: importing OpenCV at module load
    # would slow every worker startup even for endpoints that never write PNGs.
    import cv2  # noqa: WPS433 — deferred so the module import stays cheap

    # Spooling, directory creation, extraction, and zipping all happen inside
    # _cleanup_on_error: an exception at any of those steps (not just inside
    # the extraction loop) previously left the temp dir — and the spooled
    # upload — leaked on disk, since only the extraction loop itself was
    # guarded.
    tmp = _new_tmpdir()
    with _cleanup_on_error(tmp):
        src = _spool(file, tmp, suffix_hint=Path(file.filename or "").suffix or ".mp4")
        frames_dir = tmp / "frames"
        frames_dir.mkdir()
        # Extraction can fail deep in a backend; classify the status code here
        # while cleanup is still handled by the context manager above.
        try:
            for i, frame in enumerate(
                extract_frames(
                    video_path=str(src),
                    frame_step=frame_step,
                    frame_interval=frame_interval,
                    start_instant=start,
                    end_instant=end,
                    backend=backend,
                    output_width=output_width,
                    output_height=output_height,
                    pad_color=pad_color,
                )
            ):
                cv2.imwrite(str(frames_dir / f"frame_{i:09d}.png"), frame)
        except Exception as exc:
            raise HTTPException(
                status_code=_status_for(exc), detail=f"extract-frames failed: {exc}"
            ) from exc
        buf = _zip_folder(frames_dir)
    background.add_task(_cleanup, tmp)
    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="frames.zip"'},
    )


@app.post("/extract-flow", tags=["actions"])
def extract_flow_route(
    background: BackgroundTasks,
    file: UploadFile = File(...),
    output_format: str = Form(
        "video", description="'video' (HSV-visualization mp4) or 'npy' (raw flow array)."
    ),
    method: str = Form(
        "dis", description="'dis', 'farneback', or 'raft' (needs the [flow] extra)."
    ),
    dis_preset: str = Form("fast", description="'ultrafast', 'fast', or 'medium'."),
    raft_variant: str = Form("small", description="'small' or 'large'."),
    device: str = Form("cpu", description="Torch device for method='raft': cpu/mps/cuda/auto."),
    clip_flow: float | None = Form(None),
    start: float | None = Form(None),
    end: float | None = Form(None),
    frame_step: int = Form(1),
    frame_interval: float | None = Form(None),
    fps: float | None = Form(None),
    output_width: int | None = Form(
        None, description="Resize the flow field to this width (needs output_height too)."
    ),
    output_height: int | None = Form(None, description="Resize the flow field to this height."),
    wavelet: str = Form("db2", description="PyWavelets wavelet name for the resize above."),
) -> FileResponse:
    """Dense optical flow for the uploaded video: HSV-visualization mp4 (default) or raw .npy."""
    if output_format not in ("video", "npy"):
        raise HTTPException(
            status_code=400, detail=f"output_format must be 'video' or 'npy', got {output_format!r}"
        )
    if method not in ("dis", "farneback", "raft"):
        raise HTTPException(
            status_code=400,
            detail=f"method must be 'dis', 'farneback', or 'raft', got {method!r}",
        )
    if dis_preset not in ("ultrafast", "fast", "medium"):
        raise HTTPException(
            status_code=400,
            detail=f"dis_preset must be 'ultrafast', 'fast', or 'medium', got {dis_preset!r}",
        )
    if raft_variant not in ("small", "large"):
        raise HTTPException(
            status_code=400,
            detail=f"raft_variant must be 'small' or 'large', got {raft_variant!r}",
        )
    # Spooling and the flow computation both happen inside _cleanup_on_error:
    # a spool failure previously left the temp dir (and the partial upload)
    # leaked on disk, since only the extract_optical_flow call itself was
    # guarded.
    tmp = _new_tmpdir()
    with _cleanup_on_error(tmp):
        src = _spool(file, tmp, suffix_hint=Path(file.filename or "").suffix or ".mp4")
        dst = tmp / ("flow.npy" if output_format == "npy" else "flow.mp4")
        try:
            extract_optical_flow(
                input_video=str(src),
                output_path=str(dst),
                # Validated against these exact values just above.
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
                overwrite=True,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=_status_for(exc), detail=f"extract-flow failed: {exc}"
            ) from exc
    background.add_task(_cleanup, tmp)
    return FileResponse(str(dst), filename=dst.name, media_type="application/octet-stream")
