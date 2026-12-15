"""Unified command-line interface for HandTrack applications."""

from __future__ import annotations

import argparse
import importlib
import sys
from collections.abc import Sequence
from pathlib import Path

_BACKEND_ENTRYPOINTS = {
    "optitrack": {
        "gui": "unity_hand_tracking.optitrack_cam_py.mocap_handtrack_gui",
        "calibrate": "handtrack.applications.optitrack_calibration",
        "cameras": "unity_hand_tracking.optitrack_cam_py.multi_mjpeg",
        "board": "unity_hand_tracking.optitrack_cam_py.generate_charuco_board",
        "test-sender": "unity_hand_tracking.optitrack_cam_py.test_sender",
    },
    "webcam": {
        "gui": "unity_hand_tracking.webcam.mocap_handracker_gui",
        "calibrate": "handtrack.applications.webcam_calibration",
        "cameras": "unity_hand_tracking.webcam.multi_webcam",
        "board": "unity_hand_tracking.webcam.generate_charuco_board",
        "test-sender": "unity_hand_tracking.webcam.test_sender",
    },
}


def _optitrack_sdk_available() -> bool:
    try:
        config = importlib.import_module("unity_hand_tracking.optitrack_cam_py.config")
    except Exception:  # noqa: BLE001 - Optional native SDK availability probe.
        return False

    return getattr(config, "optitrack_cam", None) is not None


def _resolve_backend(requested_backend: str) -> str:
    if requested_backend != "auto":
        return requested_backend

    if _optitrack_sdk_available():
        return "optitrack"

    return "webcam"


def _run_module_entrypoint(module_name: str, argv=None) -> int:
    module = importlib.import_module(module_name)
    main = getattr(module, "main", None)
    if main is None:
        raise RuntimeError(
            f"Module '{module_name}' does not expose a main() entrypoint."
        )

    # Backend applications own their argument parsers.  Do not let the outer
    # ``handtracker`` command (for example, ``gui``) leak into those parsers.
    # The unified CLI has already consumed and validated its arguments here.
    previous_argv = sys.argv
    sys.argv = [previous_argv[0], *(argv or [])]
    try:
        result = main()
    finally:
        sys.argv = previous_argv

    return 0 if result is None else int(result)


def _run_doctor(selected_backend: str) -> int:
    from ._doctor import main as doctor_main

    argv = ["--backend", selected_backend]
    return int(doctor_main(argv))


def _run_inspect_calibration(selected_backend: str, *, candidate=False) -> int:
    from ._inspect_calibration import main as inspect_main

    argv = ["--backend", selected_backend]
    if candidate:
        argv.append("--candidate")
    return int(inspect_main(argv))


def _run_benchmark(selected_backend: str, args: argparse.Namespace) -> int:
    from ._benchmark import main as benchmark_main

    argv = [
        "--backend",
        selected_backend,
        "--frames",
        str(args.frames),
        "--warmup",
        str(args.warmup),
        "--min-det-conf",
        str(args.min_det_conf),
        "--min-track-conf",
        str(args.min_track_conf),
    ]
    return int(benchmark_main(argv))


def _run_record(args: argparse.Namespace) -> int:
    from ._record import main as record_main

    argv = [
        "--source",
        str(args.source),
        "--output-dir",
        args.output_dir,
        "--max-hands",
        str(args.max_hands),
        "--confidence",
        str(args.confidence),
    ]
    argv.extend(["--chunk-frames", str(args.chunk_frames), "--mode", args.mode, "--visibility-threshold", str(args.visibility_threshold),
                 "--max-gap", str(args.max_gap)])
    if args.session_name is not None:
        argv.extend(["--session-name", args.session_name])
    if args.frames is not None:
        argv.extend(["--frames", str(args.frames)])
    if args.save_video:
        argv.append("--save-video")
    if args.flip_frame:
        argv.append("--flip-frame")
    if args.no_kalman:
        argv.append("--no-kalman")
    if args.verbose:
        argv.append("--verbose")
    return int(record_main(argv))


def _run_replay(args: argparse.Namespace) -> int:
    from ._replay import main as replay_main

    argv = [
        args.session,
        "--width",
        str(args.width),
        "--height",
        str(args.height),
    ]
    if args.fps is not None:
        argv.extend(["--fps", str(args.fps)])
    if args.loop:
        argv.append("--loop")
    if args.no_display:
        argv.append("--no-display")
    return int(replay_main(argv))


def _run_export(args: argparse.Namespace) -> int:
    from ._export import main as export_main

    argv = [args.session, "--variant", args.variant]
    if args.output_dir is not None:
        argv.extend(["--output-dir", args.output_dir])
    if args.skip_angles:
        argv.append("--skip-angles")
    return int(export_main(argv))


def _add_backend_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--backend",
        choices=("auto", "optitrack", "webcam"),
        default="webcam",
        help="camera backend (default: webcam); auto prefers OptiTrack when its SDK is available",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mavis" if Path(sys.argv[0]).stem.casefold() == "mavis" else "mavis-track",
        description="MaViS: Motion Analysis and Visual Interaction Suite.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    from mavis_track import _headless_capture, capture

    _headless_capture.add_arguments(subparsers.add_parser(
        "capture", help="serve headless multi-camera video recording over local UDP"))
    capture.add_arguments(subparsers.add_parser(
        "control", help="check, start, or stop a local MaViS recording"))

    models_parser = subparsers.add_parser("models", help="prefetch the MediaPipe Tasks model files")
    models_parser.add_argument("tracking_modes", nargs="*", metavar="MODE",
                               help="model to download: hands, face, pose, or holistic; defaults to all")
    gui_parser = subparsers.add_parser("gui", help="launch the multi-camera tracking dashboard")
    _add_backend_argument(gui_parser)
    gui_mode = gui_parser.add_mutually_exclusive_group()
    gui_mode.add_argument("--advanced-hands", dest="advanced_hands", action="store_true",
                          help="use the default multi-camera hands dashboard (compatibility option)")
    gui_mode.add_argument("--studio", dest="advanced_hands", action="store_false",
                          help="explicitly open the single-camera/video Studio")
    gui_parser.set_defaults(advanced_hands=True)
    gui_mode.add_argument("--playback", "--reprojection", dest="reprojection", metavar="RECORDING",
                          help="open a MAVIS capture directory, manifest or .mavis.json playback bundle")
    gui_parser.add_argument("--source", default=None, help="Studio camera index or video path; requires --studio")
    gui_parser.add_argument("--mode", choices=("hands", "face", "pose", "holistic"), default="hands",
                            help="tracking mode; WiLoR supports hands only")
    gui_parser.add_argument("--wilor-batch-size", type=int, choices=range(1, 17), default=2,
                            help="maximum hand crops per shared WiLoR inference batch")
    demo_parser = subparsers.add_parser("demo", help="start tracking with one camera, without calibration")
    demo_parser.add_argument("--source", default="0")
    demo_parser.add_argument("--mode", choices=("hands", "face", "pose", "holistic"), default="hands")

    for preview_parser in (gui_parser, demo_parser):
        preview_parser.add_argument("--model", choices=("mediapipe", "wilor", "rtmpose"), default="mediapipe")
        preview_parser.add_argument("--wilor-root", help="official WiLoR source and asset directory")
        preview_parser.add_argument("--wilor-device", choices=("auto", "cpu", "cuda"), default="auto")
        preview_parser.add_argument("--wilor-fast", action="store_true", help="CUDA FP16 and depth pruning")

    calibrate_parser = subparsers.add_parser(
        "calibrate",
        help="launch the multi-camera ChArUco calibration workflow",
    )
    _add_backend_argument(calibrate_parser)
    resume_group = calibrate_parser.add_mutually_exclusive_group()
    resume_group.add_argument("--resume", help="resume webcam capture from a saved observation archive")
    resume_group.add_argument("--resume-latest", action="store_true",
                              help="resume the newest webcam observation checkpoint, including incomplete sessions")

    calibration_replay_parser = subparsers.add_parser(
        "replay-calibration", help="recompute calibration from saved corner observations")
    calibration_replay_parser.add_argument("observations", nargs="?", help="saved corner observation archive")
    calibration_replay_parser.add_argument("--latest", action="store_true",
                                           help="find the newest complete observations beside the active calibration")
    calibration_replay_parser.add_argument("--output", help="output file; --latest defaults to the active calibration")
    calibration_replay_parser.add_argument("--backend", choices=("optitrack", "webcam"), default="webcam",
                                           help="calibration backend (default: webcam)")

    validation_parser = subparsers.add_parser(
        'validate-calibration', help='measure distance error, jitter and repeatability at workspace locations')
    _add_backend_argument(validation_parser)
    from ._validate_calibration import add_validation_arguments
    add_validation_arguments(validation_parser)

    cameras_parser = subparsers.add_parser(
        "cameras",
        help="preview live feeds from the selected camera backend",
    )
    _add_backend_argument(cameras_parser)

    board_parser = subparsers.add_parser(
        "board",
        help="generate the ChArUco board used for camera calibration",
    )
    _add_backend_argument(board_parser)

    sender_parser = subparsers.add_parser(
        "test-sender",
        help="send sample landmark and joint-angle packets for downstream testing",
    )
    _add_backend_argument(sender_parser)

    benchmark_parser = subparsers.add_parser(
        "benchmark",
        help="measure backend timing and throughput over a fixed number of frames",
    )
    _add_backend_argument(benchmark_parser)
    benchmark_parser.add_argument(
        "--frames",
        type=int,
        default=60,
        help="number of measured frames to process after warmup",
    )
    benchmark_parser.add_argument(
        "--warmup",
        type=int,
        default=5,
        help="number of warmup frames to discard before measurement",
    )
    benchmark_parser.add_argument(
        "--min-det-conf",
        type=float,
        default=0.6,
        help="minimum MediaPipe detection confidence",
    )
    benchmark_parser.add_argument(
        "--min-track-conf",
        type=float,
        default=0.6,
        help="minimum MediaPipe tracking confidence",
    )

    inspect_parser = subparsers.add_parser(
        "inspect-calibration",
        help="summarize the saved calibration file for the selected backend",
    )
    _add_backend_argument(inspect_parser)
    inspect_parser.add_argument("--candidate", action="store_true",
                                help="inspect the last rejected calibration candidate")

    record_parser = subparsers.add_parser(
        "record",
        help="record a webcam or video source into a session bundle",
    )
    record_parser.add_argument("--chunk-frames", type=int, default=4096,
                               help="maximum buffered frames, 1-16384 (default 4096)")
    record_parser.add_argument("--mode", choices=("hands", "hand-body"), default="hands",
                               help="hand-only or synchronized single-person hand/body tracking")
    record_parser.add_argument("--visibility-threshold", type=float, default=0.5)
    record_parser.add_argument("--max-gap", type=float, default=0.5,
                               help="tracking gap threshold in seconds")
    record_parser.add_argument(
        "--source",
        default="0",
        help="camera index or video path (default: webcam 0)",
    )
    record_parser.add_argument(
        "--output-dir",
        default="recordings",
        help="parent directory where the session folder should be created",
    )
    record_parser.add_argument(
        "--session-name",
        default=None,
        help="optional session folder name; defaults to a timestamped name",
    )
    record_parser.add_argument(
        "--frames",
        type=int,
        default=None,
        help="maximum number of frames to record; defaults to all frames for video or 300 for webcam",
    )
    record_parser.add_argument(
        "--save-video",
        action="store_true",
        help="also save an annotated MP4 alongside the data bundle",
    )
    record_parser.add_argument(
        "--flip-frame",
        action="store_true",
        help="flip incoming frames horizontally before processing",
    )
    record_parser.add_argument(
        "--max-hands",
        type=int,
        default=1,
        help="maximum number of hands to detect",
    )
    record_parser.add_argument(
        "--confidence",
        type=float,
        default=0.5,
        help="minimum MediaPipe detection confidence",
    )
    record_parser.add_argument(
        "--no-kalman",
        action="store_true",
        help="disable hand landmark Kalman smoothing",
    )
    record_parser.add_argument(
        "--verbose",
        action="store_true",
        help="print additional tracker information while recording",
    )

    replay_parser = subparsers.add_parser(
        "replay",
        help="replay a recorded landmarks session",
    )
    replay_parser.add_argument(
        "session",
        help="path to a session folder containing landmarks.npz",
    )
    replay_parser.add_argument(
        "--fps",
        type=float,
        default=None,
        help="override playback rate; defaults to the session sampling rate",
    )
    replay_parser.add_argument(
        "--width",
        type=int,
        default=960,
        help="window width in pixels",
    )
    replay_parser.add_argument(
        "--height",
        type=int,
        default=720,
        help="window height in pixels",
    )
    replay_parser.add_argument(
        "--loop",
        action="store_true",
        help="loop playback until Escape is pressed",
    )

    replay_parser.add_argument("--no-display", action="store_true", help="validate and render without opening a window")

    export_parser = subparsers.add_parser(
        "export",
        help="export a recorded session bundle into flat CSV files",
    )
    export_parser.add_argument(
        "session",
        help="path to a session folder containing landmarks.npz",
    )
    export_parser.add_argument(
        "--output-dir",
        default=None,
        help="directory for exported files; defaults to <session>/exports",
    )
    export_parser.add_argument(
        "--variant",
        choices=("landmarks", "raw_landmarks"),
        default="landmarks",
        help="which landmark array to export",
    )
    export_parser.add_argument(
        "--skip-angles",
        action="store_true",
        help="skip exporting angle_values to CSV",
    )

    doctor_parser = subparsers.add_parser(
        "doctor",
        help="check runtime dependencies and backend availability",
    )
    _add_backend_argument(doctor_parser)
    doctor_parser.add_argument("--gui", action="store_true")
    doctor_parser.add_argument("--model", choices=("mediapipe", "wilor"), default="mediapipe")
    doctor_parser.add_argument("--wilor-root", help="official WiLoR source and asset directory")

    from ._sync_tools import add_parsers
    add_parsers(subparsers)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "models":
        from mavis_track._mediapipe_models import MODELS, model_path
        modes = args.tracking_modes or MODELS
        unknown = set(modes) - MODELS.keys()
        if unknown:
            parser.error(f"Unknown tracking model: {', '.join(sorted(unknown))}")
        try:
            for mode in modes:
                print(f"{mode}: {model_path(mode)}")
        except (OSError, RuntimeError) as exc:
            print(f"MAVIS models: {exc}", file=sys.stderr)
            return 1
        return 0

    if args.command == "replay-calibration":
        from ._calibration_replay import main as replay_calibration_main
        forwarded = ["--backend", args.backend]
        if args.observations is not None:
            forwarded.append(args.observations)
        if args.latest:
            forwarded.append("--latest")
        if args.output is not None:
            forwarded.extend(["--output", args.output])
        return replay_calibration_main(forwarded)

    if args.command in ('sync-report', 'sync-replay'):
        from ._sync_tools import run
        return run(args)

    if args.command == "doctor" and args.model == "wilor":
        from ._wilor_doctor import run
        return run(args.wilor_root, backend=_resolve_backend(args.backend), gui=args.gui)

    if getattr(args, "model", "mediapipe") == "wilor" and args.mode != "hands":
        parser.error("WiLoR supports hands only; use --mode hands")
    if args.command == "gui" and not args.advanced_hands and args.backend == "auto":
        args.backend = "webcam"

    if args.command == "capture":
        from mavis_track._headless_capture import run

        try:
            return run(args)
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"MAVIS capture: {exc}", file=sys.stderr)
            return 1

    if args.command == "control":
        from mavis_track.capture import run as run_control

        return run_control(args)

    if args.command == "gui" and args.reprojection:
        if args.source is not None:
            parser.error("Playback supplies its own camera sources")
        if args.model == "rtmpose":
            parser.error("Select RTMPose from Body backend in the dashboard or use --studio --mode pose")
        from ._recent_recordings import RECORDING_ERRORS
        from ._reprojection_qt import launch

        options = {name: getattr(args, name) for name in
                   ("backend", "model", "mode", "wilor_root", "wilor_device", "wilor_fast", "wilor_batch_size")}
        try:
            return launch(args.reprojection, live_options=options)
        except RECORDING_ERRORS as exc:
            print(f"MAVIS review: {exc}", file=sys.stderr)
            return 1

    selected_backend = None
    if hasattr(args, "backend"):
        selected_backend = _resolve_backend(args.backend)
    if getattr(args, "backend", None) == "auto":
        print(f"[mavis-track] Selected backend: {selected_backend}")

    if args.command == "gui":
        if args.advanced_hands:
            if args.model == "rtmpose":
                parser.error("Select RTMPose from Body backend in the dashboard or use --studio --mode pose")
            if args.source is not None:
                parser.error("The dashboard selects sources through Choose cameras; use --studio for --source")
        elif selected_backend != "webcam":
            parser.error("Studio uses webcam/video sources; use --backend webcam or omit --studio")

    if args.command == "demo" or (args.command == "gui" and not args.advanced_hands):
        try:
            from .mediapipe_gui import main as demo_main
        except ImportError as exc:
            parser.error(f"Install the desktop extra: pip install 'mavis-track[gui]' ({exc})")
        preview_args = ["--source", "0" if args.source is None else args.source,
                        "--mode", args.mode, "--model", args.model,
                        "--wilor-device", args.wilor_device]
        if args.wilor_root is not None:
            preview_args.extend(["--wilor-root", args.wilor_root])
        if args.wilor_fast:
            preview_args.append("--wilor-fast")
        return int(demo_main(preview_args))

    if args.command == "calibrate" and (args.resume is not None or args.resume_latest):
        from ._calibration_resume import resume_path
        from ._calibration_runtime import main as calibrate_main
        try:
            path = resume_path(selected_backend, args.resume, latest=args.resume_latest)
            return int(calibrate_main(selected_backend, resume=path))
        except (OSError, ValueError, KeyError) as exc:
            print(f"Cannot resume calibration: {exc}")
            return 1

    if args.command == "doctor":
        if args.gui:
            from ._doctor import main as doctor_main
            return int(doctor_main(["--backend", selected_backend, "--gui"]))
        return _run_doctor(selected_backend)

    if args.command == "inspect-calibration":
        return (_run_inspect_calibration(selected_backend, candidate=True) if args.candidate
                else _run_inspect_calibration(selected_backend))

    if args.command == 'validate-calibration':
        from ._validate_calibration import run_validation, validate_arguments
        try:
            validate_arguments(args)
        except ValueError as error:
            parser.error(str(error))
        return run_validation(args, selected_backend)

    if args.command == "benchmark":
        return _run_benchmark(selected_backend, args)

    if args.command == "record":
        return _run_record(args)

    if args.command == "replay":
        return _run_replay(args)

    if args.command == "export":
        return _run_export(args)

    if args.command == "gui":
        if (selected_backend == "webcam" and args.model == "mediapipe" and args.mode == "hands"
                and args.wilor_root is None and args.wilor_device == "auto" and not args.wilor_fast
                and args.wilor_batch_size == 2):
            return _run_module_entrypoint(_BACKEND_ENTRYPOINTS["webcam"]["gui"])
        native_args = ["--model", args.model, "--mode", args.mode, "--wilor-device", args.wilor_device,
                       "--wilor-batch-size", str(args.wilor_batch_size)]
        if args.wilor_root is not None:
            native_args.extend(["--wilor-root", args.wilor_root])
        if args.wilor_fast:
            native_args.append("--wilor-fast")
        return _run_module_entrypoint(_BACKEND_ENTRYPOINTS[selected_backend]["gui"], native_args)

    module_name = _BACKEND_ENTRYPOINTS[selected_backend][args.command]
    return _run_module_entrypoint(module_name)


if __name__ == "__main__":
    raise SystemExit(main())
