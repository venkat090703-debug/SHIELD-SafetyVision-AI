"""Headless monitoring from the command line.

Processes a video file, RTSP stream or webcam with the full pipeline,
stores violations / snapshots / alerts like the dashboard does, and can
write an annotated MP4 (handy for the demo video).

Examples::

    python -m scripts.run_monitor --camera cam-01 --max-frames 300
    python -m scripts.run_monitor --source data/samples/hardhat.mp4 \
        --output reports/demo_hardhat.mp4 --frame-skip 2
    python -m scripts.run_monitor --source rtsp://192.168.1.20/stream1
"""

from __future__ import annotations

import argparse
import time
from collections import Counter
from pathlib import Path

import cv2

from safetyvision.rules.zones import CameraConfig
from safetyvision.services import get_services
from safetyvision.video.ingest import iter_frames, probe_source
from safetyvision.video.preprocess import Preprocessor


def run(camera: CameraConfig, output: Path | None, frame_skip: int,
        max_frames: int | None, max_width: int, record: bool,
        show: bool) -> dict:
    """Process a source and return a summary."""
    svc = get_services()
    info = probe_source(camera.source)
    print(f"Source: {info.kind} {info.width}x{info.height} "
          f"@ {info.fps:.1f} fps")
    pipeline = svc.make_pipeline(camera, Preprocessor(max_width=max_width))
    writer = None
    counts: Counter = Counter()
    start = time.time()
    for index, frame in iter_frames(camera.source, frame_skip=frame_skip,
                                    max_frames=max_frames):
        # Files use their own timeline so speed / debounce are correct
        # regardless of processing speed; live sources use the clock.
        ts = start + index / info.fps if not info.is_live else None
        result = pipeline.process(frame, timestamp=ts, record=record)
        for event in result.new_events:
            counts[event["type"]] += 1
            print(f"  [{index:5d}] {event['severity'].upper():8s} "
                  f"{event['title']} - {event['message']}")
        if output is not None:
            if writer is None:
                output.parent.mkdir(parents=True, exist_ok=True)
                h, w = result.annotated.shape[:2]
                out_fps = max(info.fps / (frame_skip + 1), 1.0)
                writer = cv2.VideoWriter(str(output),
                                         cv2.VideoWriter_fourcc(*"mp4v"),
                                         out_fps, (w, h))
            writer.write(result.annotated)
        if show:
            cv2.imshow("SafetyVision", result.annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    if writer is not None:
        writer.release()
    if show:
        cv2.destroyAllWindows()
    svc.alerts.shutdown()
    elapsed = time.time() - start
    summary = {"frames": pipeline.frames_processed,
               "seconds": round(elapsed, 1),
               "fps": round(pipeline.frames_processed / max(elapsed, 1e-6),
                            2),
               "events": dict(counts)}
    print(f"Done: {summary}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Headless safety monitor.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--camera", help="camera id from the database / "
                                        "config/cameras.yaml")
    group.add_argument("--source", help="video file, RTSP URL or webcam "
                                        "index")
    parser.add_argument("--output", type=Path, help="annotated MP4 to write")
    parser.add_argument("--frame-skip", type=int, default=1,
                        help="skip N frames between processed ones")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--max-width", type=int, default=960)
    parser.add_argument("--no-record", action="store_true",
                        help="do not store violations / send alerts")
    parser.add_argument("--show", action="store_true",
                        help="open a preview window (press q to quit)")
    args = parser.parse_args()
    svc = get_services()
    if args.camera:
        camera = svc.camera(args.camera)
        if camera is None:
            parser.error(f"unknown camera '{args.camera}'")
    else:
        camera = CameraConfig("cli", "CLI source", args.source)
    run(camera, args.output, args.frame_skip, args.max_frames,
        args.max_width, not args.no_record, args.show)


if __name__ == "__main__":
    main()
