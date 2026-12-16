"""Measure pull-stream startup and render throughput without retaining a video.

Run from an environment with this checkout installed, or PYTHONPATH=.:
python benchmarks/stream_frames.py photo.jpg speech.wav
"""
import argparse
from contextlib import closing
import json
from time import perf_counter

from ampixa_talkinghead import Avatar


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('portrait')
    parser.add_argument('audio')
    args = parser.parse_args()
    start = perf_counter()
    avatar = Avatar(args.portrait)
    print(json.dumps({'registration_seconds': perf_counter() - start}), flush=True)
    for run in ('first', 'warm'):
        start = perf_counter()
        with closing(avatar.speak_frames(args.audio)) as frames:
            next(frames)
            first = perf_counter()
            count = 1 + sum(1 for _ in frames)
        end = perf_counter()
        print(json.dumps({'run': run, 'backend': avatar.backend, 'frames': count,
                          'first_frame_seconds': first - start, 'total_seconds': end - start,
                          'remaining_fps': (count - 1) / (end - first)}), flush=True)


if __name__ == '__main__':
    main()
