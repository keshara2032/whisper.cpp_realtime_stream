#!/usr/bin/env python3
"""Read transcripts from a FIFO and print them with timestamps."""
import argparse
import pathlib
import signal
import sys
import time


def main():
    parser = argparse.ArgumentParser(description="Read Whisper transcripts from a FIFO pipe and pretty-print them.")
    parser.add_argument("fifo", help="Path to the transcript FIFO (e.g. /tmp/egosim_transcript.fifo)")
    parser.add_argument("--timestamp", action="store_true", help="Prepend human timestamps to each line")
    args = parser.parse_args()

    fifo_path = pathlib.Path(args.fifo)
    if not fifo_path.exists():
        print(f"error: FIFO {fifo_path} does not exist", file=sys.stderr)
        print("hint: create it with 'mkfifo' and start egosim_stream with --text-fifo", file=sys.stderr)
        sys.exit(1)

    def handle_sigint(signum, frame):
        raise SystemExit

    signal.signal(signal.SIGINT, handle_sigint)

    print(f"listening on {fifo_path} (Ctrl-C to stop)\n")
    try:
        with fifo_path.open("r") as fifo:
            for line in fifo:
                line = line.rstrip("\n")
                if not line:
                    continue
                if args.timestamp:
                    now = time.strftime("%H:%M:%S")
                    print(f"[{now}] {line}")
                else:
                    print(line)
    except SystemExit:
        pass
    except Exception as err:
        print(f"reader error: {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
