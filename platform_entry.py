"""Serve the copied platform API with only the MuJoCo backend connected."""

import argparse
from time import sleep
from wsgiref.simple_server import make_server

from collection import ROOT, registry
from platform_api import create_app
from platform_jobs import Jobs


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="mode", required=True)
    serve = commands.add_parser("serve")
    serve.add_argument("--port", type=int, default=8793)
    work = commands.add_parser("work")
    work.add_argument("--once", action="store_true")
    args = parser.parse_args()
    state = ROOT / "platform-state"
    adapters = registry()
    if args.mode == "serve":
        with make_server("127.0.0.1", args.port, create_app(state, adapters)) as server:
            print(f"Listening on 127.0.0.1:{server.server_port}", flush=True)
            server.serve_forever()
    else:
        jobs = Jobs(state)
        with jobs.worker():
            while True:
                handled = jobs.run_next(adapters)
                if args.once:
                    return
                if not handled:
                    sleep(0.5)


if __name__ == "__main__":
    main()
