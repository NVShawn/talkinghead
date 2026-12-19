"""Serve the repo on localhost with the isolation headers needed by threaded browser WASM.

  python3 browser/scripts/serve.py --port 8793
For the normal single-thread fallback, plain python3 -m http.server works too.
"""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class IsolatedHandler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header('Cross-Origin-Opener-Policy', 'same-origin')
        self.send_header('Cross-Origin-Embedder-Policy', 'credentialless')
        super().end_headers()


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--port', type=int, default=8793)
    port = ap.parse_args().port
    handler = partial(IsolatedHandler, directory=str(Path(__file__).resolve().parents[2]))
    with ThreadingHTTPServer(('127.0.0.1', port), handler) as server:
        print(f'Local live demo: http://127.0.0.1:{port}/browser/web/text.html?live=5', flush=True)
        server.serve_forever()
