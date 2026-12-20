"""Local isolated WebGPU demo server. Use --demo-only before proxying from a tailnet.

  python3 browser/scripts/serve.py --port 8793
  python3 browser/scripts/serve.py --demo-only --port 8797
  python3 browser/scripts/serve.py --redirect-to https://HOST:8443/ --port 8798
"""
import argparse
import hashlib
import json
import re
from contextlib import ExitStack
from functools import partial
from http.server import BaseHTTPRequestHandler, SimpleHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import ip_address, ip_network
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urlsplit

from sync_pkg import FILES

ROOT = Path(__file__).resolve().parents[2]
DEMO = '/browser/web/text.html?live=auto'


class IsolatedHandler(SimpleHTTPRequestHandler):
    def end_headers(self):
        url = urlsplit(getattr(self, 'path', ''))
        path = url.path
        if re.search(r'\.[0-9a-f]{16}\.js$', path):
            self.send_header('Cache-Control', 'private, max-age=31536000, immutable')
        elif path.endswith(('.html', '.js', '.py')) or path == '/':
            self.send_header('Cache-Control', 'no-cache')
        self.send_header('Cross-Origin-Opener-Policy', 'same-origin')
        # Low-memory speech needs no shared heap. WebKit otherwise blocks the
        # worker's cross-origin ES module imports under credentialless COEP.
        low = path.endswith(('/puck-sequential.html','/speech-only.html')) or parse_qs(url.query).get('memory') == ['low'] and (
            path.endswith(('/text.html','/voice-review.html')) or re.search(r'/piper-worker(?:\.[0-9a-f]{16})?\.js$', path)
        )
        self.send_header('Cross-Origin-Embedder-Policy', 'unsafe-none' if low else 'credentialless')
        super().end_headers()


class DemoHandler(IsolatedHandler):
    def send_head(self):
        if urlsplit(self.path).path == '/':
            self.send_response(302)
            self.send_header('Location', DEMO)
            self.end_headers()
            return None
        return super().send_head()

    def list_directory(self, path):
        self.send_error(404)


class RedirectHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(302)
        self.send_header('Location', self.server.destination)
        self.send_header('Content-Length', '0')
        self.end_headers()

    do_HEAD = do_GET


def version_demo_modules(dest, assets):
    """Keep an HTML/ESM/worker graph on one build; leave model URLs and cache keys alone."""
    files = sorted((p for p in assets if p.suffix in ('.html', '.js')), key=lambda p: p.as_posix())
    digest = hashlib.sha256(b'demo-esm-v1\0')
    for p in files:
        digest.update(p.relative_to(dest).as_posix().encode() + b'\0' + p.read_bytes() + b'\0')
    build = digest.hexdigest()[:16]
    modules = {p.resolve() for p in files if p.suffix == '.js'}
    specifier = re.compile(r'''(['"])((?:\./|\.\./)[\w./-]+)\.js\1''')
    for p in files:
        def rewrite(m):
            if (p.parent / (m[2] + '.js')).resolve() not in modules:
                raise ValueError(f'Unstaged module {m[2]}.js referenced by {p.name}')
            return f'{m[1]}{m[2]}.{build}.js{m[1]}'
        text = specifier.sub(rewrite, p.read_text())
        if p.suffix == '.js':
            versioned = p.with_suffix(f'.{build}.js')
            versioned.write_text(text)
            # Diagnostics importing the old name still get the same module instance.
            p.write_text(f"export * from './{versioned.name}';\n")
        else:
            p.write_text(text.replace('<meta charset="utf-8">', f'<meta charset="utf-8"><meta name="demo-build" content="{build}">', 1))
    return build


def stage_demo(dest, voice_pilot=False):
    # A real, separate document root. Never proxy the source checkout (including
    # .git), ignored model experiments, a home directory or user uploads.
    web = ROOT / 'browser/web'
    modules = ('engine', 'gpu-compositor', 'live-five', 'live-rate', 'text-playback', 'piper-worker', 'model-cache',
               'decoder-kernels', 'decoder-scratch', 'gpu-benchmark', 'mixed-decoder', 'pose-atlas', 'tiled-warp', 'warp-kernels', 'pilot-voice', 'tablet-clips', 'speech-gate')
    assets = [web/'text.html', web/'speech-only.html', web/'example/face06.npz', *(web/f'{name}.js' for name in modules), web/'py/web_avatar.py', web/'py/pkg/manifest.json',
              *(web/'py/pkg/ampixa_talkinghead'/f for f in FILES), web/'warp/head.onnx', web/'warp/tail.onnx',
              web/'warp/manifest.json', web/'decoder/manifest.json', web/'mixed/decoder-fp16.onnx',
              ROOT/'examples/faces/face06.jpg', ROOT/'examples/ATTRIBUTION.md',
              ROOT/'browser/bench/decoder.html', ROOT/'browser/bench/warp.html']
    if voice_pilot:
        # Explicitly opted-in generated examples only. Never expose reference.wav,
        # teacher inputs, training directories, checkpoints, or all of models/.
        src = web / 'voice-pilot/manifest.json'
        if src.is_symlink() or not src.resolve().is_relative_to(ROOT):
            raise ValueError('Invalid pilot manifest path')
        m = json.loads(src.read_text())
        if m.get('version') != 1 or m.get('character') != 'puck' or not re.fullmatch(r'[a-f0-9]{64}', m['revision']) or len(m['heldout']) != 3:
            raise ValueError('Invalid Puck pilot manifest')
        folder = src.parent / m['revision']
        assets += [web/'voice-review.html', web/'puck-sequential.html', folder/'voice.onnx', folder/'voice.onnx.json',
                   *(folder/f'{kind}-{i}.wav' for kind in ('base','teacher','student') for i in range(3))]
        manifest = dest / src.relative_to(ROOT)
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps({k:m[k] for k in ('version','character','revision','heldout')} | {'has_reference_audio':False}))
    for src in assets:
        if not src.resolve().is_relative_to(ROOT) or src.is_symlink():
            raise ValueError(f'Refusing to stage external asset: {src.name}')
        dst = dest / src.relative_to(ROOT)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    return version_demo_modules(dest, [dest / src.relative_to(ROOT) for src in assets])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--port', type=int, default=8793)
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument('--demo-only', action='store_true', help='serve a minimal snapshot, no directory listings')
    modes.add_argument('--redirect-to', help='redirect every HTTP request to this fixed HTTPS demo URL')
    ap.add_argument('--redirect-bind', default='127.0.0.1', help='bind a redirect-only listener to a local Tailscale IPv4 address')
    ap.add_argument('--voice-pilot', action='store_true', help='include the installed Puck model and generated listening examples in a demo-only snapshot')
    args = ap.parse_args()
    if args.voice_pilot and not args.demo_only:
        ap.error('--voice-pilot requires --demo-only')
    if args.redirect_bind != '127.0.0.1' and (not args.redirect_to or ip_address(args.redirect_bind) not in ip_network('100.64.0.0/10')):
        ap.error('only the redirect-only listener may bind a Tailscale IPv4 address')
    with ExitStack() as stack:
        if args.redirect_to:
            if urlsplit(args.redirect_to).scheme != 'https' or not urlsplit(args.redirect_to).hostname or any(ord(c)<32 for c in args.redirect_to):
                ap.error('--redirect-to requires an HTTPS URL')
            handler = RedirectHandler
        else:
            root = ROOT
            if args.demo_only:
                root = Path(stack.enter_context(TemporaryDirectory(prefix='talkinghead-demo-')))
                print('Demo build:', stage_demo(root, args.voice_pilot), flush=True)
            handler = partial(DemoHandler if args.demo_only else IsolatedHandler, directory=str(root))
        server = stack.enter_context(ThreadingHTTPServer((args.redirect_bind, args.port), handler))
        server.destination = args.redirect_to
        print(f'Listening on {args.redirect_bind}:{args.port}', flush=True)
        server.serve_forever()
