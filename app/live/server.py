# -*- coding: utf-8 -*-
"""Live presentation demo: an animated view of a real Flower federation on this machine.

    python app/live/server.py            # opens http://127.0.0.1:8765 in the browser
    python app/live/server.py --port 8770 --no-browser

The page starts a short federation (standard private federated averaging, 3 or 5 rounds, with or
without secure aggregation) through experiments/live_demo.py and animates each round as it
finishes. It can also replay a recorded run from results/final/protocol_secure_aggregation.

Safety: experiments/live_demo.py never loads the frozen hold-out and scores no bank's test or
calibration fold. The numbers on screen are validation-fold scores and the banks' own privacy
ledgers. A demo run is a demonstration only and is never used as a result.

The server listens on 127.0.0.1 only, needs no internet and uses the standard library only.
"""
import argparse
import atexit
import json
import os
import re
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
ARM = 'baseline_dp_fedavg'
ROUND_CHOICES = (3, 5)
ANSI = re.compile(r'\x1b\[[0-9;]*m')
KEYS = re.compile(r'keys exchanged with \d+ banks in ([\d.]+)s')


def load_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def slim_history(H):
    """history.json -> the few fields the page shows, one entry per round (round 0 is the untrained model)."""
    out = []
    for h in H.get('history', []):
        weights = h.get('weights') or h.get('size_weights') or []
        sa = h.get('secure_aggregation')
        out.append({'round': int(h['round']), 'ap': float(h['global']['auc_pr']),
                    'auc_roc': float(h['global'].get('auc_roc', 0.0)), 'seconds': float(h.get('seconds', 0.0)),
                    'banks': [{'bank': int(c['client']), 'n_train': int(c['n_train']), 'epsilon': float(c.get('epsilon') or 0.0),
                               'sigma': float(c.get('sigma') or 0.0), 'weight': float(weights[i]) if i < len(weights) else 0.0}
                              for i, c in enumerate(h.get('clients', []))],
                    'secure': {'bytes': int(sa['bytes_per_upload']), 'dtype': str(sa['dtype'])} if sa else None})
    return out


def validate_start(body):
    """The page's start request -> {'rounds', 'secure', 'seed'}; ValueError on anything else."""
    if not isinstance(body, dict):
        raise ValueError('the request body must be a JSON object')
    rounds, secure, seed = body.get('rounds', 3), body.get('secure', True), body.get('seed', 0)
    if type(rounds) is not int or rounds not in ROUND_CHOICES:
        raise ValueError(f'rounds must be one of {ROUND_CHOICES}')
    if type(secure) is not bool:
        raise ValueError('secure must be true or false')
    if type(seed) is not int or not 0 <= seed <= 99:
        raise ValueError('seed must be a whole number from 0 to 99')
    return {'rounds': rounds, 'secure': secure, 'seed': seed}


def request_allowed(headers, port):
    """Only this machine's own page may call the server: refuse foreign Host and Origin headers."""
    hosts = {f'127.0.0.1:{port}', f'localhost:{port}'}
    if headers.get('Host') not in hosts:
        return False
    origin = headers.get('Origin')
    return origin is None or origin in {f'http://{h}' for h in hosts}


def recorded(root, secure):
    """The recorded 20-round run of 23 December (seed 0), for the replay. None when it is not on disk."""
    path = os.path.join(root, 'results', 'final', 'protocol_secure_aggregation', 'secure' if secure else 'plain',
                        'seed_0', 'history.json')
    if not os.path.exists(path):
        return None
    H = load_json(path)
    hist = slim_history(H)
    return {'secure': bool(secure), 'rounds': len(hist) - 1, 'history': hist,
            'key_setup_seconds': (H.get('secure_aggregation') or {}).get('key_setup_seconds'),
            'source': 'results/final/protocol_secure_aggregation, seed 0, 23 December 2026'}


def popen(cmd, log_path):
    env = dict(os.environ, PYTHONPATH=ROOT, PYTHONUTF8='1', PYTHONWARNINGS='ignore', OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO='0', RAY_DEDUP_LOGS='1')
    with open(log_path, 'w', encoding='utf-8') as out:
        return subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT)


class Demo:
    """One demo federation at a time: start it, stop it, report its progress."""

    def __init__(self, root=ROOT, out=None, launch=None):
        self.root = root
        self.out = out or os.path.join(root, 'results', 'final', 'live_demo')
        self.launch = launch or popen
        self.lock = threading.Lock()
        self.proc, self.params, self.started, self.stopped = None, None, 0.0, False
        self.run_dir, self.log_path = None, None

    def running(self):
        return self.proc is not None and self.proc.poll() is None

    def start(self, rounds, secure, seed):
        with self.lock:
            if self.running():
                raise RuntimeError('a demo run is already in progress')
            name = f"demo_{ARM}{'_secure' if secure else ''}"
            os.makedirs(self.out, exist_ok=True)
            self.run_dir = os.path.join(self.out, name, f'seed_{seed}')
            self.log_path = os.path.join(self.out, f'{name}_stdout.log')
            cmd = [sys.executable, '-u', os.path.join(self.root, 'experiments', 'live_demo.py'), '--arm', ARM,
                   '--rounds', str(rounds), '--seed', str(seed), '--results', self.out]
            if secure:
                cmd.append('--secure')
            self.params = {'rounds': rounds, 'secure': secure, 'seed': seed}
            self.started, self.stopped = time.time(), False
            self.proc = self.launch(cmd, self.log_path)

    def kill(self, proc):
        if os.name == 'nt':                       # Ray starts child processes: stop the whole tree
            subprocess.run(['taskkill', '/F', '/T', '/PID', str(proc.pid)], capture_output=True)
        else:
            proc.terminate()

    def stop(self):
        with self.lock:
            if self.running():
                self.kill(self.proc)
                self.stopped = True

    def fresh(self, name):
        """Path of a run file written by this run, or None (a file left by an earlier run is ignored)."""
        path = os.path.join(self.run_dir, name)
        if os.path.exists(path) and os.path.getmtime(path) >= self.started - 2:
            return path
        return None

    def log_lines(self):
        path = self.fresh('run.log')
        if not path:
            return []
        with open(path, encoding='utf-8', errors='ignore') as f:
            return [l.rstrip() for l in f if l.strip()]

    def error_tail(self):
        if not self.log_path or not os.path.exists(self.log_path):
            return 'the run ended without output'
        with open(self.log_path, encoding='utf-8', errors='ignore') as f:
            lines = [ANSI.sub('', l).rstrip() for l in f]
        keep = [l for l in lines if l.strip() and ':DEBUG:' not in l and 'ClientAppActor' not in l]
        return '\n'.join(keep[-12:]) or 'the run ended without output'

    def state(self):
        if self.proc is None:
            return {'status': 'idle', 'history': [], 'log': [], 'error': None}
        code = self.proc.poll()
        log = self.log_lines()
        history, key_s = [], None
        path = self.fresh('history.json')
        if path:
            try:
                history = slim_history(load_json(path))
            except (ValueError, KeyError, OSError):      # caught mid-write: the next poll reads it whole
                history = []
        for line in log:
            m = KEYS.search(line)
            if m:
                key_s = float(m.group(1))
        error = None
        if self.stopped:
            status = 'stopped'
        elif code is None:
            status = 'training' if any('SuperNodes' in l for l in log) else 'starting'
        elif code == 0 and self.fresh('summary.json'):
            status = 'finished'
        else:
            status, error = 'failed', self.error_tail()
        return dict(self.params, status=status, elapsed=time.time() - self.started, history=history,
                    key_setup_seconds=key_s, log=log[-8:], error=error)


class Handler(BaseHTTPRequestHandler):
    demo = None
    server_version = 'FraudDemo'

    def log_message(self, fmt, *args):
        pass

    def send(self, code, body, ctype='application/json'):
        data = body if isinstance(body, bytes) else json.dumps(body).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(data)

    def allowed(self):
        if request_allowed(self.headers, self.server.server_address[1]):
            return True
        self.send(403, {'error': 'this server answers only its own page on this machine'})
        return False

    def do_GET(self):
        if not self.allowed():
            return
        url = urlparse(self.path)
        if url.path in ('/', '/index.html'):
            with open(os.path.join(HERE, 'index.html'), 'rb') as f:
                return self.send(200, f.read(), 'text/html; charset=utf-8')
        if url.path == '/api/state':
            return self.send(200, self.demo.state())
        if url.path == '/api/recorded':
            rec = recorded(self.demo.root, parse_qs(url.query).get('secure', ['1'])[0] == '1')
            if rec is None:
                return self.send(404, {'error': 'the recorded run is not on this machine '
                                                '(results/final/protocol_secure_aggregation)'})
            return self.send(200, rec)
        self.send(404, {'error': 'not found'})

    def do_POST(self):
        if not self.allowed():
            return
        url = urlparse(self.path)
        if url.path == '/api/stop':
            self.demo.stop()
            return self.send(200, {'ok': True})
        if url.path != '/api/start':
            return self.send(404, {'error': 'not found'})
        try:
            n = int(self.headers.get('Content-Length') or 0)
            if n > 4096:
                raise ValueError('the request is too large')
            params = validate_start(json.loads(self.rfile.read(n).decode('utf-8') or '{}'))
        except ValueError as e:
            return self.send(400, {'error': str(e)})
        try:
            self.demo.start(**params)
        except RuntimeError as e:
            return self.send(409, {'error': str(e)})
        self.send(200, {'ok': True})


def make_server(demo, port):
    handler = type('DemoHandler', (Handler,), {'demo': demo})
    return ThreadingHTTPServer(('127.0.0.1', port), handler)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--port', type=int, default=8765)
    ap.add_argument('--no-browser', action='store_true')
    args = ap.parse_args()
    demo = Demo()
    atexit.register(demo.stop)
    httpd = make_server(demo, args.port)
    url = f'http://127.0.0.1:{httpd.server_address[1]}'
    print(f'Live demo at {url}  (Ctrl+C to stop)', flush=True)
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        demo.stop()
        httpd.server_close()


if __name__ == '__main__':
    main()
