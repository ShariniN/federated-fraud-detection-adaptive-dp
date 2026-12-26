"""Tests for the live presentation demo: experiments/live_demo.py and app/live/server.py.

No federation is started here: the server's child process is replaced by a fake launcher, and
every file is written to a temporary folder.
"""
import argparse
import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'experiments'))
sys.path.insert(0, os.path.join(ROOT, 'app', 'live'))
import live_demo   # noqa: E402
import server      # noqa: E402


def demo_args(arm='baseline_dp_fedavg', secure=False, rounds=3):
    return argparse.Namespace(arm=arm, secure=secure, rounds=rounds, data='data/final/full', max_grad_norm=1.0,
                              delta=1e-7, lambda_adapt=None)


def history_file(rounds=2, secure=True):
    hist = [{'round': 0, 'global': {'auc_pr': 0.04, 'auc_roc': 0.5}, 'epsilon_max': 0.0}]
    for r in range(1, rounds + 1):
        hist.append({'round': r, 'global': {'auc_pr': 0.2 + 0.05 * r, 'auc_roc': 0.78}, 'seconds': 17.2,
                     'clients': [{'client': i, 'n_train': 1000 * (i + 1), 'epsilon': 2.4 + 0.3 * r, 'sigma': 1.5 + i,
                                  'q': 0.1, 'steps': 10} for i in range(5)],
                     'weights': None, 'size_weights': [0.1, 0.1, 0.2, 0.2, 0.4],
                     'secure_aggregation': {'bytes_per_upload': 63816, 'dtype': 'uint32', 'clipped_values': 0,
                                            'error_bound': 2.4e-6} if secure else None})
    top = {'config': {}, 'seed': 0, 'history': hist}
    if secure:
        top['secure_aggregation'] = {'enabled': True, 'key_setup_seconds': 18.2}
    return top


class FakeProc:
    def __init__(self):
        self.code, self.pid = None, 4242

    def poll(self):
        return self.code


class Launcher:
    def __init__(self):
        self.calls, self.proc = [], None

    def __call__(self, cmd, log_path):
        self.calls.append(cmd)
        with open(log_path, 'w', encoding='utf-8') as f:
            f.write('')
        self.proc = FakeProc()
        return self.proc


class LauncherTests(unittest.TestCase):
    def test_clear_previous_removes_progress_files_only(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ('history.json', 'summary.json', 'run.log', 'global_model.npz'):
                open(os.path.join(d, name), 'w').close()
            live_demo.clear_previous(d)
            self.assertEqual(os.listdir(d), ['global_model.npz'])
            live_demo.clear_previous(d)                                   # nothing left to remove: no error

    def test_secure_only_for_size_weighted_arms(self):
        allowed = {a: live_demo.secure_allowed(live_demo.build_cfg(demo_args(a))) for a in live_demo.ARMS}
        self.assertEqual(allowed, {'baseline_dp_fedavg': True, 'component1_only': True, 'component2_only': False,
                                   'full_system': False, 'component2_benign': False, 'full_system_benign': False})

    def test_build_cfg(self):
        cfg = live_demo.build_cfg(demo_args(secure=True, rounds=5))
        self.assertEqual(cfg['name'], 'demo_baseline_dp_fedavg_secure')
        self.assertEqual(cfg['fl']['n_rounds'], 5)
        self.assertEqual(cfg['dp']['delta'], 1e-7)
        self.assertEqual(cfg['data']['processed_dir'], 'data/final/full')
        self.assertEqual(live_demo.build_cfg(demo_args())['name'], 'demo_baseline_dp_fedavg')


class ServerLogicTests(unittest.TestCase):
    def test_slim_history(self):
        rounds = server.slim_history(history_file(2, secure=True))
        self.assertEqual([r['round'] for r in rounds], [0, 1, 2])
        self.assertEqual(rounds[0]['banks'], [])
        self.assertAlmostEqual(rounds[2]['ap'], 0.3)
        self.assertEqual(rounds[1]['secure'], {'bytes': 63816, 'dtype': 'uint32'})
        b4 = rounds[1]['banks'][4]
        self.assertEqual((b4['bank'], b4['n_train'], b4['sigma'], b4['weight']), (4, 5000, 5.5, 0.4))
        self.assertAlmostEqual(b4['epsilon'], 2.7)
        self.assertIsNone(server.slim_history(history_file(1, secure=False))[1]['secure'])

    def test_validate_start(self):
        self.assertEqual(server.validate_start({'rounds': 5, 'secure': True, 'seed': 0}),
                         {'rounds': 5, 'secure': True, 'seed': 0})
        self.assertEqual(server.validate_start({}), {'rounds': 3, 'secure': True, 'seed': 0})
        for bad in ({'rounds': 20}, {'rounds': '5'}, {'seed': -1}, {'seed': 100}, {'secure': 'yes'}, {'rounds': True},
                    ['rounds', 3]):
            with self.assertRaises(ValueError, msg=bad):
                server.validate_start(bad)

    def test_request_allowed(self):
        ok = {'Host': '127.0.0.1:8765'}
        self.assertTrue(server.request_allowed(ok, 8765))
        self.assertTrue(server.request_allowed({'Host': 'localhost:8765', 'Origin': 'http://localhost:8765'}, 8765))
        self.assertFalse(server.request_allowed({'Host': 'evil.example'}, 8765))
        self.assertFalse(server.request_allowed({'Host': '127.0.0.1:8765', 'Origin': 'http://evil.example'}, 8765))
        self.assertFalse(server.request_allowed({}, 8765))

    def test_recorded(self):
        with tempfile.TemporaryDirectory() as root:
            self.assertIsNone(server.recorded(root, True))
            d = os.path.join(root, 'results', 'final', 'protocol_secure_aggregation', 'secure', 'seed_0')
            os.makedirs(d)
            with open(os.path.join(d, 'history.json'), 'w') as f:
                json.dump(history_file(2, secure=True), f)
            rec = server.recorded(root, True)
            self.assertEqual(len(rec['history']), 3)
            self.assertTrue(rec['secure'])
            self.assertEqual(rec['key_setup_seconds'], 18.2)
            self.assertIsNone(server.recorded(root, False))


class DemoStateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.launch = Launcher()
        self.demo = server.Demo(ROOT, self.tmp.name, launch=self.launch)

    def run_dir(self, secure=True):
        d = os.path.join(self.tmp.name, 'demo_baseline_dp_fedavg' + ('_secure' if secure else ''), 'seed_0')
        os.makedirs(d, exist_ok=True)
        return d

    def write(self, name, obj, secure=True):
        with open(os.path.join(self.run_dir(secure), name), 'w', encoding='utf-8') as f:
            f.write(obj if isinstance(obj, str) else json.dumps(obj))

    def test_idle_then_full_run(self):
        self.assertEqual(self.demo.state()['status'], 'idle')
        self.demo.start(3, True, 0)
        cmd = self.launch.calls[0]
        self.assertTrue(cmd[2].endswith('live_demo.py'))
        self.assertIn('--secure', cmd)
        self.assertEqual(cmd[cmd.index('--rounds') + 1], '3')
        self.assertEqual(cmd[cmd.index('--arm') + 1], 'baseline_dp_fedavg')
        self.assertNotIn('run_flower.py', ' '.join(cmd))
        s = self.demo.state()
        self.assertEqual((s['status'], s['history'], s['rounds'], s['secure']), ('starting', [], 3, True))

        self.write('run.log', '[09:13:18] [demo seed 0] secure aggregation: keys exchanged with 5 banks in 18.2s\n'
                              '[09:13:18] [demo seed 0] Flower 1.30.0: 5 SuperNodes, 3 rounds, rule=size\n')
        s = self.demo.state()
        self.assertEqual(s['status'], 'training')
        self.assertEqual(s['key_setup_seconds'], 18.2)

        self.write('history.json', history_file(2, secure=True))
        s = self.demo.state()
        self.assertEqual((s['status'], len(s['history'])), ('training', 3))

        self.write('summary.json', {'holdout_scored': False})
        self.launch.proc.code = 0
        self.assertEqual(self.demo.state()['status'], 'finished')

    def test_failure_carries_the_log_tail(self):
        self.demo.start(3, False, 0)
        with open(self.demo.log_path, 'w', encoding='utf-8') as f:
            f.write('12/26/2026 09:12:50:DEBUG:noise\nValueError: Ray could not bind port 6379\n')
        self.launch.proc.code = 1
        s = self.demo.state()
        self.assertEqual(s['status'], 'failed')
        self.assertIn('Ray could not bind port 6379', s['error'])
        self.assertNotIn('DEBUG', s['error'])

    def test_stale_history_is_ignored(self):
        self.write('history.json', history_file(2, secure=True))
        old = time.time() - 3600
        os.utime(os.path.join(self.run_dir(), 'history.json'), (old, old))
        self.demo.start(3, True, 0)
        self.assertEqual(self.demo.state()['history'], [])

    def test_second_start_is_refused_while_running(self):
        self.demo.start(3, True, 0)
        with self.assertRaises(RuntimeError):
            self.demo.start(3, True, 0)
        self.launch.proc.code = 0
        self.demo.start(5, False, 1)                                      # allowed once the first has ended
        self.assertEqual(len(self.launch.calls), 2)

    def test_stop(self):
        killed = []
        self.demo.kill = lambda proc: (killed.append(proc.pid), setattr(proc, 'code', 1))
        self.demo.start(3, True, 0)
        self.demo.stop()
        self.assertEqual(killed, [4242])
        self.assertEqual(self.demo.state()['status'], 'stopped')


class HttpTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.launch = Launcher()
        self.demo = server.Demo(ROOT, self.tmp.name, launch=self.launch)
        self.httpd = server.make_server(self.demo, 0)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def call(self, path, body=None, headers=None):
        req = urllib.request.Request(f'http://127.0.0.1:{self.port}{path}',
                                     data=None if body is None else json.dumps(body).encode(),
                                     headers=dict({'Content-Type': 'application/json'}, **(headers or {})),
                                     method='GET' if body is None else 'POST')
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    def test_page_and_state(self):
        code, page = self.call('/')
        self.assertEqual(code, 200)
        self.assertIn(b'<!DOCTYPE html>', page[:200])
        code, body = self.call('/api/state')
        self.assertEqual((code, json.loads(body)['status']), (200, 'idle'))
        self.assertEqual(self.call('/nope')[0], 404)

    def test_start_validation_and_conflict(self):
        self.assertEqual(self.call('/api/start', {'rounds': 20})[0], 400)
        self.assertEqual(self.launch.calls, [])
        self.assertEqual(self.call('/api/start', {'rounds': 3, 'secure': True, 'seed': 0})[0], 200)
        self.assertEqual(self.call('/api/start', {'rounds': 3})[0], 409)
        self.assertEqual(len(self.launch.calls), 1)

    def test_foreign_origin_is_refused(self):
        self.assertEqual(self.call('/api/start', {'rounds': 3}, {'Origin': 'http://evil.example'})[0], 403)
        self.assertEqual(self.call('/api/state', headers={'Host': 'evil.example'})[0], 403)
        self.assertEqual(self.launch.calls, [])

    def test_recorded(self):
        present = os.path.exists(os.path.join(ROOT, 'results', 'final', 'protocol_secure_aggregation', 'secure', 'seed_0',
                                              'history.json'))
        code, body = self.call('/api/recorded?secure=1')
        self.assertEqual(code, 200 if present else 404)
        if present:
            self.assertEqual(len(json.loads(body)['history']), 21)


if __name__ == '__main__':
    unittest.main()
