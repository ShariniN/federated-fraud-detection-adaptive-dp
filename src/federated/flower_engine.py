"""Flower federated engine (Flower 1.30 Message API: ServerApp + ClientApp + Strategy).

This is the engine behind every federated result in ``results/final``.

ClientApp (one SuperNode per simulated bank)
    * ``node_config['partition-id']`` selects the bank; the bank memory-maps only
      its own folds from the .npy layout (``data/final/<representation>``).
    * Training settings arrive from the server in the message's ConfigRecord, so
      the same ClientApp serves every experiment arm.
    * The bank's RDP accountant history lives in the node's persistent
      ``context.state`` and is restored before each local fit, so epsilon composes
      over rounds although Flower builds a fresh client object every round.
    * Reply: updated weights (ArrayRecord) + MetricRecord with num-examples,
      epsilon, sigma, steps, clipping diagnostics and, for uncertainty-weighted
      arms, the Laplace-noised uncertainty statistic (Component 2 input).
    * ``evaluate``: federated evaluation of the global model on the bank's own
      validation fold (what a real consortium could monitor).

ServerApp
    * ``FraudStrategy`` (a ``flwr.serverapp.strategy.FedAvg`` subclass) sends the
      arm's settings, aggregates with ``server.aggregate`` (size / uncertainty /
      uncertainty_clipped / trimmed_mean / median), records per-round client
      metrics and weights, and keeps EMA copies of the global model.
    * The offline research evaluator (``evaluate_fn``) scores the global model on
      the pooled validation folds every round and on the hold-out at the end.

Two ways to run it:
    python experiments/run_flower.py --config experiments/configs/full_system.yaml --seed 0
        (Python simulation API, one process per run - used for the experiment grid)
    flwr run flower_app --stream
        (the packaged Flower App; see flower_app/pyproject.toml)
"""

import logging
import hmac
import os
import sys
import time

import numpy as np
import torch

import flwr
from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg

from ..utils import set_seed, save_json, load_json, load_bank
from ..training import state_to_numpy
from ..dp.accountant import opacus_sample_rate
from ..evaluation.metrics import evaluate_model
from .client import BankClient
from .server import aggregate
from . import secure_aggregation as sa
from .common import (merge_cfg, client_cfg, EvalData, EMATracker, build_model, validation_metrics,
                     finalize_run, finalize_run_validation_only, arrays_sha256)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))

# --------------------------------------------------------------------------- client side

_BANKS = {}


def _bank(data_dir, pid):
    """Per-process cache of at most two banks (actors may serve different nodes over time)."""
    key = (data_dir, int(pid))
    if key not in _BANKS:
        while len(_BANKS) >= 2:
            _BANKS.pop(next(iter(_BANKS)))
        _BANKS[key] = load_bank(data_dir, pid, mmap=True)
    return _BANKS[key]


def _settings(record):
    """ConfigRecord sent by FraudStrategy -> (BankClient cfg, runtime settings)."""
    c = dict(record)
    ccfg = {k[4:]: v for k, v in c.items() if k.startswith('cfg.')}
    if ccfg.get('sigma', -1.0) is not None and float(ccfg.get('sigma', -1.0)) <= 0:
        ccfg['sigma'] = None
    malicious = [int(x) for x in str(c.get('malicious', '')).split(',') if x.strip() != '']
    return ccfg, {'data_dir': c['data_dir'], 'seed': int(c['seed']), 'threads': int(c.get('threads', 1)),
                  'diag_dir': c.get('diag_dir') or None,
                  'malicious': malicious, 'attack_type': c.get('attack_type') or None,
                  'server_round': int(c.get('server-round', 1))}


def _numeric(metrics):
    out = {}
    for k, v in metrics.items():
        if isinstance(v, bool):
            out[k] = int(v)
        elif isinstance(v, (int, np.integer)):
            out[k] = int(v)
        elif isinstance(v, (float, np.floating)) and np.isfinite(v):
            out[k] = float(v)
    return out


def client_train(msg: Message, context: Context) -> Message:
    ccfg, rt = _settings(msg.content['config'])
    torch.set_num_threads(rt['threads'])
    pid = int(context.node_config['partition-id'])
    state = dict(context.state['dp']) if 'dp' in context.state else None
    if state and ccfg.get('private', True) and ccfg.get('sigma') is None:
        ccfg = dict(ccfg, sigma=float(state['sigma']))          # solved once in round 1, then reused
    bank = _bank(rt['data_dir'], pid)
    client = BankClient(pid, bank, ccfg, seed=rt['seed'],
                        malicious=rt['attack_type'] if pid in rt['malicious'] else None)
    client.load_dp_state(state)
    arrays, n, metrics = client.fit(msg.content['arrays'].to_numpy_ndarrays(), rt['server_round'])
    client.write_diagnostics(rt['diag_dir'])                 # stays bank-side; never in the reply
    if client.private:
        context.state['dp'] = ConfigRecord(client.dp_state())
    reply = _numeric(metrics)
    reply.update({'num-examples': int(n), 'partition-id': pid, 'q': float(opacus_sample_rate(n, ccfg['batch_size']))})
    c = dict(msg.content['config'])
    if int(c.get('secagg.on', 0)):
        arrays, clipped = _secure_upload(c, context, pid, n, arrays, rt)
        reply['secagg-clipped'] = int(clipped)
    return Message(content=RecordDict({'arrays': ArrayRecord(arrays), 'metrics': MetricRecord(reply)}),
                   reply_to=msg)


def _secure_upload(c, context, pid, n, arrays, rt):
    """Scale by n/N, encode, and add this bank's pairwise masks. Returns ([masked uint32 vector], clipped count).
    With audit on, the unmasked scaled vector is written to the bank's own diagnostics folder (never sent)."""
    if 'secagg' not in context.state:
        raise RuntimeError(f'bank {pid}: secure aggregation was requested before key setup')
    keys = {int(k.rsplit('.', 1)[1]): v for k, v in c.items() if k.startswith('secagg.pub.')}
    vec, _ = sa.flatten(arrays)
    scaled = vec * (float(n) / float(c['secagg.n_total']))
    codes, clipped = sa.encode(scaled, clip=float(c['secagg.clip']), level_bits=int(c['secagg.level_bits']))
    st = dict(context.state['secagg'])
    if c.get('secagg.kem', 'x25519') == 'hybrid':
        secrets = {j: st.get(f'pair.{j}') for j in keys if j != pid}
        if any(v is None for v in secrets.values()):
            raise RuntimeError(f'bank {pid}: hybrid key setup did not complete for every pair')
        masked = sa.mask_with_secrets(codes, pid, secrets, c['secagg.nonce'], rt['server_round'], n_banks=len(keys))
    else:
        masked = sa.mask(codes, pid, keys, st['private'], c['secagg.nonce'], rt['server_round'])
    if int(c.get('secagg.audit', 0)) and rt['diag_dir']:
        d = os.path.join(rt['diag_dir'], 'secagg_audit')
        os.makedirs(d, exist_ok=True)
        np.save(os.path.join(d, f"bank_{pid}_r{rt['server_round']:02d}.npy"), scaled)
    return [masked], clipped


def client_query(msg: Message, context: Context) -> Message:
    """Secure-aggregation key setup. Private keys and pair secrets stay in this node's state.

    'secagg-setup': make an X25519 key pair (and, with kem='hybrid', an ML-KEM-768 key pair); reply with the
        public key(s) and the bank's training-row count (already public accounting metadata).
    'secagg-encap' (hybrid): for every bank j above this one, encapsulate to j's ML-KEM key, keep the hybrid
        pair secret, reply with the ciphertext and a key-confirmation tag.
    'secagg-decap' (hybrid): decapsulate each ciphertext from a bank below this one, keep the hybrid pair
        secret, reply with a key-confirmation tag."""
    c = dict(msg.content['config'])
    action = c.get('action')
    pid = int(context.node_config['partition-id'])
    if action == 'secagg-setup':
        private, public = sa.new_keypair()
        state, out = {'private': private}, {'partition-id': pid, 'public-key': public}
        if c.get('kem', 'x25519') == 'hybrid':
            dk, ek = sa.new_kem_keypair()
            state.update({'kem-private': dk, 'public': public})
            out['kem-public'] = ek
        context.state['secagg'] = ConfigRecord(state)
        out['n-train'] = int(len(_bank(c['data_dir'], pid)['train'][1]))
        return Message(content=RecordDict({'config': ConfigRecord(out)}), reply_to=msg)
    if action not in ('secagg-encap', 'secagg-decap'):
        raise ValueError(f"unknown query action {action!r}")
    if 'secagg' not in context.state or 'kem-private' not in dict(context.state['secagg']):
        raise RuntimeError(f'bank {pid}: hybrid key exchange before key setup')
    st = dict(context.state['secagg'])
    pubs = {int(k[4:]): v for k, v in c.items() if k.startswith('pub.')}
    eks = {int(k[3:]): v for k, v in c.items() if k.startswith('ek.')}
    out = {'partition-id': pid}
    if action == 'secagg-encap':
        for j in sorted(pubs):
            if j <= pid:
                continue
            kem_secret, ct = sa.encapsulate(eks[j])
            secret = sa.hybrid_secret(kem_secret, st['private'], pubs[j], pid, j, st['public'], pubs[j], eks[j], ct)
            st[f'pair.{j}'] = secret
            out[f'ct.{j}'], out[f'tag.{j}'] = ct, sa.confirmation_tag(secret, pid, j)
    else:
        for k, ct in c.items():
            if not k.startswith('ct.'):
                continue
            i = int(k[3:])
            kem_secret = sa.decapsulate(st['kem-private'], ct)
            secret = sa.hybrid_secret(kem_secret, st['private'], pubs[i], i, pid, pubs[i], st['public'], eks[pid], ct)
            st[f'pair.{i}'] = secret
            out[f'tag.{i}'] = sa.confirmation_tag(secret, i, pid)
    context.state['secagg'] = ConfigRecord(st)
    return Message(content=RecordDict({'config': ConfigRecord(out)}), reply_to=msg)


def client_evaluate(msg: Message, context: Context) -> Message:
    ccfg, rt = _settings(msg.content['config'])
    torch.set_num_threads(rt['threads'])
    pid = int(context.node_config['partition-id'])
    bank = _bank(rt['data_dir'], pid)
    X, y = bank['validation']
    model = build_model(ccfg, X.shape[1], msg.content['arrays'].to_numpy_ndarrays())
    m = evaluate_model(model, X, y, tau=0.5)
    # Monitoring only: two threshold-free scores (no class counts). These are un-noised statistics of
    # the validation fold and are listed as unaccounted in the privacy ledger; a deployment would
    # disable federated evaluation (federated_eval=False) or release them with noise.
    reply = {'num-examples': int(len(y)), 'partition-id': pid,
             'auc-pr': float(m['auc_pr']) if m['auc_pr'] is not None else -1.0,
             'auc-roc': float(m['auc_roc']) if m['auc_roc'] is not None else -1.0}
    return Message(content=RecordDict({'metrics': MetricRecord(reply)}), reply_to=msg)


client_app = ClientApp()
client_app.train()(client_train)
client_app.evaluate()(client_evaluate)
client_app.query()(client_query)


# --------------------------------------------------------------------------- server side

def client_record(cfg, seed, threads=1, diag_dir=None):
    """Flat ConfigRecord payload carrying one arm's client settings (no None values allowed)."""
    rec = {'data_dir': os.path.abspath(cfg['data']['processed_dir']), 'seed': int(seed), 'threads': int(threads),
           'diag_dir': os.path.abspath(diag_dir) if diag_dir else '',
           'malicious': ','.join(str(int(i)) for i in (cfg['attack'].get('malicious_clients') or [])),
           'attack_type': cfg['attack'].get('type') or '', 'project_root': PROJECT_ROOT}
    for k, v in client_cfg(cfg).items():
        if v is None:
            v = -1.0 if k in ('sigma', 'target_epsilon') else ''
        rec[f'cfg.{k}'] = v
    return rec


class FraudStrategy(FedAvg):
    """FedAvg message plumbing + the project's aggregation rules and run recording."""

    def __init__(self, cfg, seed, threads=1, federated_eval=True, diag_dir=None):
        n = int(cfg['fl']['n_clients'])
        super().__init__(fraction_train=1.0, fraction_evaluate=1.0 if federated_eval else 0.0,
                         min_train_nodes=n, min_evaluate_nodes=n if federated_eval else 0,
                         min_available_nodes=n)
        self.cfg, self.n = cfg, n
        self.payload = client_record(cfg, seed, threads, diag_dir)
        fl = cfg['fl']
        self.rule = fl['weighting']
        self.eps_u = float(client_cfg(cfg)['eps_uncertainty'])
        self.agg_kwargs = {'u_floor': fl['u_floor'], 'clip_lo': fl['clip_lo'], 'clip_hi': fl['clip_hi'],
                           'trim_ratio': fl['trim_ratio']}
        self.ema = EMATracker()
        self.round_train, self.round_fed_eval, self.t_round = {}, [], time.time()
        self.secagg, self.shapes, self.key_setup_info = None, None, None

    def enable_secure_aggregation(self, public_keys, n_train, audit_dir=None, kem='x25519'):
        """Switch to secure aggregation: the server will receive only masked uploads."""
        if kem not in sa.KEMS:
            raise ValueError(f'unknown key agreement {kem!r}; expected one of {sa.KEMS}')
        if self.rule != 'size' or self.eps_u > 0:
            raise ValueError('secure aggregation supports size-weighted averaging only (no uncertainty weighting, '
                             'median or trimmed mean: those need each bank\'s update or statistic)')
        if self.cfg['attack'].get('type'):
            raise ValueError('secure aggregation is not combined with the malicious-bank studies')
        if sorted(public_keys) != list(range(self.n)):
            raise RuntimeError(f'key setup reached banks {sorted(public_keys)}, expected {self.n}')
        nonce = os.urandom(32)
        self.secagg = {'n_train': dict(n_train), 'n_total': int(sum(n_train.values())), 'audit_dir': audit_dir}
        self.payload.update({'secagg.on': 1, 'secagg.nonce': nonce, 'secagg.n_total': self.secagg['n_total'],
                             'secagg.clip': float(sa.CLIP), 'secagg.level_bits': int(sa.LEVEL_BITS),
                             'secagg.audit': int(audit_dir is not None), 'secagg.kem': kem})
        for pid, pub in public_keys.items():
            self.payload[f'secagg.pub.{pid}'] = pub

    def summary(self):
        logging.getLogger('flwr').debug('FraudStrategy rule=%s eps_u=%s', self.rule, self.eps_u)

    def configure_train(self, server_round, arrays, config, grid):
        self.t_round = time.time()
        self.shapes = [a.shape for a in arrays.to_numpy_ndarrays()]
        return super().configure_train(server_round, arrays, ConfigRecord(dict(self.payload)), grid)

    def configure_evaluate(self, server_round, arrays, config, grid):
        return super().configure_evaluate(server_round, arrays, ConfigRecord(dict(self.payload)), grid)

    def aggregate_train(self, server_round, replies):
        valid, failed = self._check_and_log_replies(replies, is_train=True)
        if failed or len(valid) < self.n:
            reasons = '; '.join(str(m.error.reason) for m in failed)
            raise RuntimeError(f'round {server_round}: {len(valid)}/{self.n} banks replied ({reasons})')
        contents = sorted((m.content for m in valid), key=lambda c: int(c['metrics']['partition-id']))
        mets = [dict(c['metrics']) for c in contents]
        n_list = [int(m['num-examples']) for m in mets]
        secure_info = None
        if self.secagg:
            # The server holds only masked uploads; the pairwise masks cancel in the sum.
            if n_list != [self.secagg['n_train'][int(m['partition-id'])] for m in mets]:
                raise RuntimeError(f'round {server_round}: training-row counts differ from those given at key setup')
            masked = [c['arrays'].to_numpy_ndarrays()[0] for c in contents]
            new = sa.secure_weighted_average(masked, self.shapes)
            weights = [n / self.secagg['n_total'] for n in n_list]
            secure_info = {'bytes_per_upload': int(masked[0].nbytes), 'dtype': str(masked[0].dtype),
                           'clipped_values': int(sum(int(m.get('secagg-clipped', 0)) for m in mets)),
                           'error_bound': float(sa.error_bound(len(masked)))}
            if self.secagg['audit_dir']:
                os.makedirs(self.secagg['audit_dir'], exist_ok=True)
                flat, _ = sa.flatten(new)
                np.save(os.path.join(self.secagg['audit_dir'], f'server_r{server_round:02d}.npy'), flat)
        else:
            arrays = [c['arrays'].to_numpy_ndarrays() for c in contents]
            u_list = [float(m['uncertainty']) for m in mets] if self.eps_u > 0 else None
            new, weights = aggregate(self.rule, arrays, n_list, u_list, **self.agg_kwargs)
        self.ema.update(new)
        clients = []
        for m in mets:
            row = {k.replace('-', '_'): v for k, v in m.items() if k not in ('num-examples',)}
            row['client'] = int(m['partition-id'])
            row['n_train'] = int(m['num-examples'])
            clients.append(row)
        eps = [float(m.get('epsilon', 0.0)) for m in mets]
        self.round_train = {'clients': clients, 'n_list': n_list,
                            'weights': None if weights is None else [float(w) for w in weights],
                            'epsilon_max': float(max(eps)), 'epsilon_mean': float(np.mean(eps)),
                            'secure_aggregation': secure_info}
        return ArrayRecord(new), MetricRecord({'epsilon-max': float(max(eps))})

    def aggregate_evaluate(self, server_round, replies):
        valid, _ = self._check_and_log_replies(replies, is_train=False)
        rows = sorted((dict(m.content['metrics']) for m in valid), key=lambda r: int(r['partition-id']))
        self.round_fed_eval = [{'client': int(r['partition-id']), 'n': int(r['num-examples']),
                                'auc_pr': float(r['auc-pr']), 'auc_roc': float(r['auc-roc'])} for r in rows]
        if not rows:
            return None
        w = np.array([r['num-examples'] for r in rows], dtype=float)
        return MetricRecord({'auc-pr': float(np.dot(w, [r['auc-pr'] for r in rows]) / w.sum())})


def hybrid_key_exchange(send, public_keys, kem_keys):
    """Rounds 2 and 3 of hybrid key setup, and the key-confirmation check.

    send({bank id: config dict}) -> {bank id: reply config dict}. Raises RuntimeError if any pair is missing or
    the two confirmation tags of a pair differ (a corrupted or substituted ciphertext). Returns traffic counts."""
    base = {f'pub.{k}': v for k, v in public_keys.items()}
    base.update({f'ek.{k}': v for k, v in kem_keys.items()})
    banks = sorted(public_keys)
    r2 = send({k: dict(base, action='secagg-encap') for k in banks})
    cts, tags = {}, {}
    for i, c in r2.items():
        for key, v in c.items():
            if key.startswith('ct.'):
                cts[(i, int(key[3:]))] = v
            elif key.startswith('tag.'):
                tags[(i, int(key[4:]))] = v
    pairs = [(i, j) for i in banks for j in banks if i < j]
    if sorted(cts) != pairs:
        raise RuntimeError(f'hybrid key setup: ciphertexts for {sorted(cts)}, expected {pairs}')
    r3 = send({j: dict(base, action='secagg-decap', **{f'ct.{i}': cts[(i, j)] for i in banks if i < j}) for j in banks})
    confirmed = 0
    for j, c in r3.items():
        for key, v in c.items():
            if key.startswith('tag.'):
                i = int(key[4:])
                if not hmac.compare_digest(bytes(v), bytes(tags[(i, j)])):
                    raise RuntimeError(f'hybrid key setup: key confirmation failed for banks {i} and {j}')
                confirmed += 1
    if confirmed != len(pairs):
        raise RuntimeError(f'hybrid key setup: {confirmed} of {len(pairs)} pairs confirmed')
    return {'pairs_confirmed': confirmed, 'kem_public_key_bytes': int(sum(len(v) for v in kem_keys.values())),
            'ciphertext_bytes': int(sum(len(v) for v in cts.values())),
            'confirmation_tag_bytes': int(2 * sum(len(v) for v in tags.values()))}


def secure_key_setup(grid: Grid, strategy, n, data_dir, timeout=600, kem='x25519'):
    """Key setup. X25519: one query round, every bank returns its public key and the server keeps the relay.
    Hybrid: that round also collects ML-KEM keys, then hybrid_key_exchange runs rounds 2 and 3."""
    t0 = time.time()
    node_ids = list(grid.get_node_ids())
    while len(node_ids) < n and time.time() - t0 < timeout:
        time.sleep(1)
        node_ids = list(grid.get_node_ids())
    def ask(configs_by_node):
        msgs = [Message(content=RecordDict({'config': ConfigRecord(cfg_)}), dst_node_id=nid, message_type='query')
                for nid, cfg_ in configs_by_node.items()]
        replies = list(grid.send_and_receive(msgs, timeout=timeout))
        bad = [r for r in replies if r.has_error()]
        if bad or len(replies) != len(msgs):
            raise RuntimeError(f'secure key setup: {len(replies)} replies, {len(bad)} errors '
                               f'({"; ".join(str(r.error.reason) for r in bad)})')
        return replies

    replies = ask({nid: {'action': 'secagg-setup', 'data_dir': data_dir, 'kem': kem} for nid in node_ids})
    if len(replies) != n:
        raise RuntimeError(f'secure key setup: {len(replies)} replies, expected {n}')
    pubs, ns, eks, node_of = {}, {}, {}, {}
    for r in replies:
        c = dict(r.content['config'])
        pid = int(c['partition-id'])
        pubs[pid], ns[pid], node_of[pid] = c['public-key'], int(c['n-train']), r.metadata.src_node_id
        if kem == 'hybrid':
            eks[pid] = c['kem-public']
    info = {'kem': kem, 'x25519_public_key_bytes': int(sum(len(v) for v in pubs.values()))}
    if kem == 'hybrid':
        def send(by_bank):
            out = ask({node_of[pid]: cfg_ for pid, cfg_ in by_bank.items()})
            return {int(dict(r.content['config'])['partition-id']): dict(r.content['config']) for r in out}
        info.update(hybrid_key_exchange(send, pubs, eks))
    strategy.key_setup_info = info
    return pubs, ns, time.time() - t0


def run_server(grid: Grid, cfg, seed, run_dir, threads=1, log=print, federated_eval=True,
               secure_agg=False, audit=False, score_holdout=True):
    """ServerApp body: drive the strategy, record history, write the final artefacts.

    secure_agg: aggregate with pairwise-masked uploads (src/federated/secure_aggregation.py). True uses X25519
           key agreement; 'hybrid' adds ML-KEM-768 (post-quantum) with key confirmation.
    audit: with secure_agg, banks keep their unmasked scaled update in their own diagnostics folder and the
           server stores its decoded aggregate, so the two can be compared offline.
    score_holdout=False: never load or score the chronological hold-out, and score no bank's test fold;
           the run is finalised from the pooled validation folds only."""
    cfg = merge_cfg(cfg)
    fl = cfg['fl']
    os.makedirs(run_dir, exist_ok=True)
    set_seed(seed)
    ev = EvalData(cfg['data']['processed_dir'], fl['n_clients'], holdout=None if score_holdout else False)
    initial = state_to_numpy(build_model(cfg, ev.input_dim))      # seeded initialisation
    strategy = FraudStrategy(cfg, seed, threads=threads, federated_eval=federated_eval,
                             diag_dir=os.path.join(run_dir, 'bank_diagnostics'))
    history = []
    engine_info = {'engine': 'flower', 'flower_version': flwr.__version__,
                   'api': 'Message API (ServerApp/ClientApp, flwr.serverapp.strategy.FedAvg subclass)'}
    t_start = time.time()
    if secure_agg:
        kem = 'hybrid' if secure_agg == 'hybrid' else 'x25519'
        pubs, ns, setup_s = secure_key_setup(grid, strategy, int(fl['n_clients']), strategy.payload['data_dir'], kem=kem)
        strategy.enable_secure_aggregation(pubs, ns, os.path.join(run_dir, 'secagg_audit') if audit else None, kem=kem)
        engine_info['secure_aggregation'] = {'enabled': True, 'key_setup_seconds': setup_s, 'clip': sa.CLIP,
                                             'level_bits': sa.LEVEL_BITS, 'modulus_bits': sa.MOD_BITS,
                                             'audit': bool(audit), 'key_setup': strategy.key_setup_info}
        log(f"[{cfg['name']} seed {seed}] secure aggregation: keys exchanged with {len(pubs)} banks in {setup_s:.1f}s")
    log(f"[{cfg['name']} seed {seed}] Flower {flwr.__version__}: {fl['n_clients']} SuperNodes, {fl['n_rounds']} rounds, "
        f"rule={fl['weighting']} lambda={cfg['dp']['lambda_adapt']} model={cfg.get('model', 'fraud_mlp')} "
        f"dim={ev.input_dim} data={cfg['data']['processed_dir']}")

    def evaluate_fn(server_round, arrays_record):
        arrays = arrays_record.to_numpy_ndarrays()
        g = validation_metrics(cfg, ev, arrays)
        if server_round == 0:
            history.append({'round': 0, 'global': g, 'epsilon_max': 0.0, 'epsilon_mean': 0.0,
                            'initial_sha256': arrays_sha256(arrays)})
            return MetricRecord({'auc-pr': float(g['auc_pr'])})
        tr = strategy.round_train
        ema_ap = {str(b): float(validation_metrics(cfg, ev, strategy.ema.arrays(b, arrays))['auc_pr'])
                  for b in strategy.ema.betas}
        n_list = np.asarray(tr['n_list'], dtype=float)
        rec = {'round': server_round, 'global': g, 'clients': tr['clients'], 'weights': tr['weights'],
               'size_weights': [float(x) for x in n_list / n_list.sum()],
               'epsilon_max': tr['epsilon_max'], 'epsilon_mean': tr['epsilon_mean'],
               'epsilon_uncertainty_total': server_round * strategy.eps_u,
               'federated_eval': strategy.round_fed_eval, 'ema_validation_auc_pr': ema_ap,
               'seconds': time.time() - strategy.t_round, 'secure_aggregation': tr.get('secure_aggregation')}
        history.append(rec)
        save_json({'config': cfg, 'seed': seed, **engine_info, 'history': history},
                  os.path.join(run_dir, 'history.json'))
        wtxt = '' if tr['weights'] is None else ' w=' + '/'.join(f'{w:.2f}' for w in tr['weights'])
        log(f"  r{server_round:02d} val AUC-PR={g['auc_pr']:.4f} AUC-ROC={g['auc_roc']:.4f} "
            f"eps_max={tr['epsilon_max']:.3f}{wtxt} ({rec['seconds']:.0f}s)")
        return MetricRecord({'auc-pr': float(g['auc_pr'])})

    result = strategy.start(grid=grid, initial_arrays=ArrayRecord(initial), num_rounds=int(fl['n_rounds']),
                            evaluate_fn=evaluate_fn)
    final_arrays = result.arrays.to_numpy_ndarrays()
    last = history[-1]['clients']
    per_client = [{'client': c['client'], 'n_train': c['n_train'], 'batch': fl['batch_size'],
                   'q': c.get('q'), 'sigma': c.get('sigma'), 'steps': c.get('steps'),
                   'epsilon': c.get('epsilon') if cfg['dp']['private'] else float('inf'),
                   'delta': cfg['dp']['delta']} for c in last]
    finish = finalize_run if score_holdout else finalize_run_validation_only
    return finish(run_dir, cfg, seed, history, per_client, final_arrays, ev, ema=strategy.ema,
                  engine='flower', extra=engine_info, t_start=t_start, log=log, federated_eval=federated_eval)


def make_server_app(cfg, seed, run_dir, threads=1, log=print, federated_eval=True, secure_agg=False, audit=False,
                    score_holdout=True):
    app = ServerApp()

    @app.main()
    def main(grid: Grid, context: Context) -> None:
        run_server(grid, cfg, seed, run_dir, threads=threads, log=log, federated_eval=federated_eval,
                   secure_agg=secure_agg, audit=audit, score_holdout=score_holdout)

    return app


def backend_config(actors=3):
    return {'client_resources': {'num_cpus': 1, 'num_gpus': 0.0},
            'init_args': {'num_cpus': int(actors), 'num_gpus': 0, 'include_dashboard': False,
                          'logging_level': logging.ERROR, 'object_store_memory': 200 * 1024 * 1024}}


def run_flower(cfg, seed, out_dir, actors=3, threads=1, log=print, federated_eval=True, secure_agg=False,
               audit=False, score_holdout=True):
    """Run one arm/seed through Flower's simulation engine (Ray backend). Returns summary.json."""
    from flwr.simulation import run_simulation
    cfg = merge_cfg(cfg)
    run_dir = os.path.join(out_dir, cfg['name'], f'seed_{seed}')
    os.makedirs(run_dir, exist_ok=True)
    summary_path = os.path.join(run_dir, 'summary.json')
    if os.path.exists(summary_path):
        os.remove(summary_path)
    # Ray workers inherit this and can import ``src`` to unpickle the ClientApp handlers.
    os.environ['PYTHONPATH'] = PROJECT_ROOT + os.pathsep + os.environ.get('PYTHONPATH', '')
    os.environ.setdefault('RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO', '0')
    if PROJECT_ROOT not in sys.path:
        sys.path.insert(0, PROJECT_ROOT)
    run_simulation(server_app=make_server_app(cfg, seed, run_dir, threads, log, federated_eval, secure_agg, audit,
                                              score_holdout),
                   client_app=client_app, num_supernodes=int(cfg['fl']['n_clients']),
                   backend_config=backend_config(actors))
    if not os.path.exists(summary_path):
        raise RuntimeError(f'Flower run {cfg["name"]} seed {seed} ended without a summary - see the log')
    return load_json(summary_path)


# --------------------------------------------------------------------------- `flwr run` entry point

def cfg_from_run_config(rc):
    """Build an arm configuration from a Flower run-config (pyproject [tool.flwr.app.config] + --run-config)."""
    import yaml
    root = rc.get('project-root') or PROJECT_ROOT
    path = rc.get('config', 'experiments/configs/full_system.yaml')
    path = path if os.path.isabs(path) else os.path.join(root, path)
    with open(path) as f:
        cfg = merge_cfg(yaml.safe_load(f))
    if rc.get('num-server-rounds'):
        cfg['fl']['n_rounds'] = int(rc['num-server-rounds'])
    data_dir = rc.get('data-dir') or cfg['data']['processed_dir']
    cfg['data']['processed_dir'] = data_dir if os.path.isabs(data_dir) else os.path.join(root, data_dir)
    return cfg, int(rc.get('seed', 0)), root


flwr_server_app = ServerApp()


@flwr_server_app.main()
def _flwr_main(grid: Grid, context: Context) -> None:
    cfg, seed, root = cfg_from_run_config(dict(context.run_config))
    out = context.run_config.get('out-dir') or os.path.join(root, 'results', 'final', 'flower_cli')
    out = out if os.path.isabs(out) else os.path.join(root, out)
    run_server(grid, cfg, seed, os.path.join(out, cfg['name'], f'seed_{seed}'))
