#!/usr/bin/env python3
"""Launch existing Lombardi Flower local-simulation, without any server monitor.

Reads only original run config and the SA-Joint V13 standalone adapter.
No custom simulator, no server hooks, no evaluation data invented.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

LEVELS=(0,25,50,75,100)

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def verify(repo):
    if not (repo/'SA_JOINT_V13_STANDALONE_MANIFEST.json').exists():
        raise ValueError('SA-Joint standalone not installed: see INSTALLA.py in this ZIP')
    manifest=json.loads((repo/'SA_JOINT_V13_STANDALONE_MANIFEST.json').read_text(encoding='utf-8'))
    if manifest.get('version')!='SA_JOINT_V13_LOMBARDI_PROXY_STANDALONE':
        raise ValueError('The installed method is not SA-Joint')
    # Verify both original server/task and installed attack modules byte-for-byte.
    fingerprints={**manifest.get('after_sha256', {}),
                  **manifest.get('added_sha256', {})}
    for name,expected in fingerprints.items():
        # The TOML may contain Flower 1.43's migrated federation config and the
        # PyTorch CPU index. This runner is the *only* hand-edited script, so its
        # original manifest digest is intentionally not enforced here.
        # All model, server, client and SA-Joint modules remain hash-checked.
        if name in ('pyproject.toml', 'ESEGUI_TEST.py'):
            continue
        file=repo/name
        if not file.is_file() or digest(file)!=expected:
            raise ValueError(f'Integrity mismatch: {name}; do not launch simulation')
    server=(repo/'LSTMfederated/server_app.py').read_text(encoding='utf-8')
    if 'THESIS-LIVE-V3' in server or 'THESIS-LIVE-V3.4-MONITOR' in server:
        raise ValueError('A LIVE monitor was inserted into server_app.py: restore original server first')
    if (repo/'LSTMfederated/thesis_live_monitor.py').is_file():
        raise ValueError('LIVE monitor module found: do not mix patch generations')
    doc=tomllib.loads((repo/'pyproject.toml').read_text(encoding='utf-8'))
    app=doc['tool']['flwr']['app']
    cfg=app['config']; federation=doc['tool']['flwr'].get('federations')
    if app['components'].get('serverapp')!='LSTMfederated.server_app:app' or app['components'].get('clientapp')!='LSTMfederated.client_app:app':
        raise ValueError('Flower components no longer point to Lombardi application')
    # Flower >=1.43 can migrate the federation connection settings out of
    # pyproject.toml. This runner always sets 5 supernodes explicitly on CLI.
    if federation is not None:
        simulation=federation.get('local-simulation', {})
        configured_nodes=simulation.get('options', {}).get('num-supernodes')
        if configured_nodes is not None and int(configured_nodes)!=5:
            raise ValueError('Flower local-simulation does not have 5 clients')
    if int(cfg['local-epochs'])!=1 or str(cfg['malicious-ids'])!='4':
        raise ValueError('Unexpected local-epochs or malicious-ids configuration')
    if manifest.get('selected_defense')!='DistanceBasedDefenseStrategy' or manifest.get('attacker_id')!=4:
        raise ValueError('SA-Joint manifest does not describe this experiment')
    for name in ('thesis-active','thesis-visibility','thesis-seed','thesis-warmup','thesis-root','thesis-tag'):
        if name not in cfg:
            raise ValueError(f'Missing attack config: {name}')
    # Compare current TOML to the original repo-level experiment config, allowing
    # only V2's known thesis keys and original federation restoration.
    baseline_path=repo/'.sa_joint_v13_standalone_backup/pyproject.toml'
    if baseline_path.is_file():
        baseline=tomllib.loads(baseline_path.read_text(encoding='utf-8'))
        current_restricted=json.loads(json.dumps(doc))
        baseline_restricted=json.loads(json.dumps(baseline))
        current_restricted['tool']['flwr'].pop('federations', None)
        baseline_restricted['tool']['flwr'].pop('federations', None)
        # Flower/uv's CPU-only PyTorch index affects dependency resolution,
        # not the scientific experiment. Only this exact index is allowed.
        uv_config=current_restricted['tool'].pop('uv', None)
        allowed_uv={
            'sources': {'torch': {'index': 'pytorch-cpu'}},
            'index': [{'name': 'pytorch-cpu',
                       'url': 'https://download.pytorch.org/whl/cpu',
                       'explicit': True}],
        }
        if uv_config is not None and uv_config!=allowed_uv:
            raise ValueError('Unexpected [tool.uv] settings; only the official PyTorch CPU index is supported')
        baseline_restricted['tool']['flwr']['app']['config']['malicious-ids']='4'
        for key in ('thesis-active','thesis-visibility','thesis-seed',
                    'thesis-warmup','thesis-root','thesis-tag'):
            current_restricted['tool']['flwr']['app']['config'].pop(key,None)
        if current_restricted!=baseline_restricted:
            raise ValueError('pyproject has drift beyond the thesis keys and Flower federation; review it first')
    return manifest

def run_one(command,repo,log,show):
    env=os.environ.copy();env['PYTHONUNBUFFERED']='1'
    with log.open('w',encoding='utf-8') as output:
        if show:
            with subprocess.Popen(command,cwd=repo,env=env,stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',bufsize=1) as proc:
                for line in proc.stdout:
                    print(line,end='',flush=True)
                    output.write(line)
                return proc.wait()
        return subprocess.run(command,cwd=repo,env=env,stdout=output,
                              stderr=subprocess.STDOUT).returncode

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=Path('.'))
    p.add_argument('--only',type=int,choices=LEVELS)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--rounds',type=int,default=20)
    p.add_argument('--warmup',type=int,default=5)
    p.add_argument('--tag-prefix',default='lombardi_sa')
    p.add_argument('--no-clean',action='store_true')
    p.add_argument('--show-flower',action='store_true',help='Stream unmodified Flower stdout to screen')
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    repo=args.repo.expanduser().resolve()
    if args.seed<0 or args.rounds<2 or not 0<=args.warmup<args.rounds or not re.fullmatch('[A-Za-z0-9_-]{1,50}',args.tag_prefix):
        p.error('Invalid seed/rounds/warmup/tag-prefix')
    try: verify(repo)
    except Exception as e: p.error(str(e))
    if not args.dry_run and shutil.which('flwr') is None:
        p.error('flwr command unavailable; activate your Flower virtualenv')
    jobs=([('clean',0)] if not args.no_clean else []) + [('attack', v) for v in ([args.only] if args.only is not None else LEVELS)]
    out=repo/'xfed_outputs'
    for kind,vis in jobs:
        attack=kind=='attack'
        tag=f'{args.tag_prefix}_sa_joint_{kind}_{vis}_s{args.seed}'
        runconf=(f'num-server-rounds={args.rounds} local-epochs=1 malicious-ids="4" '
                 f'thesis-active={str(attack).lower()} thesis-visibility={vis} '
                 f'thesis-seed={args.seed} thesis-warmup={args.warmup} '
                 f'thesis-tag="{tag}" thesis-root="{out.resolve()}"')
        command=['flwr','run','.','local-simulation','--stream','--federation-config',
                 'num-supernodes=5 client-resources-num-cpus=1 client-resources-num-gpus=0',
                 '--run-config',runconf]
        print('\n',tag,'\n',shlex.join(command),flush=True)
        if args.dry_run: continue
        out.mkdir(exist_ok=True)
        log=out/f'{tag}_console.log'
        meta=out/f'{tag}_run.json'
        if any(f.exists() for f in (log,meta,out/f'{tag}_visibility.csv')):
            p.error('Existing output; choose a new --tag-prefix: '+tag)
        meta.write_text(json.dumps({'tag':tag,'method':'sa-joint','kind':kind,'visibility_pct':vis,
                                   'seed':args.seed,'command':command,'status':'running'},indent=2),encoding='utf-8')
        result=run_one(command,repo,log,args.show_flower)
        result_meta=json.loads(meta.read_text())
        # With Flower 1.43, `flwr run --stream` may exit with status 0 even
        # though the SuperLink-side simulation has raised an exception.
        console=log.read_text(encoding='utf-8',errors='replace')
        failure_markers=(
            'Simulation raised an exception',
            'Runtime installation of app dependencies failed',
            'Exit Code: 608',
            'Traceback (most recent call last)',
        )
        failure_marker=next((marker for marker in failure_markers if marker in console),None)
        failed=(result!=0 or failure_marker is not None)
        result_meta['status']='failed' if failed else 'completed'
        if failure_marker:
            result_meta['failure_marker']=failure_marker
        result_meta['returncode']=result
        result_meta['evaluation_csv_available']=(out/f'{tag}_eval.csv').exists()
        result_meta['attacker_log_available']=(out/f'{tag}_visibility.csv').exists()
        meta.write_text(json.dumps(result_meta,indent=2),encoding='utf-8')
        if failed:
            p.error(f'Flower simulation failed (exit {result}, marker={failure_marker!r}). See {log}')
        if attack:
            vislog=out/f'{tag}_visibility.csv'
            if not vislog.is_file():
                result_meta['status']='failed'
                result_meta['failure_marker']='Missing attack visibility log'
                meta.write_text(json.dumps(result_meta,indent=2),encoding='utf-8')
                p.error('Missing attack log: '+str(vislog))
            with vislog.open(newline='',encoding='utf-8') as f:
                rows=list(csv.DictReader(f))
            if [int(x['round']) for x in rows]!=list(range(1,args.rounds+1)):
                p.error('Attack log has missing rounds')
            peers=tuple(int(x) for x in rows[-1]['observed_ids'].split(';') if x)
            for row in rows[args.warmup:]:
                actual=tuple(int(x) for x in row['observed_ids'].split(';') if x)
                if int(row['attack_active'])!=1 or float(row['injected_norm'])<=1e-9:
                    p.error(f'Nonpoisoned attack round: {row["round"]}')
                if actual!=peers or len(actual)!=vis//25:
                    p.error(f'Observation client set not fixed at round {row["round"]}')
                if vis>0 and int(row['source_round'])!=int(row['round'])-1:
                    p.error('Future or stale observation detected')
        print('COMPLETED:',tag,'(MSE comes only from original Flower evaluation/logs)',flush=True)
    print('Done. Console logs and attacker diagnostics in',out)

if __name__=='__main__':main()
