#!/usr/bin/env python3
"""Launch existing Lombardi Flower local-simulation, without any server monitor.

Reads only original run config and the SA-Joint V13 standalone adapter.
No custom simulator, no server hooks, no evaluation data invented.
"""
from __future__ import annotations
import argparse
import csv
import math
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
TELEMETRY_RUNTIME_SHA256='8dcfa1fe62994e298ff4b37e36bdd1729454708ffd78e39227eb6eb40fb5187c'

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
        # This exact, telemetry-only runtime revision is also permitted.
        # Every other protected model/defense/source file remains SHA-checked.
        if name == 'LSTMfederated/thesis_runtime.py' and digest(repo/name) == TELEMETRY_RUNTIME_SHA256:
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


# ----------------- Post-run extraction: NO server/client data fed back -----------------
# These functions only interpret Flower's original text output after the run.
import ast

V13_OLD_FIELDS=(
    'round',
    'visibility_pct_requested',
    'visibility_k_requested',
    'visibility_k_actual',
    'source_round',
    'observed_ids',
    'attack_active',
    'alpha',
    'proxy_pass_rate',
    'proxy_safe',
    'injected_norm',
    'loss_direction',
    'proxy_margin_p10',
    'robust_no_safe',
    'predicted_local_mse_gain',
    'surrogate_reference_mse',
    'surrogate_candidate_mse',
    'candidate_evaluations',
    'sa_attack_attempted',
    'sa_best_effort',
    'sa_power_fraction',
    'sa_proxy_honest_clients',
    'sa_proxy_total_clients',
    'sa_attacker_nominal_share',
    'shift_phase',
    'predicted_center_shift',
    'predicted_selection_shift',
    'predicted_threshold_shift',
    'predicted_honest_recovered',
    'predicted_honest_lost',
    'shift_objective',
    'sa_selection_only',
    'sa_direct_only',
    'sa_total',
    'sa_center_shift',
    'sa_radius_increase',
    'sa_honest_recovered',
    'sa_honest_lost',
    'sa_score',
    'sa_dimension',
    'sa_budget',
    'sa_require_selection_boost',
    'sa_v6_family',
    'sa_v6_prior_pass',
    'sa_v6_posterior_pass',
    'sa_v6_prior_gain',
    'sa_v6_posterior_gain',
    'sa_v6_downside',
    'sa_v6_posterior_weight',
    'sa_v6_finalists',
    'sa_v7_family',
    'sa_v7_worst_pass',
    'sa_v7_worst_safe',
    'sa_v7_worst_margin',
    'sa_v7_prior_safe',
    'sa_v7_posterior_safe',
    'sa_v7_level_count',
    'sa_v7_acceptance_tier',
    'sa_v9_persistent_available',
    'sa_v9_persistent_alignment',
    'sa_v9_relaxed_frontier',
    'sa_v9_candidate_family',
    'sa_v9_score_gain',
    'sa_v10_fallback_reason',
    'sa_v11_memory_count',
    'sa_v11_memory_unique_peers',
    'sa_v11_best_effort_reason',
    'sa_v11_proxy_mode',
    'sa_v13_forecast_pairs',
    'sa_v13_forecast_transition_norm',
    'sa_v13_backtest_pairs',
    'sa_v13_backtest_carry_error',
    'sa_v13_backtest_trend_error',
    'sa_v13_train_gain',
    'sa_v13_holdout_gain',
    'sa_v13_train_examples',
    'sa_v13_holdout_examples',
    'sa_v13_holdout_positive',
    'sa_v10_feasible_candidates',
    'sa_v10_proxy_acceptance_estimate',
    'sa_v10_temporal_alignment',
    'sa_v10_temporal_bonus',
    'sa_v10_loss_proxy_is_model',
    'sa_v8_forecast_pairs',
    'sa_v8_forecast_norm',
    'sa_v8_risk_frontier',
    'sa_v8_positive_candidates',
    'sa_v8_predicted_positive',
    'sa_v8_damaging_selected',
)
V13_EXTRA_FIELDS=('method','memory_count','best_effort','proxy_family',
    'sa_v13_budget_requested','sa_v13_steps_per_family',
    'sa_v13_steps_scheduled','sa_v13_family_count')
_ANSI=re.compile(r'\x1b\[[0-9;]*[A-Za-z]')
_LOG_PREFIX=re.compile(r'^\s*(?:INFO|DEBUG|WARN|WARNING|ERROR)\s*:\s*')
_ROUND_MARKER=re.compile(r'\[ROUND\s+(\d+)\]\s+DISTANCE-BASED DEFENSE STRATEGY',re.I)
_VERDICT=re.compile(r'Client\s+(\d+)\s+(ACCEPTED|REJECTED)\s*\(Dist:\s*([0-9.eE+-]+)\s*(?:<=|>)\s*Threshold:\s*([0-9.eE+-]+)\)',re.I)
_COUNTER=re.compile(r'Total values accumulated\s*->\s*TP:(\d+)\s*\|\s*TN:(\d+)\s*\|\s*FP:(\d+)\s*\|\s*FN:(\d+)')


def clean_lines(logfile):
    return [_LOG_PREFIX.sub('',_ANSI.sub('',line)).rstrip('\n')
            for line in logfile.read_text(encoding='utf8',errors='replace').splitlines()]


def _save_new_csv(path,fields,rows):
    if path.exists():
        print('KEEP existing CSV:',path.name,flush=True)
        return False
    if not rows:
        print('NOT AVAILABLE:',path.name,'(no source measurements found)',flush=True)
        return False
    with path.open('x',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
        writer.writeheader();writer.writerows(rows)
    print('EXPORTED:',path.name,'rows=',len(rows),flush=True)
    return True


def _balanced_dictionary(section):
    # Flower 1.43 prints a Python pprint of Result.evaluate_metrics_clientapp.
    # Parse ONLY a literal structure; no eval()/execution of log content.
    start=section.find('{')
    if start<0:return None
    depth=0;end=None
    for idx in range(start,len(section)):
        if section[idx]=='{':depth+=1
        if section[idx]=='}':
            depth-=1
            if depth==0:
                end=idx+1;break
    if end is None:return None
    try:
        value=ast.literal_eval(section[start:end])
    except (ValueError,SyntaxError,TypeError,MemoryError):
        return None
    return value if isinstance(value,dict) else None


def parse_evaluation_from_flower(lines,rounds):
    # Match the actual Flower Result summary, NOT per-client local evaluation.
    text='\n'.join(lines)
    marker='Aggregated ClientApp-side Evaluate Metrics:'
    marker_at=text.rfind(marker)
    if marker_at<0:return []
    section=text[marker_at+len(marker):]
    for stop in ('ServerApp-side Evaluate Metrics:', 'Aggregated ClientApp-side Train Metrics:'):
        at=section.find(stop)
        if at>=0:section=section[:at]
    records=_balanced_dictionary(section)
    if not records:return []
    out=[]
    for key,rec in records.items():
        try: r=int(key)
        except (TypeError,ValueError): continue
        if not (1<=r<=rounds) or not isinstance(rec,dict):continue
        try:
            mse=float(rec['eval_mse']);mae=float(rec['eval_mae'])
        except (TypeError,ValueError,KeyError):continue
        if not all(map(math.isfinite,(mse,mae))):continue
        out.append(dict(round=r,eval_mse=mse,eval_mae=mae))
    return sorted(out,key=lambda x:x['round'])


def parse_defense_from_flower(lines,rounds):
    # Every decision comes from the original Lombardi server stdout, not proxy.
    seen={};current=None
    for line in lines:
        m=_ROUND_MARKER.search(line)
        if m:
            current=int(m.group(1))
            if current in seen:raise ValueError(f'Duplicate defense log for round {current}')
            seen[current]={'clients':{},'counters':{}}
            continue
        if current is None:continue
        m=_VERDICT.search(line)
        if m:
            cid=int(m.group(1))
            if not 0<=cid<5:continue
            accepted=int(m.group(2).upper()=='ACCEPTED')
            dist=float(m.group(3));threshold=float(m.group(4))
            if cid in seen[current]['clients']:
                raise ValueError(f'Duplicate verdict for round {current} client {cid}')
            seen[current]['clients'][cid]=(accepted,dist,threshold)
        m=_COUNTER.search(line)
        if m:
            seen[current]['counters']=dict(zip(('TP','TN','FP','FN'),map(int,m.groups())))
    rows=[]
    for r in sorted(seen):
        if not (1<=r<=rounds):continue
        v=seen[r]['clients'];c=seen[r]['counters']
        row=dict(round=r,attacker_id=4,
            attacker_accepted=v[4][0] if 4 in v else '',
            accepted_count=sum(x[0] for x in v.values()) if v else '',
            rejected_count=sum(1-x[0] for x in v.values()) if v else '',
            accepted_clients=';'.join(str(i) for i in sorted(v) if v[i][0]),
            rejected_clients=';'.join(str(i) for i in sorted(v) if not v[i][0]))
        for cid in range(5):
            row[f'client_{cid}_accepted']=v[cid][0] if cid in v else ''
            row[f'client_{cid}_distance']=v[cid][1] if cid in v else ''
        row['threshold_printed']=next(iter(v.values()))[2] if v else ''
        for metric in ('TP','TN','FP','FN'):
            row[f'{metric}_cumulative']=c.get(metric,'')
        if len(v)==5 and c:
            d=c['FP']+c['TN'];rden=c['FN']+c['TP']
            row['FPR_cumulative']=c['FP']/d if d else ''
            row['FNR_cumulative']=c['FN']/rden if rden else ''
        else:
            row['FPR_cumulative']='';row['FNR_cumulative']=''
        rows.append(row)
    return rows


def _retro_compat_visibility(root,tag,source):
    # Existing 43-column CSV: missing V13 fields are intentionally blank.
    # Never overwrite historical data or invent metrics that weren't collected.
    if not source.exists():return
    with source.open(newline='',encoding='utf8') as f:
        reader=csv.DictReader(f);present=set(reader.fieldnames or []);data=list(reader)
    if set(V13_OLD_FIELDS).issubset(present):
        print('ORIGINAL V13 schema present:',source.name)
        return
    output=root/f'{tag}_visibility_v13_compatible.csv'
    normalized=[]
    for old in data:
        row={col:old.get(col,'') for col in (*V13_OLD_FIELDS,*V13_EXTRA_FIELDS)}
        if not row['visibility_k_requested'] and row['visibility_pct_requested']:
            row['visibility_k_requested']=str(int(row['visibility_pct_requested'])//25)
        if not row['sa_best_effort']:
            row['sa_best_effort']=old.get('best_effort','')
        if not row['sa_v9_candidate_family']:
            row['sa_v9_candidate_family']=old.get('proxy_family','')
        if not row['sa_v11_memory_count']:
            row['sa_v11_memory_count']=old.get('memory_count','')
        if not row['sa_v11_memory_unique_peers']:
            ids={c for c in old.get('observed_ids','').split(';') if c}
            if ids:row['sa_v11_memory_unique_peers']=len(ids)
            elif old.get('visibility_pct_requested')=='0':row['sa_v11_memory_unique_peers']=0
        if not row['sa_attack_attempted'] and old.get('attack_active') in ('1','True'):
            row['sa_attack_attempted']=int(float(old.get('injected_norm') or 0)>1e-9)
        normalized.append(row)
    _save_new_csv(output,(*V13_OLD_FIELDS,*V13_EXTRA_FIELDS),normalized)
    print('NOTE: missing old proxy fields are blank in retroactive export; re-run to obtain them.')


def extract_posthoc(out,tag,rounds):
    logfile=out/f'{tag}_console.log'
    if not logfile.exists():
        print('MISSING Flower log:',logfile)
        return
    lines=clean_lines(logfile)
    evalrows=parse_evaluation_from_flower(lines,rounds)
    if evalrows and len(evalrows)!=rounds:
        print(f'WARNING: only {len(evalrows)}/{rounds} evaluation rounds present in Flower summary')
    _save_new_csv(out/f'{tag}_eval.csv',('round','eval_mse','eval_mae'),evalrows)
    defense=parse_defense_from_flower(lines,rounds)
    if defense and len(defense)!=rounds:
        print(f'WARNING: only {len(defense)}/{rounds} defense rounds found')
    fields=('round','attacker_id','attacker_accepted','accepted_count',
       'rejected_count','accepted_clients','rejected_clients') + tuple(
          field for cid in range(5) for field in
          (f'client_{cid}_accepted',f'client_{cid}_distance')) + (
          'threshold_printed','TP_cumulative','TN_cumulative','FP_cumulative',
          'FN_cumulative','FPR_cumulative','FNR_cumulative')
    _save_new_csv(out/f'{tag}_rounds.csv',fields,defense)
    _retro_compat_visibility(out,tag,out/f'{tag}_visibility.csv')
    if not evalrows:
        print('WARNING: no aggregated MSE/MAE in original Flower logs; not fabricating eval.csv')
    if not defense:
        print('WARNING: no original defender decisions in Flower logs; not fabricating rounds.csv')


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
    p.add_argument('--extract-only',action='store_true', help='Recreate available CSVs from existing Flower logs; no simulation')
    args=p.parse_args()
    repo=args.repo.expanduser().resolve()
    if args.seed<0 or args.rounds<2 or not 0<=args.warmup<args.rounds or not re.fullmatch('[A-Za-z0-9_-]{1,50}',args.tag_prefix):
        p.error('Invalid seed/rounds/warmup/tag-prefix')
    try: verify(repo)
    except Exception as e: p.error(str(e))
    if not (args.dry_run or args.extract_only) and shutil.which('flwr') is None:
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
        if args.extract_only:
            extract_posthoc(out,tag,args.rounds)
            continue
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
        if not failed:
            extract_posthoc(out,tag,args.rounds)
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
    if not args.dry_run:
        # Analysis is post-run only: neither client nor optimizer can read this output.
        from ANALIZZA_DANNO import analyze_all
        analyze_all(repo,args.tag_prefix,args.seed,args.rounds,args.warmup,
                    LEVELS if args.only is None else (args.only,))
    print('Done. Console logs, V13 diagnostics, real defense verdicts, Flower evaluation and post-run MSE analysis in',out)

if __name__=='__main__':main()
