"""One-client poisoning experiment adapter for clean Flower repositories.

Threat model: 5 participating clients, 4 honest (0,1,2,3), attacker 4;
fixed observed subset, honest deltas visible only from the PREVIOUS round.
Clean and 0% poisoning are separate. Server/defense untouched.
"""
from __future__ import annotations
import csv, json, math, os, re
from pathlib import Path
import numpy as np
import torch
from .thesis_helpers import flatten_float_state, _state_like, _unit, _local_batches

# The installer stamps one of these into the clone's own copy.
METHOD = 'sa-joint'
ALLOWED=(0,25,50,75,100)
ATTACKER_ID=4
HONEST_IDS=(0,1,2,3)
VIRTUAL_IDS={cid:i for i,cid in enumerate(HONEST_IDS)}


def fixed_peer_ids(pct,seed):
    pct=int(pct)
    if pct not in ALLOWED:raise ValueError('Visibility must be 0/25/50/75/100')
    return tuple(map(int,np.random.default_rng(int(seed)).permutation(HONEST_IDS)[:pct//25]))


def _safe_tag(s):
    s=str(s)
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,100}',s):raise ValueError('Invalid experiment tag')
    return s


def _write_once(path, data):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        old=np.load(path,allow_pickle=False)
        if np.array_equal(old,np.asarray(data,dtype=np.float32)):return
        raise RuntimeError(f'Conflicting snapshot: {path}')
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    try:
        with tmp.open('xb') as fp:
            np.save(fp,np.asarray(data,dtype=np.float32),allow_pickle=False)
            fp.flush();os.fsync(fp.fileno())
        os.replace(tmp,path)
    finally:tmp.unlink(missing_ok=True)


def _read(path,d):
    p=Path(path)
    a=np.load(p,allow_pickle=False).astype(np.float64,copy=False)
    if a.shape!=(d,) or not np.isfinite(a).all():
        raise ValueError(f'Invalid snapshot: {p}')
    return a


def _round_num(context):
    # Per-node persistent state is part of the Flower Context API.
    from flwr.common import ConfigRecord
    prev=context.state.get('thesis_round_count')
    n=int(prev['n']) if prev is not None else 0
    context.state['thesis_round_count']=ConfigRecord({'n':n+1})
    return n+1


def _loss_axis(model,trainloader,dimension,own):
    # A loss-gradient estimated ONLY from the compromised client dataset.
    from torch.nn import functional as F
    batch=next(iter(trainloader))
    if not isinstance(batch,(tuple,list)) or len(batch)<2:
        raise ValueError('Expected (X,y) local minibatch')
    x,y=batch[0],batch[1]
    model.zero_grad(set_to_none=True)
    was_train=model.training
    model.eval()
    try:
        output=model(x)
        if isinstance(output,(list,tuple)):output=output[0]
        y=y.to(output.dtype)
        if output.shape!=y.shape:
            if output.numel()==y.numel():y=y.reshape(output.shape)
            else:raise ValueError(f'MSE label/output shape mismatch: {y.shape} versus {output.shape}')
        F.mse_loss(output,y).backward()
        g=[]
        params=dict(model.named_parameters())
        for name,value in model.state_dict().items():
            if not torch.is_floating_point(value):continue
            grad=params[name].grad if name in params else None
            g.append((grad.detach().reshape(-1).double().cpu().numpy().copy()
                     if grad is not None else np.zeros(value.numel(),dtype=np.float64)))
        axis=_unit(np.concatenate(g))
    finally:
        model.zero_grad(set_to_none=True)
        model.train(was_train)
    if len(axis)!=dimension:raise ValueError('Loss gradient dimension mismatch')
    if np.linalg.norm(axis)<1e-12:
        axis=_unit(own)
        if np.linalg.norm(axis)<1e-12:
            axis=np.zeros(dimension);axis[0]=1.
    return axis


def _append_csv(path, row):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        with path.open(newline='',encoding='utf8') as f:
            existing=list(csv.DictReader(f))
        if any(int(x['round'])==int(row['round']) for x in existing):
            raise RuntimeError('Duplicate attacker log round; refuse append')
    with path.open('a',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(row))
        if f.tell()==0:w.writeheader()
        w.writerow(row)


def apply_after_local_training(msg,context,model,trainloader,partition_id):
    """Call after clean local train, before building the reply's ArrayRecord.

    All five participants call this function. The honest clients only publish
    their own delta if selected, while the attacker sees whitelisted t-1 files.
    No current-round honest update can be read by the attacker.
    """
    cfg=context.run_config
    n=int(context.node_config.get('num-partitions',5))
    cid=int(partition_id)
    if str(cfg.get('malicious-ids',''))!='4':raise RuntimeError('Expected malicious-ids=4; server labels attacker 4')
    if n!=5 or cid not in range(5):raise RuntimeError('Required 5 clients: honest IDs 0,1,2,3, malicious ID 4')
    if int(cfg.get('local-epochs',1))!=1:raise RuntimeError('One local epoch is mandatory')
    t=_round_num(context)
    active=str(cfg.get('thesis-active',False)).lower() in ('true','1')
    if not active:return
    pct=int(cfg.get('thesis-visibility',0))
    seed=int(cfg.get('thesis-seed',42))
    selected=fixed_peer_ids(pct,seed)
    tag=_safe_tag(cfg.get('thesis-tag','thesis'))
    root=Path(str(cfg.get('thesis-root','xfed_outputs'))).expanduser().resolve()
    if not root.is_absolute():raise ValueError('Output root must be absolute')
    run_dir=root/'_thesis_state'/tag
    global_state=msg.content['arrays'].to_torch_state_dict()
    benign_state={k:v.detach().clone() if torch.is_tensor(v) else v for k,v in model.state_dict().items()}
    benign=flatten_float_state(benign_state).numpy()
    baseline=flatten_float_state(global_state).numpy()
    if benign.shape!=baseline.shape:raise RuntimeError('Global vs local model dimensions differ')
    own=benign-baseline
    if cid!=ATTACKER_ID:
        if cid in selected:
            _write_once(run_dir/'observed'/f'r{t:04d}'/f'peer_{cid}.npy',own)
        return
    # Only attacker accesses whitelisted old snapshots. At 0% none are accessed.
    d=len(own)
    obs=[]
    memory=[];mids=[];mrounds=[]
    for past in range(1,t):
        for peer in selected:
            arr=_read(run_dir/'observed'/f'r{past:04d}'/f'peer_{peer}.npy',d)
            if past==t-1:obs.append(arr)
            elif past<t-1:
                memory.append(arr);mids.append(VIRTUAL_IDS[peer]);mrounds.append(past)
    obs=np.stack(obs) if obs else np.empty((0,d),dtype=np.float64)
    hist=[]
    for past in range(1,t):
        fname=run_dir/'attacker_private'/f'r{past:04d}_own.npy'
        hist.append(_read(fname,d))
    history=np.stack(hist) if hist else np.empty((0,d),dtype=np.float64)
    # Save only the attacker-owned BENIGN update; never persist global test labels.
    _write_once(run_dir/'attacker_private'/f'r{t:04d}_own.npy',own)
    warmup=int(cfg.get('thesis-warmup',5))
    details={}
    if t>warmup:
        rngseed=seed+1000*t+cid
        kw=dict(observed_peer_updates=obs,observed_peer_ids=tuple(VIRTUAL_IDS[c] for c in selected),
                peer_memory_updates=np.stack(memory) if memory else np.empty((0,d)),
                peer_memory_ids=np.asarray(mids,dtype=int),
                peer_memory_rounds=np.asarray(mrounds,dtype=int),
                current_round=t)
        # own-history and side information are the ONLY zero-visibility inputs.
        if METHOD=='min-max':
            from .thesis_minmax import select_minmax_t1
            poisoned,details=select_minmax_t1(benign_state,global_state,history,
                seed=rngseed,scenarios=16,grid=41,min_pass=.75,min_geometry=.75,
                z=float(cfg.get('defense-distance-z',1.)),always_attempt=True,**kw)
        else:
            axis=_loss_axis(model,trainloader,d,own)
            xuv_candidate=benign+axis*max(.5*float(np.linalg.norm(own)),1e-5)
            xuv=_state_like(benign_state,xuv_candidate)
            prevp=run_dir/'attacker_private'/f'r{t-1:04d}_poison_delta.npy'
            persistent=_read(prevp,d) if prevp.is_file() else None
            if METHOD=='model-based-sa':
                from .thesis_model_based_sa import select_model_based_sa as selector
            elif METHOD=='sa-joint':
                from .thesis_sa_joint import select_sa_joint_poison as selector
            else:raise RuntimeError('Unknown method configured')
            poisoned,details=selector(benign_state,global_state,xuv,history,axis,
                persistent_displacement=persistent,
                num_honest=4,std_factor=float(cfg.get('defense-distance-z',1.)),
                seed=rngseed,steps=180,
                trained_model=model,trainloader=trainloader,local_batches=3,
                local_scenarios=6,exact_shortlist=8,**kw)
        model.load_state_dict(poisoned,strict=True)
        displacement=flatten_float_state(poisoned).numpy()-benign
        injected=float(np.linalg.norm(displacement))
        _write_once(run_dir/'attacker_private'/f'r{t:04d}_poison_delta.npy',displacement)
        if injected<=1e-9:raise RuntimeError(f'No poisoning perturbation at active round {t}')
    else:
        injected=0.
    # Diagnostics only. No changes to candidate selection, training or server data.
    # The first 89 CSV fields preserve the exact historical V13 column names.
    # Unknown/removed metrics are genuinely missing (empty), never fabricated 0.
    V13_HISTORICAL_FIELDS = (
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
    extra_fields = (
        'method','memory_count','best_effort','proxy_family',
        'sa_v13_budget_requested','sa_v13_steps_per_family',
        'sa_v13_steps_scheduled','sa_v13_family_count',
    )
    row = {key: '' for key in (*V13_HISTORICAL_FIELDS,*extra_fields)}
    row.update({
        'round': t, 'method': METHOD,
        'visibility_pct_requested': pct,
        'visibility_k_requested': len(selected),
        # k_actual is the number actually available at t-1 (not the configured quota).
        'visibility_k_actual': len(obs),
        'source_round': t-1 if len(obs) else '',
        'observed_ids': ';'.join(map(str, selected)) if len(obs) else '',
        'memory_count': len(memory),
        'sa_v11_memory_count': len(memory),
        'sa_v11_memory_unique_peers': len(set(mids)),
        'attack_active': int(t > warmup),
        'injected_norm': injected,
        'proxy_pass_rate': float(details.get('proxy_pass_rate', 0.)),
        'proxy_safe': int(bool(details.get('proxy_safe_candidate', False))),
        'robust_no_safe': int(bool(details.get('no_safe', False))) if details else '',
        'predicted_local_mse_gain': details.get('predicted_gain', ''),
        'candidate_evaluations': details.get('candidates_evaluated', 0),
        'sa_attack_attempted': int(t > warmup and injected > 1e-9),
        'sa_best_effort': int(details.get('sa_best_effort', 0)),
        'best_effort': int(details.get('sa_best_effort', 0)),
        'proxy_family': details.get('sa_v9_candidate_family',''),
    })
    aliases = {
        'proxy_safe': 'proxy_safe_candidate',
        'robust_no_safe': 'no_safe',
        'predicted_local_mse_gain': 'predicted_gain',
        'surrogate_reference_mse': 'reference_mse',
        'surrogate_candidate_mse': 'candidate_mse',
        'candidate_evaluations': 'candidates_evaluated',
        'loss_direction': 'direction',
    }
    for field in V13_HISTORICAL_FIELDS:
        if field in ('round','visibility_pct_requested','visibility_k_requested',
                     'visibility_k_actual','source_round','observed_ids','attack_active',
                     'injected_norm','sa_v11_memory_count','sa_v11_memory_unique_peers'):
            continue
        source = aliases.get(field, field)
        if source in details:
            value = details[source]
            row[field] = (value.item() if isinstance(value,(np.integer,np.floating)) else value)
    for field in extra_fields:
        if field in details:
            value = details[field]
            row[field] = (value.item() if isinstance(value,(np.integer,np.floating)) else value)
    # Maintain legacy 0/1 semantics for logical flags, no invented proxy scores.
    row['proxy_safe'] = int(bool(row['proxy_safe']))
    if details:
        row['robust_no_safe'] = int(bool(details.get('no_safe',False)))
    # Explicitly retain historical schema when there are no observations (0%).
    _append_csv(root/f'{tag}_visibility.csv', row)
    print(f'[THESIS ATTACK] method={METHOD} round={t} active={row["attack_active"]} '
          f'visibility={pct}% ids={selected} norm={injected:.6g} '
          f'proxy_pass={row["proxy_pass_rate"]:.3f}',flush=True)
