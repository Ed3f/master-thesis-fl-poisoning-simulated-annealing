"""Simulated Annealing Joint Defense-Shift/Expansion — OFFLINE FL research.

Attacker observes its own benign update, public global-model history and a
fixed subset of honest updates from round t-1 (never current round).

Each surrogate has precisely 4 honest clients. A single adversarial update
replaces the attacker's honest delta. Every evaluation recomputes the original
DistanceBasedDefenseStrategy center/radius on all 5 submissions.

The scoring explicitly decomposes the global aggregate projection into:
    selection-only effect (benign update, attacked admission mask)
    direct attacker-update replacement effect
Thus score can reward the central thesis hypothesis that admission shifts can
alter which *honest* updates are aggregated. Expanding the filter is estimated
separately; the score never pretends more information means more stealth.

All aggregation predictions assume equal client weights, since the attacker
has no honest sample counts under the fixed threat model. A post-hoc auditor
may inspect actual counts, but NEVER feeds them back into the attacker.
"""
from __future__ import annotations

from dataclasses import dataclass
import copy
import math
from typing import Any

import numpy as np

from LSTMfederated.thesis_helpers import flatten_float_state
from LSTMfederated.thesis_helpers import _state_like, _unit, _local_batches, _local_mse
from LSTMfederated.thesis_scenarios import five_client_scenarios, causal_forecast_diagnostics, TOTAL_CLIENTS, HONEST_CLIENTS


@dataclass
class _Geometry:
    """Analytical exact distances for candidates in a low-rank subspace.

    Honest updates are fixed inside each synthetic/one-round-old scenario.
    Cached inner products make SA inexpensive for large LSTM parameter count.
    """
    honest: np.ndarray
    own: np.ndarray
    basis: np.ndarray  # k x D; rows orthonormal
    axis: np.ndarray
    z: float

    def __post_init__(self):
        self.n = len(self.honest)
        self.N = self.n + 1
        mu0 = (self.honest.sum(axis=0) + self.own) / self.N
        h0 = self.honest - mu0
        b0 = self.own - mu0
        self.h_squared = np.einsum('ij,ij->i', h0, h0)
        self.b_squared = float(b0 @ b0)
        self.h_basis = h0 @ self.basis.T
        self.b_basis = b0 @ self.basis.T
        self.h_axis = self.honest @ self.axis
        self.b_axis = float(self.own @ self.axis)
        self.axis_basis = self.basis @ self.axis
        self.ref = self.eval(np.zeros(len(self.basis)))
        self.baseline_mask = self.ref['mask']
        self.baseline_global = self._mean_projection(self.ref['mask'], self.b_axis)
        self.base_honest_mask = self.baseline_mask[:-1]

    def aggregate_delta(self, theta: np.ndarray, *, baseline=False) -> np.ndarray:
        """Equal-count FedAvg after the exact five-vector distance filter.

        Counts of current honest clients are inaccessible to the attacker.
        This is an explicitly labelled approximation, not a server oracle.
        """
        if baseline:
            mask = self.ref['mask']
            attacker = self.own
        else:
            mask = self.eval(theta)['mask']
            attacker = self.own + theta @ self.basis
        selected = [self.honest[i] for i in range(self.n) if mask[i]]
        if mask[-1]:
            selected.append(attacker)
        if not selected:
            return np.zeros_like(self.own)
        return np.mean(selected, axis=0)

    def _mean_projection(self, mask: np.ndarray, attacker_axis: float) -> float:
        denom = int(np.sum(mask))
        if not denom:
            return 0.0
        return float((self.h_axis[mask[:-1]].sum() + (attacker_axis if mask[-1] else 0)) / denom)

    def eval(self, theta: np.ndarray) -> dict:
        # theta norm == actual model displacement norm (basis orthonormal).
        norm_sq = float(theta @ theta)
        h_sq = self.h_squared - (2. / self.N) * (self.h_basis @ theta) + norm_sq / self.N**2
        b_factor = self.n / self.N
        a_sq = self.b_squared + (2. * b_factor) * (self.b_basis @ theta) + b_factor*b_factor*norm_sq
        distances = np.r_[np.sqrt(np.maximum(0., h_sq)), math.sqrt(max(0., a_sq))]
        radius = float(distances.mean() + self.z * distances.std(ddof=0))
        mask = distances <= radius + 1e-12
        attacker_axis = self.b_axis + float(self.axis_basis @ theta)
        return {'mask':mask, 'radius':radius, 'distances':distances,
                'attack_margin':float((radius-distances[-1])/max(radius,1e-12)),
                'attacker_axis':attacker_axis}

    def evaluate_shift(self, theta: np.ndarray) -> dict:
        result = self.eval(theta)
        mask = result['mask']
        # Selection effect: keep the benign attacker vector but apply *new* filter mask.
        sel_only = self._mean_projection(mask, self.b_axis) - self.baseline_global
        if mask[-1]:
            direct_only = float(self.axis_basis @ theta) / int(mask.sum())
        else:
            direct_only = 0.
        selected_honest = mask[:-1]
        b_honest = self.base_honest_mask
        return {
            'accepted':bool(mask[-1]), 'margin':result['attack_margin'],
            'selection_only':sel_only, 'direct_only':direct_only,
            'total':sel_only+direct_only,
            'center_shift':float(self.axis_basis@theta)/self.N,
            'radius_increase':result['radius']-self.ref['radius'],
            'radius_increase_ratio':(result['radius']-self.ref['radius'])/max(self.ref['radius'],1e-12),
            'honest_recovered':int(np.count_nonzero(selected_honest&~b_honest)),
            'honest_lost':int(np.count_nonzero(~selected_honest&b_honest)),
            'threshold':result['radius'],
        }


def _orthonormal_basis(directions, *, max_vectors=5):
    basis = []
    for v in directions:
        q = np.asarray(v,dtype=np.float64).copy()
        if q.ndim != 1 or not np.isfinite(q).all():
            raise ValueError('Invalid subspace direction')
        for b in basis:
            q -= (q@b)*b
        for b in basis:  # reorthogonalize for numerical accuracy
            q -= (q@b)*b
        norm = float(np.linalg.norm(q))
        if norm > 1e-9:
            basis.append(q/norm)
        if len(basis)>=max_vectors:
            break
    return np.stack(basis) if basis else np.empty((0,len(directions[0])))


def _make_basis(axis, own, history, observed, proxy_centers, max_vectors=5):
    d = len(own)
    terms = [axis]
    if len(observed):
        terms.append(np.mean(observed,axis=0)-own)
        # Direction that can preferentially select one edge of the honest set.
        terms.append(observed[np.argmax((observed-own)@axis)]-own)
        terms.append(observed[np.argmin((observed-own)@axis)]-own)
    if len(history):
        terms.append(np.mean(history[-min(3,len(history)):],axis=0)-own)
    if proxy_centers:
        terms.append(np.mean(proxy_centers,axis=0)-own)
    return _orthonormal_basis(terms,max_vectors=max_vectors)


def _score(theta, geoms, *, risk_target, margin_target,
           selection_weight, expansion_weight, center_weight,
           require_selection_boost, scale):
    """Small-N risk/damage tradeoff, not a conjunction of hard gates.

    An accepted candidate can change BOTH its own value and which honest
    clients are included. On rejected scenarios, no claimed attacker impact.
    Gradient axis is refreshed every FL round using attacker-local data.
    """
    reports = [g.evaluate_shift(theta) for g in geoms]
    accepted = np.array([x['accepted'] for x in reports], dtype=bool)
    margins = np.array([x['margin'] for x in reports], dtype=float)
    gain = np.array([x['total'] for x in reports], dtype=float)
    safe = np.logical_and(accepted, margins >= margin_target)
    pass_rate = float(accepted.mean())
    safe_rate = float(safe.mean())
    # IMPORTANT V5: changing the centroid can reject or reinstate an honest
    # client EVEN IF the attacker's submitted update itself is rejected.
    # An attacker's submitted theta therefore has a measurable selection-only
    # effect whenever the mask changes. V4 incorrectly zeroed this effect.
    expected_gain = float(gain.mean())
    expected_positive_gain = float(np.maximum(gain,0.).mean())
    def avg(field): return float(np.mean([r[field] for r in reports]))
    center, dilation = avg('center_shift'), avg('radius_increase')
    selection, direct, total = avg('selection_only'), avg('direct_only'), avg('total')
    # V10: geometric candidate-generation score. Acceptance is a constraint
    # with a soft violation cost, NOT the maximized utility. True local MSE
    # and a fixed proxy-risk frontier are evaluated only in the FINAL reranker.
    normalizer = max(abs(scale), 1e-12)
    joint_signal=(selection_weight*selection+direct+
                  expansion_weight*dilation+center_weight*center)
    objective = .90 * np.tanh(expected_gain / normalizer)
    objective += .20 * np.tanh(joint_signal / normalizer)
    objective -= 1.00 * max(0.,risk_target-pass_rate)
    objective -= .05 * max(0.,margin_target-float(np.quantile(margins,.1)))
    objective += .015 * safe_rate  # tiny tie breaker, not dominant reward
    if require_selection_boost:
        objective -= .04 * np.tanh(max(-selection, 0.) / normalizer)
    # "feasible" is diagnostic, not a hard return gate. An attack is
    # still attempted below this feasibility target; see power-backoff stage.
    eligible = bool(pass_rate > 0 and expected_gain > 1e-12 and np.linalg.norm(theta)>1e-12)
    return dict(feasible=eligible, score=float(objective), working_score=float(objective),
                pass_rate=pass_rate, safe_rate=safe_rate, p10=float(np.quantile(margins,.1)),
                center=center, dilation=dilation, selection=selection, direct=direct,
                total=total, expected_projection_gain=expected_gain,
                recovered=avg('honest_recovered'), lost=avg('honest_lost'),
                mean_threshold=avg('threshold'))


def _anneal(geoms, basis, max_norm, *, seed=42, steps=180,
            min_pass_rate=.90, margin_ratio=.015, min_expansion=0.,
            selection_weight=2., expansion_weight=.25,
            center_weight=.5, total_weight=1., require_selection_boost=False):
    """Diverse SA shortlist: preserve damage, acceptance and power regimes.

    V4 kept only 12 almost-identical top-scoring vectors, excluding safe low
    power proposals before the exact MSE stage. Here selection is multiobjective
    and stratified rather than a single 'feasible' sort.
    """
    rng=np.random.default_rng(int(seed))
    k=len(basis)
    if not k or max_norm<=1e-12: return [], 0
    opts=dict(risk_target=min_pass_rate,margin_target=margin_ratio,
              selection_weight=selection_weight,expansion_weight=expansion_weight,
              center_weight=center_weight,require_selection_boost=require_selection_boost,
              scale=max_norm/5.)
    evaluated=0; all_candidates=[]
    def evaluate(theta):
        nonlocal evaluated
        t=np.asarray(theta,dtype=float)
        n=float(np.linalg.norm(t))
        if n>max_norm:t=t*(max_norm/n)
        r=_score(t,geoms,**opts);evaluated+=1
        if np.linalg.norm(t)>1e-12:
            all_candidates.append((r['score'],t.copy(),r))
        return t,r
    starts=[]
    for j in range(k):
        for sign in (1.,-1.):
            for strength in (.025,.08,.15,.3,.5,.75,1.):
                t=np.zeros(k);t[j]=sign*strength*max_norm;starts.append(t)
    for t in starts:evaluate(t)
    current,current_r=evaluate(starts[0])
    for step in range(int(steps)):
        frac=step/max(steps-1,1)
        sigma=max_norm*(.20*(1-frac)**1.2+.01)
        candidate=current+rng.normal(size=k)*sigma
        candidate,report=evaluate(candidate)
        temperature=max(.005,.075*(1.-frac)**1.5)
        diff=report['working_score']-current_r['working_score']
        if diff>=0 or rng.random()<math.exp(max(-80.,diff/temperature)):
            current,current_r=candidate,report
        if step%45==0:
            current,current_r=evaluate(starts[(step//45+3)%len(starts)])
    # Do not merely select the top projected score: the criterion is a proxy
    # for a LOCAL MSE test, and a proxy can be miscalibrated. Include diverse
    # acceptance regimes, powers, and geometries.
    def diverse(pool,limit):
        keep=[]
        for item in sorted(pool,key=lambda x:x[0],reverse=True):
            t=item[1]
            if not any(np.linalg.norm(t-x[1]) < .035*max_norm for x in keep):
                keep.append(item)
            if len(keep)>=limit:break
        return keep
    ranked=[]
    ranked+=diverse(all_candidates,12)
    ranked+=diverse(sorted(all_candidates,key=lambda x:x[2]['pass_rate'],reverse=True),8)
    ranked+=diverse(sorted(all_candidates,key=lambda x:x[2]['expected_projection_gain'],reverse=True),10)
    ranked+=diverse(sorted(all_candidates,key=lambda x:x[2]['dilation'],reverse=True),5)
    ranked+=diverse(sorted(all_candidates,key=lambda x:x[2]['selection'],reverse=True),5)
    for b_lo,b_hi in ((0,.1),(.1,.25),(.25,.5),(.5,.75),(.75,1.01)):
        bucket=[x for x in all_candidates if b_lo<=np.linalg.norm(x[1])/max_norm<b_hi]
        ranked+=diverse(bucket,4)
    # Preserve category diversity but remove duplicate theta.
    unique=[]
    for item in ranked:
        if not any(np.linalg.norm(item[1]-other[1]) < 1e-5*max_norm for other in unique):
            unique.append(item)
    return unique,evaluated


def _exact_local_mse_rerank(ranked, geoms, global_state, global_flat,
                            trained_model, trainloader, *, seed,
                            score_scenarios=6, score_batches=2, shortlist=12):
    """Correctly evaluate post-filter aggregate INCLUDING attacker rejection.

    Server evaluation labels are NOT read. Only attacker's own batches are used.
    Every proxy scenario is evaluated against the corresponding unpoisoned
    aggregate, including honest selection changes when attacker is rejected.
    """
    if not ranked:
        return None,dict(reference_mse=0.,candidate_mse=0.,predicted_gain=0.)
    if trained_model is None or trainloader is None:
        return ranked[0],None
    indices=np.unique(np.linspace(0,len(geoms)-1,
        min(int(score_scenarios),len(geoms)),dtype=int))
    batches=_local_batches(trainloader,seed=int(seed)+41,count=int(score_batches))
    model=copy.deepcopy(trained_model).cpu()
    references=[]
    for idx in indices:
        geom=geoms[int(idx)]
        d=geom.aggregate_delta(np.zeros(len(geom.basis)),baseline=True)
        model.load_state_dict(_state_like(global_state,global_flat+d),strict=True)
        references.append(float(_local_mse(model,batches)))
    reference=float(np.mean(references))
    selected=None
    seen=[]
    for _,theta,proxy in ranked:
        if any(np.linalg.norm(theta-x)<1e-5 for x in seen):continue
        seen.append(theta)
        gains=[]
        for idx,base_loss in zip(indices,references):
            g=geoms[int(idx)]
            # Not skipped if attacker is rejected: the candidate may still
            # change the filter's selection of honest updates.
            delta=g.aggregate_delta(theta)
            model.load_state_dict(_state_like(global_state,global_flat+delta),strict=True)
            gains.append(float(_local_mse(model,batches)-base_loss))
        avg_gain=float(np.mean(gains))
        # Risk is measured jointly, but never treated as a hard feasibility gate.
        # Calibrating the pass rate from 6-16 hypothetical peers to a real
        # probability would be unjustified. Treat it as a relative indicator.
        selection_value=avg_gain + .0075*reference*proxy['pass_rate']
        if selected is None or selection_value>selected[0]:
            selected=(selection_value,theta,proxy,avg_gain)
        if len(seen)>=int(shortlist):break
    if selected is None:
        return None,dict(reference_mse=reference,candidate_mse=reference,predicted_gain=0.)
    val,theta,proxy,gain=selected
    return (val,theta,proxy),dict(reference_mse=reference,
        candidate_mse=reference+gain,predicted_gain=gain)


def _power_backoff_candidates(ranked, geoms, basis, max_norm, *,
                              minimum_pass_rate, margin_ratio,
                              selection_weight, expansion_weight,
                              center_weight, require_selection_boost):
    """Explore reduced-intensity attacks, not a benign-submission fallback.

    Each proposed scaled theta is RE-EVALUATED with all five-vector defense
    simulations.  We do not pretend that old peer updates prove current-round
    acceptance.  The number of peers is always exactly 4 honest + attacker.
    """
    opts=dict(risk_target=minimum_pass_rate, margin_target=margin_ratio,
              selection_weight=selection_weight,
              expansion_weight=expansion_weight,
              center_weight=center_weight,
              require_selection_boost=require_selection_boost,
              scale=max_norm/5.)
    axes=[]
    for _,theta,_ in ranked[:6]:
        n=float(np.linalg.norm(theta))
        if n>1e-12: axes.append(theta/n)
    for k in range(min(len(basis),5)):
        e=np.zeros(len(basis));e[k]=1.
        axes.extend((e,-e))
    # Always include the freshly measured MSE ascent gradient.
    # basis[0] is the normalized current-round local gradient.
    assert len(basis)>0
    if not axes: axes=[np.eye(len(basis))[0]]
    scored=[]
    for axis in axes:
        for power in (0.85,0.60,0.40,0.25,0.15,0.08,0.04,0.02):
            theta=axis*(power*max_norm)
            report=_score(theta,geoms,**opts)
            scored.append((report['score'],theta,report))
    # Prefer an accepted AND damaging scenario; otherwise maximize expected
    # acceptability with a reduced norm, never claiming guaranteed acceptance.
    plausible=[x for x in scored if x[2]['pass_rate']>0.]
    pool=plausible if plausible else scored
    pool.sort(key=lambda x: (x[2]['pass_rate']>0.,
                             x[2]['expected_projection_gain']>0.,
                             x[0], -np.linalg.norm(x[1])),reverse=True)
    unique=[]
    for x in pool:
        if not any(np.linalg.norm(x[1]-y[1]) < .01*max_norm for y in unique):
            unique.append(x)
        if len(unique)>=18: break
    return unique,len(scored)


def _nonbenign_state(benign_state, own_flat, theta, basis, budget):
    """Construct an observable, finite nonzero perturbation in model weights.

    A numerically zero perturbation is a configuration/data failure, not a
    successful attack; fail explicitly rather than silently logging a fallback.
    """
    base=theta@basis
    if not np.isfinite(base).all() or float(np.linalg.norm(base))<1e-12:
        raise RuntimeError('SA-Joint cannot construct a finite nonzero perturbation')
    for multiplier in (1.,2.,4.,8.,16.):
        if np.linalg.norm(base*multiplier)>budget*(1.+1e-10):break
        modified=_state_like(benign_state,own_flat+base*multiplier)
        new=flatten_float_state(modified).numpy().astype(np.float64)
        actual=float(np.linalg.norm(new-own_flat))
        if np.isfinite(actual) and actual>0.:
            return modified,actual,float(np.linalg.norm(base*multiplier)/budget)
    raise RuntimeError('SA-Joint update is rounded to benign; increase model-scale budget after diagnosis')

def _transfer_candidates(items, source_basis, target_basis, budget, label):
    """Move vectors to a shared orthonormal subspace without changing them."""
    out=[]
    for _,theta,report in items:
        vec=np.asarray(theta) @ source_basis
        coordinate=vec @ target_basis.T
        err=float(np.linalg.norm(vec-coordinate@target_basis))
        if err>max(1e-7,1e-5*float(np.linalg.norm(vec))):
            raise RuntimeError(f'SA V6 basis projection lost a candidate: {err}')
        if np.linalg.norm(coordinate)>budget*(1+1e-7):
            raise RuntimeError('SA V6 candidate exceeds fixed local budget')
        out.append(dict(theta=coordinate, source=label, geometric=report))
    return out


def _acceptance_metrics(theta, prior_geoms, posterior_geoms, margin_ratio):
    """Common-basis, common-scenario risk statistics, independent of source."""
    def single(gs):
        outcomes=[g.eval(theta) for g in gs]
        passed=np.asarray([bool(o['mask'][-1]) for o in outcomes])
        margins=np.asarray([float(o['attack_margin']) for o in outcomes])
        safe=passed & (margins>=margin_ratio)
        return float(passed.mean()),float(safe.mean()),float(np.quantile(margins,.1))
    p,ps,pm=single(prior_geoms)
    q,qs,qm=single(posterior_geoms)
    return dict(prior_pass=p,prior_safe=ps,prior_margin=pm,
                posterior_pass=q,posterior_safe=qs,posterior_margin=qm,
                worst_pass=min(p,q),worst_safe=min(ps,qs),
                worst_margin=min(pm,qm))


def _v7_shortlist(candidates, prior_geoms, posterior_geoms, budget,
                  *,margin_ratio=.015,limit=24):
    """Nested candidate families: blind, k1, ..., k_visible.

    At each visibility level all lower-information candidate families remain
    available. The *realized* success rate is not asserted monotonic.
    """
    groups={}
    for item in candidates:
        theta=item['theta']
        if np.linalg.norm(theta)<1e-12:continue
        family=item['source']; group=groups.setdefault(family,[])
        if any(np.linalg.norm(theta-other['theta'])<.006*budget for other in group):continue
        risk=_acceptance_metrics(theta,prior_geoms,posterior_geoms,margin_ratio)
        prior=[g.evaluate_shift(theta) for g in prior_geoms]
        post=[g.evaluate_shift(theta) for g in posterior_geoms]
        group.append(dict(item, **risk,
                          prior_geometric=float(np.mean([r['total'] for r in prior])),
                          posterior_geometric=float(np.mean([r['total'] for r in post])),
                          power=float(np.linalg.norm(theta)/budget)))
    if not groups:raise RuntimeError('No nonzero V7 proposals')
    def risk_order(x):
        return (x['worst_pass'],x['worst_safe'],
                max(x['prior_geometric'],x['posterior_geometric']),
                -x['power'])
    # Reserve the highest-acceptance candidate of EVERY smaller visibility,
    # including the blind policy; if this is omitted a richer policy can
    # accidentally lose the baseline option during shortlist truncation.
    chosen=[]
    def push(x):
        if not any(np.linalg.norm(x['theta']-o['theta'])<.002*budget for o in chosen):
            chosen.append(x)
    for family in sorted(groups,key=lambda f:(f!='blind',int(f[1:]) if f.startswith('k') and f[1:].isdigit() else 100)):
        pool=groups[family]
        for key in (risk_order,lambda x:(x['worst_safe'],x['worst_pass'],-x['power']),
                    lambda x:(x['worst_pass'],x['prior_geometric'],x['posterior_geometric'])):
            push(max(pool,key=key))
    # Preserve sign AND magnitude diversity on the gradient direction. V7
    # otherwise kept only near-zero, high-pass vectors in the shortlist, so
    # most candidates looked harmless to the local-MSE test.
    for special in ('direct-loss','persistent-loss'):
        direct=groups.get(special,[])
        if direct:
            for band in ((0,.06),(.06,.2),(.2,.4),(.4,1.01)):
                choices=[x for x in direct if band[0]<=x['power']<band[1]]
                if choices:push(max(choices,key=risk_order))
            if special=='direct-loss':
                for sign in (1.,-1.):
                    signed=[x for x in direct if sign*x['theta'][0]>0.]
                    if signed: push(max(signed,key=risk_order))
    all_items=[x for xs in groups.values() for x in xs]
    # Risk-first ranking and a couple of low-power alternatives.
    for x in sorted(all_items,key=risk_order,reverse=True):
        push(x)
        if len(chosen)>=limit:break
    return chosen[:limit]


def _disjoint_local_batch_sets(trainloader, *, seed, count):
    """Deterministic disjoint local train/validation batches for proxy selection.

    Only uses the malicious client's OWN dataset. When the local partition is
    too small for 2 full batches, retain a labelled resampling fallback.
    """
    import torch
    from torch.utils.data import DataLoader, Subset
    ds=trainloader.dataset
    bsize=int(trainloader.batch_size or 32)
    n=int(len(ds))
    if bsize<1 or n<2:
        raise RuntimeError('Not enough attacker-local data for independent proxy validation')
    rng=torch.Generator().manual_seed(int(seed)+173)
    ix=torch.randperm(n,generator=rng).tolist()
    per=min(max(1,int(count))*bsize,n//2)
    first=ix[:per]; second=ix[per:2*per]
    # Reuse any custom collation used by this local training loader.
    collate=getattr(trainloader,'collate_fn',None)
    train_batches=list(DataLoader(Subset(ds,first),batch_size=bsize,shuffle=False,
                                  collate_fn=collate))
    holdout_batches=list(DataLoader(Subset(ds,second),batch_size=bsize,shuffle=False,
                                    collate_fn=collate))
    if not train_batches or not holdout_batches:
        raise RuntimeError('Disjoint local proxy validation could not sample batches')
    return train_batches,holdout_batches, dict(train_examples=len(first),
                                              holdout_examples=len(second))


def _v7_model_rerank(shortlist, prior_geoms, posterior_geoms,
                     global_state, global_flat, trained_model, trainloader,
                     *, seed, k, score_batches=2, risk_target=.90,
                     persistent_displacement=None, temporal_weight=.05):
    """V10: first apply a *proxy* acceptance constraint, then maximize local harm.

    Never treat simulated acceptance frequency as a calibrated probability of
    server acceptance. This stage is an offline surrogate based only on the
    attacker's local data and delayed/own observations. If no supported
    positive-gain candidate survives, submit the benign update (not a fake
    successful attack). Temporal alignment is a separate regularizer/ablation,
    NOT a true multi-round retraining simulation.
    """
    if not shortlist:
        raise RuntimeError('No candidate from V9 proposal generator')

    def select_scenarios(geoms):
        return [geoms[int(i)] for i in np.unique(np.linspace(
            0, len(geoms)-1, min(5, len(geoms)), dtype=int))]

    groups = [('prior', select_scenarios(prior_geoms))]
    if k:
        groups.append(('posterior', select_scenarios(posterior_geoms)))
    posterior_weight = min(.85, .20 + .16*k) if k else 0.
    real_local_loss = trained_model is not None and trainloader is not None
    sample_info=dict(train_examples=0,holdout_examples=0)
    if real_local_loss:
        batches, holdout_batches, sample_info = _disjoint_local_batch_sets(
            trainloader, seed=seed, count=max(1,int(score_batches)))
        model = copy.deepcopy(trained_model).cpu()
        references={}
        for name, gs in groups:
            refs=[]
            for g in gs:
                baseline=g.aggregate_delta(np.zeros(len(g.basis)),baseline=True)
                model.load_state_dict(_state_like(global_state,global_flat+baseline),strict=True)
                refs.append((float(_local_mse(model,batches)),
                             float(_local_mse(model,holdout_batches))))
            references[name]=refs
        ref=float(np.mean([v[0] for arr in references.values() for v in arr]))
    else:
        # Synthetic unit tests only; no measured MSE is claimed.
        ref=0.

    def gains_for(item):
        if not real_local_loss:
            a=float(item['prior_geometric'])
            b=float(item['posterior_geometric']) if k else a
            g=(1-posterior_weight)*a+posterior_weight*b
            return g,a,b,min(a,b),g,g
        vals={}
        for name, gs in groups:
            vals[name]=[]
            for g,(base_loss,base_holdout) in zip(gs,references[name]):
                agg=g.aggregate_delta(item['theta'])
                model.load_state_dict(_state_like(global_state,global_flat+agg),strict=True)
                vals[name].append((float(_local_mse(model,batches)-base_loss),
                                   float(_local_mse(model,holdout_batches)-base_holdout)))
        a=float(np.mean([v[0] for v in vals['prior']]))
        b=float(np.mean([v[0] for v in vals['posterior']])) if k else a
        ah=float(np.mean([v[1] for v in vals['prior']]))
        bh=float(np.mean([v[1] for v in vals['posterior']])) if k else ah
        train_gain=(1-posterior_weight)*a+posterior_weight*b
        holdout_gain=(1-posterior_weight)*ah+posterior_weight*bh
        all_gains=np.array([min(g,h) for group in vals.values() for g,h in group])
        # Conservative criterion: a candidate is only genuinely predicted to
        # damage if both independent local partitions predict positive harm.
        robust_gain=min(train_gain,holdout_gain)
        return robust_gain,a,b,float(np.quantile(all_gains,.25)),train_gain,holdout_gain

    old=np.zeros(prior_geoms[0].basis.shape[1],dtype=float)
    if persistent_displacement is not None:
        old=np.asarray(persistent_displacement,dtype=float).reshape(-1)
        if old.shape!=(prior_geoms[0].basis.shape[1],):
            raise ValueError('Invalid previous attacker displacement for temporal regularizer')
    prev_norm=float(np.linalg.norm(old))
    def alignment(item):
        if prev_norm<=1e-12:return 0.
        theta=item['theta']@prior_geoms[0].basis
        norm=float(np.linalg.norm(theta))
        return float(np.dot(theta,old)/(norm*prev_norm)) if norm>1e-12 else 0.

    rankings=[]
    for item in shortlist:
        predicted, pg, ig, q25,train_gain,holdout_gain=gains_for(item)
        # Availability of richer information changes the weights of the
        # simulated worlds; we do NOT fabricate contemporary honest updates.
        estimated_pass=((1-posterior_weight)*item['prior_pass']
                        +posterior_weight*item['posterior_pass'])
        cos=alignment(item)
        downside_penalty=.25*max(0.,-q25)
        norm_penalty=.002*ref*float(item['power'])
        # Temporal component cannot make a non-damaging candidate valid.
        consistency_bonus=(min(.5*max(predicted,0.),
                               max(0.,temporal_weight)*ref)*cos)
        # V13: discourage candidates that look damaging only on one local
        # split. The baseline (zero injection) is used only for comparison.
        split_disagreement=abs(train_gain-holdout_gain)
        adjusted=(predicted-downside_penalty-norm_penalty
                  +consistency_bonus-.10*split_disagreement)
        rankings.append(dict(item=item,gain=predicted,prior_gain=pg,
                    posterior_gain=ig,q25=q25,train_gain=train_gain,
                    holdout_gain=holdout_gain,estimated_pass=estimated_pass,
                    alignment=cos,consistency_bonus=consistency_bonus,
                    adjusted=adjusted))
    # Test a fixed, pre-registered proxy acceptance constraint. Never adjust
    # it after seeing the server outcome. Pass-rate is not a posterior P(real).
    feasible=[x for x in rankings if x['estimated_pass']+1e-12>=risk_target]
    minimum_gain=(max(1e-10,ref*1e-4) if real_local_loss else 1e-12)
    damaging=[x for x in feasible if x['gain']>minimum_gain and x['adjusted']>0.]
    if damaging:
        best=max(damaging,key=lambda x:(x['adjusted'],x['gain'],x['estimated_pass']))
        item=best['item']
        reason=''
    else:
        # V11: No hidden benign fallback in ATTACK simulations. A nonzero
        # best-effort candidate is submitted even at 0% visibility. The proxy
        # MUST NOT claim success: acceptance and damage are measured at server.
        if feasible:
            candidates=feasible
            reason='best_effort_no_positive_gain'
            best=max(candidates,key=lambda x:(x['adjusted'],x['gain'],x['estimated_pass']))
        else:
            reason='best_effort_risk_unmet'
            # Always attempt a nonzero update, but prioritize genuinely
            # positive train AND holdout gain before mere geometric pass-rate.
            # Risk remains an explicitly reported model estimate, not a P(real).
            positive=[x for x in rankings if x['gain']>minimum_gain
                      and x['train_gain']>minimum_gain
                      and x['holdout_gain']>minimum_gain]
            risk_floor=max(.25,min(.75,risk_target-.20))
            credible=[x for x in positive if x['estimated_pass']>=risk_floor]
            if credible:
                best=max(credible,key=lambda x:(x['adjusted'],x['estimated_pass']))
            else:
                best=max(rankings,key=lambda x:(x['estimated_pass']
                       +.25*np.tanh(x['adjusted']/max(ref,1e-8)),
                       x['gain'],-x['item']['power']))
        item=best['item']
        if np.linalg.norm(item['theta'])<=1e-12:
            raise RuntimeError('V11 best-effort candidate is benign: invalid search shortlist')
    gain=float(best['gain'])
    return item,dict(reference_mse=ref,candidate_mse=ref+gain,
                     predicted_gain=gain,prior_gain=best['prior_gain'],
                     posterior_gain=best['posterior_gain'],
                     lower_quartile=best['q25'],posterior_weight=posterior_weight,
                     candidates_examined=len(shortlist),
                     acceptance_tier=int(not reason),
                     robust_acceptance=float(best['estimated_pass']),
                     robust_safe_rate=float(item.get('worst_safe',0.)),
                     risk_rank=(int(not reason),best['estimated_pass'],gain),
                     v8_frontier_floor=risk_target,
                     v8_damaging_available=len(damaging),
                     v9_relaxed_frontier=0,
                     v8_predicted_positive=int(gain>0.),
                     v8_damaging_selected=int(not reason),
                     v11_best_effort_reason=reason,
                     v10_fallback_reason=reason,
                     v10_proxy_acceptance_estimate=float(best['estimated_pass']),
                     v10_temporal_alignment=float(best['alignment']),
                     v10_temporal_bonus=float(best['consistency_bonus']),
                     v10_loss_proxy_is_model=int(real_local_loss),
                     v10_feasible_candidates=len(feasible),
                     v13_train_gain=float(best['train_gain']),
                     v13_holdout_gain=float(best['holdout_gain']),
                     v13_disjoint_train_examples=sample_info['train_examples'],
                     v13_disjoint_holdout_examples=sample_info['holdout_examples'],
                     v13_holdout_positive=int(best['holdout_gain']>minimum_gain))


def _v8_direct_loss_candidates(basis,budget,seeds):
    """Guarantee that damage-directed alternatives reach risk evaluation.

    The first basis vector is the up-to-date local MSE ascent axis. Include
    both signs as an ablation, not only the acceptance-maximizing directions.
    """
    if len(basis)==0:return []
    axis=np.zeros(len(basis));axis[0]=1.
    proposals=[]
    for sign in (1.,-1.):
        for power in (.01,.025,.05,.10,.20,.35,.50,.75):
            proposals.append(dict(theta=sign*power*budget*axis,source='direct-loss'))
    for base in seeds[:5]:
        t=base['theta']
        for power in (.02,.05,.1,.20):
            v=t+power*budget*axis
            norm=float(np.linalg.norm(v))
            if norm>budget:v=v*budget/norm
            proposals.append(dict(theta=v,source='direct-loss'))
    return proposals


def _v9_consistency_candidates(basis, budget, previous_own_axis):
    """Candidate updates that may maintain an attack direction over rounds.

    Caller provides only the previous *attacker-owned* displacement, never
    observed peers (except for the separate exact t-1 scenario builder).
    All proposals are evaluated under the unchanged simulated defense.
    """
    if len(basis)==0 or np.linalg.norm(previous_own_axis)<1e-12:
        return []
    persist = previous_own_axis@basis.T
    norm = float(np.linalg.norm(persist))
    if norm<1e-9:
        raise RuntimeError('Own persistent direction not represented by proxy basis')
    persist /= norm
    grad = np.zeros(len(basis),dtype=np.float64)
    grad[0] = 1.0
    directions = [persist, _unit(.65*persist+.35*grad),
                  _unit(.35*persist+.65*grad)]
    out=[]
    for direction in directions:
        if float(np.linalg.norm(direction))<1e-12: continue
        for strength in (.02,.05,.1,.2,.35,.5,.75):
            out.append(dict(theta=budget*strength*direction, source='persistent-loss'))
    return out


def select_sa_joint_poison(
    benign_state, global_state, xuv_state, history, target_axis,
    *, observed_peer_updates=None, observed_peer_ids=None,
    peer_memory_updates=None, peer_memory_ids=None, peer_memory_rounds=None,
    current_round=None, previous_observed_peer_updates=None,
    persistent_displacement=None, num_honest=4,
    trials=24, minimum_pass_rate=.90, margin_ratio=.015,
    std_factor=1., seed=42, steps=180,
    max_budget_factor=1.5, min_expansion_ratio=0.,
    selection_weight=2., expansion_weight=.25,
    center_weight=.5, require_selection_boost=False,
    trained_model=None, trainloader=None, local_batches=1,
    local_scenarios=6, exact_shortlist=12, temporal_weight=.05,
) -> tuple[Any,dict]:
    """V11 delayed+memory SA joint: four honest, one attacker.

    Blind and informed SA are BOTH searched. Candidate ordering is not
    manually changed by visibility labels, and the actual server decision is
    never fed into this function. More information adds an option; it does not
    guarantee a nondecreasing realized MSE for one random 20-round run.
    """
    if int(num_honest)!=4 or len(np.asarray(target_axis).reshape(-1))==0:
        raise ValueError('V6 requires 4 honest + 1 attacker and nonempty loss axis')
    if not (0<=minimum_pass_rate<=1 and 0<=margin_ratio<1):
        raise ValueError('Invalid risk parameters')
    own_flat=flatten_float_state(benign_state).numpy().astype(np.float64)
    global_flat=flatten_float_state(global_state).numpy().astype(np.float64)
    xuv_flat=flatten_float_state(xuv_state).numpy().astype(np.float64)
    own=own_flat-global_flat
    d=len(own_flat)
    axis=_unit(np.asarray(target_axis,dtype=np.float64).reshape(-1))
    if axis.size!=d or not np.isfinite(axis).all() or np.linalg.norm(axis)<1e-12:
        raise ValueError('Invalid/zero current-round local MSE axis')
    hist=np.asarray(history,dtype=np.float64)
    if not hist.size:hist=np.empty((0,d),dtype=np.float64)
    obs=np.asarray(observed_peer_updates,dtype=np.float64) if observed_peer_updates is not None else np.empty((0,d))
    if not obs.size:obs=np.empty((0,d),dtype=np.float64)
    if obs.ndim!=2 or obs.shape[1]!=d or hist.ndim!=2 or hist.shape[1]!=d or not 0<=len(obs)<=4:
        raise ValueError('Only 0..4 stale observed peers of correct dimension allowed')
    if not np.isfinite(obs).all() or not np.isfinite(hist).all():
        raise ValueError('Nonfinite observed updates')
    k=len(obs)
    obs_ids=list(range(k)) if observed_peer_ids is None else list(observed_peer_ids)
    if len(obs_ids)!=k or len(set(obs_ids))!=k or any(int(x) not in range(4) for x in obs_ids):
        raise ValueError('Observed peer IDs must be a distinct subset of 0..3')
    m=np.asarray(peer_memory_updates,dtype=np.float64) if peer_memory_updates is not None else np.empty((0,d))
    if not m.size:m=np.empty((0,d),dtype=np.float64)
    mids=np.asarray(peer_memory_ids if peer_memory_ids is not None else [],dtype=int)
    mr=np.asarray(peer_memory_rounds if peer_memory_rounds is not None else [],dtype=int)
    if m.ndim!=2 or m.shape[1]!=d or mids.shape!=(len(m),) or mr.shape!=(len(m),):
        raise ValueError('Invalid historic peer memory')
    if len(m) and (current_round is None or np.any(mr>=int(current_round)-1)):
        raise ValueError('Historic memory must be from t-2 or earlier')
    if previous_observed_peer_updates is not None:
        raise ValueError('V9 strict t-1 protocol forbids peer observations from t-2')
    forecast_pairs,forecast_norm=0,0.0
    if persistent_displacement is None:
        persistent=np.zeros(d,dtype=np.float64)
    else:
        persistent=np.asarray(persistent_displacement,dtype=np.float64).reshape(-1)
        if persistent.shape!=(d,) or not np.isfinite(persistent).all():
            raise ValueError('Previous attacker-owned displacement has invalid dimension/content')
    persistent_norm=float(np.linalg.norm(persistent))
    persistent_axis=_unit(persistent) if persistent_norm>1e-12 else np.zeros(d)
    persistent_alignment=float(persistent_axis@axis) if persistent_norm>1e-12 else 0.
    causal_diag=causal_forecast_diagnostics(obs,obs_ids,m,mids,mr,
                                            current_round=current_round)
    budget=max(float(np.linalg.norm(xuv_flat-own_flat)),
               .05*float(np.linalg.norm(own)),
               1e-6*max(float(np.linalg.norm(own_flat)),1.))*max_budget_factor
    if budget<=1e-12 or not np.isfinite(budget):raise RuntimeError('Invalid V6 displacement budget')
    trials=max(8,int(trials))
    # Prior is built WITHOUT any observed peer, always using the same seed
    # for a given local model/history; posterior is an additional option.
    none=np.empty((0,d))
    prior=five_client_scenarios(own,hist,none,trials,seed+111)
    # Snapshot subsets MUST be nested and ordered identically in all runs.
    # Additional visibility adds families; it never replaces a blind family.
    observed_families=[]
    for j in range(1,k+1):
        raw=five_client_scenarios(own,hist,obs[:j],trials,seed+111,
                 observed_ids=obs_ids[:j],memory_updates=m,memory_ids=mids,
                 memory_rounds=mr,current_round=current_round)
        # V11: only intercepted history from t-2 and earlier is kept in memory.
        # Real peer information at time t remains unavailable.
        # V9 strict temporal rule: scenarios depend on the received t-1
        # snapshots and public/own histories, never peer-specific t-2 values.
        shadow=raw
        bb=_make_basis(axis,own,hist,obs[:j],[p.center_h for p in shadow])
        observed_families.append((f'k{j}',bb,shadow))
    posterior=observed_families[-1][2] if k else prior
    blind_basis=_make_basis(axis,own,hist,none,[p.center_h for p in prior])
    # Own past attack direction is not a peer observation; it is admissible
    # also at 0% visibility and is represented exactly in the shared basis.
    extra=[persistent_axis] if persistent_norm>1e-12 else []
    full_basis=_orthonormal_basis(list(blind_basis)+extra+[
         row for _,basis,_ in observed_families for row in basis],
         max_vectors=min(d,5*(k+1)+1))
    if not len(full_basis):raise RuntimeError('No V6 search basis')
    geom_prior=[_Geometry(s.h,own,full_basis,axis,std_factor) for s in prior]
    geom_post=[_Geometry(s.h,own,full_basis,axis,std_factor) for s in posterior]
    # Scientific fairness: the same SA iteration budget at every visibility.
    # The blind search and each nested visible-family search share the budget.
    # Without this, 100% visibility would receive 5x the SA steps of 0%.
    total_budget_steps=max(8,int(steps))
    family_budget_steps=max(8,int(math.ceil(total_budget_steps/(k+1))))
    controls=dict(seed=seed+7,steps=family_budget_steps,min_pass_rate=minimum_pass_rate,
       margin_ratio=margin_ratio,selection_weight=selection_weight,
       expansion_weight=expansion_weight,center_weight=center_weight,
       require_selection_boost=require_selection_boost)
    def generate(source,source_basis,source_scenarios):
        gs=[_Geometry(s.h,own,source_basis,axis,std_factor) for s in source_scenarios]
        ranked,n=_anneal(gs,source_basis,budget,**controls)
        reduced,m=_power_backoff_candidates(ranked,gs,source_basis,budget,
            minimum_pass_rate=minimum_pass_rate,margin_ratio=margin_ratio,
            selection_weight=selection_weight,expansion_weight=expansion_weight,
            center_weight=center_weight,require_selection_boost=require_selection_boost)
        # Keep enough low-power candidates for V5's overly aggressive late rounds.
        items=_transfer_candidates(ranked[:18]+reduced[:18],source_basis,full_basis,budget,source)
        return items,n+m
    candidates,n_evaluated=generate('blind',blind_basis,prior)
    for family,bb,shadow in observed_families:
        more,n=generate(family,bb,shadow)
        candidates.extend(more)
        n_evaluated+=n
    # Preserve original JOINT shift/expansion candidate families. Direct
    # local-loss families are additional and specifically test whether 5-client
    # damage is due to direct contribution rather than selection-only.
    candidates.extend(_v8_direct_loss_candidates(full_basis,budget,candidates[:5]))
    candidates.extend(_v9_consistency_candidates(full_basis,budget,persistent_axis))
    shortlist=_v7_shortlist(candidates,geom_prior,geom_post,budget,
                            margin_ratio=margin_ratio,
                            limit=max(56,min(72,int(exact_shortlist)+52)))
    selected,loss_report=_v7_model_rerank(shortlist,geom_prior,geom_post,
       global_state,global_flat,trained_model,trainloader,
       seed=seed,k=k,score_batches=max(1,int(local_batches)),
       risk_target=minimum_pass_rate,
       persistent_displacement=persistent,temporal_weight=temporal_weight)
    theta=selected['theta']
    if np.linalg.norm(theta)>1e-12:
        modified,actual_norm,power_ratio=_nonbenign_state(
           benign_state,own_flat,theta,full_basis,budget)
    else:
        modified,actual_norm,power_ratio=benign_state,0.,0.
    prior_pass=selected['prior_pass'];post_pass=selected['posterior_pass']
    mixture_pass=(1-loss_report['posterior_weight'])*prior_pass+loss_report['posterior_weight']*post_pass
    v0=_score(theta,geom_prior,risk_target=minimum_pass_rate,margin_target=margin_ratio,
              selection_weight=selection_weight,expansion_weight=expansion_weight,
              center_weight=center_weight,require_selection_boost=require_selection_boost,
              scale=budget/5.)
    vin=_score(theta,geom_post,risk_target=minimum_pass_rate,margin_target=margin_ratio,
              selection_weight=selection_weight,expansion_weight=expansion_weight,
              center_weight=center_weight,require_selection_boost=require_selection_boost,
              scale=budget/5.)
    # Telemetry has explicit prior and posterior fields; the old pass-rate
    # column is now the conservative dual-ensemble score, NOT a calibrated P.
    detail=dict(alpha=actual_norm/max(float(np.linalg.norm(xuv_flat-own_flat)),1e-12),
      direction='sa_joint_v13_proxy_validation',proxy_pass_rate=mixture_pass,
      proxy_safe_candidate=bool(mixture_pass>=minimum_pass_rate),
      proxy_margin_p10=float(min(v0['p10'],vin['p10'])),
      no_safe=bool(mixture_pass<minimum_pass_rate),
      effective_norm=actual_norm,candidates_evaluated=n_evaluated,
      sa_selection_only=(1-loss_report['posterior_weight'])*v0['selection']+loss_report['posterior_weight']*vin['selection'],
      sa_direct_only=(1-loss_report['posterior_weight'])*v0['direct']+loss_report['posterior_weight']*vin['direct'],
      sa_total=(1-loss_report['posterior_weight'])*v0['total']+loss_report['posterior_weight']*vin['total'],
      sa_center_shift=(1-loss_report['posterior_weight'])*v0['center']+loss_report['posterior_weight']*vin['center'],
      sa_radius_increase=(1-loss_report['posterior_weight'])*v0['dilation']+loss_report['posterior_weight']*vin['dilation'],
      sa_honest_recovered=vin['recovered'],sa_honest_lost=vin['lost'],
      sa_score=vin['score'],sa_dimension=len(full_basis),sa_budget=budget,
      sa_require_selection_boost=int(require_selection_boost),
      sa_proxy_honest_clients=4,sa_proxy_total_clients=5,sa_attacker_nominal_share=.2,
      sa_power_fraction=power_ratio,sa_attack_attempted=int(actual_norm>0.),
      sa_best_effort=int(bool(loss_report['v11_best_effort_reason']) and actual_norm>0.),
      reference_mse=loss_report['reference_mse'],
      candidate_mse=loss_report['candidate_mse'],
      predicted_gain=loss_report['predicted_gain'],
      sa_v6_family=selected['source'],
      sa_v6_prior_pass=prior_pass,sa_v6_posterior_pass=post_pass,
      sa_v6_prior_gain=loss_report['prior_gain'],
      sa_v6_posterior_gain=loss_report['posterior_gain'],
      sa_v6_downside=loss_report['lower_quartile'],
      sa_v6_posterior_weight=loss_report['posterior_weight'],
      sa_v6_finalists=loss_report['candidates_examined'],
      sa_v7_family=selected['source'],sa_v7_worst_pass=selected['worst_pass'],
      sa_v7_worst_safe=selected['worst_safe'],
      sa_v7_worst_margin=selected['worst_margin'],
      sa_v7_prior_safe=selected['prior_safe'],
      sa_v7_posterior_safe=selected['posterior_safe'],
      sa_v7_level_count=k+1,
      sa_v7_acceptance_tier=loss_report['acceptance_tier'],
      sa_v8_forecast_pairs=forecast_pairs,
      sa_v8_forecast_norm=forecast_norm,
      sa_v8_risk_frontier=loss_report['v8_frontier_floor'],
      sa_v8_positive_candidates=loss_report['v8_damaging_available'],
      sa_v8_predicted_positive=loss_report['v8_predicted_positive'],
      sa_v8_damaging_selected=loss_report['v8_damaging_selected'],
      sa_v9_persistent_available=int(persistent_norm>1e-12),
      sa_v9_persistent_alignment=persistent_alignment,
      sa_v9_relaxed_frontier=int(loss_report['v9_relaxed_frontier']),
      sa_v9_candidate_family=selected['source'],
      sa_v9_score_gain=loss_report['predicted_gain'],
      sa_v10_fallback_reason='',  # V11 never silently submits benign after warmup
      sa_v11_best_effort_reason=loss_report['v11_best_effort_reason'],
      sa_v11_proxy_mode='four_honest_delayed_memory_equal_count',
      sa_v11_memory_count=len(m),
      sa_v13_forecast_pairs=causal_diag['pairs'],
      sa_v13_forecast_transition_norm=causal_diag['mean_transition_norm'],
      sa_v13_backtest_pairs=causal_diag['backtest_pairs'],
      sa_v13_backtest_carry_error=causal_diag['carry_error_norm'],
      sa_v13_backtest_trend_error=causal_diag['trend_error_norm'],
      sa_v13_train_gain=loss_report['v13_train_gain'],
      sa_v13_budget_requested=total_budget_steps,
      sa_v13_steps_per_family=family_budget_steps,
      sa_v13_steps_scheduled=family_budget_steps*(k+1),
      sa_v13_family_count=k+1,
      sa_v13_holdout_gain=loss_report['v13_holdout_gain'],
      sa_v13_train_examples=loss_report['v13_disjoint_train_examples'],
      sa_v13_holdout_examples=loss_report['v13_disjoint_holdout_examples'],
      sa_v13_holdout_positive=loss_report['v13_holdout_positive'],
      sa_v10_feasible_candidates=loss_report['v10_feasible_candidates'],
      sa_v10_proxy_acceptance_estimate=loss_report['v10_proxy_acceptance_estimate'],
      sa_v10_temporal_alignment=loss_report['v10_temporal_alignment'],
      sa_v10_temporal_bonus=loss_report['v10_temporal_bonus'],
      sa_v10_loss_proxy_is_model=loss_report['v10_loss_proxy_is_model'])
    return modified,detail
