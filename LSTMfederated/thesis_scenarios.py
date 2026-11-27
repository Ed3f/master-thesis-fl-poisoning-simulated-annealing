"""Five-client forecast V13-C: one adversary, four honest synthetic/delayed peers.

Observed peer updates are at t-1 only. Older intercepted updates are stored
with their original source round; last observation and between-round trends
inform statistical estimates for missing peer IDs, never treated as t peers.
At 0% the forecast uses attacker-local update + public global history only.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

HONEST_CLIENTS=4
TOTAL_CLIENTS=5

@dataclass
class Scenario:
    h: np.ndarray
    mode: str='unknown'
    def __post_init__(self):
        self.h=np.asarray(self.h,dtype=np.float64)
        if self.h.ndim!=2 or self.h.shape[0]!=HONEST_CLIENTS or not np.isfinite(self.h).all():
            raise ValueError('Scenario must contain four finite honest vectors')
        self.center_h=self.h.mean(axis=0)

def _unit(v):
    n=float(np.linalg.norm(v))
    return v/n if n>1e-12 else np.zeros_like(v)

def _walk_forward_trend_alpha(history_pairs):
    """Past-only ridge calibration of one-step velocity extrapolation.

    Each element is (source_round, honest_update). Backtest targets may use
    *only* rounds <= t-1. 0 means carry-forward, 1 means full linear trend.
    Insist on >=2 chronological backtests and >10% SSE improvement over
    carry-forward before adopting nonzero extrapolation.  High-dimensional
    forecasts are regularized heavily so one volatile transition cannot
    dominate a round. No global test labels or server verdicts are read.
    """
    pairs=sorted(history_pairs,key=lambda x:x[0])
    if len(pairs)<4:
        return 0.0
    steps=[]; targets=[]
    for i in range(2,len(pairs)):
        ra,ua=pairs[i-2]; rb,ub=pairs[i-1]; rc,uc=pairs[i]
        if not (ra<rb<rc):
            raise ValueError('Non-increasing historical peer rounds')
        velocity=(ub-ua)/float(rb-ra)
        step=velocity*float(rc-rb)
        steps.append(step)
        targets.append(uc-ub)
    if len(steps)<2:
        return 0.0
    # Ridge means little data -> stronger preference for the carry model.
    denom=sum(float(v@v) for v in steps)
    numer=sum(float(v@y) for v,y in zip(steps,targets))
    if denom<=1e-24:
        return 0.0
    regularizer=.40*denom
    alpha=float(np.clip(numer/(denom+regularizer),0.,.65))
    err_carry=sum(float(y@y) for y in targets)
    err_adjusted=sum(float((y-alpha*v)@(y-alpha*v)) for v,y in zip(steps,targets))
    if err_carry<=1e-24 or err_adjusted>=.90*err_carry:
        return 0.0
    return alpha


def five_client_scenarios(own, history, observed_t_minus_1, trials, seed,
                          *, observed_ids=None, memory_updates=None,
                          memory_ids=None, memory_rounds=None, current_round=None):
    own=np.asarray(own,dtype=np.float64).reshape(-1)
    d=len(own)
    hist=np.asarray(history,dtype=np.float64)
    obs=np.asarray(observed_t_minus_1,dtype=np.float64)
    if not hist.size:hist=np.empty((0,d))
    if not obs.size:obs=np.empty((0,d))
    if hist.ndim!=2 or obs.ndim!=2 or hist.shape[1]!=d or obs.shape[1]!=d:
        raise ValueError('Invalid shape for own/global/observed peer vectors')
    if len(obs)>4 or trials<8 or not np.isfinite(own).all() or not np.isfinite(hist).all() or not np.isfinite(obs).all():
        raise ValueError('Invalid scenario inputs')
    k=len(obs)
    ids=np.asarray(list(range(k)) if observed_ids is None else observed_ids,dtype=int)
    if ids.shape!=(k,) or np.any((ids<0)|(ids>3)) or len(set(ids.tolist()))!=k:
        raise ValueError('Invalid observed IDs')
    memory=np.asarray(memory_updates if memory_updates is not None else np.empty((0,d)),dtype=np.float64)
    if not memory.size:memory=np.empty((0,d))
    mids=np.asarray(memory_ids if memory_ids is not None else np.empty(0,dtype=int),dtype=int)
    rounds=np.asarray(memory_rounds if memory_rounds is not None else np.empty(0,dtype=int),dtype=int)
    if memory.ndim!=2 or memory.shape[1]!=d or mids.shape!=(len(memory),) or rounds.shape!=(len(memory),):
        raise ValueError('Invalid historic peer memory')
    if len(memory) and (current_round is None or np.any(rounds>=int(current_round)-1) or
                        np.any(rounds<1) or np.any((mids<0)|(mids>3))):
        raise ValueError('Historic peer memory must be from t-2 or earlier')
    if not np.isfinite(memory).all():raise ValueError('Nonfinite historical memory')
    # Calculate public/attacker-local drift and uncertainty without peeking at honest t.
    last=hist[-1] if len(hist) else own
    older=hist[-2] if len(hist)>1 else last
    median=np.median(hist[-min(4,len(hist)):],axis=0) if len(hist) else own
    global_drift=last-older
    local_drift=own-last
    anchor=.65*own+.35*last
    visible_center=obs.mean(axis=0) if k else anchor
    observed_dispersion=float(np.sqrt(np.mean(np.sum((obs-visible_center)**2,axis=1)))) if k>1 else 0.
    hist_dispersion=float(np.sqrt(np.mean(np.sum((hist[-min(4,len(hist)):]-median)**2,axis=1)))) if len(hist)>1 else 0.
    memory_dispersion=float(np.sqrt(np.mean(np.sum((memory-memory.mean(axis=0))**2,axis=1)))) if len(memory)>1 else 0.
    spread=max(observed_dispersion, .20*float(np.linalg.norm(own)),
               .3*hist_dispersion, .3*memory_dispersion, 1e-8)
    temporal=max(.20*float(np.linalg.norm(global_drift)),
                 .12*float(np.linalg.norm(local_drift)),.06*spread,1e-9)
    axes=[_unit(global_drift),_unit(local_drift),_unit(own-median),_unit(own)]
    axes=[x for x in axes if np.linalg.norm(x)>1e-12]
    if not axes:
        axis=np.zeros(d);axis[0]=1.;axes=[axis]
    latest={}
    trends={}
    for cid in range(4):
        matches=np.where(mids==cid)[0]
        if len(matches):
            latest_idx=int(matches[np.argmax(rounds[matches])])
            latest[cid]=(memory[latest_idx],int(rounds[latest_idx]))
            old=matches[rounds[matches]<rounds[latest_idx]]
            if len(old):
                old_idx=int(old[np.argmax(rounds[old])])
                gap=max(1,int(rounds[latest_idx]-rounds[old_idx]))
                trends[cid]=(memory[latest_idx]-memory[old_idx])/gap
    # V13 causal one-step residuals: only t-2 (memory) and t-1 (observed).
    # They quantify how uncertain a t-1-based prediction for t should be.
    innovations=[]
    latest_observed_trends={}
    trend_strength={}
    for cid, value in zip(ids.tolist(),obs):
        if cid in latest:
            previous, previous_round = latest[cid]
            gap=max(1,int(current_round)-1-previous_round)
            estimated_velocity=(value-previous)/gap
            latest_observed_trends[cid]=estimated_velocity
            innovations.append(float(np.linalg.norm(value-previous)))
            # Calibrate an extrapolation multiplier using only the same
            # selected peer's historical (round, update) pairs through t-1.
            # In previous V13 even a trend worse than carry was given >=0.10;
            # here carry is selected when trend has no demonstrated advantage.
            past_idx=np.where(mids==cid)[0]
            chronology=[(int(rounds[ii]),memory[ii]) for ii in past_idx]
            chronology.append((int(current_round)-1,value))
            trend_strength[cid]=_walk_forward_trend_alpha(chronology)
    # Use only observed transitions to expand uncertainty, never an admission
    # verdict or a true current-round peer update. At 0%, this is unavailable.
    transition_uncertainty=float(np.median(innovations)) if innovations else 0.
    spread=max(spread,.60*transition_uncertainty)
    temporal=max(temporal,.35*transition_uncertainty)
    known=dict(zip(ids.tolist(),obs))
    # A single observed peer is NOT a reliable estimate of the other three
    # station-specific non-IID client updates. Shrink the unseen-peer centre
    # toward the own/public prior, weighted by the number actually seen.
    unseen_center=(k/float(HONEST_CLIENTS))*visible_center + (1.-k/float(HONEST_CLIENTS))*anchor
    rng=np.random.default_rng(int(seed))
    modes=('carry','contract','expand','drift-plus','drift-minus','rotate','wide','local')
    out=[]
    for j in range(int(trials)):
        mode=modes[j%len(modes)]
        direction=axes[(j//len(modes))%len(axes)]
        common=np.zeros(d)
        if mode=='drift-plus':common=temporal*direction
        elif mode=='drift-minus':common=-temporal*direction
        elif mode=='wide':common=1.5*temporal*direction
        elif mode=='local':common=.75*temporal*_unit(local_drift)
        shrink={'contract':.65,'expand':1.35,'wide':1.5}.get(mode,1.)
        p=np.empty((4,d),dtype=np.float64)
        for cid in range(4):
            if cid in known:
                # Anchored at the real t-1 observation, *not* the current round.
                base=visible_center+shrink*(known[cid]-visible_center)
                # Dampened peer-specific extrapolation: observation is t-1,
                # NOT a current-round truth. Clip to avoid stale spikes.
                trend=latest_observed_trends.get(cid,global_drift)
                drift=trend_strength.get(cid,.20)*trend
                norm_drift=float(np.linalg.norm(drift))
                max_drift=.35*spread
                if norm_drift>max_drift:drift*=max_drift/norm_drift
                base=base+drift
                noise_scale=max(.12*temporal,.20*transition_uncertainty)
            elif cid in latest:
                old,round_seen=latest[cid]
                age=int(current_round)-round_seen
                confidence=1./(1.+.15*max(0,age-1))
                # Old observations move toward estimated current centre as they age.
                base=confidence*old+(1.-confidence)*visible_center
                # Temporal extrapolation is bounded to avoid exploding stale trends.
                drift=trends.get(cid,global_drift)
                bounded=drift*min(2.,float(age))
                bnorm=float(np.linalg.norm(bounded))
                maxdrift=.35*spread
                if bnorm>maxdrift:bounded*=maxdrift/bnorm
                base+=bounded
                noise_scale=spread*(.18+.06*np.sqrt(max(1,age)))
            else:
                # Never-observed peers are simulated from own local/global data.
                base=unseen_center+.50*spread*axes[(cid+j)%len(axes)]*((-1)**(cid+j))
                noise_scale=.65*spread
            jitter=rng.normal(size=d)
            norm=float(np.linalg.norm(jitter))
            if norm>1e-12:jitter/=norm
            p[cid]=base+common+noise_scale*(.75*jitter+.25*axes[(cid+j)%len(axes)])
        out.append(Scenario(p,mode))
    return out


def causal_forecast_diagnostics(observed_t_minus_1, observed_ids,
                                memory_updates, memory_ids, memory_rounds, *, current_round):
    """One-step drift diagnostics from legal observations only.

    Returns peer transitions whose newest source round is precisely t-1 and
    whose comparison snapshot is <=t-2. Never consumes server truth at t.
    """
    obs=np.asarray(observed_t_minus_1,dtype=np.float64)
    mids=np.asarray(memory_ids,dtype=int)
    mrounds=np.asarray(memory_rounds,dtype=int)
    memory=np.asarray(memory_updates,dtype=np.float64)
    if not len(obs):return dict(pairs=0,mean_transition_norm=0.,max_transition_norm=0.,backtest_pairs=0,carry_error_norm=0.,trend_error_norm=0.)
    if obs.ndim!=2 or memory.ndim!=2 or obs.shape[1]!=memory.shape[1]:
        raise ValueError('Causal diagnostic dimensions mismatch')
    if np.any(mrounds>=current_round-1):
        raise ValueError('Causal diagnostic received a future memory record')
    vals=[]
    errors_carry=[]
    errors_trend=[]
    for cid,vec in zip(observed_ids,obs):
        matches=np.where(mids==int(cid))[0]
        if not len(matches):continue
        i=int(matches[np.argmax(mrounds[matches])])
        dt=current_round-1-int(mrounds[i])
        if dt<=0:raise ValueError('Noncausal peer transition')
        vals.append(float(np.linalg.norm(vec-memory[i])/dt))
        older=matches[mrounds[matches]<mrounds[i]]
        if len(older):
            j=int(older[np.argmax(mrounds[older])])
            old_dt=int(mrounds[i]-mrounds[j])
            trend=(memory[i]-memory[j])/max(1,old_dt)
            errors_carry.append(float(np.linalg.norm(vec-memory[i])))
            errors_trend.append(float(np.linalg.norm(vec-(memory[i]+trend*dt))))
    return dict(pairs=len(vals),mean_transition_norm=float(np.mean(vals)) if vals else 0.,
                max_transition_norm=float(max(vals)) if vals else 0.,
                backtest_pairs=len(errors_trend),
                carry_error_norm=float(np.mean(errors_carry)) if errors_carry else 0.,
                trend_error_norm=float(np.mean(errors_trend)) if errors_trend else 0.)
