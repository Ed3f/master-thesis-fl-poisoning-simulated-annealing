#!/usr/bin/env python3
"""Read-only integrity checks for Lombardi SA-Joint V13 standalone install."""
from __future__ import annotations
import argparse,ast,hashlib,json,tomllib
from pathlib import Path

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,default=Path('.'));a=p.parse_args()
    r=a.repo.expanduser().resolve();m=json.loads((r/'SA_JOINT_V13_STANDALONE_MANIFEST.json').read_text(encoding='utf8'))
    checks={**m['after_sha256'],**m['added_sha256']}
    for rel,expected in checks.items():
        f=r/rel
        if not f.is_file() or sha(f)!=expected:raise SystemExit(f'FAILED integrity: {rel}')
    code=(r/'LSTMfederated/server_app.py').read_text(encoding='utf8')
    tr=ast.parse(code)
    classes=[n for n in tr.body if isinstance(n,ast.ClassDef) and n.name=='DistanceBasedDefenseStrategy']
    assert len(classes)==1
    source=ast.get_source_segment(code,classes[0])
    assert hashlib.sha256(source.encode()).hexdigest()==m['defense_class_sha256']
    mains=[n for n in tr.body if isinstance(n,ast.FunctionDef) and n.name=='main']
    assert len(mains)==1
    assigns=[s for s in ast.walk(mains[0]) if isinstance(s,ast.Assign)
             and len(s.targets)==1 and isinstance(s.targets[0],ast.Name)
             and s.targets[0].id=='strategy']
    assert len(assigns)==1 and isinstance(assigns[0].value,ast.Call)
    assert isinstance(assigns[0].value.func,ast.Name) and assigns[0].value.func.id=='DistanceBasedDefenseStrategy'
    assert any(kw.arg=='malicious_id' and isinstance(kw.value,ast.Constant) and kw.value.value==4
               for kw in assigns[0].value.keywords)
    cfg=tomllib.loads((r/'pyproject.toml').read_text(encoding='utf8'))['tool']['flwr']
    assert cfg['app']['components']['serverapp']=='LSTMfederated.server_app:app'
    assert cfg['app']['components']['clientapp']=='LSTMfederated.client_app:app'
    assert cfg['app']['config']['local-epochs']==1
    assert cfg['app']['config']['malicious-ids']=='4'
    assert cfg['federations']['local-simulation']['options']['num-supernodes']==5
    assert m['honest_ids']==[0,1,2,3] and m['attacker_id']==4
    from importlib.util import spec_from_file_location,module_from_spec
    module=r/'LSTMfederated/thesis_runtime.py'
    assert 'for past in range(1,t)' in module.read_text(encoding='utf8')
    # Import helpers without Flower, through installed package on sys.path.
    import sys
    sys.path.insert(0,str(r))
    from LSTMfederated.thesis_runtime import fixed_peer_ids, HONEST_IDS
    import numpy as np
    assert HONEST_IDS==(0,1,2,3)
    order=fixed_peer_ids(100,42)
    for k in (0,25,50,75,100):
        ids=fixed_peer_ids(k,42)
        assert len(ids)==k//25 and ids==order[:k//25]
    print('OK: standalone files unchanged (SHA-256)')
    print('OK: original DistanceBasedDefenseStrategy class unchanged')
    print('OK: active server strategy DistanceBasedDefenseStrategy, malicious_id=4')
    print('OK: 5 clients, attacker=4, local-epochs=1, original Flower entrypoints')
    print('OK: fixed peers nested by visibility; t-1 temporal protocol (source structural check)')
    print('VERIFIED (static). Full Flower runtime remains a separate validation.')
if __name__=='__main__':main()
