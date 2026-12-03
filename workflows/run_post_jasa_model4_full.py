"""Checkpointed 200-replication run for post-JASA Simulation Model 4."""
from __future__ import annotations
import csv,json,sys
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
PROJECT_ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / 'src'))
import numpy as np
from ibsdcode.definitive_protocol import MASTER_SEED,replication_seeds
from ibsdcode.explainability_experiments import ExplainabilityConfig,_models,evaluate_multiscale_model,generate_multiscale_simulation
OUTPUT=PROJECT_ROOT/'results'/'post_jasa_definitive_full'/'model4'
METHODS=('c_ibsd','f_ibsd');SCENARIOS=('coarse','intermediate','fine','mixed')
def write_csv(path,rows):
    if not rows:return
    fields=list(rows[0]);tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    tmp.replace(path)
def read_csv(path):
    if not path.is_file():return []
    with path.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
def run_cell(scenario,repetition,seed):
    c=ExplainabilityConfig();d=generate_multiscale_simulation(seed=seed,scenario=scenario,n_train_per_class=c.n_train_per_class,n_test_per_class=c.n_test_per_class,image_shape=c.image_shape,signal_strength=c.signal_strength,noise_scale=c.noise_scale,max_rotation_degrees=c.max_rotation_degrees,max_shift_pixels=c.max_shift_pixels)
    out=[]
    for method in METHODS:
        try:
            rows,arrays=evaluate_multiscale_model(_models(c,seed)[method],d,method=method)
            for row in rows:row.update(repetition=repetition,status='ok')
            out.extend(rows)
            if repetition==1:np.savez_compressed(OUTPUT/f'example_{scenario}_{method}.npz',**arrays)
        except Exception as e:
            out.append(dict(scenario=scenario,seed=seed,repetition=repetition,method=method,level=0,status='failed',error=f'{type(e).__name__}: {e}'))
    return out
def main():
    OUTPUT.mkdir(parents=True,exist_ok=True);seeds=replication_seeds(200);path=OUTPUT/'level_metrics.csv';rows=read_csv(path)
    done={(r['scenario'],int(r['repetition']),r['method']) for r in rows if int(r['level'])==5 or r['status']=='failed'}
    cells=[]
    for scenario in SCENARIOS:
        for rep,seed in enumerate(seeds,1):
            if not all((scenario,rep,m) in done for m in METHODS):cells.append((scenario,rep,seed))
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs=[ex.submit(run_cell,*c) for c in cells];complete=800-len(cells)
        for fut in as_completed(futs):rows.extend(fut.result());complete+=1;write_csv(path,rows)
        # no console per cell to avoid I/O; final audit below
    keys=[(r['scenario'],int(r['repetition']),r['method'],int(r['level'])) for r in rows]
    failures=sum(r['status']!='ok' for r in rows);expected=4*200*2*5
    audit={'status':'complete' if len(rows)==expected and len(set(keys))==expected and failures==0 else 'incomplete','expected_rows':expected,'observed_rows':len(rows),'duplicate_keys':len(keys)-len(set(keys)),'failed_fits':failures}
    (OUTPUT/'audit.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf-8')
    (OUTPUT/'protocol.json').write_text(json.dumps({'master_seed':MASTER_SEED,'n_replications':200,'scenarios':SCENARIOS,'methods':METHODS,'n_train_per_class':20,'n_test_per_class':150,'n_levels':5},indent=2)+'\n',encoding='utf-8')
    print(json.dumps(audit,indent=2))
if __name__=='__main__':main()
