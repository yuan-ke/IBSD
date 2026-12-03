"""Checkpointed 200-replication run for post-JASA Simulation Model 3."""
from __future__ import annotations
import csv, json, sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
PROJECT_ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / 'src'))
import numpy as np
from ibsdcode.definitive_protocol import MASTER_SEED,SAMPLE_SIZES,replication_seeds
from ibsdcode.experiments import (Model3OcclusionConfig,_make_dataset,_method_candidates,
    _positive_probability,select_one_standard_error)
from ibsdcode.metrics import binary_metrics,perturbation_summary
OUTPUT=PROJECT_ROOT/'results'/'post_jasa_definitive_full'/'model3'
METHODS=('c_ibsd','f_ibsd')

def write_csv(path,rows):
    if not rows:return
    fields=sorted({k for r in rows for k in r}); tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    tmp.replace(path)
def read_csv(path):
    if not path.is_file():return []
    with path.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))

def run_cell(n_train,repetition,seed):
    config=replace(Model3OcclusionConfig(),n_train_per_class=n_train,n_test_per_class=250)
    data=_make_dataset(config,'shape_hard',seed); out=[]
    for mi,method in enumerate(METHODS):
        mseed=int(seed+1009*mi)
        try:
            est,tune=select_one_standard_error(_method_candidates(method,config,mseed),data.X_train,data.y_train,n_splits=config.inner_folds,random_state=mseed)
            est.fit(data.X_train,data.y_train); acc={}
            for condition,X in data.X_tests.items():
                metrics=binary_metrics(data.y_test,_positive_probability(est,X));acc[condition]=metrics['balanced_accuracy']
                out.append(dict(n_train_per_class=n_train,repetition=repetition,data_seed=seed,fit_seed=mseed,method=method,condition=condition,status='ok',selected=tune['selected'],converged=bool(getattr(est,'converged_',True)),n_groups=getattr(est,'n_groups_',''),**metrics))
            out.append(dict(n_train_per_class=n_train,repetition=repetition,data_seed=seed,fit_seed=mseed,method=method,condition='aggregate',status='ok',**perturbation_summary(acc)))
        except Exception as e:
            out.append(dict(n_train_per_class=n_train,repetition=repetition,data_seed=seed,fit_seed=mseed,method=method,condition='fit_failure',status='failed',error=f'{type(e).__name__}: {e}'))
    return out

def main():
    OUTPUT.mkdir(parents=True,exist_ok=True); seeds=replication_seeds(200); path=OUTPUT/'results.csv';rows=read_csv(path)
    done={(int(r['n_train_per_class']),int(r['repetition']),r['method']) for r in rows if r['condition']=='aggregate' or r['condition']=='fit_failure'}
    cells=[]
    for n in SAMPLE_SIZES:
        for rep,seed in enumerate(seeds,1):
            if not all((n,rep,m) in done for m in METHODS):cells.append((n,rep,seed))
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs=[ex.submit(run_cell,*c) for c in cells]; complete=len(SAMPLE_SIZES)*200-len(cells)
        for fut in as_completed(futs):
            rows.extend(fut.result());complete+=1;write_csv(path,rows)
            if complete%20==0 or complete==800:print(f'Model 3 cells={complete}/800 rows={len(rows)}',flush=True)
    keys=[(int(r['n_train_per_class']),int(r['repetition']),r['method'],r['condition']) for r in rows]
    failures=sum(r['status']!='ok' for r in rows); expected=4*200*2*6
    audit={'status':'complete' if len(rows)==expected and len(set(keys))==expected and failures==0 else 'incomplete','expected_rows':expected,'observed_rows':len(rows),'duplicate_keys':len(keys)-len(set(keys)),'failed_fits':failures}
    (OUTPUT/'audit.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf-8')
    (OUTPUT/'protocol.json').write_text(json.dumps({'master_seed':MASTER_SEED,'n_replications':200,'sample_sizes_per_class':SAMPLE_SIZES,'methods':METHODS,'conditions':['clean','blur','partial_occlusion','rotation','impulse_corruption']},indent=2)+'\n',encoding='utf-8')
    print(json.dumps(audit,indent=2))
if __name__=='__main__':main()
