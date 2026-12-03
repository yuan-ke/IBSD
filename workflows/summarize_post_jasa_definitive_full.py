"""Create audited summaries for the definitive post-JASA numerical run."""
from __future__ import annotations
import json,sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import pandas as pd
RUN=ROOT/'results'/'post_jasa_definitive_full'
def mean_se(frame,keys,metrics):
    g=frame.groupby(keys)[metrics].agg(['mean','sem']).reset_index();g.columns=['_'.join(x).rstrip('_') for x in g.columns];return g
def main():
    audits={name:json.loads((RUN/name/'audit.json').read_text()) for name in ('models12','model3','model4')}
    if any(x['status']!='complete' for x in audits.values()):raise RuntimeError(audits)
    m3=pd.read_csv(RUN/'model3'/'results.csv')
    conditions=m3[m3.condition!='aggregate']; aggregate=m3[m3.condition=='aggregate']
    mean_se(conditions,['n_train_per_class','method','condition'],['balanced_accuracy']).to_csv(RUN/'model3'/'condition_summary.csv',index=False)
    mean_se(aggregate,['n_train_per_class','method'],['clean_balanced_accuracy','mean_perturbed_balanced_accuracy','worst_perturbed_balanced_accuracy','clean_to_mean_drop','clean_to_worst_drop']).to_csv(RUN/'model3'/'aggregate_summary.csv',index=False)
    m4=pd.read_csv(RUN/'model4'/'level_metrics.csv'); one=m4[m4.level==1]
    mean_se(one,['scenario','method'],['balanced_accuracy','log_loss','resolution_centroid','total_localization_rank_correlation','localization_average_precision_lift']).to_csv(RUN/'model4'/'scenario_summary.csv',index=False)
    mean_se(m4,['scenario','method','level'],['mean_absolute_contribution_mass','ablation_log_loss_increase','cumulative_log_loss']).to_csv(RUN/'model4'/'level_summary.csv',index=False)
    combined={'status':'complete','components':audits,'total_rows':sum(x['observed_rows'] for x in audits.values()),'total_failed_fits':sum(x['failed_fits'] for x in audits.values())}
    (RUN/'audit.json').write_text(json.dumps(combined,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(combined,indent=2))
if __name__=='__main__':main()
