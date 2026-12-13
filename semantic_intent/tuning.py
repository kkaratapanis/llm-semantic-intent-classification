"""Training-only model selection used before the official evaluation."""
from .core import fit_prob, predict_prob, classification_metrics, log_pool, normalize_text
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
C_GRID=(.1,1.,10.,100.)
FUSION_GRID=tuple(np.linspace(0,1,11).round(1))
def choose_c_oof(name,X,tr,labels,folds,grid=C_GRID):
    # Every row's probability is predicted by a classifier fitted without its group.
    tuning=[]; all_oof={}
    for c in grid:
        p=np.full((len(tr),len(labels)),np.nan); converged=True
        for a,b in folds:
            m,prior,ok=fit_prob(X[a],tr.label.iloc[a],c,labels)
            p[b]=predict_prob(m,prior,X[b]); converged &= ok
        assert np.isfinite(p).all()
        metrics=classification_metrics(tr.label,p,labels)
        tuning.append({'representation':name,'C':float(c),'train_OOF_accuracy':metrics['accuracy'],
                       'train_OOF_log_loss':metrics['log_loss'],'converged':bool(converged)})
        all_oof[float(c)]=p
    best=min(tuning,key=lambda r:(-r['train_OOF_accuracy'],r['C']))
    print(name, 'selected C =',best['C'],'| train OOF accuracy =',round(best['train_OOF_accuracy'],4),flush=True)
    if not best['converged']:print('WARNING: selected OOF model had a non-converged fold.',flush=True)
    return best['C'],all_oof[best['C']],tuning


def tune_fusion(raw,desc,y,labels,grid=FUSION_GRID):
    records=[]
    for a in grid:
        metrics=classification_metrics(y,log_pool(raw,desc,a),labels)
        records.append({'description_weight':float(a),'train_OOF_accuracy':metrics['accuracy'],
                        'train_OOF_log_loss':metrics['log_loss']})
    selected=min(records,key=lambda r:(-r['train_OOF_accuracy'],r['description_weight']))
    return selected['description_weight'],records



def make_folds(tr,seed):
    groups=tr.text.map(normalize_text)
    labels=set(tr.label)
    # Prefer same grouped CV design as Phase 3. Retry deterministically if a fold
    # lacks a class (possible with just five labeled rows per intent).
    for offset in range(50):
        rs=seed+1+offset
        cv=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=rs)
        folds=list(cv.split(np.zeros(len(tr)),tr.label,groups))
        if all(set(tr.label.iloc[a])==labels and set(groups.iloc[a]).isdisjoint(groups.iloc[b]) for a,b in folds):
            return folds,rs
    raise RuntimeError(f'Could not construct group-safe training folds for seed {seed}.')

