import numpy as np
import pandas as pd
from semantic_intent.core import (normalize_text, membership_fingerprint, joint_features,
    log_pool, classification_metrics, chat_messages, trial_predictions, score_trial)
from semantic_intent.runner import verify_results

def test_archive():
    verify_results()

def test_transformations():
    assert normalize_text('  Ａ  B\t')=='a b'
    a=np.array([[.2,.8],[.7,.3]]);b=np.array([[.8,.2],[.3,.7]])
    np.testing.assert_allclose(log_pool(a,b,0),a);np.testing.assert_allclose(log_pool(a,b,1),b)
    np.testing.assert_allclose(log_pool(a,b,.5),.5)
    x=np.eye(2); np.testing.assert_allclose(np.linalg.norm(joint_features(x,x),axis=1),1)
    m=classification_metrics(['a','b'],np.array([[.9,.1],[.4,.6]]),['a','b'])
    assert m['accuracy']==m['map_at_3']==1.0
    assert 'Customer message (quoted data)' in chat_messages('Where is my card?')[1]['content']
    assert membership_fingerprint([1,3,2])==membership_fingerprint([3,2,1])

def test_synthetic_trial():
    # Synthetic independent rows, never BANKING77 examples.
    rng=np.random.default_rng(17); labels=[f'intent_{i:02d}' for i in range(77)]
    def frame(n):
        return pd.DataFrame([(i,f'query about {c} unique-{i}',c) for i,c in enumerate(np.repeat(labels,n))],columns=['row_id','text','label'])
    tr=frame(5); ev=frame(2); ev['text']='new '+ev['text']; ev['row_id']+=1000
    centres=np.eye(77,384)
    def emb(df):
        z=centres[np.array([labels.index(c) for c in df.label])]+.02*rng.normal(size=(len(df),384))
        return z/np.linalg.norm(z,axis=1,keepdims=True)
    pred,timing=trial_predictions(tr,ev[['row_id','text']],emb(tr),emb(tr),emb(ev),emb(ev),labels,42,5)
    assert len(pred)==5 and all(p.shape==(154,77) for p in pred.values())
    rows,paired,conf,overlap=score_trial(pred,timing,ev,tr,tr,labels,42,5)
    assert len(rows)==len(paired)==15 and overlap['exact_normalized_official_train_overlap']==0
    assert all(np.isfinite(r['log_loss']) for r in rows)

def test_training_only_tuning():
    from semantic_intent.tuning import make_folds, choose_c_oof, tune_fusion
    labels=['a','b','c'];tr=pd.DataFrame({'label':np.repeat(labels,5),'text':[f'query {i}' for i in range(15)]})
    x=np.repeat(np.eye(3),5,axis=0);folds,_=make_folds(tr,42)
    c,p,grid=choose_c_oof('synthetic',x,tr,labels,folds,grid=[1,10]);assert c in (1,10) and p.shape==(15,3)
    a,grid2=tune_fusion(p,p,tr.label,labels,grid=[0,.5,1]);assert a in (0,.5,1) and len(grid2)==3
