"""Portable runner: no Google Drive paths, credentials or bundled text."""
from .core import *
from .tuning import make_folds, choose_c_oof, tune_fusion

REPO=Path(__file__).resolve().parents[1]
PROTOCOL=REPO/'protocol'
RESULTS=REPO/'results'/'official'
TEST_SHA256='d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d'

def verify_results():
    frozen=read_json(PROTOCOL/'frozen_protocol.json')
    assert sha256(json.dumps(frozen['protocol'],sort_keys=True).encode()).hexdigest()==frozen['protocol_sha256']
    config=read_json(RESULTS/'run_config.json')
    assert config['status']=='complete' and config['protocol_sha256']==frozen['protocol_sha256']
    m=pd.read_csv(PROTOCOL/'training_membership.csv')
    v=pd.read_csv(PROTOCOL/'validation_membership.csv').row_id
    assert membership_fingerprint(v)==VALIDATION_FINGERPRINT and len(v)==1996
    assert not m.duplicated(['seed','shots','row_id']).any()
    for (seed,shots),g in m.groupby(['seed','shots']):
        assert len(g)==77*shots and membership_fingerprint(g.row_id)==FROZEN[(seed,shots)][-1]
        assert set(g.row_id).isdisjoint(v)
    r=pd.read_csv(RESULTS/'official_test_runs.csv')
    assert len(r)==180 and not r.duplicated(['seed','shots','subset','model']).any()
    full=r[r.subset=='official_full']; assert len(full)==60 and (full.n_test==3080).all()
    assert full.converged.all()
    cols=['accuracy','macro_f1','map_at_3','top3_accuracy','log_loss','ece_15']
    summary=r.groupby(['subset','shots','model'])[cols].agg(['mean','std','count']);summary.columns=['_'.join(c) for c in summary.columns]
    saved=pd.read_csv(RESULTS/'official_test_learning_curve_summary.csv').set_index(['subset','shots','model']).sort_index()
    pd.testing.assert_frame_equal(summary.sort_index(),saved,check_dtype=False,rtol=1e-10,atol=1e-12)
    pairs=pd.read_csv(RESULTS/'paired_accuracy_changes.csv')
    gain=pairs.groupby(['subset','shots','model']).accuracy_delta_vs_raw.agg(['mean','std','count','min','max']).sort_index()
    stored=pd.read_csv(RESULTS/'paired_gain_summary.csv').set_index(['subset','shots','model']).sort_index()
    pd.testing.assert_frame_equal(gain,stored,check_dtype=False,rtol=1e-10,atol=1e-12)
    p=full.pivot(index=['seed','shots'],columns='model',values='accuracy')
    assert (p.joint_minilm>p.raw_minilm).all() and (p.log_fusion>p.raw_minilm).all()
    print('Verified archived protocol hash, sample IDs, all 60 official evaluations, all 180 metric rows, and aggregate summaries.')
    print((100*full.groupby(['shots','model']).accuracy.mean().unstack()).round(2).to_string())

def get_trials(train):
    m=pd.read_csv(PROTOCOL/'training_membership.csv'); val_ids=pd.read_csv(PROTOCOL/'validation_membership.csv').row_id
    lookup=train.set_index('row_id',drop=False);labels=sorted(train.label.unique());trials={}
    for seed in SEEDS:
        previous=set()
        for shots in SHOTS:
            ids=set(m[(m.seed==seed)&(m.shots==shots)].row_id)
            assert len(ids)==77*shots and previous<=ids and ids.isdisjoint(val_ids)
            assert membership_fingerprint(ids)==FROZEN[(seed,shots)][-1]
            tr=lookup.loc[sorted(ids)].reset_index(drop=True)
            assert (tr.label.value_counts()==shots).all() and set(tr.label)==set(labels)
            trials[seed,shots]=tr;previous=ids
    # Historical train cache also has the development rows.
    ids=sorted(set(m.row_id)|set(val_ids))
    assert len(ids)==6969 and membership_fingerprint(ids)==ROW_FINGERPRINT
    return trials,lookup.loc[ids].reset_index(drop=True),labels

def validated_embeddings(path, rows, expected_hash=None):
    if expected_hash and sha256(Path(path).read_bytes()).hexdigest()!=expected_hash:
        raise ValueError(f'Unexpected embedding artifact SHA-256: {path}')
    with np.load(path,allow_pickle=False) as z:
        ids=z['row_id'];raw=z['raw'];desc=z['description']
    assert np.array_equal(ids,rows.row_id.to_numpy()) and raw.shape==desc.shape==(len(rows),384)
    for a in [raw,desc]:
        assert np.isfinite(a).all() and np.allclose(np.linalg.norm(a,axis=1),1,atol=.002)
    return raw,desc

def features(rows, directory, torch):
    # This function receives only row_id and text, never category names or targets.
    assert list(rows.columns)==['row_id','text']
    directory.mkdir(parents=True,exist_ok=True); path=directory/'embeddings.npz';meta=directory/'signature.json'
    texts=rows.text.tolist();keys=[diagnosis_key(t,QWEN_REVISION,QWEN_PRECISION) for t in texts]
    signature=sha256(json.dumps([rows.row_id.tolist(),keys,EMBEDDING_MODEL,EMBEDDING_REVISION]).encode()).hexdigest()
    if path.exists() and meta.exists():
        info=read_json(meta)
        if info['signature']==signature: return validated_embeddings(path,rows,info['sha256'])
        raise ValueError('Feature cache does not match these inputs; use a new work directory.')
    from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM
    cache_path=directory/'qwen_cache.jsonl';cache=read_cache(cache_path)
    if not set(keys)<=set(cache):
        if not torch.cuda.is_available():raise RuntimeError('A CUDA GPU is required for fresh Qwen descriptions; use verified historical embeddings to replay on CPU.')
        tok=AutoTokenizer.from_pretrained(QWEN_MODEL,revision=QWEN_REVISION,padding_side='left');tok.padding_side='left'
        if tok.pad_token_id is None:tok.pad_token=tok.eos_token
        model=AutoModelForCausalLM.from_pretrained(QWEN_MODEL,revision=QWEN_REVISION,torch_dtype=torch.float16,device_map={'':'cuda:0'},attn_implementation='sdpa').eval()
        descriptions,_,_=generate_diagnoses(texts,tok,model,QWEN_REVISION,QWEN_PRECISION,cache_path,torch)
        del model,tok;gc.collect();torch.cuda.empty_cache()
    else:descriptions=[cache[k] for k in keys]
    assert all(d.strip() for d in descriptions)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    tok=AutoTokenizer.from_pretrained(EMBEDDING_MODEL,revision=EMBEDDING_REVISION)
    model=AutoModel.from_pretrained(EMBEDDING_MODEL,revision=EMBEDDING_REVISION).to(device).eval()
    raw=encode_sentences(texts,tok,model,torch);desc=encode_sentences(descriptions,tok,model,torch)
    del model,tok;gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()
    atomic_npz(path,row_id=rows.row_id.to_numpy(),raw=raw,description=desc)
    atomic_json(meta,{'signature':signature,'sha256':sha256(path.read_bytes()).hexdigest()})
    return validated_embeddings(path,rows)

def reproduce(work, train_npz=None, test_npz=None, audit=False):
    verify_results();import torch
    torch.set_num_threads(CPU_THREADS)
    work=Path(work).resolve()
    if work==REPO or work in REPO.parents or work.is_relative_to(REPO/'results'):
        raise ValueError('Use a separate work directory, not the archived results directory.')
    work.mkdir(parents=True,exist_ok=True)
    cfg=read_json(RESULTS/'run_config.json'); frozen=read_json(PROTOCOL/'frozen_protocol.json')['protocol']
    train,_=load_official('train',work/'data');trials,train_rows,labels=get_trials(train)
    x=train_rows[['row_id','text']]
    raw,desc=validated_embeddings(train_npz,x,frozen['training_embeddings_sha256']) if train_npz else features(x,work/'train_features',torch)
    pos={int(i):j for j,i in enumerate(x.row_id)}
    if audit:
        tuning=[];weights=[]
        for (seed,shots),tr in trials.items():
            ix=[pos[int(i)] for i in tr.row_id];folds,_=make_folds(tr,seed);oof={}
            for name,X in [('raw',raw[ix]),('description',desc[ix]),('joint',joint_features(raw[ix],desc[ix]))]:
                c,oof[name],records=choose_c_oof(name,X,tr,labels,folds)
                tuning.extend(dict(seed=seed,shots=shots,**r) for r in records)
            alpha,records=tune_fusion(oof['raw'],oof['description'],tr.label,labels)
            weights.extend(dict(seed=seed,shots=shots,**r) for r in records)
        atomic_csv(work/'audit_C.csv',pd.DataFrame(tuning));atomic_csv(work/'audit_fusion.csv',pd.DataFrame(weights))
    # Only now load test. The frozen settings never change, regardless of audit results.
    test,test_hash=load_official('test',work/'data');assert test_hash==TEST_SHA256 and set(test.label)==set(labels)
    test_x=test[['row_id','text']]
    Er,Ed=validated_embeddings(test_npz,test_x,cfg['test_embeddings_sha256']) if test_npz else features(test_x,work/'test_features',torch)
    out=work/'evaluation';out.mkdir(exist_ok=True); completed=[]
    for (seed,shots),tr in trials.items():
        ix=[pos[int(i)] for i in tr.row_id]
        pred,timing=trial_predictions(tr,test_x,raw[ix],desc[ix],Er,Ed,labels,seed,shots)
        records,paired,conf,overlap=score_trial(pred,timing,test,train,tr,labels,seed,shots)
        completed.append(dict(rows=records,paired=paired,confusions=conf,overlap=overlap));aggregate(out,completed)
        print(f'Completed seed {seed}, {shots}-shot',flush=True)
    atomic_json(out/'reproduction_config.json',dict(status='complete',historical_train_cache=bool(train_npz),historical_test_cache=bool(test_npz),sklearn=sklearn.__version__,torch=torch.__version__,protocol_sha256=cfg['protocol_sha256'],note='Separate reproduction; never overwrite archived observations.'))
    print('Saved reproduction to',out)
