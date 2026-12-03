#!/usr/bin/env python3
"""Evaluate original and reference-free NSGK-MultiScale on HAWT-Acad corpora.

The source-paper ID is the split unit: all AI variants of one source paper
stay in one partition, avoiding source leakage between calibration and test.
"""
from __future__ import annotations
import argparse, csv, html, json, os, time
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from multiscale_nsgk_experiment import (FEATURE_NAMES, auc, calibration_fusion,
    extract_modes, get_cached_embedder, NSGKDetector, set_seed, rank_ensemble)

# Internal 800/5,000-paper corpora are not part of the public release.  The
# default is a local symlink under data/hawt_acad_509/internal; set
# NSGK_HAWT_INTERNAL to point elsewhere.
ROOT = Path(os.environ.get(
    'NSGK_HAWT_INTERNAL', Path(__file__).resolve().parent / 'data' / 'hawt_acad_509' / 'internal'))
SCORES = ROOT/'gateway_runs/20261117_detection_7000/scores'
LEGACY = ROOT/'expansion_batches/gpt61_sol_overnight_20261018/papers'
BATCH = ROOT/'gateway_runs/20261117_batch_3000/papers'
DRAFTS = ROOT/'gateway_runs/20261117_batch_3000/drafts'
REVISIONS = ROOT/'gateway_runs/20261117_batch_3000_review_revision/drafts'
OUT = Path(__file__).resolve().parent / 'outputs' / 'multiscale_nsgk_selfbuilt'

def section_text(value):
    """Human source.json sections are dicts; AI sections are plain strings.

    Prefer the pipeline's cleaned prose (`text_clean`); never stringify a dict.
    """
    if isinstance(value, dict):
        value = value.get('text_clean') or value.get('text')
    return str(value or '')

def join_sections(d):
    return '\n\n'.join(section_text(d.get(k,'')) for k in ('introduction','method','experiments') if d.get(k))

def score_rows(corpus):
    for p in sorted(SCORES.glob('*.json')):
        try: d=json.loads(p.read_text())
        except Exception: continue
        if d.get('corpus')==corpus: yield d

def load_corpus(corpus):
    humans={}; machines={}; missing=[]
    for s in score_rows(corpus):
        sid=s['safe_id']; alias=s.get('alias'); cond=s.get('condition')
        try:
            if corpus=='legacy_draft':
                p=LEGACY/sid/'generated_bundle.json'; src=LEGACY/sid/'source.json'
            elif corpus=='new_draft':
                p=DRAFTS/f'{sid}__{alias}__{cond}'/'sections.json'; src=BATCH/sid/'source.json'
            else:
                p=REVISIONS/f'{sid}__{alias}__{cond}'/'revised.json'; src=BATCH/sid/'source.json'
            ai=join_sections(json.loads(p.read_text(encoding='utf-8')))
            human=join_sections(json.loads(src.read_text(encoding='utf-8')))
            if len(ai.split())<30 or len(human.split())<30: raise ValueError('too short')
        except Exception as e:
            missing.append((s.get('name'),str(e))); continue
        humans[sid]=human; machines.setdefault(sid,[]).append(ai)
    return humans,machines,missing

def grouped_split(humans,machines,seed):
    ids=list(humans); rng=np.random.default_rng(seed); rng.shuffle(ids)
    n=len(ids); a=max(1,int(.4*n)); b=max(a+1,int(.6*n)); groups=[ids[:a],ids[a:b],ids[b:]]
    out=[]
    for gs in groups:
        out.append(([humans[i] for i in gs],[x for i in gs for x in machines.get(i,[])]))
    return out

def run_one(name, humans, machines, embedder, seed):
    (h_ref,m_ref),(h_cal,m_cal),(h_eval,m_eval)=grouped_split(humans,machines,seed)
    texts=h_eval+m_eval; labels=np.array([0]*len(h_eval)+[1]*len(m_eval)); cal_labels=np.array([0]*len(h_cal)+[1]*len(m_cal))
    t0=time.time(); mode_feats=[extract_modes(t,embedder) for t in texts]; cal_feats=[extract_modes(t,embedder) for t in h_cal+m_cal]; elapsed=time.time()-t0
    def matrix(fs):
        return np.array([[float(np.mean([b[f] for b in x.values() if f in b])) if x else 0.0 for f in FEATURE_NAMES] for x in fs])
    mat=matrix(mode_feats); cal_mat=matrix(cal_feats)
    dirs,w,rank_score,vote_score=calibration_fusion(cal_mat,cal_labels,mat)
    mu=cal_mat.mean(0); sd=cal_mat.std(0)+1e-8; clf=LogisticRegression(max_iter=1000,class_weight='balanced',random_state=seed).fit((cal_mat-mu)/sd,cal_labels); log_score=clf.predict_proba((mat-mu)/sd)[:,1]
    rows=[]
    def add(method,score,ref=False):
        a,b=auc(labels,score); rows.append({'corpus':name,'method':method,'n_human':len(h_eval),'n_ai':len(m_eval),'auroc':a,'best_orientation_auroc':b,'seconds_per_doc':elapsed/len(texts),'uses_reference_set':ref})
    add('NSGK-MultiScale equal-weight fusion',rank_ensemble(mat,dirs)); add('NSGK-MultiScale weighted rank fusion',rank_score); add('NSGK-MultiScale weighted vote',vote_score); add('NSGK-MultiScale logistic calibration',log_score)
    # Original reference-kernel baseline, trained only on source groups in ref.
    det=NSGKDetector(embed_model_name='/home/lihe/models/compositional-bert-large-uncased',device=embedder.device); det.fit(h_ref,m_ref)
    hs=det.score_many(h_eval,desc=f'{name} original human'); ms=det.score_many(m_eval,desc=f'{name} original AI'); add('NSGK original (reference kernel)',np.asarray(hs+ms),True)
    for mode in ('sentence','paragraph','token_window','resampled'):
        mm=np.array([[x.get(mode,{f:0.0 for f in FEATURE_NAMES})[f] for f in FEATURE_NAMES] for x in mode_feats]); cm=np.array([[x.get(mode,{f:0.0 for f in FEATURE_NAMES})[f] for f in FEATURE_NAMES] for x in cal_feats])
        if not np.any(np.abs(mm)): continue
        d,ww,rr,vv=calibration_fusion(cm,cal_labels,mm); add(f'NSGK-MultiScale {mode}-only ensemble',rr)
    return rows,{'corpus':name,'source_groups':len(humans),'ai_documents':sum(map(len,machines.values()))}

def main(args):
    set_seed(args.seed); OUT.mkdir(parents=True,exist_ok=True); embed=get_cached_embedder(args.embed_model,args.device)
    allrows=[]; details=[]
    for corpus in ('legacy_draft','new_draft','new_revised'):
        h,m,missing=load_corpus(corpus); print(corpus,'groups',len(h),'ai',sum(map(len,m.values())),'missing',len(missing))
        if args.max_groups>0:
            keys=sorted(h)[:args.max_groups]; h={k:h[k] for k in keys}; m={k:m[k] for k in keys}
        rows,detail=run_one(corpus,h,m,embed,args.seed); allrows.extend(rows); detail['missing']=missing; details.append(detail)
    fields=list(allrows[0].keys()); csvp=OUT/'results.csv';
    with csvp.open('w',newline='',encoding='utf-8') as f: w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(allrows)
    (OUT/'details.json').write_text(json.dumps(details,ensure_ascii=False,indent=2),encoding='utf-8')
    table=''.join('<tr>'+''.join(f'<td>{html.escape(str(r.get(k,"")))}</td>' for k in fields)+'</tr>' for r in allrows); heads=''.join(f'<th>{html.escape(k)}</th>' for k in fields)
    htmlp=OUT/'report.html'; htmlp.write_text(f'''<!doctype html><meta charset="utf-8"><title>HAWT-Acad NSGK 综合检测</title><style>body{{font:14px system-ui;margin:30px;color:#24313d}}table{{border-collapse:collapse;width:100%;font-size:12px}}td,th{{border:1px solid #ccd5df;padding:6px;text-align:left}}th{{background:#edf3f8;position:sticky;top:0}}.note{{background:#fff7e6;padding:12px;border-left:4px solid #e4a11b;line-height:1.6}}</style><h1>HAWT-Acad 三个自建数据集</h1><div class="note">源论文 ID 是划分单位，同一源论文的所有 AI 版本保持在同一分区。原始 NSGK 使用参考库；MultiScale 仅用 calibration split 确定方向、权重和分类器参数，不进行参考库核距离比较。测试集未参与调参。</div><table><thead><tr>{heads}</tr></thead><tbody>{table}</tbody></table>''',encoding='utf-8')
    print(json.dumps({'csv':str(csvp),'html':str(htmlp),'rows':len(allrows)},ensure_ascii=False))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--run',action='store_true'); p.add_argument('--max-groups',type=int,default=-1); p.add_argument('--device',default=None); p.add_argument('--embed-model',default='/home/lihe/models/compositional-bert-large-uncased'); p.add_argument('--seed',type=int,default=42); a=p.parse_args();
    if not a.run: p.error('use --run')
    main(a)
