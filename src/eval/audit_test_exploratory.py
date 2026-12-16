from pathlib import Path
import argparse, csv, json, hashlib, importlib.util
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, precision_recall_curve, auc

parser=argparse.ArgumentParser(description='Independent exploratory test audit; labels with zero support have N/A metrics.')
parser.add_argument('--repo-root',type=Path,required=True)
parser.add_argument('--package-test-dir',type=Path,required=True)
parser.add_argument('--out-dir',type=Path,required=True)
args=parser.parse_args()
root=args.repo_root.resolve()
pkg=args.package_test_dir.resolve()
out=args.out_dir.resolve()
out.mkdir(exist_ok=True)
src=root/'src/eval/evaluate.py'
spec=importlib.util.spec_from_file_location('wto_evaluate',src)
ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev)
labels=ev.LABELS
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def readcsv(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def asfloat(v):
    if v is None or str(v).strip().upper() in ('','N/A','NA'):return None
    return float(v)
def near(a,b):
    aa,bb=asfloat(a),asfloat(b)
    return (aa is None and bb is None) or (aa is not None and bb is not None and abs(aa-bb)<2e-6)
split={r['doc_id']:r['split'] for r in readcsv(root/'data/splits/split_dsgroup_v1.csv')}
gold=ev.read_jsonl(root/'data/annotations/gold/gold_341_labeled_v1.jsonl','gold')
test={k:v for k,v in gold.items() if split[v['doc_id']]=='test'}
assert len(test)==46
support={x:sum(v['function_label']==x for v in test.values()) for x in labels}
bs={46:{(r['model'],str(r['seed'])):r for r in readcsv(pkg/'tables/B_test46.csv')},33:{(r['model'],str(r['seed'])):r for r in readcsv(pkg/'tables/B_test33_no_ds212.csv')}}
errors=[]; stats={'n_test':len(test),'support':support,'evaluator_sha256':sha(src),'gold_sha256':sha(root/'data/annotations/gold/gold_341_labeled_v1.jsonl'),'split_sha256':sha(root/'data/splits/split_dsgroup_v1.csv'),'pred_files':0,'prob_sum_max_error':0,'argmax_mismatch_non_b4':0,'comparison_cells':0}
results={46:[],33:[]}
for p in sorted((pkg/'predictions').glob('*_test.jsonl')):
    stats['pred_files']+=1
    stem=p.stem.removesuffix('_test'); model,seed=stem.rsplit('_seed',1);key=(model,seed)
    pred=ev.read_jsonl(p,'pred')
    try:ids,prow,grow=ev.align_by_anchor_id(pred,test,'pred','gold')
    except Exception as e:errors.append(f'{stem} ids {e}');continue
    scores=ev.load_class_scores(prow)
    maxerr=float(np.max(np.abs(scores.sum(axis=1)-1)))
    stats['prob_sum_max_error']=max(stats['prob_sum_max_error'],maxerr)
    if maxerr>0.002:errors.append(f'{stem} probability sum {maxerr}')
    if model!='b4_fewshot':
        mismatches=sum(labels[int(np.argmax(scores[i]))]!=x['function_label'] for i,x in enumerate(prow))
        stats['argmax_mismatch_non_b4']+=mismatches
        if mismatches:errors.append(f'{stem} argmax mismatch {mismatches}')
    for n in [46,33]:
        use=[i for i,k in enumerate(ids) if n==46 or not k.startswith('DS212_PANEL_2003#')]
        assert len(use)==n
        yt=[grow[i]['function_label'] for i in use]; yp=[prow[i]['function_label'] for i in use]
        sm=scores[use,:]
        cm=confusion_matrix(yt,yp,labels=labels)
        per=precision_recall_fscore_support(yt,yp,labels=labels,zero_division=0)
        ps,rs,fs,sups=per
        cls={}
        for j,lbl in enumerate(labels):
            if sups[j]==0:
                cls[lbl]={'support':0,'precision':'N/A','recall':'N/A','f1':'N/A','pr_auc':'N/A'}
            else:
                binary=np.array([x==lbl for x in yt],dtype=int)
                pre,rec,_=precision_recall_curve(binary,sm[:,j]);pra=float(auc(rec,pre))
                cls[lbl]={'support':int(sups[j]),'precision':float(ps[j]),'recall':float(rs[j]),'f1':float(fs[j]),'pr_auc':('N/A' if model=='b4_fewshot' else pra)}
        macro=float(np.mean([v['f1'] for v in cls.values() if v['support']>0]))
        b=bs[n].get(key)
        if b is None:errors.append(f'{stem} missing B table {n}');continue
        if int(b['n'])!=n:errors.append(f'{stem} n {n}')
        if b['five_class_headline']!='N/A':errors.append(f'{stem} invalid headline {n}')
        for lbl in labels:
            for metric in ['support','precision','recall','f1','pr_auc']:
                col=metric+'_'+lbl
                stats['comparison_cells']+=1
                if not near(b[col],cls[lbl][metric]):errors.append(f'{stem} {n} {col} B={b[col]} C={cls[lbl][metric]}')
        stats['comparison_cells']+=1
        if not near(b['macro_f1_over_classes_with_support'],macro):errors.append(f'{stem} {n} macro')
        cp=pkg/'tables'/('confusion46' if n==46 else 'confusion33')/(stem+'.csv')
        if not cp.exists():errors.append(f'{stem} {n} missing confusion')
        else:
            raw=list(csv.reader(cp.open(encoding='utf-8-sig',newline='')))
            if raw[0]!=['gold/pred',*labels] or [x[0] for x in raw[1:]]!=labels or [[int(z) for z in x[1:]] for x in raw[1:]]!=cm.tolist():errors.append(f'{stem} {n} confusion differs')
        results[n].append({'model':model,'seed':seed,'n':n,'macro_f1_over_supported':macro,'support':{k:v['support'] for k,v in cls.items()},'per_class':cls,'confusion':cm.tolist(),'prediction_sha256':sha(p)})
for n in [46,33]:
    if len(results[n])!=39:errors.append(f'{n} result count {len(results[n])}')
    (out/f'C_independent_{n}.json').write_text(json.dumps(results[n],ensure_ascii=False,indent=2),encoding='utf-8')
(out/'audit_summary.json').write_text(json.dumps({'stats':stats,'errors':errors},ensure_ascii=False,indent=2),encoding='utf-8')
manifest=[]
for p in sorted((pkg/'predictions').glob('*_test.jsonl')):
    stem=p.stem.removesuffix('_test');model,seed=stem.rsplit('_seed',1)
    manifest.append({'model':model,'seed':seed,'n':46,'prediction_file':p.name,'sha256':sha(p)})
with (out/'C_test_prediction_manifest.csv').open('w',encoding='utf-8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(manifest[0]));w.writeheader();w.writerows(manifest)
flat=[]
for n in [46,33]:
    for r in results[n]:
        x={'slice':f'test{n}_exploratory','model':r['model'],'seed':r['seed'],'n':n,'macro_f1_over_supported':r['macro_f1_over_supported'],'prediction_sha256':r['prediction_sha256']}
        for lbl in labels:
            x[f'support_{lbl}']=r['per_class'][lbl]['support'];x[f'f1_{lbl}']=r['per_class'][lbl]['f1'];x[f'pr_auc_{lbl}']=r['per_class'][lbl]['pr_auc']
        flat.append(x)
with (out/'C_independent_test_summary.csv').open('w',encoding='utf-8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
print(json.dumps({'stats':stats,'errors_count':len(errors),'errors':errors[:30]},ensure_ascii=False,indent=2))
