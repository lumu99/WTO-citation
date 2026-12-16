from pathlib import Path
import csv,json,sys,hashlib,platform,argparse
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import precision_recall_fscore_support,confusion_matrix
parser=argparse.ArgumentParser();parser.add_argument('--repo-root',type=Path,required=True);parser.add_argument('--out-dir',type=Path,required=True);args=parser.parse_args()
root=args.repo_root.resolve();out=args.out_dir.resolve();out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(root/'src/models'))
from common import LABELS,LABEL2ID,sample_weights,softmax
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
cfgp=root/'exp/configs/week3_val_candidates/b1_tfidf_svm_seed42.yaml'
import yaml,sklearn
cfg=yaml.safe_load(cfgp.read_text(encoding='utf-8'))
split={x['doc_id']:x['split'] for x in rows(root/'data/splits/split_dsgroup_v1.csv')}
gold=[json.loads(x) for x in (root/'data/annotations/gold/gold_341_labeled_v1.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
train=[x for x in gold if split[x['doc_id']]=='train'];val=[x for x in gold if split[x['doc_id']]=='val'];assert len(train)==236 and len(val)==59
inputs=[json.loads(x) for x in (out/'C_E4_candidate_inputs.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()];assert len(inputs)==113
vec=TfidfVectorizer(ngram_range=tuple(cfg['tfidf']['ngram_range']),min_df=cfg['tfidf']['min_df'],max_features=cfg['tfidf']['max_features'],sublinear_tf=cfg['tfidf']['sublinear_tf'],lowercase=True)
xt=vec.fit_transform([x['context_window'] for x in train]);xv=vec.transform([x['context_window'] for x in val]);xe=vec.transform([x['context_window'] for x in inputs]);y=np.array([LABEL2ID[x['function_label']] for x in train])
clf=LinearSVC(C=float(cfg['model']['C']),max_iter=int(cfg['model']['max_iter']),random_state=42);clf.fit(xt,y,sample_weight=sample_weights(train,cfg))
def predict(x):
 scores=np.full((x.shape[0],len(LABELS)),-1e4);scores[:,clf.classes_]=clf.decision_function(x);return softmax(scores)
pv=predict(xv);pe=predict(xe)
old={x['anchor_id']:x for x in (json.loads(z) for z in (root/'results/predictions/week3_val/b1_tfidf_svm_seed42_val.jsonl').read_text(encoding='utf-8').splitlines() if z.strip())}
same=sum(LABELS[int(np.argmax(pv[i]))]==old[x['anchor_id']]['function_label'] for i,x in enumerate(val));maxdiff=max(abs(round(float(pv[i,j]),4)-old[x['anchor_id']]['class_probs'][l]) for i,x in enumerate(val) for j,l in enumerate(LABELS))
pred=[]
for i,x in enumerate(inputs):
 j=int(np.argmax(pe[i]));pred.append({'row_id':x['row_id'],'approximate_target':x['approximate_target'],'predicted_wto5':LABELS[j],'confidence':round(float(pe[i,j]),4),'class_probs':{l:round(float(pe[i,k]),4) for k,l in enumerate(LABELS)}})
with (out/'C_E4_B1_zero_shot_predictions.jsonl').open('w',encoding='utf-8') as f:
 for x in pred:f.write(json.dumps(x,ensure_ascii=False)+'\n')
targets=['DISTINGUISH','DEPART'];yt=[x['approximate_target'] for x in pred];yp=[x['predicted_wto5'] for x in pred]
p,r,f,s=precision_recall_fscore_support(yt,yp,labels=targets,zero_division=0);cm=confusion_matrix(yt,yp,labels=LABELS)
with (out/'C_E4_external_results.csv').open('w',encoding='utf-8',newline='') as ff:
 w=csv.writer(ff);w.writerow(['split','model','target','support','precision','recall','f1','note']);
 for i,l in enumerate(targets):w.writerow(['nllp239_unique_exact_approved','B1_retrained_seed42',l,int(s[i]),float(p[i]),float(r[i]),float(f[i]),'cross_system_approximate_label_not_WTO_gold'])
meta={'model':'B1_retrained_seed42','train_n':len(train),'val_n':len(val),'external_n':len(inputs),'val_labels_match_original':same,'val_total':len(val),'val_probability_max_abs_rounded_diff':maxdiff,'external_support':dict(zip(targets,map(int,s))),'external_prediction_counts':dict((l,yp.count(l)) for l in LABELS),'confusion_label_order':LABELS,'confusion':cm.tolist(),'config_sha256':sha(cfgp),'gold_sha256':sha(root/'data/annotations/gold/gold_341_labeled_v1.jsonl'),'split_sha256':sha(root/'data/splits/split_dsgroup_v1.csv'),'input_sha256':sha(out/'C_E4_candidate_inputs.jsonl'),'prediction_sha256':sha(out/'C_E4_B1_zero_shot_predictions.jsonl'),'sklearn':sklearn.__version__,'numpy':np.__version__,'python':platform.python_version()}
(out/'C_E4_B1_run.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(meta,ensure_ascii=False,indent=2))
