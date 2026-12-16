from pathlib import Path
import csv,sys,json,hashlib,collections,argparse
csv.field_size_limit(sys.maxsize)
parser=argparse.ArgumentParser();parser.add_argument('--repo-root',type=Path,required=True);parser.add_argument('--out-dir',type=Path,required=True);args=parser.parse_args()
root=args.repo_root.resolve();out=args.out_dir.resolve();out.mkdir(parents=True,exist_ok=True)
src=root/'data/external/nllp239/SOURCE_hf.csv';rev=root/'data/external/nllp239/nllp239_crosswalk_A_review_v1.csv'
def read(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
mapping={x['source_code']:x for x in read(rev)};data=read(src);records=[];inputs=[]
for i,x in enumerate(data,1):
 codes=[s.strip() for s in x['hellyer_correct_label'].split(',') if s.strip()]
 assert codes and all(c in mapping for c in codes)
 decisions=[mapping[c]['A_decision'] for c in codes]
 targets=sorted({mapping[c]['A_final_target'] for c in codes if mapping[c]['A_decision']=='APPROVED_MAPPED'})
 if any(d=='NOT_MAPPABLE' for d in decisions):status='not_mappable_present';target=''
 elif any(d=='QUALITATIVE_ONLY' for d in decisions):status='qualitative_only';target=''
 elif len(targets)!=1:status='multi_target_ambiguous';target=''
 else:status='approved_label_subset';target=targets[0]
 text=x['html_cleaned'];needle=x['seed_case'];low=text.casefold();q=needle.casefold();positions=[];start=0
 while q:
  j=low.find(q,start)
  if j<0:break
  positions.append(j);start=j+len(q)
 if len(positions)==1:context_status='unique_exact_citation'
 elif len(positions)>1:context_status='multiple_exact_citations'
 else:context_status='no_exact_citation'
 row={'row_id':f'NLLP{i:03d}','source_row_number':i,'seed_case':needle,'citing_case':x['citing_case'],'source_codes':'|'.join(codes),'A_mapping_status':status,'A_target':target,'exact_citation_count':len(positions),'context_status':context_status,'text_sha256':hashlib.sha256(text.encode('utf-8')).hexdigest(),'source_sha256':sha(src),'crosswalk_sha256':sha(rev)}
 records.append(row)
 if status=='approved_label_subset' and context_status=='unique_exact_citation':
  j=positions[0];window=text[max(0,j-500):min(len(text),j+len(needle)+500)]
  inputs.append({'row_id':row['row_id'],'seed_case':needle,'citing_case':x['citing_case'],'context_window':window,'approximate_target':target,'source_codes':codes,'citation_offset':j,'source_text_sha256':row['text_sha256']})
with (out/'C_E4_mapping_coverage.csv').open('w',encoding='utf-8',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
with (out/'C_E4_candidate_inputs.jsonl').open('w',encoding='utf-8',newline='') as f:
 for x in inputs:f.write(json.dumps(x,ensure_ascii=False)+'\n')
by_status=collections.Counter(x['A_mapping_status'] for x in records);by_context=collections.Counter(x['context_status'] for x in records)
joint=collections.Counter((x['A_mapping_status'],x['context_status']) for x in records)
support=collections.Counter(x['approximate_target'] for x in inputs)
summary={'source_rows':len(records),'source_sha256':sha(src),'crosswalk_sha256':sha(rev),'mapping_status':dict(by_status),'context_status':dict(by_context),'joint':{f'{a}|{b}':v for (a,b),v in joint.items()},'candidate_input_rows':len(inputs),'candidate_support':dict(support),'coverage_csv_sha256':sha(out/'C_E4_mapping_coverage.csv'),'candidate_jsonl_sha256':sha(out/'C_E4_candidate_inputs.jsonl')}
(out/'C_E4_coverage_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False,indent=2))
