


import argparse,csv,json,math
from pathlib import Path

def divide(a,b,empty):return a/b if b else empty
def metrics(c,empty):
 tp,fp,fn,tn=c
 return dict(IoU=divide(tp,tp+fp+fn,empty),F1=divide(2*tp,2*tp+fp+fn,empty),Precision=divide(tp,tp+fp,0),Recall=divide(tp,tp+fn,0),OA=divide(tp+tn,sum(c),empty))
def main():
 p=argparse.ArgumentParser();p.add_argument('--csv',type=Path);p.add_argument('--mode',choices=['segmentation','assignment','stored-metrics'],default='segmentation')
 p.add_argument('--pred',type=Path);p.add_argument('--gt',type=Path);p.add_argument('--names',type=Path);p.add_argument('--nearest',action='store_true');p.add_argument('--empty',type=float,choices=[0.,1.],default=0.);p.add_argument('--out',type=Path)
 a=p.parse_args();counts=[];ids=[]
 if a.csv:
  rows=list(csv.DictReader(a.csv.open(encoding='utf-8-sig',newline='')))
  if not rows:raise ValueError('Empty CSV')
  for col in ['id','image','image_name']:
   if col in rows[0]:
    identifiers=[r[col] for r in rows]
    if len(set(identifiers))!=len(identifiers):raise ValueError('Repeated image IDs: select exactly one dataset, method and metric mode before averaging')
    break
  if a.mode=='stored-metrics':
   cols={k:'FG_'+k for k in ['IoU','F1','Precision','Recall']}
   result=dict(n=len(rows),per_image_mean={k:math.fsum(float(r[c]) for r in rows)/len(rows) for k,c in cols.items()},evidence='Arithmetic mean of saved per-image scores; no new pixel-level evaluation')
  elif a.mode=='assignment':
   vals=[]
   for r in rows:
    ref=int(r['reference_cluster']);pred=set(json.loads(r['predicted_clusters']));inc=int(ref in pred)
    vals.append(dict(Cls_Acc=inc,Mean_predicted_clusters=len(pred),Exact_match=int(pred=={ref}),Cluster_set_IoU=inc/len(pred|{ref})))
   result=dict(n=len(rows),per_image_mean={k:math.fsum(x[k] for x in vals)/len(vals) for k in vals[0]})
  else:
   for r in rows:
    lower={k.lower():v for k,v in r.items()};counts.append([int(lower[k]) for k in ['tp','fp','fn','tn']])
 else:
  if not (a.pred and a.gt and a.names):p.error('Provide --csv or --pred --gt --names')
  import numpy as np
  from PIL import Image
  names=a.names.read_text(encoding='utf-8-sig').splitlines();ids=[Path(x).stem for x in names if x.strip()]
  if len(ids)!=len(set(ids)):raise ValueError('Duplicate IDs')
  ext={'.png','.jpg','.jpeg','.bmp','.tif','.tiff'}
  def index(folder):
   d={}
   for f in folder.iterdir():
    if f.suffix.lower() in ext:
     if f.stem in d:raise ValueError('Ambiguous stem: '+f.stem)
     d[f.stem]=f
   return d
  pred=index(a.pred);gt=index(a.gt)
  if set(pred)!=set(ids):raise ValueError('Prediction IDs differ from names list; no silent omissions')
  def binary(f):
   with Image.open(f) as im:x=np.asarray(im.convert('L'))
   if not set(np.unique(x)).issubset({0,1,255}):raise ValueError('Mask must be binary: '+str(f))
   return x>0
  for ident in ids:
   q=binary(pred[ident]);g=binary(gt[ident])
   if q.shape!=g.shape:
    if not a.nearest:raise ValueError('Shape mismatch: '+ident)
    yy=np.arange(g.shape[0])*q.shape[0]//g.shape[0];xx=np.arange(g.shape[1])*q.shape[1]//g.shape[1];q=q[np.ix_(yy,xx)]
   tn,fp,fn,tp=np.bincount((g.astype('uint8')*2+q.astype('uint8')).ravel(),minlength=4);counts.append(list(map(int,[tp,fp,fn,tn])))
 if counts:
  if any(min(c)<0 or sum(c)==0 for c in counts):raise ValueError('Invalid counts')
  vals=[metrics(c,a.empty) for c in counts]
  result=dict(n=len(vals),per_image_mean={k:math.fsum(v[k] for v in vals)/len(vals) for k in vals[0]},pooled=metrics([sum(c[i] for c in counts) for i in range(4)],a.empty),empty_union_policy=a.empty)
 payload=json.dumps(result,ensure_ascii=False,indent=2)
 if a.out:a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(payload,encoding='utf8')
 print(payload)
if __name__=='__main__':main()
