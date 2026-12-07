import argparse, csv, hashlib, json
from pathlib import Path
import numpy as np
from PIL import Image

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def read_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def binary(path):
    with Image.open(path) as im:
        a=np.asarray(im.convert('RGB'))
    if not np.array_equal(a[:,:,0],a[:,:,1]) or not np.array_equal(a[:,:,0],a[:,:,2]):
        raise ValueError(f'Non-grayscale labels: {path}')
    a=a[:,:,0]
    if not np.isin(np.unique(a),[0,1,255]).all():
        raise ValueError(f'Unsupported mask encoding: {path}')
    return a>0

def metrics(tp,fp,fn,tn):
    def ratio(a,b):return a/b if b else 0.
    return dict(F1=ratio(2*tp,2*tp+fp+fn),IoU=ratio(tp,tp+fp+fn),OA=ratio(tp+tn,tp+tn+fp+fn))

def score(manifest,data,pred,out,nearest=False):
    out.mkdir(parents=True,exist_ok=True)
    rows=read_rows(manifest)
    ids=[row['image_id'] for row in rows]
    ps={p.stem:p for p in pred.iterdir() if p.suffix.lower()=='.png'}
    if len(ids)!=len(set(ids)) or set(ids)!=set(ps):
        raise ValueError(f'Prediction IDs differ: {len(set(ids)-set(ps))} missing, {len(set(ps)-set(ids))} extra')
    result=[]
    for row in rows:
        k=row['image_id'];gt=data/row['gt_relative_path'];p=ps[k]
        if digest(gt)!=row['gt_sha256']:raise ValueError(f'GT hash mismatch {gt}')
        g=binary(gt);a=binary(p)
        if a.shape!=g.shape:
            if not nearest:raise ValueError(f'Size mismatch {p}: {a.shape} / {g.shape}')
            yy=np.arange(g.shape[0])*a.shape[0]//g.shape[0];xx=np.arange(g.shape[1])*a.shape[1]//g.shape[1]
            a=a[np.ix_(yy,xx)]
        tp=int((a&g).sum());fp=int((a&~g).sum());fn=int((~a&g).sum());tn=int((~a&~g).sum())
        result.append(dict(id=k,tp=tp,fp=fp,fn=fn,tn=tn,**metrics(tp,fp,fn,tn),prediction_sha256=digest(p),gt_sha256=row['gt_sha256']))
    with (out/'per_image.csv').open('w',newline='',encoding='utf-8') as f:
        wr=csv.DictWriter(f,fieldnames=result[0]);wr.writeheader();wr.writerows(result)
    summary=dict(n=len(result),manifest_sha256=digest(manifest),predictions=str(pred),resolution='native GT',restore='floor nearest' if nearest else 'no resize',empty_union=0,mean={m:float(np.mean([r[m] for r in result])) for m in ['F1','IoU','OA']},pooled=metrics(*(sum(r[k] for r in result) for k in ['tp','fp','fn','tn'])))
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    return summary
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['manifest','data','pred','out']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--nearest',action='store_true');print(score(**vars(p.parse_args())))

