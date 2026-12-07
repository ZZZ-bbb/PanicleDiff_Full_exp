


import csv
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
import torch
from torchvision import transforms as T
from run_official import ROOT, PROJECT, read, save, sha


CROP=T.Compose([T.Resize(320,Image.Resampling.NEAREST),T.CenterCrop(320)])


def crop(a):
    return np.asarray(CROP(Image.fromarray(a.astype(np.int32))))


def counts(p,g):
    return {'TP':int(np.sum(p&g)),'FP':int(np.sum(p&~g)),
            'FN':int(np.sum(~p&g)),'TN':int(np.sum(~p&~g))}


def metrics(c):
    tp,fp,fn,tn=(c[k] for k in ['TP','FP','FN','TN'])
    def div(a,b):return a/b if b else 0.0
    return {**c,'IoU':div(tp,tp+fp+fn),'F1':div(2*tp,2*tp+fp+fn),
            'Precision':div(tp,tp+fp),'Recall':div(tp,tp+fn),'OA':div(tp+tn,tp+fp+fn+tn)}


def matched_foreground(hist):


    r,c=linear_sum_assignment(hist,maximize=True)
    mapping={int(k):int(v) for k,v in zip(r,c)}
    fg=[k for k,v in mapping.items() if v==1]
    assert len(fg)==1
    return fg[0],mapping


def check_matching():
    hist=np.array([[9,1],[1,8],[2,0]])
    fg,m=matched_foreground(hist)
    assert fg==1 and m[0]==0

    p=np.array([0,1,2,2]);g=np.array([0,1,1,0],dtype=bool)
    assert counts(p==fg,g)=={'TP':1,'FP':0,'FN':1,'TN':2}
    assert metrics({'TP':3,'FP':1,'FN':2,'TN':4})['IoU']==0.5
    print('Evaluation checks passed',flush=True)


def evaluate(name,run,field,nclasses,support,rows,fixed=False):
    dest=ROOT/'evaluation'/name;dest.mkdir(parents=True,exist_ok=True)
    (dest/'binary_masks').mkdir(exist_ok=True)
    if not fixed:
        prov=read(run/'provenance.json');done=read(run/'prediction_complete.json')
        assert done['count']==len(rows)==100 and done['ids']==[r['id'] for r in rows]
        assert prov['prediction_reads_gt'] is False
    hist=np.zeros((nclasses,2),dtype=np.int64)
    samples=[]
    for r in rows:
        g=np.asarray(Image.open(r['gt']).convert('L'))>0
        if fixed:
            path=run/(r['id']+'.png');p=np.asarray(Image.open(path).convert('L'))>0
        else:
            path=run/'raw'/(r['id']+'.npz')
            p=np.load(path)[field].astype(np.int32)
        if support=='official_stego_center320':
            g=crop(g.astype(np.uint8))>0
            if fixed or 'stego' not in name:p=crop(p)
        assert p.shape==g.shape,(name,r['id'],p.shape,g.shape)
        valid=p>=0
        assert np.all(p[valid]<nclasses)
        hist+=np.bincount(p[valid].astype(np.int64)*2+g[valid].astype(np.int64),minlength=nclasses*2).reshape(nclasses,2)
        samples.append((r,p,g,path))
    if fixed:fg,mapping=1,{0:0,1:1}
    else:fg,mapping=matched_foreground(hist)
    total={k:0 for k in ['TP','FP','FN','TN']};per=[]
    for r,p,g,path in samples:
        binary=p==fg
        row={'id':r['id'],'raw_prediction':str(path),'raw_sha256':sha(path),'gt_sha256':sha(r['gt']),
             'evaluation_hw':list(p.shape),'void_pixels':int(np.sum(p<0)),**metrics(counts(binary,g))}
        for k in total:total[k]+=row[k]
        Image.fromarray(binary.astype(np.uint8)*255).save(dest/'binary_masks'/(r['id']+'.png'))
        per.append(row)
    summary={'name':name,'n':len(rows),'support':support,'prediction_field':field,
             'matching':'fixed PanicleDiff semantics' if fixed else 'CVRP-wide one-to-one Hungarian pixel agreement, evaluation GT used only after predictions frozen',
             'label_mapping':mapping,'panicle_cluster':fg,
             'binary_rule':'selected panicle cluster vs every other prediction; void counted as non-panicle, no pixels excluded',
             'official_native_cvrp_protocol':False,'directly_comparable_with_original_full_image_table':False,
             'reason':'New official-pretrained run with disclosed label-space adaptation; STEGO common support is a center crop. Historical table configurations are not reproduced.',
             **metrics(total),'mean_image_IoU':float(np.mean([r['IoU'] for r in per])),
             'evaluator_sha256':sha(__file__),'evidence':str(dest/'summary.json')}
    np.save(dest/'cluster_gt_confusion.npy',hist)
    save(dest/'per_image_metrics.json',per);save(dest/'summary.json',summary)
    print(name,{k:summary[k] for k in ['n','IoU','F1','panicle_cluster']},flush=True)
    return summary


def main():
    check_matching()
    rows=read(PROJECT/'manifests/cvrp_test.json')
    tasks=[
        ('stego_official_center320',ROOT/'runs/cvrp_stego_official','semantic',27,'official_stego_center320',False),
        ('u2seg_semantic_full',ROOT/'runs/cvrp_u2seg_official_800','semantic',28,'full_original_image',False),
        ('u2seg_panoptic_full',ROOT/'runs/cvrp_u2seg_official_800','panoptic_category',828,'full_original_image',False),
        ('u2seg_semantic_center320',ROOT/'runs/cvrp_u2seg_official_800','semantic',28,'official_stego_center320',False),
        ('u2seg_panoptic_center320',ROOT/'runs/cvrp_u2seg_official_800','panoptic_category',828,'official_stego_center320',False),
        ('paniclediff_existing_center320',PROJECT/'runs/cvrp_paper_v2/pn_full','binary',2,'official_stego_center320',True),
    ]
    summaries=[]
    for name,run,field,nclasses,support,fixed in tasks:
        if not fixed and not (run/'prediction_complete.json').exists():
            print('PENDING',name,flush=True);continue
        summaries.append(evaluate(name,run,field,nclasses,support,rows,fixed))
    fields=['name','n','support','matching','panicle_cluster','IoU','F1','Precision','Recall','OA','TP','FP','FN','TN','evidence']
    out=ROOT/'evaluation';out.mkdir(exist_ok=True)
    with (out/'results.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(summaries)
    save(out/'verification.json',{'inference_complete':{m:(ROOT/'runs'/r/'prediction_complete.json').exists() for m,r in [('STEGO','cvrp_stego_official'),('U2Seg','cvrp_u2seg_official_800')]},
         'row_count':len(summaries),'test_labels_used_for_global_matching':True,'per_image_best_cluster_selection':False,
         'new_training':False,'original_manuscript_changed':False,'full_image_vs_crop_separated':True,
         'cvrp_mapping_is_dataset_adaptation':True,'safe_to_paste_into_original_table_without_protocol_explanation':False})


if __name__=='__main__':main()
