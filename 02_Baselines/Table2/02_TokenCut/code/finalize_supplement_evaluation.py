
from pathlib import Path
import csv,json,shutil
from datetime import datetime
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from torchvision import transforms as T
from verify_dino_gmm_cvrp import ROOT,read,write,sha,metrics,counts,summarize
OUT=ROOT/'completion_20260909';EVAL=OUT/'evaluation';EVAL.mkdir(parents=True,exist_ok=True)
ROWS=read(ROOT/'manifests/cvrp_test.json')
CROP=T.Compose([T.Resize(320,interpolation=Image.Resampling.NEAREST),T.CenterCrop(320)])
def crop(x):return np.asarray(CROP(Image.fromarray(x.astype(np.int32))))
def evaluate(name,path,field,nclasses,support='full',native_center=False):
    dest=EVAL/(name+'_'+support);dest.mkdir(exist_ok=True)
    (dest/'masks').mkdir(exist_ok=True)
    hist=np.zeros((nclasses,2),np.int64);samples=[]
    for r in ROWS:
        gt=np.asarray(Image.open(r['gt']).convert('L'));assert set(np.unique(gt))<={0,255}
        g=gt>127
        raw=path/(r['id']+('.png' if field is None else '.npz'))
        p=(np.asarray(Image.open(raw).convert('L'))>127).astype(np.int32) if field is None else np.load(raw)[field].astype(np.int32)
        if support=='center320':
            g=crop(g)>0
            if not native_center:p=crop(p)
        assert g.shape==p.shape,(name,r['id'],p.shape,g.shape)
        valid=p>=0;assert np.all(p[valid]<nclasses)
        hist+=np.bincount(p[valid].astype(np.int64)*2+g[valid],minlength=nclasses*2).reshape(nclasses,2)
        samples.append((r,p,g,raw))
    if field is None:fg=1;mapping={0:0,1:1};rule='Fixed model foreground, no evaluation-based reassignment'
    else:
        a,b=linear_sum_assignment(hist,maximize=True);mapping={int(k):int(v) for k,v in zip(a,b)}
        fg=next(k for k,v in mapping.items() if v==1)
        rule='Dataset-global one-to-one Hungarian matching on frozen predictions using evaluation GT; not per-image oracle'
    per=[]
    for r,p,g,raw in samples:
        pred=p==fg;save=dest/'masks'/(r['id']+'.png');Image.fromarray(pred.astype(np.uint8)*255).save(save)
        per.append({'id':r['id'],**metrics(counts(pred,g)),'raw':str(raw),'raw_sha256':sha(raw),
                    'gt_sha256':sha(r['gt']),'prediction_sha256':sha(save),'shape':list(g.shape),'void_count':int((p<0).sum())})
    result={'name':name,'support':support,**summarize(per),'assignment':rule,'label_mapping':mapping,
            'panicle_class':fg,'GT_assisted_assignment':field is not None,'per_image_oracle':False,
            'empty_union_rule':'IoU and F1 equal 1 only when both prediction and GT empty',
            'evaluator_sha256':sha(__file__),'manifest_sha256':sha(ROOT/'manifests/cvrp_test.json')}
    write(dest/'summary.json',result);write(dest/'per_image.json',per);np.save(dest/'confusion.npy',hist)
    print(name,support,result['mean_image_iou'],result['mean_image_f1'],flush=True)
    return result

def student_results():
    collected=[]
    for model in ['unet','segformer']:
        for supervision in ['pseudo','ground_truth']:
            run=ROOT/'runs'/f'uav_{model}_{supervision}_seed42';cfg=read(run/'config.json')
            history=read(run/'history.json');assert len(history)==cfg['epochs']==50
            assert cfg['test_used_for_selection'] is False
            for dataset in ['uav','cvrp']:
                data=read(run/(dataset+'_test.json'));per=[{**r,**metrics({k:r[k] for k in ['tp','fp','fn','tn']})} for r in data['per_image']]
                expected=read(ROOT/'manifests'/(dataset+'_test.json'))
                assert len(per)==len(expected) and {r['id'] for r in per}=={r['id'] for r in expected}
                assert sha(data['checkpoint'])==data['checkpoint_sha256']
                entry={'model':model,'supervision':supervision,'dataset':dataset,**summarize(per),
                       'checkpoint_sha256':data['checkpoint_sha256'],'training_config_sha256':sha(run/'config.json'),
                       'pseudo_source':'paper_reproduction_v2, not the legacy pooled GMM pipeline' if supervision=='pseudo' else 'manual UAV training labels',
                       'source_result':str(run/(dataset+'_test.json'))}
                collected.append(entry)
    write(OUT/'student_recomputed_metrics.json',collected)
    return collected

if __name__=='__main__':
    assert (OUT/'stego_full320/prediction_complete.json').exists()
    assert (OUT/'paniclediff_legacy_sam2/summary.json').exists()
    tasks=[
      ('PanicleDiff_legacy_full',OUT/'paniclediff_legacy_sam2/masks',None,2),
      ('PanicleDiff_legacy_coarse',ROOT/'cvrp_reproduction_matrix/legacy_exact/masks',None,2),
      ('STEGO_full320_adapted',OUT/'stego_full320/raw','semantic',27),
      ('U2Seg_semantic',ROOT/'official_baselines/runs/cvrp_u2seg_official_800/raw','semantic',28),
      ('U2Seg_panoptic',ROOT/'official_baselines/runs/cvrp_u2seg_official_800/raw','panoptic_category',828),
      ('TokenCut_raw',ROOT/'runs/cvrp_tokencut_raw_v1/masks',None,2),
      ('PanicleDiff_paper_v2',ROOT/'runs/cvrp_paper_v2/pn_full',None,2),
    ]
    results=[]
    for task in tasks:
        results.append(evaluate(*task))
        if task[0]!='STEGO_full320_adapted':results.append(evaluate(*task,support='center320'))
    results.append(evaluate('STEGO_official',ROOT/'official_baselines/runs/cvrp_stego_official/raw','semantic',27,'center320',True))
    write(OUT/'all_evaluation_results.json',results)
    students=student_results()
    flat=[{'method':r['name'],'support':r['support'],'n':r['n'],'mean_image_IoU':r['mean_image_iou'],
           'mean_image_F1':r['mean_image_f1'],'global_pixel_IoU':r['global_metrics']['iou'],'global_pixel_F1':r['global_metrics']['f1'],
           'GT_assisted_assignment':r['GT_assisted_assignment'],'assignment':r['assignment']} for r in results]
    with (OUT/'CVRP_unified_results.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    flat_students=[{'model':r['model'],'supervision':r['supervision'],'dataset':r['dataset'],'n':r['n'],
                    'mean_image_IoU':r['mean_image_iou'],'mean_image_F1':r['mean_image_f1'],
                    'global_pixel_IoU':r['global_metrics']['iou'],'global_pixel_F1':r['global_metrics']['f1'],'pseudo_source':r['pseudo_source']} for r in students]
    with (OUT/'student_unified_results.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(flat_students[0]));writer.writeheader();writer.writerows(flat_students)
    write(OUT/'evaluation_complete.json',{'rows':len(results),'students':len(students),'CVRP_ids':100,
      'original_manuscript_modified':False,'all_reviewer_requests_complete':False,
      'remaining':'Historical full-model 0.5734 source and manuscript-to-code provenance; current configurations are fully evaluated but not historical full-score reproduction'})
    print('EVALUATION_COMPLETE',flush=True)
