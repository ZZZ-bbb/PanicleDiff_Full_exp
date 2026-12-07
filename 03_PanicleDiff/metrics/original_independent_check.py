
from pathlib import Path
from collections import Counter
import csv, hashlib, json, statistics, sys
import numpy as np
import cv2
from PIL import Image

sys.stdout.reconfigure(encoding='utf-8')
HERE=Path(__file__).resolve().parent
BASE=Path('F:/SAM2_CLIP/pythonProject1/DINOv2_FNIAL/ablation/ABLATION_RESULTS')
NAMES=['DINOv2+GMM','SAM2 only (centroid prompt, without fallback)',
       'SAM2 + Fallback (+Score Filter + IoU Fallback)',
       'SAM2 + Fallback + P/N (Full SAM2 core)']
DATA=[('UAVP','UAV_Panicles','uav',1150),('RiceP','Rice_Panicles','rice',91),('CVRP','CVRP','cvrp',100)]
OLD={'UAVP':[.5999,.3009,.6182,.6249],'RiceP':[.7060,.4441,.7257,.7345],'CVRP':[.5379,.3262,.5650,.5734]}
MET=['IoU','F1','Precision','Recall']
cv2.setNumThreads(2)

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def csvwrite(p,rows):
    with Path(p).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def binary(p):
    im=cv2.imdecode(np.frombuffer(Path(p).read_bytes(),np.uint8),cv2.IMREAD_GRAYSCALE)
    assert im is not None,p
    assert set(np.unique(im)).issubset({0,1,255}),p
    return im>(0 if im.max()<=1 else 127)
def metrics(pred,gt):

    tn,fp,fn,tp=[int(x) for x in np.bincount((gt.astype(np.uint8)*2+pred.astype(np.uint8)).ravel(),minlength=4)]
    return counts(tp,fp,fn,tn)
def counts(tp,fp,fn,tn):
    def div(a,b):return a/b if b else 0.
    return dict(TP=tp,FP=fp,FN=fn,TN=tn,IoU=div(tp,tp+fp+fn),F1=div(2*tp,2*tp+fp+fn),Precision=div(tp,tp+fp),Recall=div(tp,tp+fn))

results=[];allrows=[];hashes=[]
for ds,folder,mkey,n in DATA:
    root=BASE/folder
    meta_path=root/'_cache/alignment_metadata.json';meta=load(meta_path)
    manifest_path=Path(f'F:/PanicleDiff/revision_experiments/manifests/{mkey}_test.json')
    manifest=load(manifest_path)
    assert len(manifest)==n and len({x['id'] for x in manifest})==n
    configs={load(p)['config_name']:p for p in (root/'Only4Configs').rglob('result.json')}
    assert set(configs)==set(NAMES)
    for rank,name in enumerate(NAMES):
        logpath=configs[name];log=load(logpath);cfg=log['config']
        expected=(rank>0,rank==3,rank==3,rank>=2,rank>=2)
        actual=tuple(cfg[k] for k in ['use_sam2','use_edge_point','use_negative_point','use_score_filter','use_iou_fallback'])
        assert actual==expected,(ds,name,actual,expected)
        assert not cfg['use_crf'] and not cfg['use_tta']
        assert cfg['score_threshold']==.45 and cfg['iou_threshold']==.7
        old={Path(x['filename']).stem:x['iou'] for x in log['details']}
        assert set(old)=={x['id'] for x in manifest}
        if rank==0:
            pred_dir=root/'_cache/raw_gmm_mask_npy';ext='.npy'
        else:pred_dir=logpath.parent/'masks';ext='.png'
        predmap={p.stem:p for p in pred_dir.glob('*'+ext)}
        assert set(predmap)==set(old),(ds,name,'prediction ID set mismatch')
        rows=[];shapes=Counter();legacy_errors=[]
        for x in sorted(manifest,key=lambda x:x['id']):
            ident=x['id'];pp=predmap[ident];gp=Path(x['gt']);gt=binary(gp)
            if rank==0:
                raw=np.load(pp,allow_pickle=False)
                assert raw.ndim==2 and set(np.unique(raw)).issubset({0,1,2})
                pred=raw==meta['panicle_class']
            else:pred=binary(pp)
            shapes[str((pred.shape,gt.shape))]+=1
            native=cv2.resize(pred.astype(np.uint8),gt.shape[::-1],interpolation=cv2.INTER_NEAREST).astype(bool) if pred.shape!=gt.shape else pred
            vals=metrics(native,gt)
            assert abs(vals['F1']-2*vals['IoU']/(1+vals['IoU']))<1e-12
            legacy_gt=np.asarray(Image.fromarray(gt).resize(pred.shape[::-1],Image.Resampling.NEAREST)) if pred.shape!=gt.shape else gt
            lv=metrics(pred,legacy_gt)
            legacy_errors.append(abs(lv['IoU']-old[ident]))
            row=dict(dataset=ds,row=rank+1,configuration=name,image=ident,**vals,legacy_IoU=lv['IoU'],stored_IoU=old[ident])
            rows.append(row)
            hashes.append(dict(dataset=ds,row=rank+1,image=ident,prediction=str(pp),prediction_sha256=sha(pp),ground_truth=str(gp),ground_truth_sha256=sha(gp)))
        assert max(legacy_errors)<1e-12,(ds,name,max(legacy_errors))
        mean={k:statistics.fmean(x[k] for x in rows) for k in MET}
        result=dict(dataset=ds,row=rank+1,configuration=name,n=n,mean=mean,pooled=counts(*[sum(x[k] for x in rows) for k in ['TP','FP','FN','TN']]),
            source_shapes=dict(shapes),prediction_dir=str(pred_dir),prediction_kind='fixed_saved_cluster' if rank==0 else 'saved_binary_mask',
            saved_panicle_class=meta['panicle_class'],metadata=meta,metadata_path=str(meta_path),metadata_sha256=sha(meta_path),
            manifest=str(manifest_path),manifest_sha256=sha(manifest_path),log_path=str(logpath),log_sha256=sha(logpath),config=cfg,
            original_table_iou=OLD[ds][rank],empty_gt=sum(x['TP']+x['FN']==0 for x in rows),empty_pred=sum(x['TP']+x['FP']==0 for x in rows),
            legacy_log_max_error=max(legacy_errors),legacy_mean_iou=statistics.fmean(x['legacy_IoU'] for x in rows))
        results.append(result);allrows.extend(rows)
        print(ds,rank+1,mean,'legacy error',max(legacy_errors),flush=True)
for ds,_,_,_ in DATA:
    rr=[r for r in results if r['dataset']==ds];baseline=rr[0]['mean']['IoU']
    for r in rr:r['delta_vs_baseline_pp']=(r['mean']['IoU']-baseline)*100
write(HERE/'independent_table8_results.json',dict(groups=len(results),image_method_pairs=len(allrows),
    protocol='Fixed saved predictions; exact image IDs; foreground metrics per image averaged equally at native GT size. Only predictions resized with cv2.INTER_NEAREST. No new cluster selection or inference.',
    results=results))
csvwrite(HERE/'independent_table8_per_image.csv',allrows)
csvwrite(HERE/'independent_table8_input_hashes.csv',hashes)
print('COMPLETE',len(results),len(allrows),flush=True)
