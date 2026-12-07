
import os
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
import argparse, hashlib, json, time, warnings
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import torch
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits
from vendor import sdaa_original as src

ROOT=Path(__file__).resolve().parent

def metrics(pred,gt):
    p,g=pred.astype(bool),gt.astype(bool)
    tp=int((p&g).sum()); fp=int((p&~g).sum()); fn=int((~p&g).sum()); tn=int((~p&~g).sum())
    return {'tp':tp,'fp':fp,'fn':fn,'tn':tn,**from_counts(tp,fp,fn,tn)}

def from_counts(tp,fp,fn,tn):
    return {'iou':tp/(tp+fp+fn) if tp+fp+fn else 1.,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.,'precision':tp/(tp+fp) if tp+fp else 0.,'recall':tp/(tp+fn) if tp+fn else 0.,'oa':(tp+tn)/max(tp+fp+fn+tn,1)}

def assign(labels,scores,cfg):
    pass
    pm=scores[:,2]-scores[:,0]; lm=scores[:,1]-scores[:,0]
    mapping=np.zeros(3,dtype=np.uint8)
    selected=np.flatnonzero(pm>cfg['panicle_margin'])
    if not len(selected): selected=np.array([int(pm.argmax())])
    mapping[selected]=2
    largest=int(np.bincount(labels.ravel(),minlength=3).argmax())
    if pm[largest]<cfg['largest_background_margin']: mapping[largest]=0
    remaining=[k for k in range(3) if mapping[k]!=2 and not (k==largest and pm[k]<cfg['largest_background_margin'])]
    if remaining:
        leaf=max(remaining,key=lambda k:lm[k])
        if lm[leaf]>cfg['leaf_margin']: mapping[leaf]=1
    return mapping[labels],mapping

def components(binary):
    n,lab,stats,cent=cv2.connectedComponentsWithStats(binary.astype(np.uint8),8)
    out=[{'label':i,'area':int(stats[i,cv2.CC_STAT_AREA]),'xy':cent[i].astype(np.float32)} for i in range(1,n)]
    return lab,sorted(out,key=lambda x:(-x['area'],x['label']))

def choose_candidate(masks,scores,coarse,score_thr,iou_thr):
    ious=np.array([metrics(m,coarse)['iou'] for m in masks])
    valid=np.flatnonzero(ious>=iou_thr)
    if not len(valid): return coarse,True
    best=int(valid[np.argmax(scores[valid])])
    if scores[best]<score_thr: return coarse,True
    return masks[best].astype(bool),False

def aggregate_prompt_layers(prompt_records):
    pass
    normalized=[]
    names=list(prompt_records[0])
    if any(list(r)!=names for r in prompt_records): raise ValueError('Inconsistent attention layers')
    for name in names:
        raw=torch.stack([r[name]['map'].float() for r in prompt_records]).mean(0)
        resized=torch.nn.functional.interpolate(raw[None,None],size=(64,64),mode='bilinear',align_corners=False)[0,0]
        normalized.append((resized-resized.min())/(resized.max()-resized.min()+1e-8))
    return torch.stack(normalized).mean(0).numpy()

class Pipeline:
    def __init__(self,cfg):
        self.cfg=cfg
        torch.set_num_threads(4)
        self.dino=torch.hub.load(cfg['dino_repo'],cfg['dino_name'],source='local',pretrained=False)
        self.dino.load_state_dict(torch.load(cfg['dino_weights'],map_location='cpu',weights_only=True))
        self.dino.eval().cuda()
        src.DINO_NAME=cfg['dino_name']; src.SD_MODEL=cfg['sd_model']
        self.extractor=src.SDCrossAttentionExtractor(timestep=cfg['sd_timestep'],use_attention_prob=cfg['attention_probability'])
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        self.sam=SAM2ImagePredictor(build_sam2(cfg['sam_config'],cfg['sam_weights'],device='cuda'))
        self.transform=src.T.Compose([src.T.Resize((cfg['dino_size'],cfg['dino_size'])),src.T.ToTensor(),src.T.Normalize([.485,.456,.406],[.229,.224,.225])])

    @torch.inference_mode()
    def coarse(self,image,image_seed):
        c=self.cfg; w,h=image.size
        features=torch.nn.functional.normalize(self.dino.forward_features(self.transform(image).unsqueeze(0).cuda())['x_norm_patchtokens'],dim=-1)[0].float().cpu().numpy()
        if features.shape[1]!=c['dino_dim']: raise RuntimeError('DINO dimension mismatch')
        with threadpool_limits(limits=4):
            gmm=GaussianMixture(**c['gmm'])
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always'); labels=gmm.fit_predict(features)
        grid=c['dino_size']//14
        labels=cv2.resize(labels.reshape(grid,grid).astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST)
        maps=[]; layer_counts=[]
        for class_name,prompts in c['prompts'].items():
            per_prompt=[]
            for prompt in prompts:
                src.set_seed(image_seed)
                _,layers=self.extractor.extract(image,prompt,class_name=prompt)
                if len(layers)!=16: raise RuntimeError(f'Expected 16 SD attention layers, got {len(layers)}')
                layer_counts.append(len(layers)); per_prompt.append(layers)
            maps.append(cv2.resize(aggregate_prompt_layers(per_prompt),(w,h),interpolation=cv2.INTER_LINEAR))
        scores=np.zeros((3,3))
        for k in range(3):
            for j in range(3):
                values=maps[j][labels==k]
                scores[k,j]=c['w_mean']*values.mean()+c['w_p90']*np.percentile(values,90) if len(values) else 0.
        semantic,mapping=assign(labels,scores,c)
        meta={'cluster_scores':scores.tolist(),'cluster_to_semantic':mapping.tolist(),'gmm_converged':bool(gmm.converged_),'gmm_iterations':int(gmm.n_iter_),'gmm_warnings':[str(x.message) for x in caught],'attention_layers':layer_counts,'prompt_forward_count':9,'image_seed':image_seed}
        return labels,semantic,np.stack(maps),meta

    @torch.inference_mode()
    def refine(self,image,semantic,variant):
        c=self.cfg; h,w=semantic.shape
        lab,comps=components(semantic==2)
        result=np.zeros((h,w),dtype=bool)
        candidates=[]
        for category,limit in [(1,c['leaf_candidates']),(0,c['background_candidates'])]:
            _,pool=components(semantic==category)
            candidates.extend(x['xy'] for x in pool[:limit])
        n_call=n_fallback=n_negative=0
        for comp in comps:
            mask=lab==comp['label']
            if comp['area']<c['min_area'] or n_call>=c['max_components']:
                result|=mask; continue
            xy=comp['xy']; points=[xy]; prompt_labels=[1]
            if variant=='pn_full':
                if comp['area']>c['edge_area']:
                    yy,xx=np.nonzero(mask)
                    for index in [xx.argmin(),xx.argmax(),yy.argmin(),yy.argmax()]:
                        points.append(np.array([xx[index],yy[index]],dtype=np.float32)); prompt_labels.append(1)
                nearby=sorted(((float(np.linalg.norm(q-xy)),q) for q in candidates),key=lambda x:x[0])
                kept=[q for d,q in nearby if c['negative_min_distance']<=d<max(h,w)*c['negative_max_ratio']][:c['max_negatives']]
                points.extend(kept); prompt_labels.extend([0]*len(kept)); n_negative+=len(kept)

            scale=np.array([c['sam_size']/w,c['sam_size']/h],dtype=np.float32)
            masks,scores,_=self.sam.predict(point_coords=np.array(points,dtype=np.float32)*scale,point_labels=np.array(prompt_labels),multimask_output=True)
            coarse1024=cv2.resize(mask.astype(np.uint8),(c['sam_size'],c['sam_size']),interpolation=cv2.INTER_NEAREST).astype(bool)
            if variant=='centroid': selected=masks[int(np.argmax(scores))]; fallback=False
            else: selected,fallback=choose_candidate(masks,scores,coarse1024,c['sam_score'],c['sam_iou'])

            result|=mask if fallback else cv2.resize(selected.astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST).astype(bool)
            n_call+=1; n_fallback+=int(fallback)
        return result,{'sam_calls':n_call,'fallbacks':n_fallback,'negative_points':n_negative,'components':len(comps)}

def sync(): torch.cuda.synchronize()
def save_json(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8'); tmp.replace(path)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--manifest',required=True); ap.add_argument('--run',required=True); ap.add_argument('--limit',type=int); ap.add_argument('--offset',type=int,default=0); ap.add_argument('--variants',nargs='+',default=['coarse','centroid','fallback','pn_full']); ap.add_argument('--evaluate',action='store_true'); args=ap.parse_args()
    cfg=json.loads((ROOT/'paper_config.json').read_text(encoding='utf-8')); items=json.loads(Path(args.manifest).read_text(encoding='utf-8'))
    items=items[args.offset:args.offset+args.limit if args.limit else None]
    out=ROOT/'runs'/args.run; out.mkdir(parents=True,exist_ok=True)
    provenance={'config':cfg,'manifest':str(Path(args.manifest).resolve()),'manifest_sha256':hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),'ids':[r['id'] for r in items],'variants':args.variants,'evaluate':args.evaluate,'source_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'vendor/sdaa_original.py']}}
    if (out/'provenance.json').exists() and json.loads((out/'provenance.json').read_text(encoding='utf-8'))!=provenance: raise RuntimeError('Run provenance changed. Use a new run name.')
    save_json(out/'provenance.json',provenance)
    (out/'pipeline_snapshot.py').write_bytes(Path(__file__).read_bytes())
    pending=[r for r in items if not (out/'records'/f"{r['id']}.json").exists()]
    if not pending: print('All requested records already complete.'); return
    pipe=Pipeline(cfg)
    for i,row in enumerate(items):
        record_path=out/'records'/f"{row['id']}.json"
        if record_path.exists(): continue
        record_path.parent.mkdir(exist_ok=True)
        image=Image.open(row['image']).convert('RGB')
        seed=(cfg['seed']+int(hashlib.sha256(row['id'].encode()).hexdigest()[:8],16))%(2**31)
        sync(); start=time.perf_counter()
        labels,semantic,maps,meta=pipe.coarse(image,seed)
        sync(); coarse_seconds=time.perf_counter()-start
        meta.update({'id':row['id'],'image':row['image'],'split':row['split'],'original_size':list(image.size),'coarse_seconds':coarse_seconds,'variants':{}})
        cache=out/'coarse_cache'; cache.mkdir(exist_ok=True)
        np.savez_compressed(cache/f"{row['id']}.npz",clusters=labels,semantic=semantic,attention=maps.astype(np.float16))

        gt=None
        if args.evaluate:
            gt=np.array(Image.open(row['gt']).convert('L'))>0
            if gt.shape!=semantic.shape: raise ValueError(f'GT/image shape mismatch: {row["id"]}')
            cluster_ious=[metrics(labels==k,gt)['iou'] for k in range(3)]
            best=np.flatnonzero(np.isclose(cluster_ious,max(cluster_ious))).tolist()
            predicted=np.flatnonzero(np.array(meta['cluster_to_semantic'])==2).tolist()
            meta['panicle_best_cluster_exact_diagnostic']={'valid':bool(gt.any()),'best_gt_clusters':best,'predicted_clusters':predicted,'success':bool(gt.any() and len(predicted)==1 and predicted[0] in best),'not_paper_3class_clsacc':True}
        needs_sam=any(v!='coarse' for v in args.variants)
        encoding_seconds=0.
        if needs_sam:
            sync(); t=time.perf_counter(); pipe.sam.set_image(np.array(image.resize((cfg['sam_size'],cfg['sam_size']),Image.Resampling.BILINEAR))); sync(); encoding_seconds=time.perf_counter()-t
        for variant in args.variants:
            if variant not in ['coarse','centroid','fallback','pn_full']: raise ValueError(variant)
            sync(); t=time.perf_counter()
            pred,details=(semantic==2,{}) if variant=='coarse' else pipe.refine(image,semantic,variant)
            sync(); elapsed=time.perf_counter()-t
            dest=out/variant; dest.mkdir(exist_ok=True)
            Image.fromarray(pred.astype(np.uint8)*255).save(dest/f"{row['id']}.png")
            entry={**details,'seconds_including_coarse_and_sam_encoder':coarse_seconds+(encoding_seconds if variant!='coarse' else 0)+elapsed,'refine_seconds':elapsed}
            if gt is not None: entry['metrics']=metrics(pred,gt)
            meta['variants'][variant]=entry
        save_json(record_path,meta)
        print(json.dumps({'progress':f'{i+1}/{len(items)}','id':row['id'],'coarse_seconds':round(coarse_seconds,3),'results':{k:round(v.get('metrics',{}).get('iou',-1),4) for k,v in meta['variants'].items()}},ensure_ascii=False),flush=True)
    print('COMPLETE',flush=True)

if __name__=='__main__': main()
