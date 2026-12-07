
import argparse,hashlib,importlib.util,json,time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torchvision import transforms
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent

def load(name,file):
    spec=importlib.util.spec_from_file_location(name,file);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
dino=load('original_tokencut_dino',ROOT/'vendor/tokencut/dino.py')
utils=load('original_tokencut_resize',ROOT/'vendor/tokencut/utils.py')

discovery_source=(ROOT/'vendor/tokencut/object_discovery.py').read_text(encoding='utf-8')
discovery_namespace={}
exec(compile(discovery_source.replace(".to('cuda')",".to(feats.device)"),str(ROOT/'vendor/tokencut/object_discovery.py'),'exec'),discovery_namespace)

class Backbone(dino.ViTFeat):
    def __init__(self,weights):
        torch.nn.Module.__init__(self)
        self.model=dino.vit_small(patch_size=16,num_classes=0)
        self.model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True),strict=True)
        self.feat_dim=384;self.vit_feat='k';self.patch_size=16
    def forward(self,x):
        module=self.model.blocks[-1].attn.qkv;before=set(module._forward_hooks)
        try:return super().forward(x)
        finally:

            for key in set(module._forward_hooks)-before:del module._forward_hooks[key]

def count_metrics(pred,gt):
    tp=int((pred&gt).sum());fp=int((pred&~gt).sum());fn=int((~pred&gt).sum());tn=int((~pred&~gt).sum())
    return {'tp':tp,'fp':fp,'fn':fn,'tn':tn,'iou':tp/(tp+fp+fn) if tp+fp+fn else 1.,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.}

@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--manifest',required=True);ap.add_argument('--run',required=True);ap.add_argument('--device',default='cuda',choices=['cpu','cuda']);ap.add_argument('--limit',type=int);ap.add_argument('--wait-main-queue',action='store_true');args=ap.parse_args()
    if args.wait_main_queue:
        while True:
            q=json.loads((ROOT/'queue_status.json').read_text(encoding='utf-8'))
            if q['status']=='complete':break
            if q['status']!='running':raise RuntimeError(f'Main queue needs attention: {q["status"]}')
            if (ROOT/'STOP').exists():return
            time.sleep(5)
    torch.set_num_threads(4)
    manifest=Path(args.manifest);rows=json.loads(manifest.read_text(encoding='utf-8'))
    if args.limit:rows=rows[:args.limit]
    out=ROOT/'runs'/args.run;out.mkdir(parents=True,exist_ok=True)
    weights=ROOT/'models/tokencut/dino_deitsmall16_pretrain.pth'
    provenance={'method':'TokenCut raw saliency','backbone':'DINO ViT-S/16, key features','tau':.2,'resize':'original image size rounded to nearest multiple of 16; LANCZOS','postprocessing':'seed-connected component as in original NCut; no bilateral solver','foreground_mapping':'original salient region interpreted as panicle; no GT-dependent inversion or cluster selection','source_repository':'F:/Unsupervised/TokenCut/TokenCut-master/unsupervised_saliency_detection','compatibility_changes':['device-aware tensor placement','remove newly registered QKV hook after each image','load official downloaded weights locally'], 'weight_url':'https://dl.fbaipublicfiles.com/dino/dino_deitsmall16_pretrain/dino_deitsmall16_pretrain.pth','weight_sha256':hashlib.sha256(weights.read_bytes()).hexdigest(),'manifest_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest(),'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'vendor_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'vendor/tokencut').glob('*.py')},'device':args.device,'n_requested':len(rows),'historical_table2_configuration_verified':False}
    if (out/'provenance.json').exists() and json.loads((out/'provenance.json').read_text())!=provenance:raise RuntimeError('Use a new run name for changed provenance')
    (out/'provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    model=Backbone(weights).eval().to(args.device)
    transform=transforms.Compose([transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])]);records=[]
    (out/'masks').mkdir(exist_ok=True);(out/'records').mkdir(exist_ok=True)
    for i,row in enumerate(rows):
        path=out/'records'/f"{row['id']}.json"
        if path.exists():records.append(json.loads(path.read_text()));continue
        image=Image.open(row['image']).convert('RGB');resized,w,h,fw,fh=utils.resize_pil(image,16)
        start=time.perf_counter();features=model(transform(resized).unsqueeze(0).to(args.device))[0]
        with threadpool_limits(limits=4):seed,mask,_=discovery_namespace['ncut'](features,[fh,fw],[16,16],[h,w],tau=.2)
        pred=mask>.5;elapsed=time.perf_counter()-start
        gt=np.array(Image.open(row['gt']).convert('L'))>0
        if gt.shape!=pred.shape:raise ValueError('Shape mismatch')
        result={'id':row['id'],'metrics':count_metrics(pred,gt),'seed':int(seed),'original_size':[w,h],'feature_grid':[fh,fw],'seconds':elapsed}
        Image.fromarray(pred.astype(np.uint8)*255).save(out/'masks'/f"{row['id']}.png")
        path.write_text(json.dumps(result,indent=2),encoding='utf-8');records.append(result)
        print(json.dumps({'progress':f'{i+1}/{len(rows)}','id':row['id'],'iou':result['metrics']['iou']}),flush=True)
    tp,fp,fn,tn=[sum(r['metrics'][k] for r in records) for k in ['tp','fp','fn','tn']]
    summary={'method':'TokenCut raw saliency','n':len(records),'tp':tp,'fp':fp,'fn':fn,'tn':tn,'global_fg_iou':tp/max(tp+fp+fn,1),'global_fg_f1':2*tp/max(2*tp+fp+fn,1),'precision':tp/max(tp+fp,1),'recall':tp/max(tp+fn,1),'mean_image_iou':float(np.mean([r['metrics']['iou'] for r in records]))}
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
