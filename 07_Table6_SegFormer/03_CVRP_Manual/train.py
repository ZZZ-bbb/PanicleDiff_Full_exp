
import os
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('OMP_NUM_THREADS','4')
from pathlib import Path
import argparse, csv, hashlib, json, random, time
import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp
import torch.nn.functional as F

ROOT=Path.cwd()
CFG=dict(model='smp.Segformer',encoder='mit_b0',encoder_weights='imagenet',input_size=512,epochs=50,batch_size=4,lr=1e-4,weight_decay=1e-4,seed=42,optimizer='AdamW',scheduler='CosineAnnealingLR',loss='0.5 CE + 0.5 two-class soft Dice',checkpoint_selection='pooled foreground IoU on held-out CVRP validation only',test='100 field_scenes; per-image foreground F1/IoU arithmetic mean; argmax at 512 then nearest-neighbor restore; no TTA/CRF')

def write(p,obj):
    temp=p.with_suffix('.tmp'); temp.write_text(json.dumps(obj,indent=2),encoding='utf-8'); temp.replace(p)

class Data(Dataset):
    def __init__(self,rows,branch,aug=False): self.rows,self.branch,self.aug=rows,branch,aug; self.root=ROOT
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]
        with Image.open(r['image']) as im: x=im.convert('RGB').resize((512,512),Image.Resampling.BILINEAR)
        p=self.root/'pseudo/masks'/f"{r['id']}.png" if self.branch=='pseudo' and self.aug else r['manual_mask']
        with Image.open(p) as im: y=im.convert('L').resize((512,512),Image.Resampling.NEAREST)
        if self.aug:
            if random.random()<.5: x,y=x.transpose(Image.Transpose.FLIP_LEFT_RIGHT),y.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if random.random()<.5: x,y=x.transpose(Image.Transpose.FLIP_TOP_BOTTOM),y.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            if random.random()<.5:
                k=random.choice([Image.Transpose.ROTATE_90,Image.Transpose.ROTATE_180,Image.Transpose.ROTATE_270]); x,y=x.transpose(k),y.transpose(k)
            if random.random()<.3:
                for op in [ImageEnhance.Brightness,ImageEnhance.Contrast,ImageEnhance.Color]: x=op(x).enhance(random.uniform(.9,1.1))
        x=np.asarray(x,dtype=np.float32)/255
        x=(x-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
        return torch.from_numpy(x.transpose(2,0,1).copy()),torch.from_numpy((np.asarray(y)>0).astype(np.int64))

def loss_fn(logits,y):
    p=logits.softmax(1); t=F.one_hot(y,2).permute(0,3,1,2).float()
    dice=((2*(p*t).sum((0,2,3))+1e-6)/((p+t).sum((0,2,3))+1e-6)).mean()
    return .5*F.cross_entropy(logits,y)+.5*(1-dice)

@torch.no_grad()
def validate(model,loader):
    model.eval(); tp=fp=fn=0
    for x,y in loader:
        x,y=x.cuda(),y.cuda()>0
        with torch.autocast('cuda'): p=model(x).argmax(1)>0
        tp+=int((p&y).sum());fp+=int((p&~y).sum());fn+=int((~p&y).sum())
    return dict(iou=tp/(tp+fp+fn+1e-7),tp=tp,fp=fp,fn=fn)

@torch.no_grad()
def test(model,rows,out):
    model.eval(); md=out/'test_masks';md.mkdir(exist_ok=True); metrics=[]
    ds=Data(rows,'manual')
    for i,r in enumerate(rows):
        x,_=ds[i]
        with torch.autocast('cuda'): p=model(x[None].cuda()).argmax(1)[0].cpu().numpy().astype(np.uint8)
        with Image.open(r['manual_mask']) as im: g=np.array(im.convert('L'))>0; size=im.size
        p=np.array(Image.fromarray(p*255).resize(size,Image.Resampling.NEAREST))>0
        Image.fromarray(p.astype(np.uint8)*255).save(md/f"{r['id']}.png")
        tp=int((p&g).sum());fp=int((p&~g).sum());fn=int((~p&g).sum());tn=int((~p&~g).sum())
        metrics.append(dict(id=r['id'],tp=tp,fp=fp,fn=fn,tn=tn,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.,iou=tp/(tp+fp+fn) if tp+fp+fn else 1.))
    with (out/'per_image_metrics.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(metrics[0]));w.writeheader();w.writerows(metrics)
    s=dict(n=len(metrics),foreground_f1=float(np.mean([r['f1'] for r in metrics])),foreground_iou=float(np.mean([r['iou'] for r in metrics])),aggregation='arithmetic mean of per-image foreground metrics',checkpoint_sha256=hashlib.sha256((out/'best.pth').read_bytes()).hexdigest(),empty_gt_and_pred_score=1)
    write(out/'test_summary.json',s);print('TEST',s,flush=True)

def main():
    global ROOT
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--initial-state',type=Path,default=Path(__file__).resolve().parents[1]/'initialization/CVRP_shared_initial_state.pth')
    ap.add_argument('--branch',choices=['manual'],default='manual')
    args=ap.parse_args();ROOT=args.root.resolve()
    torch.set_num_threads(4);random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark=False
    manifest=json.loads((ROOT/'dataset_manifest.json').read_text());tr=[r for r in manifest['rows'] if r['split']=='train'];va=[r for r in manifest['rows'] if r['split']=='val']
    out=ROOT/args.branch;out.mkdir(exist_ok=True)
    cfg={**CFG,'branch':args.branch,'train_n':len(tr),'val_n':len(va),'manifest_sha256':hashlib.sha256((ROOT/'dataset_manifest.json').read_bytes()).hexdigest()}
    if args.branch=='pseudo':
        assert (ROOT/'pseudo/generation_complete.json').exists(),'Pseudo-label generation not complete'
        assert all((ROOT/'pseudo/masks'/f"{r['id']}.png").exists() for r in tr)
    write(out/'config.json',cfg)
    train_loader=DataLoader(Data(tr,args.branch,True),batch_size=4,shuffle=True,num_workers=2,pin_memory=True)
    val_loader=DataLoader(Data(va,'manual'),batch_size=4,num_workers=2,pin_memory=True)
    init=args.initial_state
    model=smp.Segformer(encoder_name='mit_b0',encoder_weights=None if init.exists() else 'imagenet',in_channels=3,classes=2)
    if init.exists():model.load_state_dict(torch.load(init,map_location='cpu',weights_only=True))
    else: torch.save(model.state_dict(),init)
    cfg['initial_state_sha256']=hashlib.sha256(init.read_bytes()).hexdigest();write(out/'config.json',cfg)
    model.cuda();opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=50);scaler=torch.amp.GradScaler('cuda')
    best=-1.;start=1
    if (out/'last.pth').exists():
        s=torch.load(out/'last.pth',map_location='cpu',weights_only=False);model.load_state_dict(s['model']);opt.load_state_dict(s['optimizer']);sched.load_state_dict(s['scheduler']);scaler.load_state_dict(s['scaler']);best=s['best'];start=s['epoch']+1
        random.setstate(s['random']);np.random.set_state(s['numpy']);torch.set_rng_state(s['torch']);torch.cuda.set_rng_state_all(s['cuda'])
    if start==1:
        random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    began=time.time()
    for epoch in range(start,51):
        model.train();total=0.;n=0
        for step,(x,y) in enumerate(train_loader):
            x,y=x.cuda(non_blocking=True),y.cuda(non_blocking=True);opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda'): loss=loss_fn(model(x),y)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
            scaler.scale(loss).backward();scaler.step(opt);scaler.update();total+=loss.item()*len(x);n+=len(x)
            if step%50==0:write(out/'progress.json',dict(stage='training',epoch=epoch,epochs=50,step=step,batches=len(train_loader),loss=total/n,elapsed_seconds=time.time()-began))
        v=validate(model,val_loader);sched.step()
        record=dict(epoch=epoch,loss=total/n,val_iou=v['iou'],elapsed_seconds=time.time()-began)
        if v['iou']>best:
            best=v['iou'];torch.save(dict(model=model.state_dict(),epoch=epoch,config=cfg,val=v),out/'best.pth')
        torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),scaler=scaler.state_dict(),epoch=epoch,best=best,random=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all()),out/'last.tmp')
        (out/'last.tmp').replace(out/'last.pth')
        with (out/'epochs.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(record)+'\n')
        print(record,flush=True)
    state=torch.load(out/'best.pth',map_location='cpu',weights_only=False);model.load_state_dict(state['model']);test(model,manifest['test'],out)
    write(out/'progress.json',dict(stage='complete',epochs=50,best_epoch=state['epoch'],elapsed_seconds=time.time()-began))

if __name__=='__main__':main()
