
import argparse,hashlib,json,random,time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset,DataLoader
import torchvision.transforms.functional as TF
import segmentation_models_pytorch as smp

ROOT=Path(__file__).resolve().parent
def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def model_for(name,pretrained=False):
    cls,encoder=(smp.Unet,'resnet34') if name=='unet' else (smp.Segformer,'mit_b0')
    return cls(encoder_name=encoder,encoder_weights='imagenet' if pretrained else None,in_channels=3,classes=2)
def tensor(image,size):
    x=TF.to_tensor(image.resize((size,size),Image.Resampling.BILINEAR))
    return TF.normalize(x,[.485,.456,.406],[.229,.224,.225])
class TrainData(Dataset):
    def __init__(self,rows,pseudo,size): self.rows,self.pseudo,self.size=rows,Path(pseudo) if pseudo else None,size
    def __len__(self): return len(self.rows)
    def __getitem__(self,index):
        row=self.rows[index]; image=Image.open(row['image']).convert('RGB'); mask=Image.open(self.pseudo/f"{row['id']}.png" if self.pseudo else row['gt']).convert('L')
        if image.size!=mask.size: raise ValueError('Pseudo-label shape mismatch')

        if random.random()<.5: image=TF.hflip(image);mask=TF.hflip(mask)
        if random.random()<.5: image=TF.vflip(image);mask=TF.vflip(mask)
        y=torch.from_numpy((np.array(mask.resize((self.size,self.size),Image.Resampling.NEAREST))>0).astype(np.int64))
        return tensor(image,self.size),y
def loss_fn(logits,y):
    p=logits.softmax(1); one=F.one_hot(y,2).permute(0,3,1,2).float()
    dice=1-((2*(p*one).sum((0,2,3))+1e-6)/((p+one).sum((0,2,3))+1e-6)).mean()
    return .5*F.cross_entropy(logits,y)+.5*dice
@torch.inference_mode()
def evaluate(model,rows,size):
    model.eval(); counts=np.zeros(4,dtype=np.int64); per_image=[]
    for r in rows:
        im=Image.open(r['image']).convert('RGB'); gt=np.array(Image.open(r['gt']).convert('L'))>0
        if gt.shape!=(im.height,im.width): raise ValueError('GT/image size mismatch')
        logits=model(tensor(im,size).unsqueeze(0).cuda())
        pred=F.interpolate(logits,size=gt.shape,mode='bilinear',align_corners=False).argmax(1)[0].cpu().numpy()>0
        c=np.array([(pred & gt).sum(),(pred & ~gt).sum(),(~pred & gt).sum(),(~pred & ~gt).sum()],dtype=np.int64);counts+=c
        tp,fp,fn,tn=map(int,c);per_image.append({'id':r['id'],'tp':tp,'fp':fp,'fn':fn,'tn':tn})
    tp,fp,fn,tn=map(int,counts)
    return {'tp':tp,'fp':fp,'fn':fn,'tn':tn,'global_fg_iou':tp/max(tp+fp+fn,1),'global_fg_f1':2*tp/max(2*tp+fp+fn,1),'precision':tp/max(tp+fp,1),'recall':tp/max(tp+fn,1),'oa':(tp+tn)/max(tp+fp+fn+tn,1),'n':len(rows),'per_image':per_image}
def main():
    ap=argparse.ArgumentParser();sub=ap.add_subparsers(dest='command',required=True)
    train=sub.add_parser('train');train.add_argument('--model',choices=['unet','segformer'],required=True);train.add_argument('--train-manifest',required=True);train.add_argument('--val-manifest',required=True);train.add_argument('--pseudo-run');train.add_argument('--supervision',choices=['pseudo','ground_truth'],default='pseudo');train.add_argument('--output',required=True);train.add_argument('--size',type=int,default=512);train.add_argument('--seed',type=int,default=42);train.add_argument('--epochs',type=int,default=50)
    test=sub.add_parser('evaluate');test.add_argument('--checkpoint',required=True);test.add_argument('--manifest',required=True);test.add_argument('--output',required=True)
    args=ap.parse_args();torch.set_num_threads(4)
    if args.command=='evaluate':
        state=torch.load(args.checkpoint,map_location='cpu',weights_only=True);model=model_for(state['model']).cuda();model.load_state_dict(state['state_dict'])
        result=evaluate(model,read(args.manifest),state['size']);result['checkpoint']=args.checkpoint;result['checkpoint_sha256']=hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest();result['manifest_sha256']=hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest();result['tta']=False;result['crf']=False
        Path(args.output).write_text(json.dumps(result,indent=2),encoding='utf-8');print({k:v for k,v in result.items() if k!='per_image'});return
    train_rows,val_rows=read(args.train_manifest),read(args.val_manifest)
    if not train_rows or not val_rows: raise ValueError('Empty split')
    if any(r['split']!='train' for r in train_rows) or any(r['split']!='val' for r in val_rows): raise ValueError('Explicit train/val roles required; never supply a test manifest for selection')
    if {r['id'] for r in train_rows}&{r['id'] for r in val_rows}: raise ValueError('Train/validation overlap')
    pseudo_run=None;provenance=None
    if args.supervision=='pseudo':
        if not args.pseudo_run: raise ValueError('--pseudo-run required for pseudo supervision')
        pseudo_run=Path(args.pseudo_run);provenance=read(pseudo_run/'provenance.json')
        if provenance['manifest_sha256']!=hashlib.sha256(Path(args.train_manifest).read_bytes()).hexdigest(): raise ValueError('Pseudo labels were generated with a different manifest')
        if set(provenance['ids'])!={r['id'] for r in train_rows}: raise ValueError('Incomplete pseudo-label run')
        for r in train_rows:
            if not (pseudo_run/'pn_full'/f"{r['id']}.png").exists() or not (pseudo_run/'records'/f"{r['id']}.json").exists(): raise FileNotFoundError(f'Missing completed pseudo-label: {r["id"]}')
    out=Path(args.output)
    if out.exists() and any(out.iterdir()): raise ValueError('Use an empty output directory to preserve previous experiments')
    out.mkdir(parents=True,exist_ok=True)
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed)
    config=vars(args)|{'optimizer':'AdamW','lr':1e-4,'weight_decay':1e-4,'batch_size':4,'loss':'0.5 CE + 0.5 Dice','pretrained':'ImageNet','best_selection':'validation global foreground IoU','test_used_for_selection':False,'tta':False,'crf':False,'cultivar_holdout_verified':False,'pseudo_provenance':provenance,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    model=model_for(args.model,pretrained=True).cuda();optim=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optim,T_max=args.epochs)
    loader=DataLoader(TrainData(train_rows,pseudo_run/'pn_full' if pseudo_run else None,args.size),batch_size=4,shuffle=True,num_workers=0);scaler=torch.amp.GradScaler('cuda');best=-1.;history=[]
    for epoch in range(1,args.epochs+1):
        model.train();loss_sum=n=0;start=time.perf_counter()
        for x,y in loader:
            x,y=x.cuda(),y.cuda();optim.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16): loss=loss_fn(model(x),y)
            scaler.scale(loss).backward();scaler.step(optim);scaler.update();loss_sum+=loss.item()*len(x);n+=len(x)
        scheduler.step();result=evaluate(model,val_rows,args.size);score=result['global_fg_iou']
        history.append({'epoch':epoch,'train_loss':loss_sum/n,'validation':{k:v for k,v in result.items() if k!='per_image'},'seconds':time.perf_counter()-start})
        if score>best:
            best=score;torch.save({'model':args.model,'size':args.size,'state_dict':model.state_dict(),'epoch':epoch,'validation_iou':best,'seed':args.seed},out/'best_validation.pth')
        (out/'history.json').write_text(json.dumps(history,indent=2),encoding='utf-8');print(json.dumps(history[-1]),flush=True)
    print('COMPLETE',flush=True)
if __name__=='__main__': main()
