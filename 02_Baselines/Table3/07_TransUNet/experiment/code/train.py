import argparse, csv, json, os, random, sys, time, subprocess, hashlib
from pathlib import Path
if os.name=='nt':
    dll=os.add_dll_directory(str(Path(sys.prefix)/'Library/bin'))
if '--model' in sys.argv and sys.argv[sys.argv.index('--model')+1] in ('gcnet','massformer'):
    root=Path(__file__).resolve().parents[1]
    sys.path[:0]=[str(root/'mm_deps'),str(root/'local_deps'),str(root/'debug_deps')]
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from score import read_rows,binary,score,digest
from models import build,ROOT

def write_json(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,default=str));tmp.replace(path)

def save(path,obj):
    tmp=path.with_suffix('.tmp');torch.save(obj,tmp);tmp.replace(path)

def images(manifest,root,with_labels):
    rows=read_rows(manifest);xs=[];ys=[]
    for r in rows:
        p=root/r['image_relative_path']
        if digest(p)!=r['image_sha256']:raise ValueError(p)
        with Image.open(p) as im:xs.append(torch.from_numpy(np.array(im.convert('RGB'))).permute(2,0,1))
        if with_labels:
            p=root/r['gt_relative_path']
            if digest(p)!=r['gt_sha256']:raise ValueError(p)
            y=binary(p)
            if y.shape!=tuple(xs[-1].shape[1:]):raise ValueError(p)
            ys.append(torch.from_numpy(y))
    return rows,torch.stack(xs),torch.stack(ys) if ys else None

def logits(model,x,size):
    result=model(x)
    outputs=list(result) if isinstance(result,(tuple,list)) else [result]
    return [F.interpolate(t,size=size,mode='bilinear',align_corners=False) if t.shape[-2:]!=size else t for t in outputs]

def loss(y,p):
    fg=p.float().softmax(1)[:,1]; truth=y.float()
    return .5*F.cross_entropy(p.float(),y)+.5*(1-(2*(fg*truth).sum()+1)/(fg.sum()+truth.sum()+1))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',choices=['uav','rice'],required=True)
    p.add_argument('--model',required=True)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--evaluate',action='store_true')
    args=p.parse_args()
    ds=args.dataset;size=256 if ds=='uav' else 512; seed=42;epochs=50;batch=8
    out=ROOT/'runs'/ds/args.model;out.mkdir(parents=True,exist_ok=True)
    mtrain=ROOT/'manifests'/('uav_train.csv' if ds=='uav' else 'rice_train_pool.csv')
    mtest=ROOT/'manifests'/(ds+'_test.csv')
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.set_num_threads(2)
    ck=out/'final.pt'
    model=build(args.model,init=not args.evaluate and not ck.exists(),size=size).cuda()
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    def norm(x):return (x.cuda().float()/255-mean)/std
    if not args.evaluate and not ck.exists():
        config=dict(dataset=ds,method=args.model,training='new rerun',seed=seed,size=size,epochs=epochs,batch=batch,selection='fixed final epoch 50; neither validation nor test used for selection',optimizer='AdamW',lr=0.0001,weight_decay=0.0001,schedule='cosine annealing to zero',loss='0.5 CE + 0.5 soft foreground Dice; auxiliary segmentation outputs weighted 0.4 each',augmentation='horizontal and vertical flips independently with probability 0.5 per sample',train_manifest=digest(mtrain),encoder_initial_files={x.name:digest(x) for x in (ROOT/'initial').glob('*.pth')},cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),torch=torch.__version__,command=sys.argv)
        if args.model=='massformer':config['loss']='upstream MaSSFormer set prediction and edge losses, full precision'
        if args.model=='ctcfnet':config['loss']+='; auxiliary target is a 3x3 morphological boundary'
        write_json(out/'config.json',config)
        (out/'environment.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))
        train,x,y=images(mtrain,args.data,True)
        assert x.shape[-2:]==(size,size)
        opt=torch.optim.AdamW(model.parameters(),lr=.0001,weight_decay=.0001)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
        scaler=torch.cuda.amp.GradScaler();start=0;history=[];recovery=out/'resume.pt'
        if recovery.exists():
            st=torch.load(recovery,map_location='cpu',weights_only=True)
            model.load_state_dict(st['net']);opt.load_state_dict(st['opt']);sched.load_state_dict(st['sched']);scaler.load_state_dict(st['scaler']);start=st['epoch'];history=st['history'];del st
        for e in range(start,epochs):
            model.train();torch.manual_seed(seed+e);torch.cuda.manual_seed_all(seed+e)
            gen=torch.Generator().manual_seed(seed+e);idx=torch.randperm(len(x),generator=gen);total=0.;n=0;t=time.time()
            chunks=list(idx.split(batch))
            if len(chunks[-1])==1:chunks[-2]=torch.cat(chunks[-2:]);chunks.pop()
            for ids in chunks:
                a=x[ids];b=y[ids]
                for axis in [-1,-2]:
                    flip=torch.rand(len(ids),generator=gen)<.5
                    a[flip]=a[flip].flip([axis]);b[flip]=b[flip].flip([axis])
                a=norm(a);b=b.long().cuda();opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16,enabled=args.model!='massformer'):
                    if args.model=='massformer':
                        l=model(a,b)
                    else:
                        outs=logits(model,a,(size,size))
                        aux=b if args.model!='ctcfnet' else (F.max_pool2d(b[:,None].float(),3,1,1)+F.max_pool2d(-b[:,None].float(),3,1,1)>0)[:,0].long()
                        l=loss(b,outs[0])+sum(.4*loss(aux,v) for v in outs[1:])
                if not torch.isfinite(l):raise ValueError('nonfinite training loss')
                scaler.scale(l).backward();scaler.step(opt);scaler.update()
                total+=l.item()*len(ids);n+=len(ids)
            lr=opt.param_groups[0]['lr'];sched.step()
            history.append(dict(epoch=e+1,n=n,loss=total/n,lr=lr,seconds=time.time()-t))
            print(history[-1],flush=True);write_json(out/'epochs.json',history)
            if (e+1)%5==0 and e+1<epochs:
                save(recovery,dict(net=model.state_dict(),opt=opt.state_dict(),scaler=scaler.state_dict(),sched=sched.state_dict(),epoch=e+1,history=history))
        save(ck,model.state_dict())
        if recovery.exists():recovery.unlink()
    model.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True));model.eval()
    rows,x,_=images(mtest,args.data,False);pred=out/'predictions';pred.mkdir(exist_ok=True)
    with torch.inference_mode():
        for start in range(0,len(rows),batch):
            group=rows[start:start+batch]
            a=norm(x[start:start+len(group)])
            masks=logits(model,a,a.shape[-2:])[0].argmax(1).cpu().numpy().astype('uint8')*255
            for row,mask in zip(group,masks):Image.fromarray(mask).save(pred/(row['image_id']+'.png'))
    result=score(mtest,args.data,pred,out)
    write_json(out/'complete.json',dict(checkpoint_sha256=digest(ck),summary=result,scorer_sha256=digest(ROOT/'code/score.py')))
if __name__=='__main__':main()


