


import os
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('OMP_NUM_THREADS', '4')
import argparse, csv, hashlib, json, platform, random, sys, time, traceback
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import segmentation_models_pytorch as smp
from torch.utils.data import DataLoader
from data import SegDataset, DiceCELoss, set_seed

ROOT = Path.cwd()
TRAIN_IMAGES = PSEUDO_MASKS = CVRP_MANIFEST = None
INITIAL_STATE = Path(__file__).resolve().parents[1]/'initialization/CVRP_shared_initial_state.pth'
INITIAL_SHA256 = '80731a66206ec5429ac6cbab6b736710ad059b223585d9c4db9611622116cb60'

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()

def write(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')
    tmp.replace(p)

def csv_write(p, rows):
    with Path(p).open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def atomic_torch_save(obj, p):
    tmp = p.with_suffix('.tmp'); torch.save(obj, tmp); tmp.replace(p)

def preflight():
    ds = SegDataset(str(TRAIN_IMAGES), str(PSEUDO_MASKS), 512, augment=True)
    assert len(ds) == 372, len(ds)
    rows = []
    for name in ds.img_names:
        ip = TRAIN_IMAGES/name; mp = Path(ds.find_mask(name))
        with Image.open(ip) as im: size = im.size; im.verify()
        with Image.open(mp) as im:
            assert im.size == size, name
            mask = np.array(im.convert('RGB'))
        assert set(np.unique(mask)).issubset({0,255}), name
        assert np.all(mask[:,:,0] == mask[:,:,1]) and np.all(mask[:,:,1] == mask[:,:,2]), name
        rows.append(dict(index=len(rows)+1,image_name=name,image=str(ip),pseudo_mask=str(mp),image_sha256=sha(ip),pseudo_mask_sha256=sha(mp)))
    write(ROOT/'training_manifest.json', rows)
    csv_write(ROOT/'RiceP_train.csv', [dict(index=r['index'],image_name=r['image_name']) for r in rows])
    test = json.loads(CVRP_MANIFEST.read_text(encoding='utf-8'))['test']
    assert len(test) == 100 and len({r['id'] for r in test}) == 100
    for r in test:
        assert Path(r['image']).is_file() and Path(r['manual_mask']).is_file()
    write(ROOT/'cvrp_test_manifest.json',test)
    csv_write(ROOT/'CVRP_test.csv',[dict(index=i+1,image_name=Path(r['image']).name) for i,r in enumerate(test)])
    manifest = json.loads(CVRP_MANIFEST.read_text(encoding='utf-8'))
    validation = [r for r in manifest['rows'] if r['split'] == 'val']
    assert len(validation) == 430 and len({r['id'] for r in validation}) == 430
    assert not ({r['id'] for r in validation} & {r['id'] for r in test})
    assert not ({r['sha256_rgb'] for r in validation} & {r['sha256_rgb'] for r in test})
    for r in validation:
        assert Path(r['image']).is_file() and Path(r['manual_mask']).is_file()
    write(ROOT/'cvrp_validation_manifest.json', validation)
    csv_write(ROOT/'CVRP_validation.csv', [dict(index=i+1,image_name=Path(r['image']).name) for i,r in enumerate(validation)])
    return ds,validation,test

def validation_cache(rows):

    cache=[]
    for r in rows:
        with Image.open(r['image']) as im:
            size=im.size
            rgb=np.asarray(im.convert('RGB').resize((512,512),Image.Resampling.BILINEAR)).copy()
        with Image.open(r['manual_mask']) as im:
            gt=np.asarray(im.convert('L'))>0
        assert gt.shape == (size[1],size[0]), r['id']
        cache.append((r['id'],size,rgb,gt))
    print(f'Cached {len(cache)} validation images and native-size GT in CPU RAM',flush=True)
    return cache

@torch.inference_mode()
def validate(model, cache, epoch):
    model.eval(); scores=[]; began=time.time()
    mean=np.array([.485,.456,.406],np.float32); std=np.array([.229,.224,.225],np.float32)
    for ident,size,rgb,gt in cache:
        rgb=rgb.astype(np.float32)/255
        x=torch.from_numpy(((rgb-mean)/std).transpose(2,0,1).copy())[None].cuda()
        with torch.autocast('cuda'):
            pred=model(x).argmax(1)[0].cpu().numpy().astype(np.uint8)
        pred=np.asarray(Image.fromarray(pred*255).resize(size,Image.Resampling.NEAREST))>0
        tp=int((pred&gt).sum()); fp=int((pred&~gt).sum()); fn=int((~pred&gt).sum()); tn=int((~pred&~gt).sum())
        scores.append(dict(id=ident,tp=tp,fp=fp,fn=fn,tn=tn,
            iou=tp/(tp+fp+fn) if tp+fp+fn else 1.,
            f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.))
    path=ROOT/'validation_per_image'; path.mkdir(exist_ok=True)
    csv_write(path/f'epoch_{epoch:02d}.csv',scores)
    tp,fp,fn=(sum(r[k] for r in scores) for k in ['tp','fp','fn'])
    return dict(val_mean_iou=float(np.mean([r['iou'] for r in scores])),
        val_mean_f1=float(np.mean([r['f1'] for r in scores])),
        val_pooled_iou=tp/(tp+fp+fn) if tp+fp+fn else 1.,
        val_pooled_f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.,
        validation_n=len(scores),validation_seconds=time.time()-began)

@torch.inference_mode()
def transfer(model, rows, checkpoint, selected_epoch, best_score):
    model.eval(); out = ROOT/'test_masks'; out.mkdir(exist_ok=True)
    results = []; began = time.time()
    mean = np.array([.485,.456,.406],np.float32); std=np.array([.229,.224,.225],np.float32)
    for i,r in enumerate(rows):
        with Image.open(r['image']) as im:
            native_size = im.size
            rgb=np.asarray(im.convert('RGB').resize((512,512),Image.Resampling.BILINEAR),dtype=np.float32)/255
        x=torch.from_numpy(((rgb-mean)/std).transpose(2,0,1).copy())[None].cuda()
        with torch.autocast('cuda'): pred=model(x).argmax(1)[0].cpu().numpy().astype(np.uint8)
        pred=np.asarray(Image.fromarray(pred*255).resize(native_size,Image.Resampling.NEAREST))>0
        Image.fromarray(pred.astype(np.uint8)*255).save(out/(r['id']+'.png'))
        with Image.open(r['manual_mask']) as im: gt=np.asarray(im.convert('L'))>0
        assert gt.shape == pred.shape, r['id']
        tp=int((pred&gt).sum()); fp=int((pred&~gt).sum()); fn=int((~pred&gt).sum()); tn=int((~pred&~gt).sum())
        results.append(dict(image_name=Path(r['image']).name,mask_name=r['id']+'.png',tp=tp,fp=fp,fn=fn,tn=tn,
            precision=tp/(tp+fp) if tp+fp else 0.,recall=tp/(tp+fn) if tp+fn else 0.,
            f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.,iou=tp/(tp+fp+fn) if tp+fp+fn else 1.))
        if (i+1)%20==0:
            write(ROOT/'progress.json',dict(stage='CVRP evaluation',completed=i+1,total=100))
            print(f'CVRP inference {i+1}/100',flush=True)
    csv_write(ROOT/'per_image_metrics.csv', results)
    tp,fp,fn,tn=(sum(r[k] for r in results) for k in ['tp','fp','fn','tn'])
    macro={k:float(np.mean([r[k] for r in results])) for k in ['precision','recall','f1','iou']}
    pooled=dict(precision=tp/(tp+fp),recall=tp/(tp+fn),f1=2*tp/(2*tp+fp+fn),iou=tp/(tp+fp+fn))
    summary=dict(n=len(results),mean_per_image=macro,pooled_pixels=pooled,counts=dict(tp=tp,fp=fp,fn=fn,tn=tn),
        checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),epoch=selected_epoch,training_epochs=50,input_size=512,
        checkpoint_selection='maximum mean per-image foreground IoU on 430 CVRP validation images',best_validation_iou=best_score,
        restore='argmax at 512x512; nearest-neighbor to original RGB size',tta=False,crf=False,
        evaluation_seconds=time.time()-began,test_used_for_model_selection=False)
    write(ROOT/'test_summary.json',summary)
    csv_write(ROOT/'summary.csv',[dict(aggregation='mean_per_image',n=100,**macro),dict(aggregation='pooled_pixels',n=100,**pooled)])
    print('FINAL CVRP:',json.dumps(summary),flush=True)

def main():
    assert torch.cuda.is_available(), 'CUDA is required for this planned run'
    assert not (ROOT/'epochs.jsonl').exists(), 'Existing training records found; refuse silent restart/overwrite'
    torch.set_num_threads(4); set_seed(42)
    ds,validation,test=preflight()
    cached_validation=validation_cache(validation)
    config=dict(experiment='NEW RiceP pseudo-label SegFormer training and CVRP transfer',model='smp.Segformer',encoder='mit_b0',
        encoder_weights='imagenet',input_size=512,classes=2,seed=42,batch_size=4,epochs=50,lr=1e-4,weight_decay=1e-4,
        optimizer='AdamW',scheduler='CosineAnnealingLR T_max=50 eta_min=0',loss='0.5 CrossEntropy + 0.5 two-class batch soft Dice',
        train_n=372,validation_n=430,validation_dataset='CVRP separate validation split',
        checkpoint_selection='maximum mean per-image foreground IoU; first epoch wins exact ties',early_stopping=False,
        validation_native_size_metrics=True,validation_inference_batch_size=1,
        target_domain_validation_labels_used=True,validation_used_for_gradient_updates=False,
        manual_training_masks_used=False,test_checkpoint_selection=False,regenerate_pseudo_masks=False,
        train_images=str(TRAIN_IMAGES),training_targets=str(PSEUDO_MASKS),num_workers=0,drop_last=True,
        augmentation='unchanged original_train.SegDataset: independent H/V flips p=.5; rotation p=.5 from 90/180/270; independent brightness/contrast/saturation p=.3 factors .9-1.1',
        normalization='ImageNet mean/std',training_precision='CUDA AMP float16 with GradScaler',
        provenance='New rerun, not a reconstruction of missing historical training logs. Code retains original architecture/loss/optimizer/transforms. RiceP input 512 is activated; CVRP validation labels select the checkpoint. No CVRP images are used in gradient updates. All 50 epochs are run; test labels never select epochs.',
        train_manifest_sha256=sha(ROOT/'training_manifest.json'),test_manifest_sha256=sha(ROOT/'cvrp_test_manifest.json'),
        validation_manifest_sha256=sha(ROOT/'cvrp_validation_manifest.json'),
        original_train_sha256=sha(Path(__file__).with_name('data.py')),runner_sha256=sha(__file__))
    write(ROOT/'config.json',config)
    write(ROOT/'environment.json',dict(python=sys.version,platform=platform.platform(),torch=torch.__version__,smp=smp.__version__,
        numpy=np.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),gpu=torch.cuda.get_device_name(0),
        cudnn_deterministic=torch.backends.cudnn.deterministic,cudnn_benchmark=torch.backends.cudnn.benchmark))
    print('Loading archived UNTRAINED ImageNet-initialized SegFormer state...',flush=True)
    assert sha(INITIAL_STATE) == INITIAL_SHA256, 'Archived initialization changed'
    model=smp.Segformer(encoder_name='mit_b0',encoder_weights=None,in_channels=3,classes=2)
    model.load_state_dict(torch.load(INITIAL_STATE,map_location='cpu',weights_only=True),strict=True)
    config['initialization_source']=str(INITIAL_STATE)
    config['initialization_source_sha256']=INITIAL_SHA256
    config['initialization_note']='Archived untrained ImageNet encoder + randomly initialized decoder, shared by prior CVRP paired runs; not a CVRP-trained checkpoint.'
    atomic_torch_save(model.state_dict(),ROOT/'initial_state.pth')
    config['initial_state_sha256']=sha(ROOT/'initial_state.pth');config['parameters']=sum(p.numel() for p in model.parameters())
    write(ROOT/'config.json',config)
    model.cuda();criterion=DiceCELoss(2)
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=50)
    scaler=torch.amp.GradScaler('cuda')
    loader=DataLoader(ds,batch_size=4,shuffle=True,num_workers=0,pin_memory=True,drop_last=True)
    started=time.time(); epochs=[]; best_score=-1.; best_epoch=None
    for epoch in range(1,51):
        model.train(); total=0.; n=0; epoch_start=time.time(); lr=optimizer.param_groups[0]['lr']
        with (ROOT/'batches.jsonl').open('a',encoding='utf-8') as batch_log:
            for step,(x,y) in enumerate(loader,1):
                x=x.cuda(non_blocking=True);y=y.cuda(non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda'): loss=criterion(model(x),y)
                assert bool(torch.isfinite(loss)), 'Non-finite training loss'
                old_scale=scaler.get_scale();scaler.scale(loss).backward();scaler.step(optimizer);scaler.update()
                val=float(loss.item());total+=val*len(x);n+=len(x)
                br=dict(epoch=epoch,batch=step,loss=val,amp_scale=scaler.get_scale(),amp_skipped_step=scaler.get_scale()<old_scale)
                batch_log.write(json.dumps(br)+'\n')
                if step%20==0 or step==len(loader):
                    batch_log.flush()
                    write(ROOT/'progress.json',dict(stage='training',epoch=epoch,epochs=50,batch=step,batches=len(loader),train_loss=total/n,elapsed_seconds=time.time()-started))
            scheduler.step()
        write(ROOT/'progress.json',dict(stage='validation',epoch=epoch,epochs=50,validation_n=430,elapsed_seconds=time.time()-started))
        val_metrics=validate(model,cached_validation,epoch)
        improved=val_metrics['val_mean_iou']>best_score
        if improved:
            best_score=val_metrics['val_mean_iou'];best_epoch=epoch
            atomic_torch_save(model.state_dict(),ROOT/'best_validation.pth')
            write(ROOT/'best_checkpoint.json',dict(epoch=epoch,mean_foreground_iou=best_score,
                checkpoint_sha256=sha(ROOT/'best_validation.pth'),**val_metrics))
        record=dict(epoch=epoch,train_loss=total/n,learning_rate=lr,samples=n,batches=len(loader),
            epoch_seconds=time.time()-epoch_start,elapsed_seconds=time.time()-started,
            **val_metrics,is_best=improved,best_epoch=best_epoch,best_validation_iou=best_score)
        epochs.append(record)
        with (ROOT/'epochs.jsonl').open('a',encoding='utf-8') as f: f.write(json.dumps(record)+'\n')
        csv_write(ROOT/'epochs.csv',epochs)
        atomic_torch_save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),
            epoch=epoch,config=config,best_epoch=best_epoch,best_validation_iou=best_score,random=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all()),ROOT/'last_training_checkpoint.pt')
        print('EPOCH',json.dumps(record),flush=True)
    atomic_torch_save(model.state_dict(),ROOT/'RiceP_Pseudo_SegFormer_MiTB0_last_epoch50.pth')
    checkpoint=ROOT/f'RiceP_Pseudo_SegFormer_MiTB0_best_epoch{best_epoch}.pth'
    import shutil
    shutil.copy2(ROOT/'best_validation.pth',checkpoint)
    write(ROOT/'training_complete.json',dict(epoch=50,selected_epoch=best_epoch,seconds=time.time()-started,checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),selection='maximum CVRP validation mean per-image foreground IoU',best_validation_iou=best_score,training_n=372,validation_n=430))

    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True),strict=True)
    transfer(model,test,checkpoint,best_epoch,best_score)
    write(ROOT/'progress.json',dict(stage='complete',epochs=50,selected_epoch=best_epoch,best_validation_iou=best_score,cvrp_predictions=100,elapsed_seconds=time.time()-started))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--train-images',type=Path,required=True)
    parser.add_argument('--pseudo-masks',type=Path,required=True)
    parser.add_argument('--cvrp-manifest',type=Path,required=True)
    parser.add_argument('--initial-state',type=Path,default=INITIAL_STATE)
    args=parser.parse_args()
    ROOT=args.output.resolve();TRAIN_IMAGES=args.train_images.resolve();PSEUDO_MASKS=args.pseudo_masks.resolve()
    CVRP_MANIFEST=args.cvrp_manifest.resolve();INITIAL_STATE=args.initial_state.resolve()
    try: main()
    except BaseException:
        write(ROOT/'failure.json',dict(error=traceback.format_exc()))
        raise
