


import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import types

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def save(p, value):
    Path(p).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def compat():

    six = types.ModuleType('torch._six')
    six.string_classes = (str, bytes)
    sys.modules.setdefault('torch._six', six)
    if not hasattr(Image, 'LINEAR'):
        Image.LINEAR = Image.BILINEAR


class Stego:
    def __init__(self):
        compat()
        self.repo = ROOT / 'STEGO'
        sys.path.insert(0, str(self.repo / 'src'))
        from modules import DinoFeaturizer, ClusterLookup
        from utils import get_transform
        from crf import dense_crf
        self.weights = ROOT / 'cocostuff27_vit_base_5.ckpt'
        ckpt = torch.load(self.weights, map_location='cpu', weights_only=False)
        cfg = ckpt['hyper_parameters']['cfg']
        state = ckpt['state_dict']
        from omegaconf import OmegaConf
        self.checkpoint_config = OmegaConf.to_container(cfg, resolve=True)
        self.eval_config = OmegaConf.to_container(OmegaConf.load(self.repo/'src/configs/eval_config.yml'), resolve=True)


        backbone = {k[len('net.model.'):]: v for k, v in state.items() if k.startswith('net.model.')}
        original_loader = torch.hub.load_state_dict_from_url
        def local_backbone(url, *args, **kwargs):
            assert url.startswith('https://dl.fbaipublicfiles.com/dino/')
            return backbone
        torch.hub.load_state_dict_from_url = local_backbone
        try:
            self.net = DinoFeaturizer(cfg.dim, cfg)
        finally:
            torch.hub.load_state_dict_from_url = original_loader
        self.net.load_state_dict({k[4:]: v for k, v in state.items() if k.startswith('net.')}, strict=True)
        cluster_state = {k[len('cluster_probe.'):]:v for k,v in state.items() if k.startswith('cluster_probe.')}
        self.n_classes = cluster_state['clusters'].shape[0]
        self.probe = ClusterLookup(cfg.dim, self.n_classes)
        self.probe.load_state_dict(cluster_state, strict=True)
        self.net.eval().cuda()
        self.probe.eval().cuda()
        self.transform = get_transform(self.eval_config['res'], False, 'center')
        self.label_transform = get_transform(self.eval_config['res'], True, 'center')
        self.dense_crf = dense_crf
        self.description = {
            'method':'STEGO official COCO-Stuff27 pretrained cluster probe',
            'checkpoint_config':self.checkpoint_config,
            'official_eval_config':self.eval_config,
            'inference':'Official nearest-neighbor shorter-edge resize + center crop 320; original/flip feature average; bilinear code resize; cluster temperature 2; official DenseCRF 10 iterations',
            'execution_changes':['Batch size 1 and sequential CPU CRF for Windows execution; no change to prediction math', 'No PiCIE or supervised linear probe, which are separate baselines', 'DINO initialization obtained from full checkpoint, all inference tensors strictly restored', 'Current compatible PyTorch runtime, not the historic Python 3.6 environment'],
            'evaluation_support':'320x320 official center crop, not the full original image',
            'classes':int(self.n_classes),
        }

    @torch.inference_mode()
    def predict(self, p):
        x = self.transform(Image.open(p).convert('RGB')).unsqueeze(0).cuda()
        _, a = self.net(x)
        _, b = self.net(x.flip(dims=[3]))
        code = F.interpolate((a+b.flip(dims=[3]))/2, x.shape[-2:], mode='bilinear', align_corners=False)
        logits = self.probe(code, 2, log_probs=True)
        pred = self.dense_crf(x[0].cpu(), logits[0].cpu()).argmax(0).astype(np.int16)
        return {'semantic':pred}, {'input_hw':list(x.shape[-2:]), 'original_wh':list(Image.open(p).size)}


class U2seg:
    def __init__(self):
        compat()
        self.repo = ROOT/'U2Seg'
        sys.path.insert(0,str(self.repo))
        os.environ['CLUSTER_NUM']='800'
        from detectron2.config import get_cfg
        from detectron2.modeling import build_model
        from detectron2.data import transforms as T
        self.cfg = get_cfg()
        self.cfg.merge_from_file(str(self.repo/'configs/COCO-PanopticSegmentation/u2seg_eval_800.yaml'))
        self.weights=ROOT/'cocotrain_800_0089999.pth'
        self.cfg.MODEL.WEIGHTS=str(self.weights)

        self.cfg.MODEL.RETINANET.SCORE_THRESH_TEST=0.5
        self.cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST=0.5
        self.cfg.MODEL.PANOPTIC_FPN.COMBINE.INSTANCES_CONFIDENCE_THRESH=0.5
        self.cfg.freeze()
        self.model=build_model(self.cfg).eval()
        state=torch.load(self.weights,map_location='cpu',weights_only=False)['model']
        self.load_result=self.model.load_state_dict(state,strict=False)

        bad_missing=[k for k in self.load_result.missing_keys if k not in ('pixel_mean','pixel_std')]
        bad_extra=[k for k in self.load_result.unexpected_keys if k not in ('pixel_mean','pixel_std')]
        if bad_missing or bad_extra:
            raise RuntimeError(f'Checkpoint mismatch: missing={bad_missing}, unexpected={bad_extra}')
        self.aug=T.ResizeShortestEdge([self.cfg.INPUT.MIN_SIZE_TEST,self.cfg.INPUT.MIN_SIZE_TEST],self.cfg.INPUT.MAX_SIZE_TEST)
        self.n_classes=28
        self.description={
            'method':'U2Seg official COCO-trained 800-cluster checkpoint',
            'official_config':'configs/COCO-PanopticSegmentation/u2seg_eval_800.yaml',
            'resolved_config':self.cfg.dump(),
            'inference':'Official demo defaults: ResNet50 Cascade PanopticFPN, shortest edge 800, max edge 1333, RGB, confidence 0.5, max 100 detections',
            'execution_changes':['Current compatible PyTorch runtime; compiled official detectron2 CPU auxiliary extension. Standard nonrotated ROIAlign and NMS still use official torchvision CUDA implementations.', 'Direct model build and state load to verify all learned tensors, bypassing unrelated demo visualization imports'],
            'checkpoint_loading':{'missing':self.load_result.missing_keys,'unexpected':self.load_result.unexpected_keys},
            'evaluation_support':'full original image',
            'semantic_head_classes':28,
            'panoptic_category_encoding':'thing 0..799; stuff category s encoded as 800+s; void -1',
        }

    @torch.inference_mode()
    def predict(self,p):

        original=np.asarray(Image.open(p).convert('RGB'))
        h,w=original.shape[:2]
        transformed=self.aug.get_transform(original).apply_image(original)
        x=torch.as_tensor(transformed.astype('float32').transpose(2,0,1))
        out=self.model([{'image':x,'height':h,'width':w}])[0]
        sem=out['sem_seg'].argmax(0).cpu().numpy().astype(np.int16)
        pan,segments=out['panoptic_seg']
        pan=pan.cpu().numpy().astype(np.int32)
        cat=np.full(pan.shape,-1,dtype=np.int16)
        for s in segments:
            cat[pan==s['id']]=int(s['category_id'])+(0 if s['isthing'] else 800)
        instances=out['instances'].to('cpu')
        details={'input_hw':list(x.shape[-2:]),'original_wh':[w,h],'segments':segments,
                 'instances':{'classes':instances.pred_classes.tolist(),'scores':instances.scores.tolist(),'boxes':instances.pred_boxes.tensor.tolist()}}
        return {'semantic':sem,'panoptic':pan,'panoptic_category':cat},details


def predict(args):
    torch.manual_seed(42);np.random.seed(42);torch.set_num_threads(8)
    manifest=PROJECT/'manifests/cvrp_test.json'
    rows=read(manifest)
    if args.limit:
        rows=rows[:args.limit]
    runner=Stego() if args.method=='stego' else U2seg()
    dest=ROOT/'runs'/args.run
    dest.mkdir(parents=True,exist_ok=True)
    for name in ['raw','records']:(dest/name).mkdir(exist_ok=True)
    prov={
        'method':args.method,'created_by':'official pretrained inference, no CVRP training',
        'official_commit':subprocess.check_output(['git','-c',f'safe.directory={runner.repo.as_posix()}','-C',str(runner.repo),'rev-parse','HEAD'],text=True).strip(),
        'runner_sha256':sha(__file__),'checkpoint':str(runner.weights),'checkpoint_sha256':sha(runner.weights),
        'manifest':str(manifest),'manifest_sha256':sha(manifest),'ids':[r['id'] for r in rows],
        'torch':torch.__version__,'python':sys.version,'gpu':torch.cuda.get_device_name(0),
        'prediction_reads_gt':False,'description':runner.description,
    }
    pp=dest/'provenance.json'
    if pp.exists() and read(pp)!=prov:raise RuntimeError('Existing run provenance differs; use a new run name')
    save(pp,prov)
    for i,row in enumerate(rows):
        rec=dest/'records'/(row['id']+'.json')
        raw=dest/'raw'/(row['id']+'.npz')
        if rec.exists() and raw.exists():continue
        torch.cuda.synchronize();start=time.perf_counter()
        arrays,details=runner.predict(row['image'])
        torch.cuda.synchronize();elapsed=time.perf_counter()-start
        np.savez_compressed(raw,**arrays)
        details.update({'id':row['id'],'image':row['image'],'image_sha256':sha(row['image']),'raw_sha256':sha(raw),'elapsed_seconds':elapsed})
        save(rec,details)
        print(f'{args.method} {i+1}/{len(rows)} {row["id"]} {elapsed:.3f}s',flush=True)
    save(dest/'prediction_complete.json',{'count':len(rows),'ground_truth_used':False,'ids':[r['id'] for r in rows]})
    print('PREDICTION_COMPLETE',dest,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('method',choices=['stego','u2seg'])
    ap.add_argument('--run',required=True)
    ap.add_argument('--limit',type=int,default=0)
    predict(ap.parse_args())
