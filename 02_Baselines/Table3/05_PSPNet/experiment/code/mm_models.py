import sys,runpy
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from models import ROOT,load_resnet

def boundary(target):
    t=target.float().unsqueeze(1)
    return (F.max_pool2d(t,3,1,1)+F.max_pool2d(-t,3,1,1)>0).long()

class GC(nn.Module):
    def __init__(self):
        super().__init__()
        from mmseg.models.backbones.gcnet import GCNet
        from mmseg.models.decode_heads.gcnet_head import GCNetHead
        self.backbone=GCNet();self.head=GCNetHead(in_channels=128,channels=64,num_classes=2,dropout_ratio=0)
        self.head.init_weights()
    def forward(self,x):
        y=self.head(self.backbone(x))
        return (y[1],y[0]) if self.training else y

class MaSS(nn.Module):
    def __init__(self,repo,init):
        super().__init__()
        from mmengine.config import ConfigDict
        from mmseg.models.decode_heads.massformer_head import MaSSFormerHead
        from mmseg.models.decode_heads.mass_decoder import ConvBNReLU
        from mmseg.models.backbones.resnet_m import ResNet_m
        cfg=ConfigDict(runpy.run_path(str(repo/'configs/massformer/massformer_r50_8xb2-90k_mass13k-1024x1024.py'))['model'])
        backbone=dict(cfg.backbone);backbone.pop('type');backbone.update(depth=18,init_cfg=None,norm_cfg=dict(type='BN',requires_grad=True))
        self.backbone=ResNet_m(**backbone)
        if init:load_resnet(self.backbone,'resnet18')
        args=cfg.decode_head.copy();args.pop('type');args.num_classes=2;args.in_channels=[64,128,256,512]
        args.loss_cls.class_weight=[1.,1.,.1]
        self.head=MaSSFormerHead(**args)
        hr=self.head.pixel_decoder.pixel_decoder
        hr.in_channels=args.in_channels
        hr.in_projections=nn.ModuleList([ConvBNReLU(n,128,1,norm=nn.BatchNorm2d,padding=0) for n in args.in_channels])
        hr.conv_avg=ConvBNReLU(512,128,1,norm=nn.BatchNorm2d,padding=0)
        self.head.init_weights()
    def forward(self,x,y=None):
        from mmseg.structures import SegDataSample
        from mmengine.structures import PixelData
        metas=[dict(img_shape=x.shape[-2:],pad_shape=x.shape[-2:]) for _ in x]
        feats=self.backbone(x)
        if y is not None:
            samples=[];edges=boundary(y)
            for i,m in enumerate(metas):
                item=SegDataSample(metainfo=m)
                item.gt_sem_seg=PixelData(data=y[i:i+1])

                edge_map=torch.where(edges[i].bool(),0,255)
                item.gt_edge_map=PixelData(data=edge_map)
                samples.append(item)
            losses=self.head.loss(feats,samples,{})
            return sum(v for k,v in losses.items() if 'loss' in k)
        return self.head.predict(feats,metas,{})

def build_mm(name,init,size):
    repo=ROOT/'sources'/({'gcnet':'GCNet','massformer':'MaSS13K'}[name])/'mmsegmentation'
    sys.path.insert(0,str(repo))
    from mmengine.registry import init_default_scope
    init_default_scope('mmseg')
    return GC() if name=='gcnet' else MaSS(repo,init)


