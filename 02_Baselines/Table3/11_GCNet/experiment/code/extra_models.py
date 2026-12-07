from pathlib import Path
import importlib.util,sys
from copy import deepcopy
import torch
import torch.nn.functional as F
from models import ROOT,load_resnet
if str(ROOT/'local_deps') not in sys.path:sys.path.insert(0,str(ROOT/'local_deps'))
def vit_state():

    from argparse import Namespace
    file=ROOT/'initial/deit_tiny_patch16_224-a1311bcf.pth'
    from score import digest
    assert digest(file)=='a1311bcf4f24e3c95adaa75535db67bc4412d95535b98f7c1dfd1164dda41c97'
    return torch.load(file,map_location='cpu',weights_only=False)['model']
def position(x,side,token):
    grid=x[:,1:].reshape(1,14,14,192).permute(0,3,1,2)
    grid=F.interpolate(grid,size=(side,side),mode='bicubic',align_corners=False).flatten(2).transpose(1,2)
    return torch.cat((x[:,:1],grid),1) if token else grid
def transunet(init,size):
    sys.path.insert(0,str(ROOT/'sources/TransUNet'))
    from networks.vit_seg_modeling import VisionTransformer,CONFIGS
    c=deepcopy(CONFIGS['ViT-B_16'])
    c.hidden_size=192;c.transformer.mlp_dim=768;c.transformer.num_heads=3;c.n_skip=0
    net=VisionTransformer(c,img_size=size,num_classes=2)
    if init:
        s=vit_state();e=net.transformer.embeddings;enc=net.transformer.encoder
        def load(dst,prefix):dst.load_state_dict({k:s[prefix+'.'+k] for k in dst.state_dict()})
        load(e.patch_embeddings,'patch_embed.proj');load(enc.encoder_norm,'norm')
        with torch.no_grad():e.position_embeddings.copy_(position(s['pos_embed'],size//16,False))
        for i,b in enumerate(enc.layer):
            prefix=f'blocks.{i}.'
            for module,key in [(b.attention_norm,'norm1'),(b.ffn_norm,'norm2'),(b.ffn.fc1,'mlp.fc1'),(b.ffn.fc2,'mlp.fc2'),(b.attn.out,'attn.proj')]:load(module,prefix+key)
            for k in ('weight','bias'):
                values=s[prefix+'attn.qkv.'+k].chunk(3,dim=0)
                with torch.no_grad():
                    for dst,v in zip([b.attn.query,b.attn.key,b.attn.value],values):getattr(dst,k).copy_(v)
    return net
def build_extra(name,init,size):
    if name=='cmtfnet':
        from cmtf_adapter import CMTFNet,ResNet50
        net=CMTFNet(num_classes=2,backbone=lambda:ResNet50(pretrained=False))
        if init:load_resnet(net.backbone,'resnet50')
        return net
    if name=='ctcfnet':
        sys.path.insert(0,str(ROOT/'sources/CTCFNet/model'))
        from CTCFNet import CTCFNet
        return CTCFNet(img_size=size,patch_size=4,embed_dims=[64,128,320,512],num_heads=[1,2,5,8],class_dim=2)
    if name=='transunet':return transunet(init,size)
    if name=='dpt':
        from segmentation_models_pytorch import DPT
        model=DPT(encoder_name='tu-vit_tiny_patch16_224',encoder_weights=None,classes=2,img_size=size)
        if init:
            s=vit_state().copy();target=model.encoder.model
            token_grid=target.pos_embed.shape[1]-1
            s['pos_embed']=position(s['pos_embed'],int(token_grid**.5),True)
            missing,extra=target.load_state_dict(s,strict=False)
            if missing or set(extra)-{'head.weight','head.bias'}:raise ValueError((missing,extra))
        return model
    from mm_models import build_mm
    return build_mm(name,init,size)


