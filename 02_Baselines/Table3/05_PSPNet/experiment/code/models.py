from pathlib import Path
import sys
import torch

ROOT=Path(__file__).resolve().parents[1]

def load_resnet(module,name):
    file=next((ROOT/'initial').glob(name+'-*.pth'))
    state=torch.load(file,map_location='cpu',weights_only=True)
    missing,extra=torch.nn.Module.load_state_dict(module,state,strict=False)
    if any(not k.endswith('num_batches_tracked') for k in missing) or set(extra)-{'fc.weight','fc.bias'}:
        raise ValueError((missing,extra))

def build(name,init=True,size=256):
    if name in ('unetplusplus','deeplabv3plus','pspnet'):
        import segmentation_models_pytorch as smp
        cls={'unetplusplus':smp.UnetPlusPlus,'deeplabv3plus':smp.DeepLabV3Plus,'pspnet':smp.PSPNet}[name]
        model=cls(encoder_name='resnet18',encoder_weights=None,classes=2)
        if init:load_resnet(model.encoder,'resnet18')
        return model
    sys.path.insert(0,str(ROOT/'sources'/'GeoSeg'))
    if name=='abcnet':
        from geoseg.models.ABCNet import ABCNet
        model=ABCNet(n_classes=2,pretrained=False)
        if init:load_resnet(model.cp.resnet,'resnet18')
        return model
    if name=='unetformer':
        from geoseg.models.UNetFormer import UNetFormer
        model=UNetFormer(backbone_name='resnet18',num_classes=2,pretrained=False)
        if init:load_resnet(model.backbone,'resnet18')
        return model
    from extra_models import build_extra
    return build_extra(name,init,size)


