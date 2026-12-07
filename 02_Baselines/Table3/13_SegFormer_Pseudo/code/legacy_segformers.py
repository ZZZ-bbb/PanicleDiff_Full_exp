from pathlib import Path
import sys,os,importlib.util,shutil,json
if os.name=='nt':_dll=os.add_dll_directory(str(Path(sys.prefix)/'Library/bin'))
import torch, numpy as np
from PIL import Image
from score import digest,score,read_rows
root=Path(__file__).resolve().parents[1];data=Path('F:/Rice_seg')
base=Path('F:/SAM2_CLIP/pythonProject1/Final/MitB0_Segformer')
source=base/'test.py';record=root/'audit/legacy_code';record.mkdir(parents=True,exist_ok=True)
for f in ['train.py','test.py']:shutil.copy2(base/f,record/f)
spec=importlib.util.spec_from_file_location('legacy',record/'test.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
specs=[('uav','UAV','pseudo','eb9f67907c40528b72592bd919dc290c398f01b17b0b4017d10187ea7456baac'),('rice','Rice_FULLSV','manual','58381a330dabba955e9cabec6e0f412fe2794315af2cc05b245c9e156f2885ff'),('rice','Rice','pseudo',None),('uav','UAV_FULLSV','manual','e3e4f03a6d7382660fe16a844394e93a0c92692305ae9c0a43d3648b9b32287f')]
for ds,suffix,label,expected in specs:
    ck=base/('segformer_mitb0_'+suffix)/'Segformer_MitB0_best.pth'
    dest=root/'audit'/ds/(label+'_segformer_final_archive_tta');pred=dest/'predictions';pred.mkdir(parents=True,exist_ok=True)
    sha=digest(ck)
    if expected:assert expected==sha
    shutil.copy2(ck,dest/'evaluated.pth')
    manifest=root/'manifests'/(ds+'_test.csv');rows=read_rows(manifest)
    model=m.smp.Segformer(encoder_name='mit_b0',encoder_weights=None,in_channels=3,classes=2)
    st=torch.load(ck,map_location='cpu',weights_only=True);model.load_state_dict(st.get('model_state_dict',st),strict=True)
    model.cuda().eval()
    with torch.inference_mode():
        for i in range(0,len(rows),4):
            group=rows[i:i+4];xs=[]
            for r in group:
                ip=data/r['image_relative_path'];assert digest(ip)==r['image_sha256']
                with Image.open(ip) as im:
                    xs.append(m.TF.normalize(m.TF.to_tensor(im.convert('RGB')),[.485,.456,.406],[.229,.224,.225]))
            outputs=m.tta_predict_proba(model,torch.stack(xs).cuda(),2,'cuda').argmax(1).cpu().numpy().astype('uint8')*255
            for r,mask in zip(group,outputs):Image.fromarray(mask).save(pred/(r['image_id']+'.png'))
    summary=score(manifest,data,pred,dest)
    info=dict(checkpoint=str(ck),sha256=sha,preprocess='native resolution; 8-view archived TTA; no CRF',source_test_sha256=digest(source),batch=4,original_binding='bound supervised UAV' if suffix=='UAV_FULLSV' else 'archive candidate, no independent original row binding',scores=summary)
    (dest/'provenance.json').write_text(json.dumps(info,indent=2));print(ds,label,summary['mean'],flush=True)

