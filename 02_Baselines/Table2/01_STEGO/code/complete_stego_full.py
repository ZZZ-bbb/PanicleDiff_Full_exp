
from pathlib import Path
import sys,time
import numpy as np
from PIL import Image
import torch
from torchvision import transforms as T
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'official_baselines'))
from run_official import Stego,read,save,sha
OUT=ROOT/'completion_20260909/stego_full320'
OUT.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(4);torch.manual_seed(42);np.random.seed(42)
model=Stego()


model.transform=T.Compose([T.Resize((320,320),interpolation=Image.Resampling.NEAREST),T.ToTensor(),T.Normalize([.485,.456,.406],[.229,.224,.225])])
rows=read(ROOT/'manifests/cvrp_test.json')
prov={'runner_sha256':sha(__file__),'base_runner_sha256':sha(ROOT/'official_baselines/run_official.py'),
 'checkpoint_sha256':sha(model.weights),'official_description':model.description,
 'adaptation':'Whole-image nearest resize to 320x320 instead of official center crop; prediction restored with nearest resize',
 'strict_official_config':False,'prediction_reads_gt':False,'manifest_sha256':sha(ROOT/'manifests/cvrp_test.json')}
if (OUT/'provenance.json').exists():assert read(OUT/'provenance.json')==prov
save(OUT/'provenance.json',prov)
for n in ['raw','records']:(OUT/n).mkdir(exist_ok=True)
for i,r in enumerate(rows):
    p=OUT/'raw'/(r['id']+'.npz');rec=OUT/'records'/(r['id']+'.json')
    if p.exists() and rec.exists():continue
    t=time.perf_counter();arrays,details=model.predict(r['image'])
    w,h=Image.open(r['image']).size
    native=arrays['semantic'];full=np.asarray(Image.fromarray(native.astype(np.int32)).resize((w,h),Image.Resampling.NEAREST)).astype(np.int16)
    np.savez_compressed(p,semantic=full,native320=native)
    save(rec,{'id':r['id'],'raw_sha256':sha(p),'image_sha256':sha(r['image']),'seconds':time.perf_counter()-t,**details})
    if (i+1)%10==0:print('STEGO_FULL',i+1,'/100',flush=True)
save(OUT/'prediction_complete.json',{'count':100,'ground_truth_used':False,'ids':[r['id'] for r in rows]})
print('COMPLETE',flush=True)
