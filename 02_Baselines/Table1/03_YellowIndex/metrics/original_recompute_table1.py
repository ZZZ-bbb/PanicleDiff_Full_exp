
from pathlib import Path
import json, csv, hashlib, statistics, time
from collections import Counter
from zipfile import ZipFile
import xml.etree.ElementTree as ET
import numpy as np
import cv2
from PIL import Image

HERE=Path(__file__).resolve().parent
BASE=Path('F:/SAM2_CLIP/pythonProject1/Final/传统聚类对比方法')
DOC=Path('C:/Users/Administrator/Desktop/COMPAG修改二/01_Manuscript_cleanl.docx')
GT={'UAVP':Path('F:/Rice_seg/UAV/data_12m_test/masks'),'RiceP':Path('F:/Rice_seg/public/test/masks')}
N={'UAVP':1150,'RiceP':91}
METHODS=['Otsu_LabB','HSV','YellowIndex','GrabCut','RGB_KMeans','LabXY_KMeans','ResNet50_KMeans','DINOv2_KMeans','DINOv2_GMM']
DIRS={'HSV':'HSV_MatureRice','GrabCut':'GrabCut_MatureRice'}
METRICS=['IoU','Precision','Recall','F1']
cv2.setNumThreads(2)

def write(p,obj):
    Path(p).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')

def csvwrite(p,rows):
    with Path(p).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def read_csv(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig')))

def read_mask(p):
    with Image.open(p) as im:
        arr=np.asarray(im.convert('L'))
    assert set(np.unique(arr).tolist()).issubset({0,1,255}),f'Nonbinary input: {p}'
    return arr > (0 if arr.max()<=1 else 127)

def calculate(p,g):
    assert p.shape==g.shape
    tp=int(np.count_nonzero(p&g));fp=int(np.count_nonzero(p&~g))
    fn=int(np.count_nonzero(~p&g));tn=int(np.count_nonzero(~p&~g))
    return from_counts(tp,fp,fn,tn)

def from_counts(tp,fp,fn,tn):
    def div(a,b):return a/b if b else 0.
    return dict(TP=tp,FP=fp,FN=fn,TN=tn,IoU=div(tp,tp+fp+fn),
        Precision=div(tp,tp+fp),Recall=div(tp,tp+fn),F1=div(2*tp,2*tp+fp+fn))

def summarize(rows):
    return dict(n=len(rows),per_image_mean={m:statistics.mean(r[m] for r in rows) for m in METRICS},
        pooled=from_counts(*[sum(r[c] for r in rows) for c in ['TP','FP','FN','TN']]),
        empty_ground_truth_images=sum(r['TP']+r['FN']==0 for r in rows),
        empty_prediction_images=sum(r['TP']+r['FP']==0 for r in rows))

ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
with ZipFile(DOC) as z:root=ET.fromstring(z.read('word/document.xml'))
tables=root.findall('.//w:body/w:tbl',ns)
t=next(t for t in tables if 'Otsu_LabB' in ''.join(t.itertext()))
paper={}
for m,r in zip(METHODS,t.findall('w:tr',ns)[2:]):
    cells=[''.join(c.itertext()) for c in r.findall('w:tc',ns)]

    cells=[''.join(c.findall('.//w:t',ns)[i].text or '' for i in range(len(c.findall('.//w:t',ns)))) for c in r.findall('w:tc',ns)]
    assert len(cells)==9,(m,cells)
    for ds,offset in [('UAVP',1),('RiceP',5)]:paper[ds,m]={k:float(v) for k,v in zip(METRICS,cells[offset:offset+4])}

specs=[]
for ds in ['UAVP','RiceP']:
    folder=BASE/('EXP1_MATURE_RICE_FG_ONLY'+('_Rice' if ds=='RiceP' else ''))
    archived={r['method']:r for r in read_csv(folder/'all_methods_summary.csv')}
    for method in METHODS[:-1]:
        key=DIRS.get(method,method); row=archived[key]
        metric_file=folder/key/('per_image_metrics.csv' if row['method_type']=='traditional' else 'best_cluster_per_image_metrics.csv')
        specs.append(dict(dataset=ds,method=method,prediction_dir=str(folder/key/'best_binary_masks'),
            gt_dir=str(GT[ds]),archived_per_image_csv=str(metric_file),archive_summary=row,
            raw_label_dir=str(folder/key/'raw_cluster_labels') if row['method_type']=='cluster' else None,
            selected_cluster=int(row['best_cluster_id']) if row['method_type']=='cluster' else None,
            foreground_selection='Saved global GT-assisted assignment, retained without reselection' if row['method_type']=='cluster' else 'Saved image-only binary predictions',
            binding_evidence=[str(folder/'config.json'),str(folder/'all_methods_summary.csv'),str(metric_file)]))

rice_gmm=Path('F:/SAM2_CLIP/pythonProject1/DINOv2_FNIAL/Rice/GMM_CLIP_SAM2_CRF_TTA_UAV_PANICLE_TEST_v7_1')
specs.append(dict(dataset='RiceP',method='DINOv2_GMM',prediction_dir=str(rice_gmm/'2_GMM_CLIP_panicle_binary_mask'),
    gt_dir=str(GT['RiceP']),raw_label_dir=str(rice_gmm/'raw_gmm_mask_npy'),raw_extension='.npy',selected_cluster=0,
    foreground_selection='Saved dataset-global CLIP-selected class0; no new assignment',
    binding_evidence=[str(rice_gmm/'global_clip_class_selection_v7.txt'),
        'D:/SDCAA/revision_round2/rice_table1_repro_20261117/archive_cv2_verification.json']))

uav_spec=HERE/'uav_gmm_evaluation_spec.json'
if uav_spec.exists():
    spec=json.loads(uav_spec.read_text(encoding='utf-8'))
    assert spec['dataset']=='UAVP' and spec['method']=='DINOv2_GMM'
    specs.append(spec)

write(HERE/'evaluation_specs.json',specs)
write(HERE/'protocol.json',dict(scope='Table1 only: two datasets, nine methods',primary='Arithmetic mean of per-image foreground metrics at native manual-GT dimensions',
    resize='Only mismatched prediction sizes restored by cv2.INTER_NEAREST; original GT unchanged',
    diagnostic='Also calculate GT-to-prediction OpenCV-nearest historical size and pooled metrics',
    binary='Stored grayscale0/255 or0/1; explicit fixed raw-cluster checks only',pairing='Exact filename stem; full expected ID coverage required',
    undefined_metric=0,empty_union_metric=0,epsilon='No epsilon in new formulas; archived1e-8 differences checked at1e-7 tolerance',
    expected_counts=N,source_document=str(DOC),source_document_sha256=sha(DOC),method_order=METHODS,
    inference_run=False,original_files_modified=False,new_cluster_selection=False))

all_results=[];all_rows=[];hash_rows=[]
cache_dir=HERE/'method_records';cache_dir.mkdir(exist_ok=True)
for spec in sorted(specs,key=lambda x:(list(N).index(x['dataset']),METHODS.index(x['method']))):
    ds,m=spec['dataset'],spec['method']; key=ds+'__'+m
    cache=cache_dir/(key+'.json'); perfile=cache_dir/(key+'_per_image.csv')
    sig=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
    if cache.exists():
        saved=json.loads(cache.read_text(encoding='utf-8'))
        if saved.get('spec_sha256')==sig:
            all_results.append(saved); all_rows.extend(read_csv(perfile));hash_rows.extend(saved['files'])
            print('CACHED',key,flush=True);continue
    pred_dir=Path(spec['prediction_dir']);gt_dir=Path(spec['gt_dir'])
    preds={p.stem:p for p in pred_dir.glob('*.png')};gts={p.stem:p for p in gt_dir.glob('*.png')}
    assert len(preds)==len(gts)==N[ds],(key,len(preds),len(gts))
    assert set(preds)==set(gts),(key,'ID mismatch')
    old={r['image_name']:r for r in read_csv(spec['archived_per_image_csv'])} if spec.get('archived_per_image_csv') else {}
    assert not old or set(old)==set(gts)
    rows=[];files=[];shape_pairs=Counter();archived_max_error={k:0. for k in METRICS};raw_diff=0
    for ident in sorted(gts):
        pp,gp=preds[ident],gts[ident];p,g=read_mask(pp),read_mask(gp)
        shape_pairs[str((p.shape,g.shape))]+=1
        rawdir=spec.get('raw_label_dir')
        if rawdir:
            rp=Path(rawdir)/(ident+spec.get('raw_extension','.png'))
            raw=np.load(rp) if rp.suffix=='.npy' else np.asarray(Image.open(rp))
            candidate=raw==spec['selected_cluster']
            if candidate.shape!=p.shape:
                assert spec.get('raw_resize')=='pil_nearest'
                candidate=np.asarray(Image.fromarray(candidate).resize((p.shape[1],p.shape[0]),Image.Resampling.NEAREST))
            raw_diff+=int(np.count_nonzero(candidate!=p))
        for mode in ['native_gt','historical_prediction_size']:
            if p.shape==g.shape:ep,eg=p,g
            elif mode=='native_gt':ep=cv2.resize(p.astype(np.uint8),(g.shape[1],g.shape[0]),interpolation=cv2.INTER_NEAREST)>0;eg=g
            else:ep=p;eg=cv2.resize(g.astype(np.uint8),(p.shape[1],p.shape[0]),interpolation=cv2.INTER_NEAREST)>0
            vals=calculate(ep,eg)
            assert abs(vals['F1']-2*vals['IoU']/(1+vals['IoU']))<1e-12
            rows.append(dict(dataset=ds,method=m,image=ident,mode=mode,**vals))
            if old and mode=='native_gt':
                for met in METRICS:archived_max_error[met]=max(archived_max_error[met],abs(vals[met]-float(old[ident][met])))
        files.append(dict(dataset=ds,method=m,image=ident,prediction=str(pp),prediction_sha256=sha(pp),ground_truth=str(gp),ground_truth_sha256=sha(gp)))
    assert raw_diff==0,(key,'Saved binary differs from fixed raw label mapping',raw_diff)
    assert not old or max(archived_max_error.values())<1e-7,(key,archived_max_error)
    native=summarize([r for r in rows if r['mode']=='native_gt']);historical=summarize([r for r in rows if r['mode']=='historical_prediction_size'])
    result=dict(dataset=ds,method=m,spec=spec,spec_sha256=sig,source_shapes=dict(shape_pairs),native=native,historical=historical,
        paper_values=paper[ds,m],delta_vs_paper={k:native['per_image_mean'][k]-paper[ds,m][k] for k in METRICS},
        archived_per_image_max_abs_error=archived_max_error if old else None,raw_mapping_different_pixels=raw_diff if rawdir else None,files=files)
    write(cache,result);csvwrite(perfile,rows)
    all_results.append(result);all_rows.extend(rows);hash_rows.extend(files)
    print('COMPLETE',key,json.dumps(native['per_image_mean']),flush=True)

write(HERE/'results.json',dict(completed_groups=len(all_results),expected_groups=18,results=all_results))
csvwrite(HERE/'per_image_metrics.csv',all_rows);csvwrite(HERE/'input_hashes.csv',hash_rows)
long=[];delta=[]
for r in all_results:
    long.append(dict(dataset=r['dataset'],method=r['method'],n=r['native']['n'],**r['native']['per_image_mean']))
    for met in METRICS:delta.append(dict(dataset=r['dataset'],method=r['method'],metric=met,original=r['paper_values'][met],recomputed=r['native']['per_image_mean'][met],delta=r['delta_vs_paper'][met],delta_percentage_points=100*r['delta_vs_paper'][met],same_at_4dp=f"{r['native']['per_image_mean'][met]:.4f}"==f"{r['paper_values'][met]:.4f}"))
csvwrite(HERE/'Table1_per_image_long.csv',long);csvwrite(HERE/'Table1_changes.csv',delta)
print('ALL_GROUPS',len(all_results),flush=True)
