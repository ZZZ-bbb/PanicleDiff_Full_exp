import csv
import hashlib
import json
import statistics
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image
from docx import Document

ROOT = Path(r'D:\SDCAA\revision_round2\text_revision')
DOC = Path(r'F:\PanicleDiff_Revision2_20261106\manuscript_update_20261109\RiceP896\Final\01_Manuscript_Revised_Yellow_RiceP896.docx')
BASE = Path(r'F:\SAM2_CLIP\pythonProject1\DINOv2_FNIAL\Pseudo_labels Training')
SUP = Path(r'F:\PanicleDiff_Revision2_20261106\per_image_unification\segformer_uav_supervised')

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def metrics(c, eps=1e-7):
    tp, fp, fn, tn = c
    p, r = tp/(tp+fp+eps), tp/(tp+fn+eps)
    return {'IoU': tp/(tp+fp+fn+eps), 'Precision': p, 'Recall': r,
            'F1': 2*p*r/(p+r+eps), 'OA': (tp+tn)/(tp+fp+fn+tn+eps)}

def make_entries():
    d = Document(DOC)
    entries = []
    for table_no in [5, 10]:
        t = d.tables[table_no-1]
        for row_idx, row in enumerate(t.rows[2:], 2):
            cells = [c.text.strip() for c in row.cells]
            for ds_idx, dataset in enumerate(['UAVP', 'RiceP']):
                if table_no == 5:
                    off = 2 + ds_idx*3
                    old = dict(zip(['F1','IoU','OA'], map(float, cells[off:off+3])))
                else:
                    off = 1 + ds_idx*4
                    old = dict(zip(['IoU','Recall','Precision','F1'], map(float, cells[off:off+4])))
                entries.append({'table': table_no, 'row_index': row_idx, 'method': cells[0],
                    'dataset': dataset, 'original': old, 'per_image': old.copy(),
                    'status': 'author_confirmed_per_image_retained',
                    'source_files': [str(DOC)],
                    'binding_evidence': 'The author explicitly confirmed remaining unbound historical values as per-image means; original values retained. This is author confirmation, not independent code provenance.',
                    'missing': ['Independent final per-image archive-to-manuscript binding remains unavailable.']})
    return entries

def verify_six(entries):
    methods = {'DeepLabV3+': 'DeepLabV3Plus', 'U-Net':'Unet', 'U-Net++':'UnetPlusPlus'}
    for e in entries:
        if e['table'] != 10 or e['method'] not in methods:
            continue
        ds = 'UAV' if e['dataset'] == 'UAVP' else 'Rice'
        folder = BASE / ('pseudo_label_smp_results_'+ds+'_test_crf_tta') / methods[e['method']]
        per_csv, summary = folder/'per_image_metrics.csv', folder/'test_metrics.csv'
        rows = list(csv.DictReader(per_csv.open(encoding='utf-8-sig')))
        n = 1150 if ds == 'UAV' else 91
        assert len(rows) == n and len({r['image'] for r in rows}) == n
        summary_rows = list(csv.reader(summary.open(encoding='utf-8-sig')))
        fg_row = next(r for r in summary_rows if r and r[0] == 'FG_cls1')
        logged = dict(zip(['IoU','Precision','Recall','F1'],map(float,fg_row[1:])))
        assert all(round(logged[k],4) == v for k,v in e['original'].items())
        means = {k: statistics.fmean(float(r['FG_'+k]) for r in rows) for k in ['IoU','Precision','Recall','F1']}
        gt_dir = Path(r'F:\Rice_seg\UAV\data_12m_test\masks') if ds == 'UAV' else Path(r'F:\Rice_seg\public\test\masks')
        size = 256 if ds == 'UAV' else 512
        counts, oa, max_err = [], [], 0.0
        ordered_hash = hashlib.sha256()
        for r in rows:
            stem = Path(r['image']).stem
            pred_path = folder/'pred_masks'/(stem+'_pred.png')
            gt_path = next((gt_dir/(stem+x) for x in ['.png','.jpg','.jpeg','.bmp','.tif','.tiff'] if (gt_dir/(stem+x)).exists()))
            pp = np.asarray(Image.open(pred_path))
            pred = np.any(pp>0,axis=-1) if pp.ndim==3 else pp>0
            gg = np.asarray(Image.open(gt_path))
            gt = np.any(gg>0,axis=-1) if gg.ndim==3 else gg>0
            gt = np.asarray(Image.fromarray(gt.astype(np.uint8)).resize((size,size),Image.Resampling.NEAREST))>0
            assert pred.shape == gt.shape == (size,size)
            c = [int((pred&gt).sum()),int((pred&~gt).sum()),int((~pred&gt).sum()),int((~pred&~gt).sum())]
            calc = metrics(c)
            max_err = max(max_err,*[abs(calc[k]-float(r['FG_'+k])) for k in ['IoU','Precision','Recall','F1']])
            counts.append(c)
            oa.append(calc['OA'])
            ordered_hash.update(r['image'].encode('utf-8'))
            ordered_hash.update(bytes.fromhex(sha(pred_path)))
        assert max_err < 1e-12, max_err
        recalc = metrics(np.asarray(counts).sum(axis=0).tolist())
        assert max(abs(recalc[k]-logged[k]) for k in logged)<1e-12
        means['OA'] = statistics.fmean(oa)
        e.update({'status':'verified_reaggregated_from_same_predictions', 'per_image':means,
            'n':n, 'pooled':recalc, 'pooled_logged':logged,
            'source_files':[str(per_csv),str(summary),str(folder/'pred_masks'),str(gt_dir),str(BASE/'test.py')],
            'source_sha256':{'per_image_csv':sha(per_csv),'summary_csv':sha(summary),'evaluation_code':sha(BASE/'test.py')},
            'binding_evidence':'All four foreground pooled values round to the original Table 10 row. All saved prediction masks independently reproduce every per-image CSV metric and the pooled log; mean values are arithmetic means of the same per-image records.',
            'verification':{'max_mask_vs_csv_error':max_err,'unique_ids':n,'prediction_grid':[size,size],
                'ordered_prediction_sha256':ordered_hash.hexdigest(),'pooled_matches_original_four_decimals':True},
            'missing':[]})
        print(e['dataset'],e['method'],means,flush=True)

def panicle(entries):
    p = Path(r'D:\SDCAA\revision_round2\paper_baseline_score_provenance_data.json')
    data = json.loads(p.read_text(encoding='utf-8'))
    for e in entries:
        if e['table'] != 5 or not e['method'].startswith('PanicleDiff'):
            continue
        needle = 'Final\\data\\UAV\\test\\GMM_TTA_Fused_white_filter_bw' if e['dataset']=='UAVP' else 'Rice\\GMM_CLIP_SAM2_CRF_TTA_UAV_PANICLE_TEST_v7_1\\6_SAM2_TTA_CRF_refined_mask'
        rec = next(x for x in data if needle in x['folder'])
        native = rec['native']
        pm = native['per_image_mean']
        pooled = native['pooled']
        oa = (pooled['tp']+pooled['tn'])/(pooled['tp']+pooled['fp']+pooled['fn']+pooled['tn'])
        original_matches = round(pooled['foreground_iou'],4)==e['original']['IoU'] and round(pooled['foreground_f1'],4)==e['original']['F1'] and round(oa,4)==e['original']['OA']
        assert original_matches
        e.update({'status':'verified_archive_mask_reaggregation_generation_provenance_qualified',
            'per_image':{'IoU':pm['foreground_iou'],'F1':pm['foreground_f1'],'Precision':pm['precision'],'Recall':pm['recall'],'OA':oa},
            'n':rec['n'], 'source_files':[str(p),rec['folder'],r'D:\SDCAA\revision_round2\paper_baseline_score_provenance_audit.md'],
            'source_sha256':{'prior_recomputation_json':sha(p),'ordered_prediction_sha256':rec['ordered_prediction_sha256']},
            'binding_evidence':'Original IoU/F1/OA all match the existing archive when pooled. Per-image IoU/F1/P/R come from the prior independent mask recomputation. All native images have equal area within each dataset (UAVP 256x256, RiceP 512x512), so mean image OA equals pooled OA exactly.',
            'missing':['Archive generating-method provenance remains qualified: UAVP matched archive traces to guided-filtered cluster masks; RiceP matched archive contains CLIP alignment records. Numeric aggregation binding does not independently establish the historical SDCAA pipeline.']})

def supervised(entries):
    result = SUP/'complete.json'
    for e in entries:
        if e['table'] != 5 or not e['method'].startswith('SegFormer(E.') or e['dataset'] != 'UAVP':
            continue
        if not result.exists():
            e.update({'status':'same_checkpoint_reevaluation_running','per_image':None,
                'source_files':[str(SUP/'manifest.json')], 'missing':['Awaiting original-config same-checkpoint inference and pooled historical match.']})
            continue
        x = json.loads(result.read_text(encoding='utf-8'))
        manifest = json.loads((SUP/'manifest.json').read_text(encoding='utf-8'))
        if x['valid_for_historical_row_reaggregation']:
            e.update({'status':'verified_same_checkpoint_reaggregation','per_image':x['per_image'],
                'n':x['n'],'pooled':x['pooled'],'source_files':[str(result),str(SUP/'manifest.json'),str(SUP/'per_image_metrics.csv')],
                'source_sha256':{'evaluation_code':manifest['source_sha256'],'checkpoint':manifest['checkpoint_sha256'],'per_image_csv':sha(SUP/'per_image_metrics.csv')},
                'binding_evidence':'Original test.py dataset/preprocessing,256x256,batch1,TTA=True,DenseCRF=False and the same bound checkpoint were evaluated. Pooled IoU/F1/OA reproduce all three historical logged values to six decimal places. Arithmetic means of the saved per-image metrics provide the replacement.',
                'verification':x['six_decimal_match'],'missing':[]})
        else:
            e.update({'status':'reevaluation_pooled_mismatch_do_not_replace','per_image':None,
                'candidate_per_image':x['per_image'],'pooled':x['pooled'],'source_files':[str(result)],
                'binding_evidence':'Same configured checkpoint re-evaluation did not exactly recover historical pooled metrics; do not substitute this run.',
                'missing':['Historical pooled reproduction failed.']})

def main():
    entries=make_entries()
    verify_six(entries)
    panicle(entries)
    supervised(entries)
    result={'created':datetime.now().isoformat(),'manuscript':str(DOC),'manuscript_sha256':sha(DOC),
        'scope':'Table 5 and Table 10 per-image unification. Unknown historical rows retained on explicit author confirmation. No pooled-to-mean inversion.',
        'entries':entries,'counts':{s:sum(e['status']==s for e in entries) for s in sorted({e['status'] for e in entries})}}
    out=ROOT/'per_image_table5_10.json'
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result['counts']),flush=True)

if __name__=='__main__':
    main()
