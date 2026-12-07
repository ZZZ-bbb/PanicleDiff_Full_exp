
import argparse,json,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def save(value):
    tmp=ROOT/'queue_status.tmp';tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(ROOT/'queue_status.json')
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--after-cvrp',action='store_true');args=ap.parse_args()
    logs=ROOT/'logs';logs.mkdir(exist_ok=True)
    jobs=[]
    def prediction(name,manifest,evaluate,variants):
        cmd=[sys.executable,'-X','utf8',str(ROOT/'paper_pipeline.py'),'--manifest',str(ROOT/'manifests'/f'{manifest}.json'),'--run',name,'--variants',*variants]
        if evaluate:cmd.append('--evaluate')
        jobs.append((name,cmd,None))
        if evaluate:jobs.append((name+'_summary',[sys.executable,'-X','utf8',str(ROOT/'summarize.py'),str(ROOT/'runs'/name)],ROOT/'runs'/name/'summary.json'))
    if not args.after_cvrp:prediction('cvrp_paper_v2','cvrp_test',True,['coarse','centroid','fallback','pn_full'])
    else:jobs.append(('cvrp_paper_v2_summary',[sys.executable,'-X','utf8',str(ROOT/'summarize.py'),str(ROOT/'runs/cvrp_paper_v2')],ROOT/'runs/cvrp_paper_v2/summary.json'))
    prediction('uav_train_paper_v2','uav_train',False,['pn_full'])
    for supervision in ['pseudo','ground_truth']:
        for model in ['unet','segformer']:
            name=f'uav_{model}_{supervision}_seed42';out=ROOT/'runs'/name
            cmd=[sys.executable,'-X','utf8',str(ROOT/'student.py'),'train','--model',model,'--train-manifest',str(ROOT/'manifests/uav_train.json'),'--val-manifest',str(ROOT/'manifests/uav_val.json'),'--supervision',supervision,'--output',str(out)]
            if supervision=='pseudo':cmd+=['--pseudo-run',str(ROOT/'runs/uav_train_paper_v2')]
            jobs.append((name,cmd,out/'training_complete.json'))
            for dataset in ['uav_test','cvrp_test']:
                dest=out/f'{dataset}.json'
                jobs.append((name+'_'+dataset,[sys.executable,'-X','utf8',str(ROOT/'student.py'),'evaluate','--checkpoint',str(out/'best_validation.pth'),'--manifest',str(ROOT/'manifests'/f'{dataset}.json'),'--output',str(dest)],dest))
    for dataset in ['uav_val','uav_test','rice_test']:
        prediction(dataset+'_paper_v2',dataset,True,['coarse','centroid','fallback','pn_full'])
    (ROOT/'queue_commands.json').write_text(json.dumps([{'id':name,'command':cmd} for name,cmd,_ in jobs],indent=2),encoding='utf-8')
    completed=[]
    for name,cmd,done in jobs:
        if (ROOT/'STOP').exists():save({'status':'stopped_before_job','job':name,'completed':completed});return
        if done and done.exists():completed.append(name);continue
        state={'status':'running','job':name,'completed':completed,'total_jobs':len(jobs),'command':cmd,'started_local':time.strftime('%Y-%m-%d %H:%M:%S'),'log':str(logs/(name+'.log'))}
        with (logs/(name+'.log')).open('a',encoding='utf-8') as f:
            child=subprocess.Popen(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
            state['pid']=child.pid;save(state);print(json.dumps(state),flush=True)
            while child.poll() is None:
                if (ROOT/'STOP').exists():
                    child.terminate();child.wait();save(state|{'status':'stopped_by_STOP_file'});return
                time.sleep(5)
        if child.returncode:
            save(state|{'status':'failed','returncode':child.returncode});raise SystemExit(child.returncode)
        if 'student.py' in ' '.join(cmd) and 'train' in cmd:
            done.write_text(json.dumps({'status':'complete','epochs':50,'checkpoint_selection':'validation only'}),encoding='utf-8')
        completed.append(name)
    save({'status':'complete','completed':completed,'completed_local':time.strftime('%Y-%m-%d %H:%M:%S')})
if __name__=='__main__':main()
