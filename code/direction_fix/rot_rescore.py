import json,glob,math,sys,os,numpy as np,soundfile as sf
sys.path.insert(0,'.'); from scoring import score_foa, load_gt_window
def wrap(x): return (x+180)%360-180
sel={r['clip']+'_'+str(r['win_f'][0]):r for r in json.load(open('../C4_scaleup/results/selected_windows_c4.json'))}
out=[]
for p in sorted(glob.glob('results/seg_*.json')):
    d=json.load(open(p)); tag=d['tag']; s=d['scores']['raw_visage_sam2']
    foa_path=s['foa'] if s['foa'].endswith('.wav') else s['foa']+'.visage_sam2.foa.wav'
    if not os.path.exists(foa_path): foa_path='<ROOT>/mmhoa/icassp2027/spike_week12/V1b_phase2/foa/'+tag+'.visage_sam2.foa.wav'
    foa,sr=sf.read(foa_path,always_2d=True); W,Y,Z,X=foa.T
    gt_az,gt_el=load_gt_window(d['clip'],d['split'],d['win_f'][0],d['win_f'][1])
    yaw=sel[tag]['win_az_mean'] if tag in sel else None
    if yaw is None: continue
    res={'tag':tag,'kind':d['kind'],'orig':float(s['azmae_hi']),'yaw':yaw}
    for sign in (+1,-1):
        th=math.radians(sign*yaw); Y2=Y*math.cos(th)+X*math.sin(th); X2=X*math.cos(th)-Y*math.sin(th)
        tmp='/tmp/rot_tmp.wav'; sf.write(tmp,np.stack([W,Y2,Z,X2],1),sr)
        r=score_foa(tmp,gt_az,gt_el,d['win_t'][0],label='rot',raw_frame=False)
        res['rot%+d'%sign]=float(r['azmae_hi']); res['span%+d'%sign]=float(r['span_comp'])
    out.append(res)
json.dump(out,open(os.environ['S']+'/visage_rot_rescore.json','w'),indent=1)
import statistics as st
for kind in ['all','moving','static']:
    rr=[r for r in out if kind=='all' or r['kind']==kind]
    print(kind,'n',len(rr),'orig %.1f'%st.mean(r['orig'] for r in rr),'rot+ %.1f'%st.mean(r['rot+1'] for r in rr),'rot- %.1f'%st.mean(r['rot-1'] for r in rr),'| median orig/rot+/rot- %.1f/%.1f/%.1f'%(st.median(r['orig'] for r in rr),st.median(r['rot+1'] for r in rr),st.median(r['rot-1'] for r in rr)))
