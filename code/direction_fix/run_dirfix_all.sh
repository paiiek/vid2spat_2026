#!/bin/bash
# Full re-generation of raw ViSAGe (SAM2-conditioned) with the camera direction set to the crop yaw (phi = -win_az_mean), seed 0.
cd <ROOT>/mmhoa/vid2spatial_v2/test/week12_spike
export HF_HOME=<ROOT>/mmhoa/vid2spatial_v2/test/week12_spike/visage/hf_home CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4
python3 - <<'PY' > <SCRATCH>/dirfix_tags.txt
import json
for r in json.load(open('<ROOT>/mmhoa/icassp2027/spike_week12/V1b_phase2/../C4_scaleup/results/selected_windows_c4.json')):
    print(r['clip']+'_'+str(r['win_f'][0]), -float(r['win_az_mean']))
PY
n=0
while read tag phi; do
  n=$((n+1)); out=<ROOT>/mmhoa/icassp2027/spike_week12/V1b_phase2/foa_dirfix/$tag.visage_sam2_dirfix.foa.wav
  [ -s "$out" ] && { echo "[$n/156] skip $tag"; continue; }
  ~/bin/oomguard -m 10G -H 9G -n 15 -- env OMP_NUM_THREADS=4 <ROOT>/mmhoa/vid2spatial_v2/test/week12_spike/.venv_visage/bin/python <ROOT>/mmhoa/vid2spatial_v2/test/week12_spike/visage/run_visage_foa_dir.py --video <ROOT>/mmhoa/icassp2027/spike_week12/V1b_phase2/crops/$tag.mp4 --out $out --track <ROOT>/mmhoa/icassp2027/spike_week12/V1b_phase2/tracks/$tag.sam2.track.json --energy moving --start-sec 0 --dur 5.000 --seed 0 --dir-phi $phi > <SCRATCH>/dirfix_logs_$tag.log 2>&1 && echo "[$n/156] $(date +%H:%M:%S) done $tag phi=$phi" || echo "[$n/156] FAIL $tag"
done < <SCRATCH>/dirfix_tags.txt
echo ALLDONE $(date)
