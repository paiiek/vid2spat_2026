#!/bin/bash
set -e
cd <ROOT>/mmhoa/vid2spatial_v2/test/week12_spike
export HF_HOME=<ROOT>/mmhoa/vid2spatial_v2/test/week12_spike/visage/hf_home CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4
for tag in $(python3 -c "import json;print(' '.join(json.load(open('<SCRATCH>/pilot_tags.json'))))"); do
  A=$(python3 -c "import json;s=json.load(open('<ROOT>/mmhoa/icassp2027/spike_week12/V1b_phase2/../C4_scaleup/results/selected_windows_c4.json'));print([r['win_az_mean'] for r in s if r['clip']+'_'+str(r['win_f'][0])=='$tag'][0])")
  for hyp in plus minus zero; do
    case $hyp in plus) phi=$A;; minus) phi=$(python3 -c "print(-$A)");; zero) phi=0;; esac
    out=<SCRATCH>/pilot/$tag.$hyp.foa.wav
    [ -f $out ] && continue
    ~/bin/oomguard -m 10G -H 9G -n 15 -- env OMP_NUM_THREADS=4 <ROOT>/mmhoa/vid2spatial_v2/test/week12_spike/.venv_visage/bin/python <ROOT>/mmhoa/vid2spatial_v2/test/week12_spike/visage/run_visage_foa_dir.py --video <ROOT>/mmhoa/icassp2027/spike_week12/V1b_phase2/crops/$tag.mp4 --out $out --track <ROOT>/mmhoa/icassp2027/spike_week12/V1b_phase2/tracks/$tag.sam2.track.json --energy moving --start-sec 0 --dur 5.000 --seed 0 --dir-phi $phi > <SCRATCH>/pilot/$tag.$hyp.log 2>&1 || echo "FAIL $tag $hyp"
    echo "done $tag $hyp phi=$phi"
  done
done
echo ALLDONE
