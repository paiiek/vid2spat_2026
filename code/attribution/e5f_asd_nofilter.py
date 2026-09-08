"""E5-F — re-run Arm B with the coverage filter removed, because the audit showed it was harmful.

E5-E found MIN_TRACK=0.30 discards the correct face outright in 4 of 8 segments, and that among
tracks surviving a loose 0.05 filter TalkNet ranks a correct track FIRST in 8/8 (chance 0.11).
This measures what that is worth in degrees.

POST-HOC AND LABELLED AS SUCH. MIN_TRACK=0.30 was fixed in advance; 0.05 was not. This is a bug
fix rather than a hyperparameter sweep -- the filter was demonstrably removing correct candidates
before any model saw them -- but the resulting number is NOT pre-registered, and is validated on
the non-speech movers, which Arm B never touched.
"""
import sys, os
sys.path.insert(0, '.')
import e5b_asd_rerank as B

B.MIN_TRACK = 0.05
B.OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "e5f_asd_nofilter.json")
print(f"MIN_TRACK = {B.MIN_TRACK} (was 0.30)\n")
B.main()
