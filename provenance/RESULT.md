# Elevation component of ViSAGe's direction vector: 5-window pilot (2026-09-08)

psi = +el or -el (ViSAGe `rotx` frame), phi = -crop yaw as in the shipped correction. Scored with the
paper's decoder (azmae_hi / elmae_hi, degrees).

| window | GT el | az-only run (az/el) | psi=+el | psi=-el |
|---|---|---|---|---|
| fold4_room10_mix008_55 | -65.0 | 115.9 / 74.5 | 109.6 / 72.1 | 107.5 / 72.6 |
| fold3_room21_mix023_7 | -61.0 | 20.2 / 60.3 | 41.6 / 20.8 | 36.3 / 63.3 |
| fold3_room22_mix008_865 | -56.3 | 130.8 / 23.8 | 45.6 / 65.7 | 57.0 / 22.6 |
| fold4_room10_mix006_1215 | +15.0 | 84.9 / 50.7 | 141.1 / 62.8 | 87.3 / 57.8 |
| fold4_room10_mix006_80 | +15.0 | 41.0 / 68.5 | 142.1 / 60.5 | 130.7 / 76.1 |

Neither sign lowers elevation error consistently (one window improves, one worsens, three flat), and
azimuth error worsens on 3-4 of 5 windows under either sign. STARSS23's sources sit at -65..-56 deg
(floor level), far from YT-Ambigen's typical camera elevations. Decision: keep the azimuth-only
direction vector for the paper; state the pilot in Limitations. A 156-window regeneration with an
unvalidated elevation sign would only add noise.
