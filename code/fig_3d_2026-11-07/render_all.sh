#!/bin/bash
# final renders of the 3D panels. A panel is skipped if its PNG is newer than blender_3d.py and the data (resumable).
set -e; cd "$(dirname "$0")"; S=${S:-96}
r() { n=$2; if [ render/$n.png -nt blender_3d.py ] && [ render/$n.png -nt data/compute_3d.npz ]; then echo "exists $n"; return; fi
      blender -b -P blender_3d.py -- "$@" > render/$n.log 2>&1 && grep 'RENDER OK' render/$n.log || { echo "ERROR $n"; tail -20 render/$n.log; exit 1; }; }
r koncept f1_concept -60 30 2000 1550 $S
r warkocz f1_braid_ideal 25 22 1300 1700 $S odra_t05 1.3 ideal
r zastosowanie f1_app 8 30 2200 1300 $S
for k in odra_t05 odra_c05 odra_t015; do r warkocz f2_$k 25 22 1200 1500 $S $k 2.9; done
r chip f3_chip1 15 38 2000 1400 $S 1
r chip f3_chip2 15 38 2000 1400 $S 2
for k in aachen_t05 aachen_c05; do r warkocz f3_$k 25 22 1200 1500 $S $k 2.4; done
r siec_v7 f5_network 10 28 1600 1250 $S
for k in v7_b0.2 v7_b1.4; do r warkocz f5_$k 25 22 1200 1500 $S $k 1.6; done
r spark f6_spark_chip -25 40 1800 1500 $S chip
r spark f6_spark_w -25 30 1800 1800 $S warstwy
echo DONE
