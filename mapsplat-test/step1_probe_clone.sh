#!/bin/bash
set -x
exec > >(tee -a /home/data/nvme1/mapsplat-test/logs/step1.log) 2>&1
echo "MARKER step1 start $(date)"
python3 -c "
from PIL import Image
import os, glob
files=sorted(glob.glob(\"/home/data/nvme1/splat2world-run/work-phase7/scene/images/DSC_*.JPG\"))
print(\"count\", len(files))
for f in files[:4]:
    im=Image.open(f); im.load(); print(os.path.basename(f), im.size, im.mode)
with open(\"/home/data/nvme1/mapsplat-test/logs/bridge_images_sorted.txt\",\"w\") as out:
    for i,f in enumerate(files): out.write(f\"{i} {os.path.basename(f)}\n\")
print(\"manifest written\")
"
cat /home/data/nvme1/mapsplat-test/logs/bridge_images_sorted.txt
cd /home/data/nvme1/mapsplat-test
if [ ! -d repo/.git ]; then git clone https://github.com/meharkhurana03/mapsplat repo; fi
cd repo && git rev-parse HEAD && git log --oneline -3
echo "MARKER step1 done $(date)"
