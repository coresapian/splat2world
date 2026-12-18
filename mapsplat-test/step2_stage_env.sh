#!/bin/bash
exec > >(tee -a /home/data/nvme1/mapsplat-test/logs/step2.log) 2>&1
set -x
echo "MARKER stage start $(date)"
SRC=/home/data/nvme1/splat2world-run/work-phase7/scene/images
mkdir -p /home/data/nvme1/mapsplat-test/inputs_bridge4 /home/data/nvme1/mapsplat-test/heldout_bridge4 /home/data/nvme1/mapsplat-test/inputs_bridge8
# inputs indices 0,27,55,82 ; heldout 13,41,69,96
for f in DSC_1174.JPG DSC_1206.JPG DSC_1234.JPG DSC_1264.JPG; do cp -v $SRC/$f /home/data/nvme1/mapsplat-test/inputs_bridge4/; cp -v $SRC/$f /home/data/nvme1/mapsplat-test/inputs_bridge8/; done
for f in DSC_1188.JPG DSC_1220.JPG DSC_1248.JPG DSC_1278.JPG; do cp -v $SRC/$f /home/data/nvme1/mapsplat-test/heldout_bridge4/; cp -v $SRC/$f /home/data/nvme1/mapsplat-test/inputs_bridge8/; done
# sort order for 8-view folder is by name, which interleaves inputs/heldout - keep manifest noting that
cat > /home/data/nvme1/mapsplat-test/inputs_bridge4/MANIFEST.txt << "EOF"
sorted_index filename role
0 DSC_1174.JPG input
27 DSC_1206.JPG input
55 DSC_1234.JPG input
82 DSC_1264.JPG input
13 DSC_1188.JPG heldout
41 DSC_1220.JPG heldout
69 DSC_1248.JPG heldout
96 DSC_1278.JPG heldout
EOF
cat /home/data/nvme1/mapsplat-test/inputs_bridge4/MANIFEST.txt
python3 -c "
from PIL import Image
import glob, os
for d in [\"inputs_bridge4\",\"heldout_bridge4\",\"inputs_bridge8\"]:
    for f in sorted(glob.glob(f\"/home/data/nvme1/mapsplat-test/{d}/*.JPG\")):
        im=Image.open(f); im.load(); print(d, os.path.basename(f), im.size)
"
echo "MARKER stage done $(date)"
echo "MARKER env start $(date)"
export MAMBA_ROOT_PREFIX=/home/data/nvme1/mapsplat-test/mamba-root
MM=/home/data/nvme1/splat2world-run/micromamba/micromamba
$MM --version
if [ ! -x /home/data/nvme1/mapsplat-test/env/bin/python ]; then $MM create -y -p /home/data/nvme1/mapsplat-test/env -c conda-forge python=3.12 pip; fi
/home/data/nvme1/mapsplat-test/env/bin/python --version
/home/data/nvme1/mapsplat-test/env/bin/pip --version
echo "MARKER env created $(date)"
/home/data/nvme1/mapsplat-test/env/bin/pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 xformers==0.0.29.post3 --index-url https://download.pytorch.org/whl/cu124 2>&1 | tail -20
echo "MARKER torch installed $(date)"
cd /home/data/nvme1/mapsplat-test/repo && /home/data/nvme1/mapsplat-test/env/bin/pip install -e ".[mapsplat]" 2>&1 | tail -30
echo "MARKER mapsplat installed $(date)"
/home/data/nvme1/mapsplat-test/env/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available()); import mapanything; print(mapanything.__file__); import gsplat; print(gsplat.__version__)"
/home/data/nvme1/mapsplat-test/env/bin/pip list 2>/dev/null | grep -Ei "torch|gsplat|xformers|mapanything|huggingface"
echo "MARKER step2 done $(date)"
