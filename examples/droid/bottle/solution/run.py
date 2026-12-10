import json, os
from pathlib import Path
import numpy as np
with np.load(Path(__file__).with_name("controls.npz"), allow_pickle=False) as f:
    (Path(os.environ["R2S_OUTPUT_DIR"])/"controls.json").write_text(json.dumps(f["controls"].tolist()))
