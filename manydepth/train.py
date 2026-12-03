# Copyright Niantic 2021. Patent Pending. All rights reserved.
#
# This software is licensed under the terms of the ManyDepth licence
# which allows for non-commercial use only, the full terms of which are made
# available in the LICENSE file.
import random
import numpy as np
from options import MonodepthOptions
import json
import os
from pathlib import Path
import sys


def seed_all(seed):
    import torch
    if not seed:
        seed = 1

    print("[ Using Seed : ", seed, " ]")

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def main():
    validate_only = "--validate-config" in sys.argv
    preflight = "--preflight" in sys.argv
    sys.argv = [a for a in sys.argv if a not in {"--validate-config", "--preflight"}]
    opts = MonodepthOptions().parse()
    if validate_only:
        print(json.dumps(opts.to_dict(), indent=2))
        return
    final = Path(opts.log_dir)/opts.model_name/"models"/f"weights_{opts.num_epochs-1}"
    if final.exists() and opts.load_weights_folder is None and not preflight:
        raise FileExistsError(f"Final checkpoint already exists: {final}. Use a new run name to retrain.")
    from trainer_mda import Trainer
    import torch
    seed_all(opts.pytorch_random_seed)
    print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES", "not restricted"), flush=True)
    if opts.no_cuda:
        from networks.depth_anything_v2.dinov2_layers import attention
        attention.XFORMERS_AVAILABLE = False
    trainer = Trainer(opts)
    if preflight:
        trainer.preflight()
    else:
        trainer.train()

if __name__ == "__main__":
    main()
