import os, sys, traceback
import hydra
import logging
from omegaconf import DictConfig

# in case of glibc++ bug
# NOTE: if error persists, run `export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH` in terminal
# NOTE: if job held, use `scontrol release JOBID`

libdir = os.path.join(sys.prefix, "lib")
prev = os.environ.get("LD_LIBRARY_PATH", "")
os.environ["LD_LIBRARY_PATH"] = f"{libdir}:{prev}"

# NOTE: if OPENBLAS error appears
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["HYDRA_FULL_ERROR"] = "1"

def bench_align(config: DictConfig):
    """
    Main function to run benchmark alignment
    """

    from dotenv import load_dotenv
    import numpy as np
    import random
    import pandas as pd

    import json
    from huggingface_hub import HfFolder
    from src.utils import setup_logging
    from src.datasets.preprocessing import create_experiment_benchmarks_pipeline, preprocessing, concat_dfs_str_pipeline
    from src.datasets.features import obtain_features
    from src.metrics_and_ltr.metrics import grand_accuracies_and_correlations_pipeline, baseline_correlations_pipeline, plot_correlation_heatmap, rewards_calculation_pipeline
    from src.metrics_and_ltr.ltr import ltr_pipeline

    # set seeds
    random_seed = config.random_seed
    np.random.seed(random_seed)
    random.seed(random_seed)

    ### setup logging
    log_dir = config.log_dir 
    log_filename = config.log_filename # TODO: read from experiment config (change by pipeline section to run) and add index 
    log_filepath = os.path.join(log_dir, log_filename + ".log")

    setup_logging(log_filepath)

    ### step 1: create list of benchmarks for experiment [cpu]
    if config.current_step == "create_experiment_benchmarks":
        create_experiment_benchmarks_pipeline(config)

    ### step 2: rewards calculation for chosen target [gpu]

    ### step 3: preprocessing [cpu]
    elif config.current_step == "preprocessing":
        preprocessing(config)

    ### step 4: learning to rank pipeline [gpu]

    else:
        raise ValueError(f"unknown current_step {config.current_step} specified in config")

@hydra.main(config_path="./config", config_name="bench_align_config_gpu", version_base=None)
def main(config: DictConfig):
    try:
        bench_align(config)
        print("Finished successfully!")
    except BaseException:
        traceback.print_exc(file=sys.stderr)
        raise
    finally:
        # flush everything
        sys.stdout.flush()
        sys.stderr.flush()

if __name__ == "__main__":
    main()