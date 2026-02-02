# BenchAlign

This repository contains the codebase for BenchAlign. 

# Formatting data

BenchAlign needs the question level responses from all models in the OpenLLMLeaderboard. They can be downloaded from HuggingFace using the following command from the `datasets` API

```python
load_dataset(f"open-llm-leaderboard/{model}-details",
name=f"{model}{hf_config}",
split="latest").to_pandas()
```

where `hf_config` is the name of the benchmark task of your choice (e.g. `"__leaderboard_bbh_boolean_expressions"`)

After downloading the data, you can use a script that obtains the question level accuracies of every model per item within a task.

You'll need the data from each task to have the following format

| source                   | item | correct |
|--------------------------|------|---------|
| 0-hero/Matter-0.2-7B-DPO | 0    | 0.0     |
| 01-ai/Yi-1.5-34B         | 0    | 1.0     |
| 01-ai/Yi-1.5-34B-32K     | 0    | 1.0     |

Their name should have the format of this example: `"bbh_boolean_expressions.csv"`

# Pipeline for BenchAlign 

## Preprocessing

Create a list of target and candidate benchmarks as a json file in this format

```json
{
  "target_benchmark": "name_of_target_filename",
  "candidate_benchmarks: ["name_of_cand_1", "name_of_cand_2", ...]
}
```

You can also use our main script to do it automatically by creating a file `create_experiment_benchmarks.yaml` config with this contents

```yaml
# @package _global_
hydra:
  sweeper:
    params:
      +current_step: "create_experiment_benchmarks" 
      +log_filename: "create_experiment_benchmarks" # log file name

      # paths
      +target_benchmark: overall_votes_arena
      +experiment_benchmarks_path: "/standard/hartvigsen_lab/marco_g/projects/bench_align/base_inputs"
      
      # benchmark selection parameters
      +updated_benchmark_prefix: "sb_"
      +exclude_patterns_candidates_str: "" # "object|three_objects|five_objects|seven_objects"
      +include_patterns_candidates_str: ""
```

Then, run `python main_cpu.py -m hydra/launcher=submitit_slurm +experiment=create_experiment_benchmarks` to create your file 

## Model rewards

To replicate the reward calculations from our paper, use

`python calculate_metrics.py -m hydra/launcher=submitit_slurm +experiment=rewards_calculation`

The config has the following structure. To facilitate running the LMs, we can use indexes to split the data

```yaml
# @package _global_
hydra:
  sweeper:
    params:
      +current_step: "rewards_calculation" 
      +log_filename: "rewards_calculation" # log file name

      +reward_model_id: "RLHFlow/RewardModel-Mistral-7B-for-DPA-v1" # reward model
      +input_path: "/standard/hartvigsen_lab/marco_g/projects/bench_align/open_llm_leaderboard"
      +base_inputs_path: "/standard/hartvigsen_lab/marco_g/projects/bench_align/base_inputs"
      +output_path: "/standard/hartvigsen_lab/marco_g/projects/bench_align/base_inputs/rewards_dpa"
      +benchmark_name: "ifeval"    
      +indexes: 695-700, 3255-3260, 3778-3780
```

## Preprocessing

To obtain the features for running BenchAlign, run the following code

`python calculate_metrics.py -m hydra/launcher=submitit_slurm +experiment=preprocessing_nc`

## Learning-to-Rank

To run the Learning-to-Rank module, run the following code

`python calculate_metrics.py -m hydra/launcher=submitit_slurm +experiment=lambdaloss_ranknet_nc_k_ms-exp`

You'll need a json file with the folllowing structure

```json
{
  "train_models": ["0-hero__matter-0.2-7b-dpo", ...],
  "test_models": ["01-ai__yi-9b-200k", ...],
  "split_id": ["name_of_your_split"]
}
```

The config should have the following structure

```yaml
# @package _global_
hydra:
  sweeper:
    params:
      +current_step: "ltr" 
      +log_filename: "lambdaloss_ranknet_nc" # log file name

      # paths
      +preprocessing_path: "/standard/hartvigsen_lab/marco_g/projects/bench_align/experiments/synthetic_preferences"
      +base_inputs_path: "/standard/hartvigsen_lab/marco_g/projects/bench_align/base_inputs"
      +experiment_benchmarks_path: "/standard/hartvigsen_lab/marco_g/projects/bench_align/base_inputs/experiment_benchmarks_json/benchmarks_armo-helpsteer-helpfulness.json"
      
      +custom_target: true

      # holdout models parameters
      +type_of_holdout: "custom"
      +ranknet_type: "linear_biases"

      # parameters
      +grid_search: true
      +lr: 0.0001 # 0.00001, 0.0001, 0.001, 0.01, 1
      +margin: 0 #, 0.05 #, 0.1, 1
      +weight_decay: 0 #, 0.0001
      +epochs: 100 # 20000
      +load_hyp_from_file: false
      +use_custom_qs_path: false

      # sampling parameters
      +model_name_column: "model_name"
      +tie_policy: "strict"
      
      # custom split parameters
      +use_custom_split: true
      +custom_split_folder_path: "/home/sgw3fy/jobs/lm_alignment_jobs/bench_align/shortcut_standard/base_inputs/model_size_exp_splits"
      +custom_split_file_name: ms_exp-i0_30b_70b.json

      # ablations
      +cleaning_protocol: no_cleaning
      +use_cval: false # use best sampled questions from cv subsampling
      +run_ranknet: true

      # logging
      +wandb_logging: true
      +wandb_project_name: "ltr_ms_exp_armo-helpsteer-helpfulness-exp-rel-20"

      # experiment prefix
      +add_experiment_prefix: true
      +experiment_prefix: "armo-"

      # lambdaloss
      +use_lambdaloss: true
      +lambdaloss_scheme: rankNet_scheme
      +max_relevance_grade: 20

      # validation
      +validation_run: false
```

# Replication

To replicate our results, use the config files from `config` and the splits from `splits`