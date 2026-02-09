import json, logging
import pandas as pd
import numpy as np
import os, sys, re, glob
import random
from functools import reduce

#### helpers ####

def preprocess_benchmarks(config, path):
    cleaning_protocol = config.cleaning_protocol
    if cleaning_protocol == "no_cleaning":
        suffix = "nc"
    else:
        raise ValueError(f"unknown cleaning protocol {cleaning_protocol} specified in config")

    preprocessing_folder = os.path.join(config.experiment_folder, f"preprocessing_{suffix}")
    cleaned_dfs_folder = os.path.join(preprocessing_folder, "cleaned_dfs")
    os.makedirs(cleaned_dfs_folder, exist_ok=True)

    # reading file name
    BM = re.sub(r"\.csv", "", os.path.basename(path))
    logging.info(f"\n=== Processing {BM} ===")

    # load data
    data = pd.read_csv(path)
    
    if cleaning_protocol == "no_cleaning":
        data.to_csv(os.path.join(cleaned_dfs_folder, f"{BM}.csv"), index=False)
        logging.info(f"Saved data to {cleaned_dfs_folder} (not cleaned)")       
    else:
        raise ValueError(f"unknown cleaning protocol {cleaning_protocol} specified in config")

def benchmarks_collect_all(basepath=""):
    """
    Merge all benchmark CSVs into one df with rows as models and columns as items like 'mmlu_chemistry_1'
    Only keeps models present in every benchmark
    Memory efficient: two passes + incremental join
    """

    files = sorted(glob.glob(os.path.join(basepath, "*.csv")))
    if not files:
        raise ValueError(f"no csv files found in {basepath}")

    def norm_name(x):
        return str(x).replace("/", "__").lower().strip()

    # pass 1: compute common_models using only the source column
    common_models = None
    for f in files:
        source_series = pd.read_csv(f, usecols=["source"])["source"].map(norm_name)
        models = set(source_series.unique())
        common_models = models if common_models is None else (common_models & models)
        logging.info(f"models in {os.path.basename(f)}: {len(models)}, common so far: {len(common_models)}")

    if not common_models:
        raise ValueError("no common models across all benchmarks")

    # pass 2: build merged frame incrementally to avoid holding all dfs
    merged = None

    for idx, f in enumerate(files):
        benchmark = re.sub(r"\.csv$", "", os.path.basename(f))

        # read only needed cols
        df = pd.read_csv(f, usecols=["source", "item", "correct"])
        df["model_name"] = df["source"].map(norm_name)
        df = df[df["model_name"].isin(common_models)]

        # drop early to reduce memory
        df = df.drop(columns=["source"])

        # pivot for this benchmark only
        wide = df.pivot_table(
            index="model_name",
            columns="item",
            values="correct",
            aggfunc="first",
        )

        # prefix columns to avoid collisions
        wide.columns = [f"{benchmark}_{c}" for c in wide.columns]

        # compact dtype: correct is typically 0/1/NaN
        # float32 is smaller than float64, and safe for mean/rank later
        wide = wide.astype("float32")

        # incremental join
        if merged is None:
            merged = wide
        else:
            merged = merged.join(wide, how="inner")

        logging.info(
            f"joined {idx+1}/{len(files)}: merged shape {merged.shape}"
        )

        # free temporaries
        del df, wide

    # return with model_name as a column
    merged = merged.reset_index()

    logging.info(
        f"Merged {len(files)} benchmarks, models remaining in all benchmarks: {len(merged)}"
    )
    return merged

def merge_benchmarks_w_target(merged_df, target_benchmark_name, candidate_benchmarks_list, config):
    """
    Cleans benchmark stats df by removing noisy samples

    - When custom target path is active, merges custom target column to benchmark stats df
    - Else, filters benchmark stats df to only candidate and target benchmarks
    """

    custom_target_path = config.custom_target_path
    model_name_column = config.model_name_column
    
    initial_num_models = merged_df[model_name_column].nunique()
    
    # merging custom target column
    custom_target_df = pd.read_excel(custom_target_path)

    # renaming model_name col if different than `model_name_column`
    if model_name_column not in custom_target_df.columns.tolist():
        custom_target_df.rename(columns={"source": model_name_column}, inplace=True)
        logging.info(f"renamed custom target df model_name column to {model_name_column}")

    # standardizing model names
    custom_target_df[model_name_column] = custom_target_df[model_name_column].apply(lambda x: str(x).replace("/", "__").lower().strip())
    # merged_df[model_name_column] = merged_df[model_name_column].apply(lambda x: x.replace("/", "__").lower().strip())
    logging.info(f"loaded custom target df from {custom_target_path} with shape {custom_target_df.shape}, columns: {custom_target_df.columns.tolist()}")
    logging.info(f"merged_df first model names: {merged_df[model_name_column].unique().tolist()[:5]}")
    logging.info(f"custom_target_df first model names: {custom_target_df[model_name_column].unique().tolist()[:5]}")
    
    # merging custom target column
    merged_df = merged_df.merge(custom_target_df[[model_name_column, target_benchmark_name]], on=model_name_column, how="inner")
    final_num_models = merged_df[model_name_column].nunique()
    logging.info(f"merged custom target column {target_benchmark_name} to merged_df, initial num models: {initial_num_models}, final num models: {final_num_models}")

    return merged_df

def stack_all_benchmarks(config, updated_target_benchmark_name, updated_candidate_benchmarks_list):
    """
    Stacks all benchmarks from metabench cleaned data into a single dataframe
    """
    
    input_folder = config.input_folder 
    experiment_folder = config.experiment_folder
    suffix = "".join([item[0] for item in config.cleaning_protocol.split("_")]) # "nc" if "no_cleaning"

    preprocessing_folder = os.path.join(experiment_folder, f"preprocessing_{suffix}")
    os.makedirs(preprocessing_folder, exist_ok=True)
    csv_files = glob.glob(os.path.join(input_folder, "*.csv"))

    # filtering csv files to only those in candidate list + target benchmark
    allowed = {updated_target_benchmark_name, *updated_candidate_benchmarks_list}
    filtered_csv_files = [
        f for f in csv_files
        if os.path.splitext(os.path.basename(f))[0] in allowed
    ]
    logging.info(f"filtered csv files to those in candidate list + target benchmark, num files kept: {len(filtered_csv_files)}, files kept: {filtered_csv_files}")

    merged_files_path = os.path.join(preprocessing_folder, "benchmarks_merged.csv")
    if not os.path.exists(merged_files_path):
        for file in filtered_csv_files:
            preprocess_benchmarks(config, file)
        
        merged_files = benchmarks_collect_all(os.path.join(preprocessing_folder, "cleaned_dfs"))
        merged_files.to_csv(merged_files_path)
        logging.info(f"saved merged file to {merged_files_path}")

        return merged_files
    else:
        logging.info(f"merged file already exists at {merged_files_path}, skipping creation")
        merged_files = pd.read_csv(merged_files_path)
        return merged_files

def create_holdout_datasets(benchmark_stats_df, train_models, holdout_models, target_benchmark_name, config):
    """
    Creates holdout datasets based on config parameters
    """

    experiment_folder = config.experiment_folder
    model_name_column = config.model_name_column
    cleaning_protocol = config.cleaning_protocol

    if cleaning_protocol == "no_cleaning":
        suffix = "nc"
    else:
        raise ValueError(f"unknown cleaning protocol {cleaning_protocol} specified in config")

    preprocessing_folder = os.path.join(config.experiment_folder, f"preprocessing_{suffix}")

    logging.info(f"total benchmark stats df shape: {benchmark_stats_df.shape}")

    logging.info(f"filtering benchmark stats df to only holdout models")
    benchmark_stats_df_holdout = benchmark_stats_df[benchmark_stats_df[model_name_column].isin(holdout_models)]
    logging.info(f"filtered benchmark stats df shape: {benchmark_stats_df_holdout.shape}")
    
    logging.info(f"filtering benchmark stats df to exclude holdout models")
    benchmark_stats_df_train = benchmark_stats_df[benchmark_stats_df[model_name_column].isin(train_models)]
    logging.info(f"filtered benchmark stats df shape: {benchmark_stats_df_train.shape}")

    target_benchmark_cols = [col for col in benchmark_stats_df.columns if target_benchmark_name in col]
    
    # obtaining target benchmark dfs
    target_benchmark_df = benchmark_stats_df[[model_name_column] + target_benchmark_cols]
    target_benchmark_df_holdout = benchmark_stats_df_holdout[[model_name_column] + target_benchmark_cols]
    target_benchmark_df_train = benchmark_stats_df_train[[model_name_column] + target_benchmark_cols]

    if config.type_of_holdout == "percent":
        holdout_str = f"p{str(config.holdout_percent).replace('0.', '')}"
    elif config.type_of_holdout == "top_k":
        holdout_str = f"k{str(config.holdout_top_k).replace('.', '')}"
    else:
        raise ValueError(f"unknown type_of_holdout {config.type_of_holdout} specified in config")

    target_benchmark_df.to_excel(os.path.join(preprocessing_folder, f"target_benchmarks_all.xlsx"), index=False)
    target_benchmark_df_holdout.to_excel(os.path.join(preprocessing_folder, f"target_benchmarks_holdout_{holdout_str}.xlsx"), index=False)
    target_benchmark_df_train.to_excel(os.path.join(preprocessing_folder, f"target_benchmarks_no_holdout_{holdout_str}.xlsx"), index=False)
    logging.info(f"saved target benchmark dfs to {preprocessing_folder}, shape target_benchmark_df: {target_benchmark_df.shape}, target_benchmark_df_holdout: {target_benchmark_df_holdout.shape}, target_benchmark_df_train: {target_benchmark_df_train.shape}")

def create_features_df(merged_df, target_benchmark_name, candidate_benchmarks_list, model_name_column):
    """
    Creates df with features needed for learning-to-rank component
    """

    logging.info(f"target_benchmark_name: {target_benchmark_name}")
    # aggregate target score
    target_cols = [c for c in merged_df.columns if target_benchmark_name in c]
    candidate_cols = [c for c in merged_df.columns if any(b in c.lower() for b in candidate_benchmarks_list)]
    merged_df["accuracy_score"] = merged_df[target_cols].mean(axis=1) # if reward, equal to reward_score (only 1 reward column), else accuracy on benchmark
    merged_df["rank"] = merged_df["accuracy_score"].rank(ascending=False, method="dense")
    
    # renaming model_name col if different than `model_name_column`
    logging.info(f"renaming source column to {model_name_column}, column names before renaming: {merged_df.columns.tolist()}")
    # merged_df = merged_df.rename(columns={"source": model_name_column})
    # logging.info(f"renaming source column to {model_name_column}, column names after renaming: {merged_df.columns.tolist()}")
    merged_df[model_name_column] = merged_df[model_name_column].apply(lambda x: x.replace("/", "__").lower())

    # save target benchmark df
    merged_df = merged_df[[model_name_column] + candidate_cols + ["rank"]]
    logging.info(f"final no cleaning merged df shape: {merged_df.shape}")
    return merged_df

#### pipeline functions ####

def create_experiment_benchmarks_pipeline(config):
    """
    Creates experiment benchmarks json file specifying candidate and target benchmarks
    """

    target_benchmark = config.target_benchmark # name of target benchmark if not custom, else column name with target benchmark scores/rank
    experiment_benchmarks_path = config.experiment_benchmarks_path

    # load benchmark stats df
    benchmark_stats_df = pd.read_excel(os.path.join(experiment_benchmarks_path, "all_models_stats.xlsx"))
    logging.info(f"loading benchmark stats w/ shape {benchmark_stats_df.shape}")

    if not os.path.exists(os.path.join(experiment_benchmarks_path, f"benchmarks_{target_benchmark}.json")):
        # obtaining candidate benchmarks list
        experiment_benchmarks = {"target_benchmark": target_benchmark,
                                 "candidate_benchmarks": []}

        if config.exclude_patterns_candidates_str != "":
            exclude_patterns_candidates = config.exclude_patterns_candidates_str.split("|")
        if config.include_patterns_candidates_str != "":
            include_patterns_candidates = config.include_patterns_candidates_str.split("|")

        for col in benchmark_stats_df.columns:
            if "_num_questions" in col and target_benchmark not in col:
                if config.exclude_patterns_candidates_str != "":
                    if any(pattern in col for pattern in exclude_patterns_candidates):
                        continue
                if config.include_patterns_candidates_str != "":
                    if not any(pattern in col for pattern in include_patterns_candidates):
                        continue
                
                # adding candidate benchmark
                experiment_benchmarks["candidate_benchmarks"].append(col.replace("_num_questions", ""))
        
        # save experiment benchmarks json
        with open(os.path.join(experiment_benchmarks_path, f"benchmarks_{target_benchmark}.json"), "w") as f:
            json.dump(experiment_benchmarks, f)
    else:
        logging.info(f"experiment benchmarks json for target benchmark {target_benchmark} already exists at {experiment_benchmarks_path}, skipping creation")
        pass
        

def preprocessing(config):
    """
    Preprocess accuracy data from Open LLM leaderboard benchmarks
    """

    cleaning_protocol = config.cleaning_protocol
    suffix = "".join([item[0] for item in cleaning_protocol.split("_")]) # "nc" if "no_cleaning"
    if cleaning_protocol in ["no_cleaning"]:
        # paths
        experiment_benchmarks_path = config.experiment_benchmarks_path

        # load benchmarks list
        with open(experiment_benchmarks_path, "r") as f:
            experiment_benchmarks = json.load(f)
            candidate_benchmarks_list = experiment_benchmarks["candidate_benchmarks"]
            target_benchmark_name = experiment_benchmarks["target_benchmark"]
        
        # standardize candidate benchmark list (mmlu_pro)
        updated_candidate_benchmarks_list = []
        updated_target_benchmark_name = target_benchmark_name
        for current_benchmark_key in candidate_benchmarks_list:
            updated_benchmark_key = current_benchmark_key
            if "mmlu_pro" in updated_benchmark_key:
                splitted_bench = current_benchmark_key.split("mmlu_pro")
                updated_benchmark_key = "mmlu_pro_" + splitted_bench[0][:-1]
            updated_benchmark_key = updated_benchmark_key.replace(" " , "_")
            updated_candidate_benchmarks_list.append(updated_benchmark_key)
        
        # standardize target benchmark name (mmlu_pro)
        if "mmlu_pro" in target_benchmark_name:
            splitted_bench = target_benchmark_name.split("mmlu_pro")
            updated_target_benchmark_name = "mmlu_pro_" + splitted_bench[0][:-1]
            updated_target_benchmark_name = updated_target_benchmark_name.replace(" " , "_")
        else:
            updated_target_benchmark_name = target_benchmark_name

        logging.info(f"updated_candidate_benchmarks_list: {updated_candidate_benchmarks_list}, updated_target_benchmark_name: {updated_target_benchmark_name}")

        # obtain pivoted data for all benchmarks
        merged_df = stack_all_benchmarks(config, updated_target_benchmark_name, updated_candidate_benchmarks_list)

        # merge w/ target
        if config.get("custom_target_path") is not None:
            merged_df = merge_benchmarks_w_target(merged_df, target_benchmark_name, candidate_benchmarks_list, config)

        # obtaining features df
        features_folder = os.path.join(config.experiment_folder, f"features_{suffix}")
        os.makedirs(features_folder, exist_ok=True)
        merged_df = create_features_df(merged_df, updated_target_benchmark_name, updated_candidate_benchmarks_list, config.model_name_column)
        merged_df.to_pickle(os.path.join(features_folder, "full_q_level.pkl"))

    else:
        raise ValueError(f"unknown cleaning protocol {config.cleaning_protocol} specified in config")

if __name__ == "__main__":
    print("Functions for preprocessing accuracy data from Open LLM leaderboard benchmarks")