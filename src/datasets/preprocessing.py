import json, logging
import pandas as pd
import numpy as np
import os, sys, re, glob
import random
from scipy.stats import pointbiserialr
from sklearn.model_selection import train_test_split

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
    Merge all benchmark CSVs into one df with rows as models and columns as items like 'mmlu_chemistry_1'.
    Only keeps models present in every benchmark.
    """

    files = glob.glob(os.path.join(basepath, "*.csv"))
    dfs = []
    benchmark_names = []

    for f in files:
        benchmark = re.sub(r"\.csv$", "", os.path.basename(f))
        df = pd.read_csv(f)
        df = df.pivot_table(index="source", columns="item", values="correct", aggfunc="first")
        df.columns = [f"{benchmark}_{c}" for c in df.columns]
        dfs.append(df)
        benchmark_names.append(benchmark)

    # merge all on common models only
    all_models = set.union(*(set(df.index) for df in dfs))
    common_models = set.intersection(*(set(df.index) for df in dfs))
    merged = pd.concat([df.loc[list(common_models)] for df in dfs], axis=1)

    logging.info(f"Merged {len(files)} benchmarks, \nModels in total: {len(all_models)}, remaining in all benchmarks: {len(common_models)}")
    return merged

def obtain_benchmark_dict(benchmark_dict_path, benchmark_stats_df, benchmark_col_suffix="_num_questions", updated_benchmark_prefix="sb_"):
    """
    Obtains benchmark dict from path or creates it if not exists
    """

    if os.path.exists(os.path.join(benchmark_dict_path, "updated_benchmark_names.json")):
        logging.info(f"loading existing benchmark dict from {benchmark_dict_path}")
        with open(os.path.join(benchmark_dict_path, "updated_benchmark_names.json"), "r") as f:
            benchmark_dict = json.load(f)
        logging.info(f"loaded existing benchmark dict with {len(benchmark_dict)} entries")
        
    else:
        logging.info(f"obtaining benchmark dict and saving to {benchmark_dict_path}")
        suffix_cols = [col for col in benchmark_stats_df.columns if col.endswith(benchmark_col_suffix)]
        unique_names = list(set([col.replace(benchmark_col_suffix, "") for col in suffix_cols]))
        benchmark_dict = {name: f"{updated_benchmark_prefix}{i}" for i, name in enumerate(unique_names)}

        # save benchmark dict
        with open(os.path.join(benchmark_dict_path, "updated_benchmark_names.json"), "w") as f:
            json.dump(benchmark_dict, f)
        
        logging.info(f"saved benchmark dict")

    return benchmark_dict

def merge_benchmarks_w_target(benchmark_stats_df, target_benchmark_name, candidate_benchmarks_list, config):
    """
    Cleans benchmark stats df by removing noisy samples
    """

    if config.custom_target_path:
        # NOTE: removal of zero accuracy samples is not done for custom target as we might only have the ranking
        custom_target_path = config.custom_target_path
        model_name_column = config.model_name_column
        
        # renaming model_name col if different than `model_name_column`
        logging.info(f"cols before rename: {benchmark_stats_df.columns.tolist()}")
        if model_name_column not in benchmark_stats_df.columns:
            benchmark_stats_df.rename(columns={"source": model_name_column}, inplace=True)
            logging.info(f"renamed benchmark stats df model_name column to {model_name_column}")
            logging.info(f"cols after rename: {benchmark_stats_df.columns.tolist()}")
        
        logging.info(f"cols post if rename: {benchmark_stats_df.columns.tolist()}")

        initial_num_models = benchmark_stats_df[model_name_column].nunique()
        type_of_holdout = config.type_of_holdout

        # merging custom target column
        custom_target_df = pd.read_excel(custom_target_path)

        # renaming model_name col if different than `model_name_column`
        if model_name_column not in custom_target_df.columns:
            custom_target_df.rename(columns={"source": model_name_column}, inplace=True)
            logging.info(f"renamed custom target df model_name column to {model_name_column}")

        custom_target_df[model_name_column] = custom_target_df[model_name_column].apply(lambda x: x.replace("/", "__").lower().strip())
        benchmark_stats_df[model_name_column] = benchmark_stats_df[model_name_column].apply(lambda x: x.replace("/", "__").lower().strip())
        logging.info(f"loaded custom target df from {custom_target_path} with shape {custom_target_df.shape}, columns: {custom_target_df.columns.tolist()}")
        logging.info(f"benchmark_stats_df first model names: {benchmark_stats_df[model_name_column].unique().tolist()[:5]}")
        logging.info(f"custom_target_df first model names: {custom_target_df[model_name_column].unique().tolist()[:5]}")
        if type_of_holdout == "custom":
            benchmark_stats_df = benchmark_stats_df.merge(custom_target_df[[model_name_column, target_benchmark_name, "custom_holdout"]], on=model_name_column, how="inner")
        else:
            custom_target_df.rename(columns={"source": model_name_column}, inplace=True)
            benchmark_stats_df = benchmark_stats_df.merge(custom_target_df[[model_name_column, target_benchmark_name]], on=model_name_column, how="inner")

        final_num_models = benchmark_stats_df[model_name_column].nunique()
        logging.info(f"merged custom target column {target_benchmark_name} to benchmark_stats_df, initial num models: {initial_num_models}, final num models: {final_num_models}")

    else:
        logging.info(f"shape of benchmark_stats_df before benchmark filtering: {benchmark_stats_df.shape}")
        
        # fixing mmlu column name if exists
        updated_candidate_benchmarks_list = []
        updated_target_benchmark_name = target_benchmark_name
        for current_benchmark_key in candidate_benchmarks_list:
            updated_benchmark_key = current_benchmark_key
            if "mmlu_pro" in updated_benchmark_key:
                splitted_bench = current_benchmark_key.split("mmlu_pro")
                updated_benchmark_key = "mmlu_pro_" + splitted_bench[0][:-1]
            updated_benchmark_key = updated_benchmark_key.replace(" " , "_")
            updated_candidate_benchmarks_list.append(updated_benchmark_key)

        if "mmlu_pro" in target_benchmark_name:
            splitted_bench = target_benchmark_name.split("mmlu_pro")
            updated_target_benchmark_name = "mmlu_pro_" + splitted_bench[0][:-1]
            updated_target_benchmark_name = updated_target_benchmark_name.replace(" " , "_")

        logging.info(f"updated_candidate_benchmarks_list: {updated_candidate_benchmarks_list}, updated_target_benchmark_name: {updated_target_benchmark_name}")

        keep_cols = [c for c in benchmark_stats_df.columns if any(b in c for b in updated_candidate_benchmarks_list) or updated_target_benchmark_name in c]
        benchmark_stats_df = benchmark_stats_df[keep_cols]
        logging.info(f"shape of benchmark_stats_df after benchmark filtering: {benchmark_stats_df.shape}")

    return benchmark_stats_df

def stack_all_benchmarks(config):
    """
    Stacks all benchmarks from metabench cleaned data into a single dataframe
    """
    
    input_folder = config.input_folder 
    experiment_folder = config.experiment_folder
    if config.cleaning_protocol == "no_cleaning":
        suffix = "nc"
    else:
        raise ValueError(f"unknown cleaning protocol {config.cleaning_protocol} specified in config")

    preprocessing_folder = os.path.join(experiment_folder, f"preprocessing_{suffix}")
    os.makedirs(preprocessing_folder, exist_ok=True)
    csv_files = glob.glob(os.path.join(input_folder, "*.csv"))
    
    merged_files_path = os.path.join(preprocessing_folder, "benchmarks_merged.csv")
    if not os.path.exists(merged_files_path):
        logging.info(f"config.exclude_patterns_candidates_str: {config.exclude_patterns_candidates_str}")
        for file in csv_files:
            if config.exclude_patterns_candidates_str in file.lower():
                logging.info(f"excluding file {file}")
                continue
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

#### pipeline functions ####

def create_experiment_benchmarks_pipeline(config):
    """
    Creates experiment benchmarks json file specifying candidate and target benchmarks
    """

    target_benchmark = config.target_benchmark # name of target benchmark if not custom, else column name with target benchmark scores/rank
    
    experiment_benchmarks_path = config.experiment_benchmarks_path
    updated_benchmark_prefix = config.updated_benchmark_prefix # e.g. "sb_"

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
    
    # obtain benchmark dict of updated names
    logging.info(f"creating benchmark dict of updated names")
    benchmark_dict = obtain_benchmark_dict(experiment_benchmarks_path, benchmark_stats_df,
                                        updated_benchmark_prefix=updated_benchmark_prefix)


def preprocessing(config):
    """
    Preprocess accuracy data from Open LLM leaderboard benchmarks
    """

    cleaning_protocol = config.cleaning_protocol
    if cleaning_protocol == "no_cleaning":
        suffix = "nc"
    else:
        raise ValueError(f"unknown cleaning protocol {cleaning_protocol} specified in config")

    if cleaning_protocol in ["no_cleaning"]:
        # paths
        experiment_benchmarks_path = config.experiment_benchmarks_path

        # load candidate benchmarks list
        with open(experiment_benchmarks_path, "r") as f:
            experiment_benchmarks = json.load(f)
            candidate_benchmarks_list = experiment_benchmarks["candidate_benchmarks"]
            target_benchmark_name = experiment_benchmarks["target_benchmark"]

        # obtain pivoted data for all benchmarks
        merged_df = stack_all_benchmarks(config)
        logging.info(f"loaded merged metabench df with shape {merged_df.shape}")

        # create all/train/holdout datasets w/ target rankings
        benchmark_stats_df = merge_benchmarks_w_target(merged_df, target_benchmark_name, candidate_benchmarks_list, config)
        
        logging.info(f"no cleaning protocol specified, skipping holdout dataset creation")
        preprocessing_folder = os.path.join(config.experiment_folder, f"preprocessing_{suffix}")
        merged_df.to_csv(os.path.join(preprocessing_folder, "target_benchmarks_all.csv"), index=False)

        # fixing mmlu column name if exists
        updated_candidate_benchmarks_list = []
        updated_target_benchmark_name = target_benchmark_name

        ## fixing mmlu in candidate benchmarks
        for current_benchmark_key in candidate_benchmarks_list:
            updated_benchmark_key = current_benchmark_key
            if "mmlu_pro" in updated_benchmark_key:
                splitted_bench = current_benchmark_key.split("mmlu_pro")
                updated_benchmark_key = "mmlu_pro_" + splitted_bench[0][:-1]
            updated_benchmark_key = updated_benchmark_key.replace(" " , "_")
            updated_candidate_benchmarks_list.append(updated_benchmark_key)

        ## fixing mmlu in target benchmark
        if "mmlu_pro" in target_benchmark_name:
            splitted_bench = target_benchmark_name.split("mmlu_pro")
            updated_target_benchmark_name = "mmlu_pro_" + splitted_bench[0][:-1]
            updated_target_benchmark_name = updated_target_benchmark_name.replace(" " , "_")

        # aggregate target score
        target_cols = [c for c in benchmark_stats_df.columns if updated_target_benchmark_name in c]
        candidate_cols = [c for c in benchmark_stats_df.columns if any(b in c.lower() for b in updated_candidate_benchmarks_list)]
        merged_df["target_score"] = merged_df[target_cols].mean(axis=1)
        merged_df["rank"] = merged_df["target_score"].rank(ascending=False, method="dense")
        
        # renaming model_name col if different than `model_name_column`
        merged_df.rename(columns={"source": config.model_name_column}, inplace=True)
        merged_df[config.model_name_column] = merged_df[config.model_name_column].apply(lambda x: x.replace("/", "__").lower())

        # save target benchmark df
        merged_df = merged_df[[config.model_name_column] + candidate_cols + ["rank"]]
        logging.info(f"final no cleaning merged df shape: {merged_df.shape}")

        # storing features
        features_folder = os.path.join(config.experiment_folder, f"features_{suffix}")
        os.makedirs(features_folder, exist_ok=True)
        merged_df.to_pickle(os.path.join(features_folder, "full_q_level.pkl"))

    else:
        raise ValueError(f"unknown cleaning protocol {config.cleaning_protocol} specified in config")

if __name__ == "__main__":
    print("Functions for preprocessing accuracy data from Open LLM leaderboard benchmarks")