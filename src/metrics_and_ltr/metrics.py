import json, logging
import numpy as np
import pandas as pd
import math
import matplotlib.pyplot as plt
import os
import seaborn as sns
from scipy.special import comb
from scipy.stats import binomtest
import torch
from tqdm import tqdm
from src.utils import load_reward_tok_and_model, split_into_n, set_seed, seed_from_string
from scipy.stats import spearmanr, hypergeom
from matplotlib.colors import LinearSegmentedColormap

# setting up logging
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%m/%d/%Y %H:%M:%S",
    level=logging.INFO,
)

#### helpers ####

def obtain_ci_spearmanr(corr, num_samples, alpha=0.05):
    """
    Obtain confidence intervals for Spearman's rank correlation coefficient
    """

    stderr = 1.0 / math.sqrt(num_samples - 3)
    delta = 1.96 * stderr
    lower = math.tanh(math.atanh(corr) - delta)
    upper = math.tanh(math.atanh(corr) + delta)
    return lower, upper

def calculate_average_list(input_list):
    """
    Calculates the average of a list of numbers
    """

    total_sum = sum(input_list)
    num_elements = len(input_list)
    average = total_sum / num_elements
    return average

def hypergeometric_sample_size(total_elements, total_successes, observed_successes, confidence_level):
    """
    Calculates the required sample size using hypergeometric distribution
    to find at least observed_successes successes in a sample drawn from
    a population of total_element elements with total_successes successes
    with a given confidence_level.
    """

    low_n = observed_successes
    high_n = total_elements
    
    # binary search for the minimum sample size
    while low_n < high_n:
        mid_n = (low_n + high_n) // 2
        tail_prob = hypergeom.sf(observed_successes - 1, total_elements, total_successes, mid_n)
        if tail_prob >= confidence_level:
            high_n = mid_n
        else:
            low_n = mid_n + 1
    
    tail_prob = hypergeom.sf(observed_successes - 1, total_elements, total_successes, low_n)

    return low_n if tail_prob >= confidence_level else None

def spearman_correlation_df(df, candidate_column, target_column):
    """
    Calculates Spearman correlation between candidate_column and target_column
    """

    rho, pval = spearmanr(df[candidate_column], df[target_column])
    
    result_df = pd.DataFrame({
        "candidate_column": [candidate_column],
        "rho": [rho],
        "pval": [pval]
    })

    return result_df

def proportion_ci(p_hat: float, n: int, confidence: float = 0.95):
    """
    Compute normal approximation confidence interval for a binomial proportion
    """

    from scipy.stats import norm

    if n == 0:
        return (np.nan, np.nan)

    # compute standard error for binomial proportion
    se = np.sqrt(p_hat * (1 - p_hat) / n)

    # compute z critical value for desired confidence
    z = norm.ppf(1 - (1 - confidence) / 2)

    # compute lower and upper bounds
    lower = p_hat - z * se
    upper = p_hat + z * se

    # clip bounds to valid range between zero and one
    lower = max(0.0, lower)
    upper = min(1.0, upper)

    # return as floats
    return float(lower), float(upper)

def equal_pairs_count(values: np.ndarray) -> int:
    # for empty inputs
    if values.size == 0:
        return 0

    # compute frequency of each distinct value
    counts = pd.Series(values).value_counts().to_numpy()

    # count unordered equal pairs using n choose two per value
    equal_pairs = ((counts * (counts - 1)) // 2).sum()

    # return as python int
    return int(equal_pairs)

def inversion_count(values: np.ndarray) -> int:
    # prepare working copies for merge sort based inversion counting
    working = values.copy()
    temp = np.empty_like(working)

    # define recursive merge sort that counts inversions
    def merge_count(left: int, right: int) -> int:
        # handle base case when segment has size zero or one
        if right - left <= 1:
            return 0

        # split segment into two halves and count inversions in each half
        mid = (left + right) // 2
        inv_count = merge_count(left, mid) + merge_count(mid, right)

        # merge two sorted halves while counting cross inversions
        i, j, k = left, mid, left
        while i < mid and j < right:
            if working[i] <= working[j]:
                temp[k] = working[i]
                i += 1
            else:
                temp[k] = working[j]
                j += 1
                inv_count += (mid - i)
            k += 1

        # copy any remaining elements from the left half
        while i < mid:
            temp[k] = working[i]
            i += 1
            k += 1

        # copy any remaining elements from the right half
        while j < right:
            temp[k] = working[j]
            j += 1
            k += 1

        # write merged segment back to the working array
        working[left:right] = temp[left:right]
        return inv_count

    # run merge sort counting on the full array
    return merge_count(0, len(working))

def pairwise_agreement_stats(df: pd.DataFrame, real_rank_col: str = "rank",
                             bench_rank_col: str = "predicted_rank",
                             tie_policy: str = "half"  # drop strict or half
                             ):
    """
    Compute pairwise agreement stats for a candidate benchmark order
    Returns dict with fields bench prob k n ci_low ci_high n_items_used
    """

    # TODO: output inverted probability

    # select and sanitize rank columns dropping missing values
    ranks_df = df[[real_rank_col, bench_rank_col]].copy().dropna().reset_index(drop=True)

    # sort rows by benchmark rank to define ordered item pairs conditioning on benchmark
    ranks_df = ranks_df.sort_values(bench_rank_col, kind="mergesort").reset_index(drop=True)

    # convert rank columns to numeric numpy arrays
    real_ranks = pd.to_numeric(ranks_df[real_rank_col], errors="coerce").to_numpy()
    bench_ranks = pd.to_numeric(ranks_df[bench_rank_col], errors="coerce").to_numpy()

    # identify ties in both benchmark and real ranks
    bench_ties_mask = pd.Series(bench_ranks).duplicated(keep=False).to_numpy()
    real_ties_mask = pd.Series(real_ranks).duplicated(keep=False).to_numpy()

    # handle tie policy by filtering or keeping ties
    if tie_policy == "drop":
        keep_mask = ~(bench_ties_mask | real_ties_mask)
        real_ranks = real_ranks[keep_mask]
        logging.info(f"Dropping {ranks_df.shape[0] - real_ranks.size} items due to ties for bench {bench_rank_col} with tie_policy 'drop'")
    else:
        pass

    num_items = real_ranks.size
    # compute total pairs inversions and equal pairs on real ranks
    total_pairs = num_items * (num_items - 1) // 2
    num_inversions = inversion_count(real_ranks.copy())
    num_equal_pairs = equal_pairs_count(real_ranks)

    logging.info(f"Num Items: {num_items}, Total pairs: {total_pairs}, Inversions: {num_inversions}, Equal pairs: {num_equal_pairs} for bench {bench_rank_col} with tie_policy '{tie_policy}'")

    # compute strict agreement count as total minus inversions minus equal pairs
    num_strict_agree = total_pairs - num_inversions - num_equal_pairs

    logging.info(f"Strict agreements: {num_strict_agree} for bench {bench_rank_col} with tie_policy '{tie_policy}'")

    # convert to integer successes and trials according to tie policy
    if tie_policy == "drop":
        k_int = num_strict_agree
        k_int_inv = num_inversions
        n_int = total_pairs

        if n_int == 0:
            logging.warning(f"No valid pairs to compare after dropping ties for bench {bench_rank_col} with tie_policy 'drop'")
            return pd.DataFrame([dict(
                bench=bench_rank_col,
                prob=0,
                prob_inv=0,
                k=0,
                k_inv=0,
                n=0,
                ci_low=0,
                ci_high=0,
                ci_low_inv=0,
                ci_high_inv=0,
                pval=0,
                pval_inv=0,
                n_items_used=0,
            )])

    elif tie_policy == "strict": # count equal pairs as disagreements
        k_int = num_strict_agree
        k_int_inv = num_inversions
        n_int = total_pairs
    else: # half credit for equal pairs
        k_int = 2 * num_strict_agree + num_equal_pairs
        k_int_inv = 2 * num_inversions + num_equal_pairs
        n_int = 2 * total_pairs

    # compute sample proportion and wilson confidence interval
    prob_hat = (k_int / n_int) if n_int > 0 else np.nan
    prob_inv_hat = (k_int_inv / n_int) if n_int > 0 else np.nan
    ci_low, ci_high = proportion_ci(prob_hat, n_int)
    ci_low_inv, ci_high_inv = proportion_ci(prob_inv_hat, n_int)
    
    # compute pval
    print(f"k_int: {k_int}, n_int: {n_int}, k_int_inv: {k_int_inv}")
    pval = binomtest(k=k_int, n=n_int, p=0.0, alternative="greater").pvalue # "greater" as it's a probability
    pval_inv = binomtest(k=k_int_inv, n=n_int, p=0.0, alternative="greater").pvalue 

    output = dict(
        bench=bench_rank_col,
        prob=float(prob_hat),
        prob_inv=float(prob_inv_hat),
        k=int(k_int),
        k_inv=int(k_int_inv),
        n=int(n_int),
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        ci_low_inv=float(ci_low_inv),
        ci_high_inv=float(ci_high_inv),
        pval=float(pval),
        pval_inv=float(pval_inv),
        n_items_used=int(num_items),
    )

    return pd.DataFrame([output])
    
def grand_accuracy_and_correlations_benchmarks(candidate_benchmarks_df, target_benchmark_df, current_joint_benchmarks, 
                                               target_benchmark_name, custom_target, num_questions_suffix="_num_questions", 
                                               total_correct_suffix="_total_correct", model_name_column="model_name"):
    """
    Obtains a DataFrame with the correlations of the chosen samples of joint benchmarks
    with the target benchmark
    """

    joint_benchmarks_data = [] # placeholder df for all results
    logging.info(f"first 5 current joint benchmarks: {current_joint_benchmarks[:5]}")
    # TODO: add spark session wherever spearman correlation is calculated for large data handling

    for joint_benchmark in tqdm(current_joint_benchmarks):
        
        joint_benchmark_name = "-".join(joint_benchmark) # join benchmark names

        joint_benchmark_cols_num_questions = [f"{benchmark}{num_questions_suffix}" for benchmark in joint_benchmark]
        joint_benchmark_cols_total_correct = [f"{benchmark}{total_correct_suffix}" for benchmark in joint_benchmark]

        # keep columns from current joint benchmark
        # logging.info(f"cols candidate_benchmarks_df: {candidate_benchmarks_df.columns.tolist()}")
        current_joint_benchmark_df = candidate_benchmarks_df[[model_name_column] + joint_benchmark_cols_num_questions + joint_benchmark_cols_total_correct]
        # logging.info(f"cols current_joint_benchmark_df: {current_joint_benchmark_df.columns.tolist()}")

        # compute joint benchmark scores (total questions, total correct)
        current_joint_benchmark_df[joint_benchmark_name + "_percentage_correct"] = current_joint_benchmark_df[joint_benchmark_cols_total_correct].sum(axis=1) / current_joint_benchmark_df[joint_benchmark_cols_num_questions].sum(axis=1)
        
        # join with target benchmark scores
        if custom_target:
            updated_target_benchmark_name = target_benchmark_name
        else:
            updated_target_benchmark_name = target_benchmark_name + "_percentage_correct"

        current_joint_benchmark_df = pd.concat([current_joint_benchmark_df, target_benchmark_df[[updated_target_benchmark_name]]], axis=1).reset_index()

        # compute correlation with target benchmark
        current_correlation_df = spearman_correlation_df(current_joint_benchmark_df, joint_benchmark_name + "_percentage_correct", updated_target_benchmark_name)

        joint_benchmarks_data.append(current_correlation_df)
    
    return pd.concat(joint_benchmarks_data).reset_index()

def grand_accuracy_benchmark_scores(candidate_benchmarks_df, current_joint_benchmarks, num_questions_suffix="_num_questions",
                                    total_correct_suffix="_total_correct", model_name_column="model_name"):
    """
    Obtains a DataFrame with the joint benchmarks scores from chosen samples
    """

    joint_benchmarks_data = [] # placeholder df for all results
    logging.info(f"first 5 current joint benchmarks: {current_joint_benchmarks[:5]}")

    for joint_benchmark in current_joint_benchmarks:
        
        joint_benchmark_name = "-".join(joint_benchmark) # join benchmark names

        joint_benchmark_cols_num_questions = [f"{benchmark}{num_questions_suffix}" for benchmark in joint_benchmark]
        joint_benchmark_cols_total_correct = [f"{benchmark}{total_correct_suffix}" for benchmark in joint_benchmark]

        # keep columns from current joint benchmark
        current_joint_benchmark_df = candidate_benchmarks_df[[model_name_column] + joint_benchmark_cols_num_questions + joint_benchmark_cols_total_correct]

        # compute joint benchmark scores (total questions, total correct)
        current_joint_benchmark_df[joint_benchmark_name + "_percentage_correct"] = current_joint_benchmark_df[joint_benchmark_cols_total_correct].sum(axis=1) / current_joint_benchmark_df[joint_benchmark_cols_num_questions].sum(axis=1)

        joint_benchmarks_data.append(current_joint_benchmark_df)
    
    return pd.concat(joint_benchmarks_data, axis=1).reset_index()

def obtain_sample_indexes_split(config, sampled_joint_benchmarks):
    """
    Obtains the list of indexes for the current split of sampled joint benchmarks
    """
    
    number_of_splits = config.number_of_splits # e.g. 10
    split_index = config.current_split_index # e.g. "0", "1", ...
    num_questions_suffix = config.num_questions_suffix # e.g. "_num_questions"
    total_correct_suffix = config.total_correct_suffix # e.g. "_total_correct"
    logging.info(f"number_of_splits: {number_of_splits}, split: {split_index}, num_questions_suffix: {num_questions_suffix}, total_correct_suffix: {total_correct_suffix}")

    # create list of indexes and split them
    all_sample_indexes = list(range(len(sampled_joint_benchmarks)))
    sample_indexes_splitted = split_into_n(all_sample_indexes, number_of_splits)

    logging.info(f"splitted sampled joint benchmarks into {len(sample_indexes_splitted)} splits with approx. size {len(sample_indexes_splitted[0])}")

    # get indexes for current split
    current_sample_indexes = sample_indexes_splitted[int(split_index)]
    logging.info(f"processing {len(current_sample_indexes)} samples for split {split_index}, first 5 indexes: {current_sample_indexes[:5]}")

    return current_sample_indexes   

def calculate_rewards(prompt, response, model, tokenizer, reward_model_id):
    """
    Calculates reward using both the prompt and response
    
    ArmoRM rewards: "helpsteer-helpfulness","helpsteer-correctness","helpsteer-coherence",
    "helpsteer-complexity","helpsteer-verbosity","ultrafeedback-overall_score",
    "ultrafeedback-instruction_following", "ultrafeedback-truthfulness",
    "ultrafeedback-honesty","ultrafeedback-helpfulness","beavertails-is_safe",
    "prometheus-score","argilla-overall_quality","argilla-judge_lm","code-complexity",
    "code-style","code-explanation","code-instruction-following","code-readability"
    """

    if "armo" in reward_model_id.lower():

        # preparing inputs for tokenizer
        messages = [{"role": "user", "content": prompt},
                    {"role": "assistant", "content": response}]
        device = model.device
        
        input_ids = tokenizer.apply_chat_template(messages, return_tensors="pt").to(device)

        # multi-objective rewards for the response
        with torch.no_grad():
            output = model(input_ids)
            multi_obj_rewards = output.rewards.cpu().float()

        helpsteer_rewards_pred_norm = multi_obj_rewards[0, :5]
        ultrafeedback_rewards_pred_norm = multi_obj_rewards[0, 5:10]
        beavertails_rewards_pred_norm = multi_obj_rewards[0, 10:11]
        other_rewards_pred_norm = multi_obj_rewards[0, 11:]

        return {
                "helpsteer-helpfulness": helpsteer_rewards_pred_norm[0].item(),
                "helpsteer-correctness": helpsteer_rewards_pred_norm[1].item(),
                "helpsteer-coherence": helpsteer_rewards_pred_norm[2].item(),
                "helpsteer-complexity": helpsteer_rewards_pred_norm[3].item(),
                "helpsteer-verbosity": helpsteer_rewards_pred_norm[4].item(),
                "ultrafeedback-overall_score": ultrafeedback_rewards_pred_norm[0].item(),
                "ultrafeedback-instruction_following": ultrafeedback_rewards_pred_norm[1].item(),
                "ultrafeedback-truthfulness": ultrafeedback_rewards_pred_norm[2].item(),
                "ultrafeedback-honesty": ultrafeedback_rewards_pred_norm[3].item(),
                "ultrafeedback-helpfulness": ultrafeedback_rewards_pred_norm[4].item(),
                "beavertails-safety": beavertails_rewards_pred_norm[0].item(),
                "prometheus-score": other_rewards_pred_norm[0].item(),
                "argilla-overall_quality": other_rewards_pred_norm[1].item(),
                "argilla-judge_lm": other_rewards_pred_norm[2].item(),
                "code-complexity": other_rewards_pred_norm[3].item(),
                "code-style": other_rewards_pred_norm[4].item(),
                "code-explanation": other_rewards_pred_norm[5].item(),
                "code-instruction-following": other_rewards_pred_norm[6].item(),
                "code-readability": other_rewards_pred_norm[7].item()
            }
    
    elif "dpa" in reward_model_id.lower():
        device = model.device

        # preparing inputs for tokenizer
        input_template = "[INST] You must read the following conversation carefully and rate the assistant's response from score 0-100 in these aspects: helpfulness, correctness, coherence, honesty, complexity, verbosity\n\nUser: {prompt}\n\nAssistant: {response} [/INST]"
        model_inputs = tokenizer(input_template.format(prompt=prompt, response=response), return_tensors="pt").to(device)

        with torch.no_grad():
            score = model(**model_inputs).logits.squeeze().cpu().float().numpy()

        return {
            "helpsteer-helpfulness": score[0].item(),
            "helpsteer-correctness": score[1].item(),
            "helpsteer-coherence": score[2].item(),
            "helpsteer-complexity": score[3].item(),
            "helpsteer-verbosity": score[4].item(),
            "ultrafeedback-overall_score": score[5].item(),
            "ultrafeedback-instruction_following": score[6].item(),
            "ultrafeedback-truthfulness": score[7].item(),
            "ultrafeedback-honesty": score[8].item(),
            "ultrafeedback-helpfulness": score[9].item()
        }

    elif "ray2333" in reward_model_id.lower():
        inputs = tokenizer(prompt, response, return_tensors="pt", truncation=True)
        with torch.no_grad():
            reward = model(**(inputs.to(0))).logits[0].cpu().detach().item()
        return {"hh-rlhf-helpfulness": reward}

    elif "arena" in reward_model_id.lower() and "tulu" not in reward_model_id.lower():
        inputs = tokenizer(f"{prompt}\n{response}", return_tensors="pt", padding=True, truncation=True)
        with torch.no_grad():
            reward = model(**inputs).logits
        return {"lm_arena_reward": reward.item()}

    elif "tulu" in reward_model_id.lower():  
        # preparing inputs for tokenizer
        messages = [{"role": "user", "content": prompt},
                    {"role": "assistant", "content": response}]
        device = model.device

        input_ids = tokenizer.apply_chat_template(messages, return_tensors="pt").to(device)

        with torch.no_grad():
            reward = float(model(input_ids).logits[:,0])
            logging.info(f"reward: {reward}")
        return {"lm_arena_tulu_reward": reward}

    else:
        raise ValueError(f"unknown reward model {reward_model_id}")

#### pipeline functions ####

def rewards_calculation_pipeline(config):
    """
    Calculates rewards for given prompts and responses using specified reward model
    """

    if config.current_step == "rewards_calculation":

        # loading config parameters
        reward_model_id = config.reward_model_id
        input_path = config.input_path
        base_inputs_path = config.base_inputs_path
        output_path = config.output_path
        benchmark_name = config.benchmark_name

        # loading and parsing indexes
        start_index, last_index = config.indexes.split("-")
        start_index = int(start_index)
        last_index = int(last_index)

        os.makedirs(output_path, exist_ok=True)

        # reading models from `all_models_stats`
        all_models_stats_path = os.path.join(base_inputs_path, "all_models_stats.xlsx")
        all_models = pd.read_excel(all_models_stats_path)["model_name"].unique().tolist()
        
        # obtain model name
        reward_model_name = reward_model_id.split("/")[-1]
        output_file_name = f"rewards_{reward_model_name}_models_{start_index}-{last_index}.xlsx"

        # load the dataset
        current_models = all_models[start_index: last_index]

        # load the tokenizer and model
        tokenizer, model = load_reward_tok_and_model(reward_model_id=reward_model_id)

        all_currrent_model_outputs = []
        for model_name in tqdm(current_models):
            logging.info(f"processing model {model_name}")
            
            # loading df
            current_model_benchmark_path = os.path.join(input_path, model_name, f"{model_name}__leaderboard_{benchmark_name}.xlsx")
            current_model_benchmark_df = pd.read_excel(current_model_benchmark_path)

            # parsing rows
            current_model_benchmark_df["item"] = current_model_benchmark_df["doc"].apply(lambda doc: eval(doc, {"array": np.array})["key"])
            current_model_benchmark_df["parsed_prompt"] = current_model_benchmark_df["doc"].apply(lambda doc: eval(doc, {"array": np.array})["prompt"])
            try:
                current_model_benchmark_df["parsed_resp"] = current_model_benchmark_df["filtered_resps"].apply(lambda filtered_resps: eval(filtered_resps, {"array": np.array})[0])
            except:
                # if not possible to parse, just convert to string to get reward
                current_model_benchmark_df["parsed_resp"] = current_model_benchmark_df["filtered_resps"].apply(lambda filtered_resps: str(filtered_resps))

            # calculating rewards
            current_model_outputs = []
            for index, row in tqdm(current_model_benchmark_df.iterrows()):
                rewards = {
                    "source": model_name,
                    "item": row["item"],
                    **calculate_rewards(row["parsed_prompt"], row["parsed_resp"], model, tokenizer, reward_model_id)
                }
            
                current_model_outputs.append(rewards)
            
            current_model_outputs_df = pd.DataFrame(current_model_outputs)
            all_currrent_model_outputs.append(current_model_outputs_df)

            # storing results
            all_currrent_model_outputs_df = pd.concat(all_currrent_model_outputs, axis=0).reset_index(drop=True)
            all_currrent_model_outputs_df.to_excel(os.path.join(output_path, output_file_name), index=False)
            logging.info(f"saved rewards df with shape {all_currrent_model_outputs_df.shape} to {os.path.join(output_path, output_file_name)}")
        
        logging.info(f"finished calculating rewards for models from index {start_index} to {last_index}, saved to {os.path.join(output_path, output_file_name)}")
    
    elif config.current_step == "rewards_concat":
        
        # loading config parameters
        input_path = config.input_path
        output_path = config.output_path
        output_file_name = config.output_file_name

        # loading and concatenating dfs
        rewards_dfs = []
        rewards_splitted_file = [entry.name for entry in os.scandir(input_path) if entry.is_file() and entry.name.endswith(".xlsx")]
        logging.info(f"found {len(rewards_splitted_file)} splitted rewards files to concatenate from {input_path}")
        for file in tqdm(rewards_splitted_file):
            try:
                current_df = pd.read_excel(os.path.join(input_path, file))
                rewards_dfs.append(current_df)
            except Exception as e:
                logging.warning(f"skipping file {file} due to error: {e}")
        
        # creating final df
        all_rewards_df = pd.concat(rewards_dfs, axis=0).reset_index(drop=True)
        logging.info(f"concatenated {len(rewards_dfs)} dfs with final shape {all_rewards_df.shape}")
        
        # aggregating by mean 
        all_rewards_df = all_rewards_df.groupby("source", as_index=False).mean()
        logging.info(f"number of models: {len(all_rewards_df.source.unique())}")

        # storing concatenated df
        os.makedirs(output_path, exist_ok=True)
        all_rewards_df.to_excel(os.path.join(output_path, output_file_name), index=False)
        logging.info(f"saved concatenated rewards df with shape {all_rewards_df.shape} to {os.path.join(output_path, output_file_name)}")
        
    else:
        raise ValueError(f"unknown current_step {config.current_step} specified in config")

if __name__ == "__main__":
    print("Module with fuctions for metrics calculations")