import json
import os, string, pickle, time
import numpy as np
import hashlib
import pandas as pd
import itertools
import logging, sys, faulthandler, signal, torch
from peft import PeftModel
from pyspark.sql import functions as F_spark
from transformers import (
    LlamaModel,
    LlamaPreTrainedModel,
    PretrainedConfig,
    PreTrainedModel,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig
)

def set_seed(seed: int):
    """
    Seed everything for reproducibility
    """
    
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def setup_logging(log_path: str, level=logging.INFO):
    """
    Sets up the global logging for the scripts being execute
    """
    
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    fmt = "%(asctime)s - %(levelname)s [%(filename)s:%(lineno)d] %(message)s"
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(level)

    fh = logging.FileHandler(log_path, mode="w")
    fh.setFormatter(logging.Formatter(fmt))
    root.addHandler(fh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(logging.Formatter(fmt))
    root.addHandler(sh)

    # uncaught Python exceptions
    def _ex_hook(exc_type, exc, tb):
        root.error("UNCAUGHT EXCEPTION", exc_info=(exc_type, exc, tb))
    sys.excepthook = _ex_hook

    # native crashes
    raw_log = open(log_path, "a", buffering=1)   # line‑buffered, low‑level
    faulthandler.enable(file=raw_log, all_threads=True)

    # optional: manual dump on SIGUSR1
    try:
        faulthandler.register(signal.SIGUSR1, file=fh.stream, all_threads=True)
    except (AttributeError, ValueError):
        # SIGUSR1 may not be available or already in use
        pass

    # optional: log receipt of SIGTERM
    def _term_handler(signum, frame):
        root.error("Received SIGTERM, exiting")
        sys.exit(1)
    signal.signal(signal.SIGTERM, _term_handler)

# def add_aggreg_score(df_spark, question_cols):
#     """
#     Adds an aggregate score column to a Spark DataFrame by summing specified question columns
#     """

#     expr = None
#     for c in question_cols:
#         col_expr = F_spark.col(c)
#         expr = col_expr if expr is None else expr + col_expr
#     return df_spark.withColumn("aggreg_score", expr)

def add_aggreg_score(df_spark, question_cols, chunk_size=50):
    """
    adds an aggregate score column to a spark dataframe by summing specified question columns
    in chunks to avoid very deep expression trees
    """
    df = df_spark
    partial_cols = []

    # step 1: create partial sums over small chunks of columns
    for i in range(0, len(question_cols), chunk_size):
        chunk = question_cols[i:i + chunk_size]
        chunk_expr = None
        for c in chunk:
            col_expr = F_spark.col(c)
            chunk_expr = col_expr if chunk_expr is None else chunk_expr + col_expr

        tmp_name = f"__partial_{i}"
        df = df.withColumn(tmp_name, chunk_expr)
        partial_cols.append(tmp_name)

    # step 2: sum partial columns into final aggreg_score
    final_expr = None
    for c in partial_cols:
        col_expr = F_spark.col(c)
        final_expr = col_expr if final_expr is None else final_expr + col_expr

    df = df.withColumn("aggreg_score", final_expr)

    # drop the temporary partial columns
    df = df.drop(*partial_cols)

    return df

def load_reward_tok_and_model(reward_model_id="RLHFlow/ArmoRM-Llama3-8B-v0.1", 
                       device_map="auto", torch_dtype=torch.float16,
                       model_dir="/scratch/sgw3fy/models/lms"):
    """
    Load the tokenizer and model from the Hugging Face hub or local cache
    for a reward model (ArmoRM)
    """

    if "armo" in reward_model_id.lower() or "dpa" in reward_model_id.lower():
        tokenizer = AutoTokenizer.from_pretrained(reward_model_id, 
                                                use_fast=True, 
                                                truncation=True,
                                                trust_remote_code=True)
        model = AutoModelForSequenceClassification.from_pretrained(reward_model_id, 
                                                                cache_dir=model_dir,
                                                                torch_dtype=torch_dtype,
                                                                trust_remote_code=True).to("cuda")
    
    elif "arena" in reward_model_id.lower() and "tulu" not in reward_model_id.lower():
        tokenizer = AutoTokenizer.from_pretrained("distilroberta-base")
        base_model = AutoModelForSequenceClassification.from_pretrained("distilroberta-base", num_labels=1)
        model = PeftModel.from_pretrained(base_model, reward_model_id)
    
    elif "ray2333" in reward_model_id.lower():
        tokenizer = AutoTokenizer.from_pretrained(reward_model_id)
        model = AutoModelForSequenceClassification.from_pretrained(
                        reward_model_id, num_labels=1, 
                        torch_dtype=torch.bfloat16, device_map=0)

    elif "tulu" in reward_model_id.lower():
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype="bfloat16",   # or torch.float16 if bfloat16 not available
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )

        tokenizer = AutoTokenizer.from_pretrained(reward_model_id)
        model = AutoModelForSequenceClassification.from_pretrained(reward_model_id,
                                use_safetensors=True, 
                                quantization_config=bnb_config)
        tokenizer.pad_token = tokenizer.eos_token

    else:
        raise ValueError(f"unknown reward model {reward_model_id}")

    return tokenizer, model

def split_into_n(lst, n):
    """
    Splits a list into n approximately equal parts.
    """
    
    if n <= 0:
        raise ValueError("n must be >= 1")
    k, m = divmod(len(lst), n)
    out = []
    start = 0
    for i in range(n):
        size = k + (1 if i < m else 0)
        out.append(lst[start:start+size])
        start += size
    return out

def seed_from_string(s: str) -> int:
    # stable 32-bit integer from string
    h = hashlib.sha256(s.encode("utf-8")).hexdigest()
    return int(h[:8], 16)  # first 8 hex chars -> 32-bit int
