import ast
import glob
import logging
import os
import pickle
import sys
from contextlib import nullcontext
from itertools import chain

import datasets
import numpy as np
import pandas as pd
from datasets import load_dataset, Features, Value
from tqdm import tqdm

import torch

from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoTokenizer
from transformers import (
    HfArgumentParser,
)

from tevatron.arguments import ModelArguments, DataArguments
from tevatron.arguments import TevatronTrainingArguments as TrainingArguments
from data import HFQueryDataset, HFCorpusDataset, CustomQueryDataset, CustomCorpusDataset

from repllama import RepLLaMA
from data import EncodeDataset, EncodeCollator
from tevatron.faiss_retriever.__main__ import pickle_load
from utils import replace_with_xformers_attention

import json
from collections import defaultdict
from pathlib import Path

from tqdm.rich import tqdm

logger = logging.getLogger(__name__)


def main():
    replace_with_xformers_attention()
    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    parser.add_argument("--beir_dataset", type=str, default=None, help="Name of the BEIR dataset.")
    # parser.add_argument("--save_path", type=str, default=None, help="Path to save the encoded data.")


    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        model_args, data_args, training_args = parser.parse_json_file(json_file=os.path.abspath(sys.argv[1]))
    else:
        model_args, data_args, training_args, other_args = parser.parse_args_into_dataclasses()
        model_args: ModelArguments
        data_args: DataArguments
        training_args: TrainingArguments


    query_path = Path(other_args.beir_dataset) / "queries.jsonl"
    document_path = Path(other_args.beir_dataset) / "corpus.jsonl"

    # if training_args.local_rank > 0 or training_args.n_gpu > 1:
    #     raise NotImplementedError('Multi-GPU encoding is not supported.')

    # Setup logging
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s -   %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO if training_args.local_rank in [-1, 0] else logging.WARN,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_args.tokenizer_name if model_args.tokenizer_name else model_args.model_name_or_path,
        cache_dir=model_args.cache_dir
    )
    tokenizer.pad_token_id = tokenizer.unk_token_id
    tokenizer.pad_token = tokenizer.unk_token
    tokenizer.padding_side = "right"

    model = RepLLaMA.load(
        model_name_or_path=model_args.model_name_or_path,
        cache_dir=model_args.cache_dir,
    )

    text_max_length = data_args.q_max_len if data_args.encode_is_qry else data_args.p_max_len

    if data_args.encode_is_qry:
        print("Loading queries")
        queries = {}
        with open(query_path, "rb") as f:
            n_lines = sum(1 for _ in f)
        with open(query_path, "r") as f:
            # query_path is jsonl file
            for line in tqdm(f, total=n_lines):
                line_obj = json.loads(line)
                query_id, query = line_obj["_id"], line_obj["text"]
                queries[query_id] = query

        data_args.custom_query_df = datasets.Dataset.from_list([
            {"query_id": qid, "query": query}
            for qid, query in queries.items()
        ])
        encode_dataset = CustomQueryDataset(tokenizer=tokenizer, data_args=data_args,
                                            cache_dir=data_args.data_cache_dir or model_args.cache_dir)
    else:
        print("Loading documents")
        documents = {}
        with open(document_path, "rb") as f:
            n_lines = sum(1 for _ in f)
        with open(document_path, "r") as fs:
            for f in tqdm(fs, total=n_lines):
                document_line = json.loads(f)
                doc_id = document_line["_id"]
                documents[doc_id] = {
                    "title": document_line["title"],
                    "text": document_line["text"],
                }

        print("documents to index: ", len(documents))
        data_args.custom_corpus_df = datasets.Dataset.from_list([
            {"docid": docid, "title": document["title"], "content": document["text"]}
            for docid, document in documents.items()
        ])

        encode_dataset = CustomCorpusDataset(tokenizer=tokenizer, data_args=data_args,
                                             cache_dir=data_args.data_cache_dir or model_args.cache_dir)

    encode_dataset = EncodeDataset(encode_dataset.process(data_args.encode_num_shard, data_args.encode_shard_index),
                                   tokenizer, max_len=text_max_length)

    encode_loader = DataLoader(
        encode_dataset,
        batch_size=training_args.per_device_eval_batch_size,
        collate_fn=EncodeCollator(
            tokenizer,
            max_length=text_max_length,
            padding='max_length'
        ),
        shuffle=False,
        drop_last=False,
        num_workers=training_args.dataloader_num_workers,
    )
    encoded = []
    lookup_indices = []
    # model = model.to(training_args.device)
    model.eval()

    for (batch_ids, batch) in tqdm(encode_loader):
        lookup_indices.extend(batch_ids)
        with torch.cuda.amp.autocast() if training_args.fp16 else nullcontext():
            with torch.no_grad():
                for k, v in batch.items():
                    batch[k] = v.to(training_args.device)
                if data_args.encode_is_qry:
                    model_output = model(query=batch)
                    encoded.append(model_output.q_reps.cpu().detach().numpy())
                else:
                    model_output = model(passage=batch)
                    encoded.append(model_output.p_reps.cpu().detach().numpy())

    encoded = np.concatenate(encoded)

    with open(data_args.encoded_save_path, 'wb') as f:
        pickle.dump((encoded, lookup_indices), f)


if __name__ == "__main__":
    main()