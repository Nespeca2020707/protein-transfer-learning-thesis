from sklearn.preprocessing import StandardScaler
import torch
import json
import pandas as pd
from torch.utils.data import TensorDataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import train_test_split
import numpy as np
from pynvml import *
import os
import torch.nn as nn
from torch.utils.data import Dataset
from plmfit.models.pretrained_models import ESMFamily
from dotenv import load_dotenv
from collections import Counter
import torch.nn.functional as F
import ast
from plmfit.shared_utils.random_state import get_random_state, get_numpy_random_state
from plmfit.shared_utils.samplers import LabelWeightedSampler
load_dotenv()
plmfit_path = os.getenv('PLMFIT_PATH', './plmfit')
data_dir = os.getenv('DATA_DIR', './data')
config_dir = os.getenv('CONFIG_DIR', './config')

def load_dataset(data_type):
    try:
        return pd.read_csv(f'{data_dir}/{data_type}/{data_type}_data_full.csv')
    except:
        return pd.read_csv(data_type)

def create_data_loaders(dataset, scores, split=None, test_size=0.2, validation_size=0.1, batch_size=64, scaler=None, dtype=torch.float16, num_workers=0, weights=None, sampler=False, dataset_type='tensor'):
    random_state = get_random_state()
    if split is None:
        random_state = get_numpy_random_state()
        X_train, X_test, y_train, y_test = train_test_split(dataset, scores, test_size=test_size, random_state=random_state)
        X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=validation_size / (1 - test_size), random_state=random_state)
        if weights is not None:
            X_train, X_test, y_train, y_test, weights_train, weights_test = train_test_split(dataset, scores, weights, test_size=test_size, random_state=random_state)
            X_train, X_val, y_train, y_val, weights_train, weights_val = train_test_split(X_train, y_train, weights_train, test_size=validation_size / (1 - test_size), random_state=random_state)
    else:
        X_train, X_val, X_test = (dataset[split == 'train'], dataset[split == 'validation'], dataset[split == 'test'])
        y_train, y_val, y_test = (scores[split == 'train'], scores[split == 'validation'], scores[split == 'test'])
        if weights is not None:
            weights_train, weights_val, weights_test = (weights[split == 'train'], weights[split == 'validation'], weights[split == 'test'])
        if X_val.shape[0] == 0 or y_val.shape[0] == 0:
            X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=validation_size, random_state=random_state)
            if weights is not None:
                X_train, X_val, y_train, y_val, weights_train, weights_val = train_test_split(X_train, y_train, weights_train, test_size=validation_size, random_state=random_state)
    if scaler:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)
        X_test = scaler.transform(X_test)
    X_train = convert_or_clone_to_tensor(X_train, dtype=dtype)
    X_val = convert_or_clone_to_tensor(X_val, dtype=dtype)
    X_test = convert_or_clone_to_tensor(X_test, dtype=dtype)
    test_ids = torch.arange(X_test.size(0))
    y_train = convert_or_clone_to_tensor(y_train, dtype=torch.float16)
    y_val = convert_or_clone_to_tensor(y_val, dtype=torch.float16)
    y_test = convert_or_clone_to_tensor(y_test, dtype=torch.float16)
    if not torch.cuda.is_available():
        y_train, y_val, y_test = y_train.float(), y_val.float(), y_test.float()
    if weights is not None:
        weights_train = convert_or_clone_to_tensor(weights_train, dtype=torch.float16)
        weights_val = convert_or_clone_to_tensor(weights_val, dtype=torch.float16)
        weights_test = convert_or_clone_to_tensor(weights_test, dtype=torch.float16)
    if dataset_type == 'tensor':
        Dataset = TensorDataset
    elif dataset_type == 'one_hot':
        Dataset = OneHotDataset
    else:
        raise ValueError("dataset_type must be either 'tensor' or 'one_hot'")
    if weights is not None and sampler is False:
        train_dataset = Dataset(X_train, y_train, weights_train)
        val_dataset = Dataset(X_val, y_val, weights_val)
        test_dataset = Dataset(X_test, y_test, test_ids, weights_test)
    else:
        train_dataset = Dataset(X_train, y_train)
        val_dataset = Dataset(X_val, y_val)
        test_dataset = Dataset(X_test, y_test, test_ids)
    if sampler:
        train_sampler = init_weighted_sampler(train_dataset, weights_train, num_samples_method='min_weighted', sampler='weighted_random' if sampler is True else sampler)
        val_sampler = init_weighted_sampler(val_dataset, weights_val, num_samples_method='min_weighted', sampler='weighted_random' if sampler is True else sampler)
        test_sampler = None
    else:
        train_sampler = None
        val_sampler = None
        test_sampler = None
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=sampler == False, num_workers=num_workers, pin_memory=num_workers > 0, sampler=train_sampler, generator=random_state)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=num_workers > 0, sampler=val_sampler, generator=random_state)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=num_workers > 0, sampler=test_sampler, generator=random_state)
    return {'train': train_loader, 'val': val_loader, 'test': test_loader}

def create_predict_data_loader(dataset, batch_size=64, dtype=torch.int8, num_workers=0, dataset_type='tensor'):
    X = convert_or_clone_to_tensor(dataset, dtype=dtype)
    if dataset_type == 'tensor':
        Dataset = TensorDataset
    elif dataset_type == 'one_hot':
        Dataset = OneHotDataset
    else:
        raise ValueError("dataset_type must be either 'tensor' or 'one_hot'")
    dataset = Dataset(X)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=num_workers > 0)

class OneHotDataset(TensorDataset):

    def __init__(self, *tensors, flatten=True):
        assert all((tensors[0].size(0) == tensor.size(0) for tensor in tensors)), 'Size mismatch between tensors'
        self.tensors = tensors
        self.flatten = True

    def set_num_classes(self, num_classes):
        self.num_classes = num_classes

    def set_flatten(self, flatten):
        self.flatten = flatten

    def __getitem__(self, index):
        return tuple((one_hot_encode(tensor[index], self.num_classes, self.flatten) if i == 0 else tensor[index] for i, tensor in enumerate(self.tensors)))

def one_hot_encode(seqs, num_classes, flatten=True):
    dtype = seqs.dtype
    seqs = seqs.long()
    encs = F.one_hot(seqs, num_classes)
    encs = encs.to(dtype=dtype)
    return encs.flatten() if flatten else encs

def init_weighted_sampler(dataset, weights, num_samples_method='min', sampler='weighted_random'):
    if num_samples_method == 'min':
        labels = dataset.tensors[1].numpy()
        class_counts = Counter(labels)
        min_class_count = min(class_counts.values())
        num_unique_classes = len(class_counts)
        num_samples = min_class_count * num_unique_classes
    elif num_samples_method == 'min_weighted':
        value_counts = pd.Series(weights.numpy()).value_counts()
        min_class_count = value_counts.min()
        num_unique_classes = len(value_counts)
        num_samples = int(min_class_count * num_unique_classes)
        unique_weight_values = value_counts.index.tolist()
        weight_to_label = {w: i for i, w in enumerate(unique_weight_values)}
        labels = torch.tensor([weight_to_label[w.item()] for w in weights], dtype=torch.int16)
    else:
        raise ValueError("num_samples_method must be 'min'")
    if sampler == 'weighted_random':
        return WeightedRandomSampler(weights=weights, num_samples=num_samples, replacement=True, generator=get_random_state())
    elif sampler == 'label_weighted':
        return LabelWeightedSampler(label_weights=unique_weight_values, labels=labels, num_samples=num_samples, replacement=True, generator=get_random_state())

def convert_or_clone_to_tensor(data, dtype):
    if isinstance(data, np.ndarray):
        return torch.tensor(data, dtype=dtype)
    elif torch.is_tensor(data):
        return data.detach().clone().to(dtype=dtype)
    elif isinstance(data, list):
        return torch.tensor(data, dtype=dtype)
    elif isinstance(data, pd.Series):
        return torch.tensor(data.values, dtype=dtype)
    else:
        raise TypeError('Input data must be a NumPy array, a DataFrame Series, a list or a PyTorch tensor.')

def convert_string_list_to_list_of_int_lists(data):
    list_data = [ast.literal_eval(sample) for sample in data]
    return list_data

def pad_list_of_lists(data, max_len, pad_value=0, convert_to_np=False, prepend_single_pad=False, append_single_pad=False):
    if prepend_single_pad:
        max_len += 1
    if append_single_pad:
        max_len += 1
    if convert_to_np:
        return np.array([pad_list(sample, max_len, pad_value, prepend_single_pad, append_single_pad) for sample in data])
    return [pad_list(sample, max_len, pad_value, prepend_single_pad, append_single_pad) for sample in data]

def pad_list(data, max_len, pad_value=0, prepend_single_pad=False, append_single_pad=False):
    if prepend_single_pad:
        data = [pad_value] + data
    if append_single_pad:
        data = data + [pad_value]
    return data + [pad_value] * (max_len - len(data))

def load_config(config_file_name):
    config_file_path = f'{config_dir}/{config_file_name}'
    with open(config_file_path, 'r') as file:
        config = json.load(file)
    return config

def get_activation_function(name):
    if name == 'relu':
        return nn.ReLU()
    elif name == 'sigmoid':
        return nn.Sigmoid()
    elif name == 'softmax':
        return nn.Softmax(dim=-1)
    elif name == 'tanh':
        return nn.Tanh()
    else:
        raise f'Unsupported activation function: {name}'

def categorical_encode(seqs, tokenizer, max_len, add_bos=False, add_eos=False, logger=None, model_name='progen2', progress_interval=100000):
    total_seqs = len(seqs)
    if logger is not None:
        logger.log(f'Initiating categorical encoding for {total_seqs} sequences.')
        logger.log(f'Memory needed for encoding (approx): {total_seqs * max_len * 4}B')
    if 'esm' in model_name:
        internal_max_len = max_len + 2
    else:
        internal_max_len = max_len + int(add_bos) + int(add_eos)
    if 'progen2' in model_name:
        pad_token = tokenizer.get_vocab()['<|pad|>']
    elif 'bert' in model_name:
        pad_token = tokenizer.get_vocab()['<pad>']
    elif 'esm2' in model_name:
        pad_token = tokenizer.get_vocab()['<pad>']
    elif 'esmc' in model_name:
        pad_token = tokenizer.pad_token_id
    else:
        raise ValueError('Model tokenizer not defined')
    seq_tokens = pad_token * torch.ones((total_seqs, internal_max_len), dtype=torch.int8)
    n_cpus = os.cpu_count() or 1
    use_parallel = False
    if logger is not None:
        if use_parallel:
            logger.log(f'Running parallel encoding with up to {n_cpus} workers.')
        else:
            logger.log('Only 1 CPU core detected. Will run in serial mode.')
    processed_so_far = 0
    for local_i, seq in enumerate(seqs):
        idx = local_i
        encoded_seq = encode_sequence(seq, tokenizer, max_len, add_bos, add_eos, model_name)
        seq_len = len(encoded_seq)
        seq_tokens[idx, :seq_len] = encoded_seq
        processed_so_far += 1
        if logger is not None and processed_so_far % progress_interval == 0:
            logger.log(f'Encoded {processed_so_far}/{total_seqs} sequences...')
    if logger is not None and total_seqs > 0:
        logger.log(f'First sequence tokens: {seq_tokens[0].tolist()}')
        logger.log('Categorical encoding finished')
    return seq_tokens

def encode_sequence(seq, tokenizer, max_len, add_bos, add_eos, model_name):
    if 'progen2' in model_name:
        internal_max_len = max_len + int(add_bos) + int(add_eos)
        encoded_seq_ids = tokenizer.encode(seq, add_special_tokens=False).ids
        sequence = []
        if add_bos:
            sequence.append(tokenizer.get_vocab()['<|bos|>'])
        sequence.extend(encoded_seq_ids[:max_len])
        if add_eos:
            sequence.append(tokenizer.get_vocab()['<|eos|>'])
        truncated_sequence = sequence[:internal_max_len]
        return torch.tensor(truncated_sequence, dtype=torch.int8)
    elif 'bert' in model_name:
        internal_max_len = max_len + int(add_bos) + int(add_eos)
        encoded_seq_ids = tokenizer.encode(seq, add_special_tokens=False).ids
        sequence = []
        if add_bos:
            sequence.append(tokenizer.get_vocab()['<cls>'])
        sequence.extend(encoded_seq_ids[:max_len])
        if add_eos:
            sequence.append(tokenizer.get_vocab()['<sep>'])
        truncated_sequence = sequence[:internal_max_len]
        return torch.tensor(truncated_sequence, dtype=torch.int8)
    elif 'esm2' in model_name:
        tok_seq = torch.tensor(tokenizer.encode(seq), dtype=torch.int8)
        return tok_seq[:max_len + 2]
    elif 'esmc' in model_name:
        raise ValueError('ESM-C is outside this experiment')
    else:
        raise ValueError('Model tokenizer not defined')

def get_parameters(model, print_w_mat=False, logger=None):
    s = 0
    c = 0
    for name, p in model.named_parameters():
        c += 1
        if print_w_mat:
            print(f' {name} size : {p.shape} trainable:{p.requires_grad}')
        if logger is not None:
            logger.log(f' {name} size : {p.shape} trainable:{p.requires_grad}')
        s += p.numel()
    return s

def trainable_parameters_summary(model, logger=None):
    total_params = sum((p.numel() for p in model.parameters()))
    trainable_params = sum((p.numel() for p in model.parameters() if p.requires_grad))
    trainable_percentage = trainable_params / total_params * 100
    output = f'trainable params: {trainable_params} || all params: {total_params} || trainable%: {trainable_percentage:.3f}'
    if logger != None:
        logger.log(output)
    else:
        print(f'trainable params: {trainable_params} || all params: {total_params} || trainable%: {trainable_percentage:.3f}')

def disable_dropout(model):
    for child in model.children():
        if isinstance(child, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            child.p = 0.0
        else:
            disable_dropout(child)

def set_modules_to_train_mode(model, module_name='all'):
    for name, module in model.named_modules():
        if module_name in name or module_name == 'all':
            module.train()

def init_plm(model_name, logger, task='regression'):
    if model_name != 'esm2_t33_650M_UR50D':
        raise ValueError('Only the final ESM-2 650M model is supported')
    return ESMFamily(model_name, logger, task)

def data_pipeline(dataset, split=None, weights=None, sampler=None, dev=False):
    dataset = load_dataset(dataset) if not isinstance(dataset, pd.DataFrame) else dataset
    if dev:
        dataset = dataset[:100000]
    split = None if split == 'sampled' and 'sampled' not in dataset else dataset.get(split)
    weights = None if weights is None else dataset.get(weights)
    sampler = False if sampler is None else sampler
    return (dataset, split, weights, sampler)
