import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import matplotlib

matplotlib.use('Agg')

from thesis_repro.results import ROOT


pytestmark = pytest.mark.training
torch = pytest.importorskip('torch')
pytest.importorskip('lightning')
pytest.importorskip('peft')
sys.path.insert(0, str(ROOT / 'vendor'))

from transformers import EsmConfig
from plmfit.args_parser import DefaultArgs
from plmfit.functions.fine_tune import fine_tune
from plmfit.functions.extract_embeddings import extract_embeddings
from plmfit.language_models.esm.modeling_esm import (
    PlmfitEsmForTokenClassification, PlmfitEsmForSequenceClassification,
    PlmfitEsmForEmbdeddingsExtraction,
)
from plmfit.logger import Logger
from plmfit.shared_utils import utils
from plmfit.shared_utils.custom_loss_functions import MaskedWeightedCrossEntropyLoss
from plmfit.shared_utils.random_state import set_seed


class TinyESM(torch.nn.Module):
    def __init__(self, task):
        super().__init__()
        self.emb_layers_dim = 16
        self.layer_to_use = 0
        self.experimenting = False
        config = EsmConfig(vocab_size=10, hidden_size=16, intermediate_size=32,
                           num_hidden_layers=1, num_attention_heads=2, max_position_embeddings=32,
                           pad_token_id=1, mask_token_id=9, num_labels=3, token_dropout=False)
        cls = {'token_classification': PlmfitEsmForTokenClassification,
               'regression': PlmfitEsmForSequenceClassification,
               'extract_embeddings': PlmfitEsmForEmbdeddingsExtraction}[task]
        self.py_model = cls(config)

    def set_layer_to_use(self, layer):
        self.py_model.trim_model(0)

    def categorical_encode(self, data):
        return torch.tensor([[0] + [3 + 'ACDE'.index(c) for c in seq] + [2]
                             for seq in data.aa_seq], dtype=torch.int8)


@pytest.mark.parametrize('task,head', [('token_classification', 'ss3_donor'),
                                       ('regression', 'regression_target')])
def test_tiny_cpu_training_checkpoint_warm_start_and_embeddings(tmp_path, monkeypatch, task, head):
    torch.set_num_threads(1)
    monkeypatch.setattr(utils, 'init_plm', lambda model_name, logger, task: TinyESM(task))
    monkeypatch.setattr(utils, 'data_dir', str(tmp_path / 'data'))
    monkeypatch.setattr(utils, 'config_dir', str(tmp_path / 'config'))
    dataset = tmp_path / 'data/tiny'
    dataset.mkdir(parents=True)
    frame = pd.DataFrame({'aa_seq': ['ACD', 'CDE', 'DEA', 'EAC'] * 3, 'len': [3] * 12,
                          'label': ['[0,1,2]', '[1,2,0]', '[2,0,1]', '[0,2,1]'] * 3,
                          'score': np.linspace(0, 1, 12),
                          'split': ['train'] * 8 + ['validation'] * 2 + ['test'] * 2})
    frame.to_csv(dataset / 'tiny_data_full.csv', index=False)
    config = json.loads((ROOT / 'configs/training' / (head + '.json')).read_text())
    config['training_parameters']['epochs'] = 1
    config['training_parameters']['gradient_accumulation'] = False
    folder = tmp_path / 'config/training'
    folder.mkdir(parents=True)
    (folder / 'tiny.json').write_text(json.dumps(config))
    (tmp_path / 'config/peft').mkdir()
    (tmp_path / 'config/peft/lora.json').write_text((ROOT / 'configs/peft/lora.json').read_text())
    args = DefaultArgs()
    args.plm = 'esm2_t33_650M_UR50D'
    args.ft_method = 'lora'
    args.data_type = 'tiny'
    args.head_config = 'tiny.json'
    args.lora_config_path = 'peft/lora.json'
    args.split = 'split'
    args.keep_checkpoint = 'True'
    args.reduction = 'none' if task == 'token_classification' else 'mean'
    args.gpus = '1'
    args.output_dir = str(tmp_path / 'runs')
    args.experiment_name = 'donor'
    args.experiment_dir = str(tmp_path / 'runs/donor')
    set_seed(42)
    logger = Logger(args.experiment_name, args.experiment_dir)
    fine_tune(args, logger)
    checkpoint = Path(args.experiment_dir) / 'lightning_logs/best_model.ckpt'
    assert checkpoint.is_file()
    metrics = json.loads((Path(args.experiment_dir) / 'donor_metrics.json').read_text())
    assert len(metrics['pred_data']['ids']) == 2
    assert sorted(metrics['pred_data']['ids']) == [0, 1]
    if task == 'token_classification':
        assert len(metrics['pred_data']['probs']) == 2
    args.model_path = str(checkpoint)
    args.experiment_name = 'embedding'
    args.experiment_dir = str(tmp_path / 'runs/embedding')
    extract_embeddings(args, Logger(args.experiment_name, args.experiment_dir))
    embeddings = torch.load(Path(args.experiment_dir) / 'embedding.pt', weights_only=True)
    assert tuple(embeddings.shape) == ((12, 5, 16) if task == 'token_classification' else (12, 16))
    assert torch.isfinite(embeddings).all()
    if task == 'token_classification':
        config['architecture_parameters']['output_dim'] = 2
        config['training_parameters'].update(loss_f='masked_weighted_ce', class_weights=[1.0, 30.0], no_classes=2)
        (folder / 'tiny.json').write_text(json.dumps(config))
        frame['label'] = ['[0,1,0]'] * 12
        frame.to_csv(dataset / 'tiny_data_full.csv', index=False)
    args.experiment_name = 'warm'
    args.experiment_dir = str(tmp_path / 'runs/warm')
    set_seed(42)
    fine_tune(args, Logger(args.experiment_name, args.experiment_dir))
    assert (Path(args.experiment_dir) / 'warm_metrics.json').is_file()
    log = (Path(args.experiment_dir) / 'training.log').read_text()
    assert 'LoRA weights loaded' in log


def test_weighted_loss_masks_padding_and_normalizes_class_weights():
    logits = torch.tensor([[[2., 0., 100.], [0., 2., -100.]]])
    targets = torch.tensor([[0, 1, -100]])
    loss = MaskedWeightedCrossEntropyLoss([1., 30.])(logits, targets)
    expected = torch.nn.functional.cross_entropy(logits, targets, weight=torch.tensor([1., 30.]),
                                                ignore_index=-100, reduction='sum') / 31
    assert torch.allclose(loss, expected)
