import torch.nn as nn
from transformers import AutoTokenizer
import plmfit.logger as l
import plmfit.shared_utils.utils as utils
from plmfit.language_models.esm.modeling_esm import PlmfitEsmForSequenceClassification, PlmfitEsmForMaskedLM, PlmfitEsmForTokenClassification, PlmfitEsmForEmbdeddingsExtraction

class IPretrainedProteinLanguageModel(nn.Module):
    name: str
    py_model: nn.Module
    head: nn.Module
    head_name: str
    no_parameters: int
    emb_layers_dim: int
    output_dim: int
    logger: l.Logger

    def __init__(self, logger, task='regression'):
        super().__init__()
        self.head_name = 'none'
        self.logger = logger
        self.task = task

    def get_name(self):
        return self.name

    def set_name(self, name):
        self.name = name

    def get_py_model(self):
        return self.py_model

    def set_py_model(self, py_model):
        self.py_model = py_model

    def get_tokenizer(self):
        return self.tokenizer

    def set_tokenizer(self, tokenizer):
        self.tokenizer = tokenizer

    def set_layer_to_use(self, layer):
        if layer == 'last':
            self.layer_to_use = self.no_layers - 1
        elif layer == 'middle':
            self.layer_to_use = (self.no_layers - 1) // 2
        elif layer == 'first':
            self.layer_to_use = 0
        elif layer == 'quarter1':
            self.layer_to_use = (self.no_layers - 1) // 4
        elif layer == 'quarter3':
            self.layer_to_use = (self.no_layers - 1) // 2 + (self.no_layers - 1) // 4
        else:
            self.layer_to_use = int(layer) if layer.isdigit() else self.no_layers - 1
        self.py_model.trim_model(self.layer_to_use)

class ESMFamily(IPretrainedProteinLanguageModel):
    tokenizer: AutoTokenizer

    def __init__(self, esm_version: str, logger: l.Logger, task: str='regression'):
        super().__init__(logger, task)
        self.version = esm_version
        if self.task == 'masked_lm':
            self.py_model: PlmfitEsmForMaskedLM = PlmfitEsmForMaskedLM.from_pretrained(f'facebook/{esm_version}', output_hidden_states=True, revision='08e4846e537177426273712802403f7ba8261b6c')
            self.output_dim = self.py_model.lm_head.decoder.out_features
        elif self.task == 'token_classification':
            self.py_model = PlmfitEsmForTokenClassification.from_pretrained(f'facebook/{esm_version}', output_hidden_states=True, revision='08e4846e537177426273712802403f7ba8261b6c')
            self.output_dim = self.py_model.classifier.out_features
        elif self.task == 'extract_embeddings':
            self.py_model = PlmfitEsmForEmbdeddingsExtraction.from_pretrained(f'facebook/{esm_version}', output_hidden_states=True, revision='08e4846e537177426273712802403f7ba8261b6c')
        else:
            self.py_model = PlmfitEsmForSequenceClassification.from_pretrained(f'facebook/{esm_version}', output_hidden_states=True, revision='08e4846e537177426273712802403f7ba8261b6c')
            self.output_dim = self.py_model.classifier.out_features
        self.no_parameters = utils.get_parameters(self.py_model)
        self.no_layers = len(self.py_model.esm.encoder.layer)
        self.emb_layers_dim = self.py_model.esm.encoder.layer[0].attention.self.query.in_features
        self.tokenizer = AutoTokenizer.from_pretrained(f'facebook/{esm_version}', revision='08e4846e537177426273712802403f7ba8261b6c')
        self.layer_to_use = self.no_layers - 1
        self.experimenting = False

    def evaluate(self, data_type):
        pass

    def categorical_encode(self, data, max_length='default'):
        encs = utils.categorical_encode(data['aa_seq'].values, self.tokenizer, max(data['len'].values) if max_length == 'default' else max_length, logger=self.logger, model_name='esm2')
        return encs
