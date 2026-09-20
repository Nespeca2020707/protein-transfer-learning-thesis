from abc import ABC
import plmfit.shared_utils.utils as utils
from plmfit.models.peft import get_peft_model
from peft import LoraConfig

class FineTuner(ABC):

    def __init__(self, logger=None):
        self.logger = logger

    def set_trainable_parameters(self, model):
        pass

    def prepare_model(self, model, target_layers='all'):
        pass

class LowRankAdaptationFineTuner(FineTuner):

    def __init__(self, logger=None, lora_config_path='peft/lora_config.json'):
        super().__init__(logger)
        peft_config = utils.load_config(lora_config_path)
        self.logger.save_data(peft_config, 'lora_config')
        self.peft_config = LoraConfig(r=peft_config['r'], lora_alpha=peft_config['lora_alpha'], lora_dropout=peft_config['lora_dropout'], modules_to_save=peft_config['modules_to_save'], bias=peft_config['bias'])

    def prepare_model(self, model, target_layers='all'):
        if target_layers == 'last':
            layers_to_train = model.layer_to_use
        else:
            layers_to_train = None
        utils.disable_dropout(model.py_model)
        self.peft_config.layers_to_transform = layers_to_train
        model.py_model = get_peft_model(model.py_model, self.peft_config)
        model.py_model.print_trainable_parameters()
        utils.set_modules_to_train_mode(model.py_model, self.peft_config.peft_type.lower())
        return model
