from peft import PeftModel as HfPeftModel
from peft import PeftConfig
from peft.peft_model import PEFT_TYPE_TO_MODEL_MAPPING

class PeftModel(HfPeftModel):

    def __init__(self, model, peft_config: PeftConfig):
        super().__init__(model, peft_config)
