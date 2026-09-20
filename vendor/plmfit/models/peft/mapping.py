from plmfit.models.peft.peft_model import PeftModel

def get_peft_model(model, peft_config):
    if peft_config.peft_type != "LORA" or model.config.model_type != "esm":
        raise ValueError("Only ESM LoRA is supported")
    peft_config.base_model_name_or_path = model.__dict__.get("name_or_path", None)
    if peft_config.target_modules is None:
        peft_config.target_modules = ["query", "key", "value"]
    return PeftModel(model, peft_config)
