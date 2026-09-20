import torch
from plmfit.shared_utils import utils
import plmfit.models.downstream_heads as heads
from plmfit.models.fine_tuners import LowRankAdaptationFineTuner
from lightning import Trainer
from lightning.pytorch.loggers import TensorBoardLogger
from plmfit.models.lightning_model import LightningModel, PredictionWriter
from lightning.pytorch.strategies import DeepSpeedStrategy
try:
    from deepspeed.runtime.zero.stage3 import estimate_zero3_model_states_mem_needs_all_live
except ImportError:
    estimate_zero3_model_states_mem_needs_all_live = None
from lightning.pytorch.tuner import Tuner
from typing import Optional
import pandas as pd

def extract_embeddings(args, logger, data: Optional[pd.DataFrame]=None):
    data = utils.load_dataset(args.data_type) if data is None else data
    model = utils.init_plm(args.plm, logger, task='extract_embeddings')
    model.experimenting = False
    if getattr(args, 'model_path', None):
        head_config = utils.load_config(f'training/{args.head_config}')
        task = head_config['architecture_parameters']['task']
        ft = utils.init_plm(args.plm, logger, task=task)
        head = heads.init_head(config=head_config, input_dim=ft.emb_layers_dim)
        ft.py_model.set_head(head)
        ft = LowRankAdaptationFineTuner(logger=logger, lora_config_path=args.lora_config_path).prepare_model(ft, target_layers=args.target_layers)
        ckpt = torch.load(args.model_path, map_location='cpu')['state_dict']
        ckpt = {k[len('model.'):]: v for k, v in ckpt.items() if k.startswith('model.')}
        ft.py_model.load_state_dict(ckpt, strict=True)
        merged = ft.py_model.merge_and_unload()
        missing, unexpected = model.py_model.esm.load_state_dict(merged.esm.state_dict(), strict=False)
        assert len(unexpected) == 0, f'[Model4] Unexpected ESM checkpoint keys: {unexpected}'
        assert all(('pooler' in k for k in missing)), f'[Model4] Missing non-pooler keys: {missing}'
        logger.log(f'[Model4] Loaded merged LoRA backbone (missing pooler={len(missing)}, unexpected={len(unexpected)})')
    model.set_layer_to_use(args.layer)
    model.py_model.reduction = args.reduction
    encs = model.categorical_encode(data)
    encs = torch.tensor(encs).clone().detach()
    logger.save_data(vars(args), 'arguments')
    data_loader = utils.create_predict_data_loader(encs, batch_size=args.batch_size)
    model = LightningModel(model.py_model, plmfit_logger=logger, log_interval=100, experimenting=model.experimenting, train=False)
    model.eval()
    lightning_logger = TensorBoardLogger(save_dir=logger.base_dir, version=0, name='lightning_logs')
    deepspeed_available = estimate_zero3_model_states_mem_needs_all_live is not None
    if torch.cuda.is_available() and deepspeed_available:
        strategy = DeepSpeedStrategy(stage=3, offload_optimizer=True, offload_parameters=True, load_full_weights=True)
        devices = args.gpus
    else:
        strategy = 'auto'
        devices = 1
    pred_writer = PredictionWriter(logger=logger, write_interval='epoch', split_size=args.split_size)
    trainer = Trainer(default_root_dir=logger.base_dir, logger=lightning_logger, enable_progress_bar=False, devices=devices, strategy=strategy, precision='16-mixed' if torch.cuda.is_available() else 32, callbacks=[pred_writer])
    if torch.cuda.is_available() and deepspeed_available:
        estimate_zero3_model_states_mem_needs_all_live(model, num_gpus_per_node=int(args.gpus), num_nodes=1)
    output = trainer.predict(model=model, dataloaders=data_loader)
    return output
