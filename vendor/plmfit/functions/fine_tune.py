import tempfile
import os
import torch
from plmfit.shared_utils import utils, data_explore
import plmfit.models.downstream_heads as heads
from plmfit.models.fine_tuners import LowRankAdaptationFineTuner
from lightning import Trainer
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.utilities.deepspeed import convert_zero_checkpoint_to_fp32_state_dict
try:
    from deepspeed.runtime.zero.stage3 import estimate_zero3_model_states_mem_needs_all_live
except ImportError:
    estimate_zero3_model_states_mem_needs_all_live = None
from plmfit.models.lightning_model import LightningModel
from lightning.pytorch.strategies import DeepSpeedStrategy
import ast
import shutil
from pathlib import Path

def fine_tune(args, logger):
    head_config = utils.load_config(f'training/{args.head_config}')
    task = head_config['architecture_parameters']['task']
    data, split, weights, sampler = utils.data_pipeline(args.data_type, args.split, head_config['training_parameters'].get('weights', None), head_config['training_parameters'].get('sampler', False), dev=args.experimenting == 'True')
    if args.evaluate == 'True' and split is None:
        raise ValueError('Cannot evaluate without a standard testing split')
    model = utils.init_plm(args.plm, logger, task=task)
    if args.zeroed == 'True':
        model.zeroed_model()
    model.experimenting = args.experimenting == 'True'
    model.set_layer_to_use(args.layer)
    logger.save_data(vars(args), 'arguments')
    logger.save_data(head_config, 'head_config')
    data_loaders, training_params = downstream_prep(model=model, args=args, data=data, split=split, task=task, head_config=head_config, weights=weights, sampler=sampler)
    fine_tuner = LowRankAdaptationFineTuner(logger=logger, lora_config_path=args.lora_config_path)
    model = fine_tuner.prepare_model(model, target_layers=args.target_layers)
    if getattr(args, 'model_path', None) and args.evaluate != 'True':
        logger.log(f'[Warm-start] Loading LoRA weights from {args.model_path}')
        _ckpt_sd = torch.load(args.model_path, map_location='cpu')['state_dict']
        _ckpt_sd = {k[len('model.'):]: v for k, v in _ckpt_sd.items() if k.startswith('model.')}
        _ckpt_sd = {k: v for k, v in _ckpt_sd.items() if '.classifier.' not in k}
        missing, unexpected = model.py_model.load_state_dict(_ckpt_sd, strict=False)
        assert len(unexpected) == 0, f'[Warm-start] Unexpected checkpoint keys: {unexpected}'
        _bad_missing = [k for k in missing if '.classifier.' not in k and 'position_ids' not in k and ('.pooler.' not in k)]
        assert not _bad_missing, f'[Warm-start] LoRA/backbone weights not loaded: {_bad_missing}'
        _expected_lora = sum(('lora_' in k for k in model.py_model.state_dict()))
        _loaded_lora = sum(('lora_' in k for k in _ckpt_sd))
        assert _loaded_lora == _expected_lora, f'[Warm-start] LoRA parameter count mismatch: checkpoint={_loaded_lora}, model={_expected_lora}'
        logger.log(f'[Warm-start] OK: {_loaded_lora} LoRA weights loaded, {len(missing)} expected missing (classifier head)')
        del _ckpt_sd
    utils.trainable_parameters_summary(model, logger)
    model.py_model.task = task
    model = LightningModel(model.py_model, training_params, plmfit_logger=logger, log_interval=100, experimenting=model.experimenting)
    lightning_logger = TensorBoardLogger(save_dir=logger.base_dir, version=0, name='lightning_logs')
    deepspeed_available = estimate_zero3_model_states_mem_needs_all_live is not None
    if torch.cuda.is_available() and deepspeed_available:
        strategy = DeepSpeedStrategy(stage=3, offload_optimizer=True, offload_parameters=True, load_full_weights=True, initial_scale_power=20, loss_scale_window=2000, min_loss_scale=0.25, contiguous_gradients=True)
        devices = args.gpus
    else:
        strategy = 'auto'
        devices = 1
    trainer = Trainer(default_root_dir=logger.base_dir, logger=lightning_logger, enable_checkpointing=False, max_epochs=model.hparams.epochs, enable_progress_bar=False, accumulate_grad_batches=model.gradient_accumulation_steps(), gradient_clip_val=model.gradient_clipping(), limit_train_batches=model.epoch_sizing(), limit_val_batches=model.epoch_sizing(), devices=devices, strategy=strategy, precision='16-mixed' if torch.cuda.is_available() else 32, callbacks=[model.early_stopping()])
    local_ckpt_dir = tempfile.mkdtemp(prefix='thesis-checkpoint-')
    model.local_ckpt_dir = local_ckpt_dir
    if torch.cuda.is_available() and deepspeed_available:
        estimate_zero3_model_states_mem_needs_all_live(model, num_gpus_per_node=int(args.gpus), num_nodes=1)
    if args.evaluate != 'True':
        model.train()
        trainer.fit(model, data_loaders['train'], data_loaders['val'])
        ckpt_path = f'{local_ckpt_dir}/best_model.ckpt'
        if torch.cuda.is_available() and deepspeed_available:
            convert_zero_checkpoint_to_fp32_state_dict(ckpt_path, f'{logger.base_dir}/best_model.ckpt')
            ckpt_path = f'{logger.base_dir}/best_model.ckpt'
        if torch.cuda.is_available():
            loss_plot = data_explore.create_loss_plot(json_path=f'{logger.base_dir}/{logger.experiment_name}_loss.json')
            logger.save_plot(loss_plot, 'training_validation_loss')
    else:
        ckpt_path = args.model_path
        if Path(ckpt_path).is_dir() and torch.cuda.is_available() and deepspeed_available:
            convert_zero_checkpoint_to_fp32_state_dict(ckpt_path, f'{logger.base_dir}/best_model.ckpt')
            ckpt_path = f'{logger.base_dir}/best_model.ckpt'
    if task != 'masked_lm':
        trainer.test(model=model, ckpt_path=ckpt_path, dataloaders=data_loaders['test'])
    if task == 'classification':
        if head_config['architecture_parameters']['output_dim'] == 1:
            fig, _ = data_explore.plot_roc_curve(json_path=f'{logger.base_dir}/{logger.experiment_name}_metrics.json')
            logger.save_plot(fig, 'roc_curve')
        fig = data_explore.plot_confusion_matrix_heatmap(json_path=f'{logger.base_dir}/{logger.experiment_name}_metrics.json')
        logger.save_plot(fig, 'confusion_matrix')
    elif task == 'regression':
        fig = data_explore.plot_actual_vs_predicted(json_path=f'{logger.base_dir}/{logger.experiment_name}_metrics.json')
        logger.save_plot(fig, 'actual_vs_predicted')
    elif task == 'token_classification':
        fig = data_explore.plot_confusion_matrix_heatmap(json_path=f'{logger.base_dir}/{logger.experiment_name}_metrics.json')
        logger.save_plot(fig, 'confusion_matrix')
    if args.evaluate != 'True' and args.keep_checkpoint == 'True':
        nfs_ckpt_dir = Path(f'{logger.base_dir}/lightning_logs')
        nfs_ckpt_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f'{local_ckpt_dir}/best_model.ckpt', nfs_ckpt_dir / 'best_model.ckpt')
    if args.evaluate != 'True' and os.path.isdir(local_ckpt_dir):
        shutil.rmtree(local_ckpt_dir)
    if torch.cuda.is_available() and args.keep_checkpoint != 'True':
        ds_ckpt = Path(f'{logger.base_dir}/lightning_logs/best_model.ckpt')
        if ds_ckpt.is_dir():
            shutil.rmtree(ds_ckpt)
        elif ds_ckpt.is_file():
            ds_ckpt.unlink()
        ckpt_dir = Path(f'{logger.base_dir}/lightning_logs/version_0/checkpoints')
        if ckpt_dir.is_dir():
            shutil.rmtree(ckpt_dir)

def downstream_prep(model, args, data, split, task, head_config, weights=None, sampler=False):
    pred_model = heads.init_head(config=head_config, input_dim=model.emb_layers_dim)
    model.py_model.set_head(pred_model)
    model.py_model.reduction = args.reduction
    encs = model.categorical_encode(data)
    if task == 'regression':
        scores = data['score'].values
    elif task == 'classification':
        if 'binary_score' in data:
            scores = data['binary_score'].values
        elif 'label' in data:
            scores = data['label'].values
        else:
            raise KeyError("Neither 'binary_score' nor 'label' found in data")
    elif task == 'token_classification':
        scores = data['label'].values
        scores = utils.convert_string_list_to_list_of_int_lists(scores)
        scores = utils.pad_list_of_lists(scores, max(data['len'].values), pad_value=-100, convert_to_np=True, prepend_single_pad=True, append_single_pad=True)
    else:
        raise ValueError('Task not supported')
    training_params = head_config['training_parameters']
    data_loaders = utils.create_data_loaders(encs, scores, scaler=training_params['scaler'], batch_size=training_params['batch_size'], validation_size=training_params['val_split'], dtype=torch.int8, split=split, num_workers=0, weights=weights, sampler=sampler)
    return (data_loaders, training_params)
