import argparse
import os
from pathlib import Path
import sys

from .pipeline import ROOT, artifact, job_dir, protocol


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', required=True)
    parser.add_argument('--work', type=Path, required=True)
    requested = parser.parse_args()
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Full ESM-2 training requires a CUDA GPU. Run the CPU tests on this machine.')
    spec = protocol()
    job = spec['jobs'][requested.job]
    directory = job_dir(requested.work, requested.job)
    sys.path.insert(0, str(ROOT / 'vendor'))
    os.environ['DATA_DIR'] = str(requested.work / 'data')
    os.environ['CONFIG_DIR'] = str(ROOT / 'configs')
    os.environ['PLMFIT_PATH'] = str(ROOT / 'vendor/plmfit')
    os.environ.setdefault('MPLBACKEND', 'Agg')
    import importlib.util
    if importlib.util.find_spec('deepspeed') is not None:
        raise RuntimeError('Use the isolated requirements-training.txt environment without DeepSpeed.')
    from plmfit.args_parser import DefaultArgs
    from plmfit.logger import Logger
    from plmfit.shared_utils.random_state import set_seed
    args = DefaultArgs()
    for key, value in job['args'].items():
        setattr(args, key, value)
    args.output_dir = str(requested.work / 'runs')
    args.experiment_dir = str(directory)
    args.experiment_name = requested.job.replace('/', '__')
    args.model_path = str(artifact(requested.work, job['checkpoint_from'], 'checkpoint')) if job['checkpoint_from'] else None
    set_seed(args.seed)
    logger = Logger(experiment_name=args.experiment_name, base_dir=args.experiment_dir, log_to_server=False)
    if args.function == 'fine_tuning':
        from plmfit.functions.fine_tune import fine_tune
        fine_tune(args, logger)
    elif args.function == 'extract_embeddings':
        from plmfit.functions.extract_embeddings import extract_embeddings
        extract_embeddings(args, logger)
    else:
        raise ValueError(f'Unsupported final-protocol function: {args.function}')


if __name__ == '__main__':
    main()
