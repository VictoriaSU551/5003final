import csv
import os
import time
import random

import numpy as np

import joblib
import torch

from full_reproduction_safety import load_training_checkpoint, save_training_checkpoint


def torch_save(checkpoint, target_path, model_name, postfix='', filetype='.m'):
    save_start_t = time.perf_counter()
    if not (target_path is None or model_name is None):
        os.makedirs(target_path, exist_ok=True)
        # make saving atomic by first writing a temp file and then renaming it
        target_temp_m_path = os.path.join(target_path, f'temp_{model_name}{postfix}{filetype}')
        torch.save(checkpoint, target_temp_m_path)

        target_m_path = os.path.join(target_path, f'{model_name}{postfix}{filetype}')
        os.replace(target_temp_m_path, target_m_path)

        print(f"Saved checkpoint to {target_m_path} in {time.perf_counter() - save_start_t:.3f} secs")
    else:
        print("Skipping saving")


def save_csv(csv_rows, target_csv_path):
    os.makedirs(os.path.dirname(target_csv_path), exist_ok=True)

    # make sure the first row contains all possible keys. Otherwise dictwriter raises an error.
    for csv_row in csv_rows:
        for key in csv_row.keys():
            if key not in csv_rows[0].keys():
                csv_rows[0][key] = None

    with open(target_csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, csv_rows[0].keys())
        for i, row in enumerate(csv_rows):
            if i == 0:
                w.writeheader()
            w.writerow(row)


def save_checkpoint(epochs_wo_improvement, epoch, model, optimizer, target_path, model_name, metrics,
                    csv_stats, finished=False):
    checkpoint = {
        'epochs_wo_improvement': epochs_wo_improvement,
        'epoch': epoch,
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'finished': finished,
        'python_rng_state': random.getstate(),
        'numpy_rng_state': np.random.get_state(),
        'torch_rng_state': torch.get_rng_state(),
        'cuda_rng_state': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    if metrics is not None:
        for m in metrics:
            checkpoint[m.metric_name + '_best_model'] = m.best_model
            checkpoint[m.metric_name + '_best_seen_value'] = m.best_seen_value

    if not (target_path is None or model_name is None):
        checkpoint_path = os.path.join(target_path, f'{model_name}.pt')
        save_training_checkpoint(checkpoint, csv_stats, model.label_norm, checkpoint_path)
        print(f'Saved checkpoint to {checkpoint_path}')
    else:
        print("Skipping saving the epoch stats")


def load_stats_csv(target_csv_path):
    with open(target_csv_path) as f:
        reader = csv.reader(f, skipinitialspace=True)
        header = next(reader)
        csv_rows = [dict(zip(header, row)) for row in reader]

    return csv_rows


def load_checkpoint(model, target_path, model_name, filetype='.pt', optimizer=None, metrics=None):
    """
    Load all training state from a checkpoint. Does not work across devices (e.g., GPU->CPU).
    """
    load_start_t = time.perf_counter()
    epochs_wo_improvement = 0
    epoch = 0
    finished = False
    csv_stats = []

    if target_path is not None and model_name is not None:
        try:
            checkpoint = load_training_checkpoint(os.path.join(target_path, f'{model_name}{filetype}'))
            epochs_wo_improvement = checkpoint['epochs_wo_improvement']
            epoch = checkpoint['epoch']
            model.load_state_dict(checkpoint['model'])

            # read label normalizer
            label_norm_path = os.path.join(target_path, f'{model_name}_label_norm.pkl')
            if os.path.exists(label_norm_path):
                model.label_norm = joblib.load(label_norm_path)

            if optimizer is not None:
                optimizer.load_state_dict(checkpoint['optimizer'])
            finished = checkpoint['finished']

            if metrics is not None:
                for m in metrics:
                    m.best_model = checkpoint[m.metric_name + '_best_model']
                    m.best_seen_value = checkpoint[m.metric_name + '_best_seen_value']

            target_csv_path = os.path.join(target_path, f'{model_name}.csv')
            csv_stats = load_stats_csv(target_csv_path)
            epoch += 1

            if 'torch_rng_state' in checkpoint:
                random.setstate(checkpoint['python_rng_state'])
                np.random.set_state(checkpoint['numpy_rng_state'])
                torch.set_rng_state(checkpoint['torch_rng_state'].cpu())
                if checkpoint.get('cuda_rng_state') is not None and torch.cuda.is_available():
                    torch.cuda.set_rng_state_all(checkpoint['cuda_rng_state'])

            print(f"Successfully loaded checkpoint from epoch {epoch} ({len(csv_stats)} csv rows) "
                  f"in {time.perf_counter() - load_start_t:.3f} secs")

        # reset to defaults if something goes wrong
        except Exception as e:
            if os.path.exists(os.path.join(target_path, f'{model_name}{filetype}')):
                raise RuntimeError(f'Cannot safely resume checkpoint {model_name}') from e
            epochs_wo_improvement = 0
            epoch = 0
            finished = False
            csv_stats = []
            print(f"No valid checkpoint found {e}")
    else:
        print("Filetype or model name are None")

    return csv_stats, epochs_wo_improvement, epoch, model, optimizer, metrics, finished
