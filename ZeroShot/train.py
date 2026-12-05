import argparse
import glob

from cross_db_benchmark.benchmark_tools.database import DatabaseSystem
from models.preprocessing.feature_statistics import gather_feature_statistics
from models.training.train import train_default, train_readout_hyperparams
from full_reproduction_safety import training_job_lock


def configure_training_runtime():
    """Keep formal training precision and inter-op scheduling aligned with the benchmark."""
    import os
    import dgl
    import torch
    threads = int(os.environ.get('OMP_NUM_THREADS', torch.get_num_threads()))
    if threads < 1:
        raise ValueError('OMP_NUM_THREADS must be positive')
    torch.set_num_threads(threads)
    dgl.utils.set_num_threads(threads)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument('--workload_runs', default=None, nargs='+')
    parser.add_argument('--test_workload_runs', default=None, nargs='+')
    parser.add_argument('--statistics_file', default=None)
    parser.add_argument('--raw_dir', default=None)
    parser.add_argument('--target', default=None)
    parser.add_argument('--job_lock_dir', default=None,
                        help='Shared logical-job writer lock directory; defaults to --target')
    parser.add_argument('--loss_class_name', default='QLoss')
    parser.add_argument('--filename_model', default=None)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--num_workers', type=int, default=1)
    parser.add_argument('--plan_cache_dir', default=None)
    parser.add_argument('--prefetch_factor', type=int, default=1)
    parser.add_argument('--max_epoch_tuples', type=int, default=100000)
    parser.add_argument('--max_no_epochs', type=int, default=None)
    parser.add_argument('--stop_after_epochs', type=int, default=None,
                        help='Checkpoint after this many additional epochs without marking training complete')
    parser.add_argument('--limit_queries', type=int, default=None)
    parser.add_argument('--limit_queries_affected_wl', type=int, default=None)
    parser.add_argument('--database', default=DatabaseSystem.POSTGRES, type=DatabaseSystem,
                        choices=list(DatabaseSystem))
    parser.add_argument('--gather_feature_statistics', action='store_true')
    parser.add_argument('--skip_train', action='store_true')
    parser.add_argument('--train_model', action='store_true')
    parser.add_argument('--plan_featurization', default='PostgresTrueCardDetail')
    parser.add_argument('--hyperparameter_path', default=None)
    parser.add_argument('--seed', type=int, default=0)

    args = parser.parse_args()
    if args.stop_after_epochs is not None and args.stop_after_epochs < 1:
        parser.error('--stop_after_epochs must be positive')
    if args.num_workers < 0 or args.prefetch_factor < 1:
        parser.error('--num_workers must be nonnegative and --prefetch_factor positive')

    if args.gather_feature_statistics:
        # gather_feature_statistics
        workload_runs = []

        for wl in args.workload_runs:
            workload_runs += glob.glob(f'{args.raw_dir}/*/{wl}')

        gather_feature_statistics(workload_runs, args.target)

    if args.train_model:
        if not (args.job_lock_dir or args.target):
            parser.error('--train_model requires --target or --job_lock_dir')
        configure_training_runtime()
        with training_job_lock(args.job_lock_dir or args.target):
            if args.hyperparameter_path is None:
                # for testing
                train_default(args.workload_runs, args.test_workload_runs, args.statistics_file, args.target,
                              args.filename_model, plan_featurization=args.plan_featurization, device=args.device,
                              num_workers=args.num_workers, max_epoch_tuples=args.max_epoch_tuples,
                              seed=args.seed, database=args.database, limit_queries=args.limit_queries,
                              limit_queries_affected_wl=args.limit_queries_affected_wl, max_no_epochs=args.max_no_epochs,
                              skip_train=args.skip_train, loss_class_name=args.loss_class_name,
                              stop_after_epochs=args.stop_after_epochs, plan_cache_dir=args.plan_cache_dir,
                              prefetch_factor=args.prefetch_factor)
            else:
                train_readout_hyperparams(args.workload_runs, args.test_workload_runs, args.statistics_file, args.target,
                                          args.filename_model, args.hyperparameter_path, device=args.device,
                                          num_workers=args.num_workers, max_epoch_tuples=args.max_epoch_tuples,
                                          seed=args.seed, database=args.database, limit_queries=args.limit_queries,
                                          limit_queries_affected_wl=args.limit_queries_affected_wl,
                                          max_no_epochs=args.max_no_epochs, skip_train=args.skip_train,
                                          loss_class_name=args.loss_class_name, stop_after_epochs=args.stop_after_epochs,
                                          plan_cache_dir=args.plan_cache_dir, prefetch_factor=args.prefetch_factor)
