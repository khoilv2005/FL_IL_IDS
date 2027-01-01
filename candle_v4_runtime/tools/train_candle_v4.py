"""Kaggle CANDLE V4 seed42; full TEST only after terminal consolidation."""
import argparse
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--variant',choices=('coverage','native-only'),default='coverage')
    parser.add_argument('--resume',help='Original-TRAIN continuation only; role-based checkpoints are incompatible')
    parser.add_argument('--checkpoint-budget-gib', type=float, default=12.)
    parser.add_argument('--task-start', type=int, default=0)
    parser.add_argument('--task-end', type=int, default=5)
    parser.add_argument('--local-replay', action='store_true',
                        help='Store up to 1088 private TRAIN exemplars per client in resume state')
    args=parser.parse_args()
    if args.variant != 'coverage':
        parser.error('V6 round snapshots require coverage')
    if not 0 <= args.task_start <= args.task_end <= 5:
        parser.error('Expected 0 <= task-start <= task-end <= 5')
    if args.task_start and not args.resume:
        parser.error('Starting after Task 0 requires a continuation checkpoint')
    if not 0 < args.checkpoint_budget_gib < float('inf'):
        parser.error('Checkpoint budget must be finite and positive')
    if not Path('/kaggle/working').is_dir():raise RuntimeError('Full training is Kaggle-only')
    root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
    import torch
    from tools.train_candle_v1 import resolve_data
    from fed_learning.training.candle_v4_original_train import VERSION
    import hashlib
    if not torch.cuda.is_available():raise RuntimeError('Enable Kaggle GPU')
    data=resolve_data(args.data_dir);output=Path(args.output).resolve()
    metadata_sha256=hashlib.sha256((data/'metadata.json').read_bytes()).hexdigest()
    for owner in range(100):
        if not (data/f'client_{owner}_train.npz').is_file():raise FileNotFoundError(f'Original TRAIN missing for client {owner}')
    if not args.resume and output.exists() and any(output.iterdir()):raise ValueError('Fresh output required')
    config=json.loads((root/'configs/candle_v1.json').read_text())
    spec=dict(version=VERSION,seed=42,input_sha256=metadata_sha256,
              data_dir=str(data),output_dir=str(output),arms=['coverage'] if args.variant=='coverage' else [],
              data_protocol='100% original current-task TRAIN; no validation',fixed_threshold=.5,
              activation_policy='training_only_unverified',
              prediction_fusion='margin_top2_guarded',local_replay=args.local_replay,console_every_rounds=5,
              per_expert_bytes=128*1024**2,per_arm_bytes=64*1024**3)
    # Keep old binary sketches by default. Raw exemplars are deliberately opt-in.
    config.update(denice_router_reference_per_class=48)
    if args.local_replay:
        config.update(denice_memory_policy='local_replay', denice_replay_capacity=1088,
                      denice_router_replay_enabled=True, denice_router_replay_per_class=32)
        spec['data_protocol']='Private TRAIN replay and current task TRAIN; no validation'
    config.update(round_checkpoint_every=20, candle_v5_round_snapshots=True,
                  denice_checkpoint_storage_budget_gib=args.checkpoint_budget_gib,
                  data_dir=str(data),output_dir=str(output),resume_output_dir=str(output),
                  denice_clean_roles_dir=None,candle_v4_full_service=spec,candle_v4_original_train=True,
                  denice_validation_fraction=0.0,
                  denice_post_task_eval_tasks=[],denice_eval_final_round=False,
                  denice_evaluation_data_role='test',
                  task_start=args.task_start, task_end=args.task_end,
                  candle_v4_terminal_full_test=(args.task_end == 5),
                  resume_state_path=str(Path(args.resume).resolve()) if args.resume else None)
    source=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()
    output.mkdir(parents=True,exist_ok=True)
    lock=dict(version=VERSION,source_commit=source,seed=42,config=config,
              protocol=spec['data_protocol'],
              evaluation='Per-task validation NOT_MEASURED; full 34-class TEST only after T5/R19 consolidation',
              controls=['native V1 counterfactual from same backbone; historical 80/2/8/10 V1 is not a matched baseline'],
              risk='Fixed threshold .5; training-qualified provisional ACTIVE, quality UNVERIFIED; recall/FAR/break/net rescue NOT_MEASURED before TEST',
              runtime=dict(python=sys.version,torch=str(torch.__version__),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0)))
    lock['resource_preflight']=dict(max_expert_count=100*34*len(spec['arms']),
        max_expert_parameter_bytes=100*34*len(spec['arms'])*2625*4,
        max_adam_moment_bytes=100*34*len(spec['arms'])*2625*8,
        serialized_wire_cap_per_arm=spec['per_arm_bytes'],
        total_expert_wire_cap_all_controls=len(spec['arms'])*spec['per_arm_bytes'],
        native_output_guard_gib=config['denice_checkpoint_storage_budget_gib'],
        policy='Caps are enforced, not a prediction of measured traffic; native traffic additional')
    lock_path=output/'candle_v4_run_lock.json'
    if args.resume:
        if not lock_path.exists():raise ValueError('Restore the same DENICE V6 run lock with continuation')
        previous=json.loads(lock_path.read_text())
        if previous['source_commit']!=source or previous['config']['candle_v4_full_service']!=spec:
            raise ValueError('Resume source/config changed')
    else:
        lock_path.write_text(json.dumps(lock,indent=2),encoding='utf-8')
        (output/'environment.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True),encoding='utf-8')
    os.environ.update(DENICE_RUN_PROFILE='legacy',DENICE_VARIANT='legacy',DENICE_TRAIN_PHASE='5',
                      DENICE_CODE_DIR=str(root),DENICE_SEED='42',DENICE_OUTPUT_DIR=str(output),
                      DENICE_CONFIG_OVERRIDES=json.dumps(config))
    print('DENICE V6',flush=True)
    print(f'Seed42 T{args.task_start}..T{args.task_end} x20 rounds; variant={args.variant}; active expert arms={spec["arms"]}.',flush=True)
    print('One GPU, native batch2048 AMP; experts CPU; per-round continuation; task ZIP. Final full TEST after T5/R19 consolidation only.',flush=True)
    started=time.perf_counter()
    runpy.run_path(str(root/'train_incremental_kaggle.py'),run_name='__main__')
    report=output/'candle_v4_development_report.json'
    if not report.exists():raise RuntimeError('Missing V4 final development report')
    result=json.loads(report.read_text())
    if [row['task'] for row in result['evaluations']] != list(range(args.task_end + 1)):
        raise RuntimeError('Incomplete task history')
    if args.task_end < 5:
        archive = output / f'checkpoint_task_{args.task_end}_all_rounds.zip'
        if not archive.is_file():raise RuntimeError('Missing task continuation archive')
        summary = dict(completed=True, task_start=args.task_start, task_end=args.task_end,
                       TEST_opened=False, continuation_archive=str(archive),
                       invocation_wall_seconds=time.perf_counter()-started)
        (output / f'candle_task_{args.task_end}_completion.json').write_text(
            json.dumps(summary, indent=2), encoding='utf-8')
        print(f'Completed through Task {args.task_end}. Resume from {archive}', flush=True)
        return
    test_report=output/'candle_v4_final_test.json'
    if not test_report.exists():raise RuntimeError('Missing terminal full TEST report')
    test=json.loads(test_report.read_text())
    if not test.get('completed') or test['evaluated_rows']!=test['test_rows']:
        raise RuntimeError('Incomplete terminal full TEST')
    (output/'candle_v4_completion.json').write_text(json.dumps(dict(completed=True,source_commit=source,
        seed=42,development_only=True,TEST_opened=True,report=str(report),test_report=str(test_report),
        invocation_wall_seconds=time.perf_counter()-started,validation_metrics_status='NOT_MEASURED',
        activation_policy='training_only_unverified',experiment_variant=args.variant,final_validation=result['evaluations'][-1],
        final_test=test['metrics']),indent=2),encoding='utf-8')
    if args.variant=='native-only':
        (output/'candle_v1_completion.json').write_bytes((output/'candle_v4_completion.json').read_bytes())
    print('Completed CANDLE V4 development:',output/'candle_v4_completion.json',flush=True)


if __name__=='__main__':main()
