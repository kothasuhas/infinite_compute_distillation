"""Run one local GPU experiment cell, or the original DCLM teacher."""
import argparse
from experiments.true_target.spec import BATCH, QUARTER_BATCH, HORIZONS, TARGET_SEED, STUDENT_SEED, WHITENED_OBJECTIVES, MODEL_SIZE_STUDENTS

METHODS = {
    'adamw_seed123': dict(optimizer_name='adamw', batch_size=BATCH, student_seed=STUDENT_SEED),
    'adamw_random_target': dict(optimizer_name='adamw', batch_size=BATCH, student_seed=STUDENT_SEED),
    'adamh': dict(optimizer_name='adamh', batch_size=BATCH, student_seed=STUDENT_SEED),
    'adamw_bs1024': dict(optimizer_name='adamw', batch_size=QUARTER_BATCH, student_seed=STUDENT_SEED),
    'muonh': dict(optimizer_name='muonh', batch_size=BATCH, student_seed=STUDENT_SEED),
    'adamw_seed42': dict(optimizer_name='adamw', batch_size=BATCH, student_seed=TARGET_SEED),
    'adamw_logits_seed42': dict(optimizer_name='adamw', batch_size=BATCH, student_seed=TARGET_SEED,
                                objective='teacher_cross_entropy'),
    'adamw_wce_seed42': dict(optimizer_name='adamw', batch_size=BATCH, student_seed=TARGET_SEED,
                             objective='whitened_teacher_cross_entropy'),
    'adamw_logits_dclm_seed42': dict(optimizer_name='adamw', batch_size=BATCH, student_seed=TARGET_SEED,
                                     objective='teacher_cross_entropy', training_source='dclm'),
    'adamw_logits_from_teacher': dict(optimizer_name='adamw', batch_size=BATCH, student_seed=TARGET_SEED,
                                     objective='teacher_cross_entropy', initialization='teacher_checkpoint'),
}
METHODS.update({method: dict(optimizer_name='adamw', batch_size=BATCH, student_seed=TARGET_SEED,
                             objective=objective) for objective, method in WHITENED_OBJECTIVES.items()})
METHODS.update({f'adamw_{model}_seed{STUDENT_SEED}': dict(
    optimizer_name='adamw', batch_size=BATCH, student_seed=STUDENT_SEED, student_model=model)
    for model in MODEL_SIZE_STUDENTS})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=['teacher']+list(METHODS), required=True)
    parser.add_argument('--tokens', type=int, choices=HORIZONS, default=HORIZONS[0])
    parser.add_argument('--lr', type=float, default=.003)
    parser.add_argument('--debug', action='store_true', help='Use eight optimizer updates')
    args = parser.parse_args()
    from experiments.true_target.train import train_model
    if args.method == 'teacher':
        train_model('target', lr=args.lr, debug=args.debug)
    else:
        if args.method == 'adamw_random_target':
            from experiments.random_target.target import verify_target
            from experiments.true_target.spec import FROZEN
            verify_target(FROZEN)
        if args.method == 'adamw_logits_from_teacher':
            from experiments.true_target.teacher_start import ensure_baseline
            from experiments.true_target.spec import RESULTS
            ensure_baseline(RESULTS / args.method)
        train_model('student', tokens=args.tokens, lr=args.lr, debug=args.debug, **METHODS[args.method])


if __name__ == '__main__':
    main()
