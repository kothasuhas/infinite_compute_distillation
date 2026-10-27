"""Select student input prefixes independently of the teacher-probability labels."""
from experiments.true_target.data import TokenRows
from experiments.true_target.spec import DATA, CONTEXT, PAYLOAD


def student_training_data(count, source, target, data_dir=DATA):
    if source not in {'teacher_samples', 'dclm'}:
        raise ValueError(f'Unsupported training input source: {source}')
    split = 'dclm_train' if source == 'dclm' else 'samples_train'
    rows = TokenRows(data_dir / split, count, repeat=source == 'dclm')
    metadata = rows.metadata
    if source == 'dclm':
        if metadata['sha256'] != target['dclm_train_sha256']:
            raise ValueError('DCLM inputs differ from the exact original teacher-training set')
    elif metadata['target_sha256'] != target['sha256']:
        raise ValueError('Training samples come from a different teacher')
    if metadata['context_length'] != CONTEXT:
        raise ValueError('Training context length differs from the frozen experiment')
    available = metadata['num_sequences']
    provenance = dict(source=source, split=split, sha256=metadata['sha256'],
                      available_sequences=available, sequence_presentations=count,
                      unique_sequences=min(count, available),
                      predicted_tokens=count * PAYLOAD,
                      unique_predicted_tokens=min(count, available) * PAYLOAD,
                      order=('fixed contiguous prefix; cycle from row zero if exhausted' if source == 'dclm'
                             else 'fixed contiguous prefix without repetition'),
                      repeated_sequences=max(0, count - available))
    return rows, provenance
