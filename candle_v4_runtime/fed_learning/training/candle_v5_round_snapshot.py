
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import torch


def save_round_snapshot(output, task, round_id, config, ids, model_states, algorithm_states, service):
    if service is None or service.arms != ('coverage',) or list(service.boundary) != [task, round_id]:
        raise RuntimeError('Round snapshot requires the current V6 coverage bank')
    if service.spec['version'] != 'denice_v6_margin_top2':
        raise RuntimeError('Unexpected V6 snapshot protocol')
    experts = {}
    for key, status in service.status['coverage'].items():
        if status != 'ACTIVE':
            continue
        if key[0] not in model_states:
            raise RuntimeError('Active expert has no receiver model')
        model = service.engines['coverage'][key].branches['joint_class_balanced'][0]
        experts[key] = dict(model=model.state_dict(), entry=service.entries[key],
                            threshold=service.thresholds['coverage'][key],
                            certificate=service.certificates['coverage'][key])
    folder = Path(output) / 'round_inference_checkpoints'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'denice_v6_task_{task}_round_{round_id:02d}.zip'
    temporary = path.with_suffix('.zip.partial')
    manifest = dict(schema='denice_v6_inference_round_v1', task=task, round=round_id, num_models=len(ids),
                    configured_clients=config['num_clients'], active_experts=len(experts),
                    version=service.spec['version'], input_sha256=service.spec['input_sha256'],
                    model_member='inference.pt', after_consolidation=False)
    state = dict(manifest=manifest, config=config, client_ids=ids,
                 client_model_states=model_states, client_algorithm_states=algorithm_states,
                 experts=experts)
    try:
        with ZipFile(temporary, 'w', compression=ZIP_DEFLATED, compresslevel=1, allowZip64=True) as archive:
            archive.writestr('round_manifest.json', json.dumps(manifest))
            with archive.open('inference.pt', 'w', force_zip64=True) as stream:
                torch.save(state, stream)
        with ZipFile(temporary) as archive:
            if not archive.getinfo('inference.pt').file_size:
                raise RuntimeError('Empty round inference checkpoint')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path
