
import csv
from collections import Counter, defaultdict
from pathlib import Path

FIELDS = (
    'native_dense_tx_bytes', 'native_dense_rx_bytes',
    'expert_discovery_tx_bytes', 'expert_discovery_rx_bytes',
    'expert_reference_tx_bytes', 'expert_reference_rx_bytes',
    'expert_gradient_tx_bytes', 'expert_gradient_rx_bytes',
    'native_train_s', 'native_peer_aggregate_s', 'router_refresh_s',
    'expert_gradient_s', 'expert_receiver_aggregate_s',
)
PEER = defaultdict(Counter)


def packet(kind, sender, receiver, size):
    PEER[int(sender)][kind + '_tx_bytes'] += size
    PEER[int(receiver)][kind + '_rx_bytes'] += size


def write_csv(path, fields, rows):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def finish_round(output, task, round_id, clients, details, native_seconds,
                 expert_bytes, native_expected, expert_seconds):
    folder = Path(output) / 'cost_by_round'
    folder.mkdir(parents=True, exist_ok=True)
    for prefix, expected in (('native_dense', native_expected), ('expert', expert_bytes)):
        for direction in ('_tx_bytes', '_rx_bytes'):
            recorded = sum(value for cost in PEER.values() for key, value in cost.items()
                           if key.startswith(prefix) and key.endswith(direction))
            if recorded != expected:
                raise RuntimeError(f'Cost accounting mismatch for {prefix}{direction}: {recorded} != {expected}')
    rows = []
    for client in sorted(clients):
        values = {field: PEER[client][field] for field in FIELDS}
        values['native_train_s'] = details[client]['train_time']
        rows.append(dict(task=task, round=round_id, client_id=client, **values))
    totals = {field: sum(row[field] for row in rows) for field in FIELDS}
    totals.update(task=task, round=round_id, active_clients=len(rows),
                  native_aggregation_stage_s=native_seconds, expert_stage_s=expert_seconds)
    tag = f't{task:02d}_r{round_id:02d}'
    write_csv(folder / f'{tag}_clients.csv', ('task', 'round', 'client_id', *FIELDS), rows)
    write_csv(folder / f'{tag}_system.csv', tuple(totals), [totals])
    PEER.clear()


def summarize(output):
    output = Path(output)
    folder = output / 'cost_by_round'
    rows = []
    system_rows = []
    for system_file in sorted(folder.glob('*_system.csv')):
        client_file = system_file.with_name(system_file.name.replace('_system.csv', '_clients.csv'))
        with system_file.open(newline='', encoding='utf-8') as stream:
            system_rows.extend(csv.DictReader(stream))
        with client_file.open(newline='', encoding='utf-8') as stream:
            rows.extend(csv.DictReader(stream))
    if not rows:
        return
    totals = defaultdict(Counter)
    counts = Counter()
    for row in rows:
        client = int(row['client_id'])
        counts[client] += 1
        for field in FIELDS:
            totals[client][field] += int(row[field]) if field.endswith('_bytes') else float(row[field])
    averages = [
        dict(client_id=client, observed_active_rounds=n,
             **{f'mean_{field}': totals[client][field] / n for field in FIELDS})
        for client, n in sorted(counts.items())
    ]
    write_csv(output / 'client_cost_detail.csv', tuple(rows[0]), rows)
    write_csv(output / 'client_cost_mean.csv', tuple(averages[0]), averages)
    write_csv(output / 'round_cost_detail.csv', tuple(system_rows[0]), system_rows)
    system_summary = {'observed_rounds': len(system_rows)}
    for field in (*FIELDS, 'native_aggregation_stage_s', 'expert_stage_s'):
        if field.endswith('_rx_bytes'):
            continue  # System traffic is counted once, at the sender.
        parse = int if field.endswith('_bytes') else float
        total = sum(parse(row[field]) for row in system_rows)
        system_summary[f'total_{field}'] = total
        system_summary[f'mean_{field}'] = total / len(system_rows)
    for prefix, fields in (
        ('native_dense', ('native_dense_tx_bytes',)),
        ('expert', ('expert_discovery_tx_bytes', 'expert_reference_tx_bytes', 'expert_gradient_tx_bytes')),
    ):
        total = sum(system_summary[f'total_{field}'] for field in fields)
        system_summary[f'total_{prefix}_bytes'] = total
        system_summary[f'mean_{prefix}_bytes'] = total / len(system_rows)
    write_csv(output / 'system_cost_summary.csv', tuple(system_summary), [system_summary])
