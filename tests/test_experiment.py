import json
from shardspark.experiment import main


def test_reference_report_links_shapes_state_and_numerical_evidence(tmp_path):
    path = tmp_path / 'audit.json'
    main(['--steps', '2', '--output', str(path)])
    report = json.loads(path.read_text())
    assert report['world_size'] == 1 and report['unique_parameter_count'] == 21
    assert len(report['data_sha256']) == 64
    rank = report['ranks'][0]
    assert len(rank['steps']) == 2
    assert max(row['gradient_max_abs_error'] for row in rank['steps']) < 1e-10
    assert rank['communication']['totals']['backend_calls'] == 0
    assert rank['steps'][-1]['storage_after_zero_grad']['gradient_bytes'] == 0
