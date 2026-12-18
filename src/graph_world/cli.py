"""Graph generation, complete-answer scoring, and scientific analysis."""

import argparse
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(prog='gw')
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('capture', 'intervene'):
        internal = commands.add_parser(name)
        internal.add_argument('manifest' if name == 'capture' else 'captures', type=Path)
        internal.add_argument('--model-id', required=True)
        internal.add_argument('--model-family', choices=('qwen3_5', 'qwen3_vl', 'gemma4'), required=True)
        internal.add_argument('--output-dir', type=Path, required=True)
    generators = commands.add_parser('gen').add_subparsers(dest='dataset', required=True)
    final_state = generators.add_parser('final-state')
    final_state.add_argument('--config', type=Path, required=True)
    final_state.add_argument('--output-dir', type=Path, required=True)
    topology = generators.add_parser('topology')
    topology.add_argument('--config', type=Path, required=True)
    topology.add_argument('--output-dir', type=Path, required=True)
    topology.add_argument('--split', choices=('calibration', 'development', 'heldout'))
    gen = generators.add_parser('k4')
    gen.add_argument('--config', type=Path, required=True)
    gen.add_argument('--output-dir', type=Path, required=True)
    gen.add_argument('--wording', choices=('a', 'b'), default='a')
    score = commands.add_parser('score')
    score.add_argument('manifest', type=Path)
    score.add_argument('--model-id', required=True)
    score.add_argument('--model-family', choices=('qwen3_5', 'qwen3_vl', 'gemma4'), required=True)
    score.add_argument('--output', type=Path, required=True)
    score.add_argument('--greedy', action='store_true')
    analyses = commands.add_parser('analyze').add_subparsers(dest='dataset', required=True)
    agreement = analyses.add_parser('agreement')
    agreement_inputs = agreement.add_mutually_exclusive_group(required=True)
    agreement_inputs.add_argument('--captures', type=Path, nargs=2)
    agreement_inputs.add_argument('--effects-report', type=Path)
    agreement.add_argument('--output', type=Path, required=True)
    internal = analyses.add_parser('internal')
    internal_inputs = internal.add_mutually_exclusive_group(required=True)
    internal_inputs.add_argument('--observations-dir', type=Path)
    internal_inputs.add_argument('--effects-report', type=Path)
    internal.add_argument('--behavior-report', type=Path)
    internal.add_argument('--model-family', choices=('qwen3_vl', 'gemma4'))
    internal.add_argument('--output', type=Path, required=True)
    final_state = analyses.add_parser('final-state')
    final_inputs = final_state.add_mutually_exclusive_group(required=True)
    final_inputs.add_argument('--scores', type=Path, nargs='+')
    final_inputs.add_argument('--effects-report', type=Path)
    final_state.add_argument('--output', type=Path, required=True)
    topology = analyses.add_parser('topology')
    topology.add_argument('--split', choices=('calibration', 'development', 'heldout'), required=True)
    topology.add_argument('--scores', type=Path, nargs=3, required=True)
    topology.add_argument('--calibration-gates', type=Path)
    topology.add_argument('--output', type=Path, required=True)
    wording = analyses.add_parser('k4-wording')
    wording.add_argument('--scores-a', type=Path, required=True)
    wording.add_argument('--scores-b', type=Path, required=True)
    wording.add_argument('--output', type=Path, required=True)
    analyze = analyses.add_parser('k4')
    inputs = analyze.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--scores', type=Path, nargs='+')
    inputs.add_argument('--effects-report', type=Path)
    analyze.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == 'capture':
        from .internal.capture import capture_manifest
        print(capture_manifest(args.manifest.resolve(), args.model_id, args.model_family, args.output_dir.resolve()))
    elif args.command == 'intervene':
        from .internal.intervention import run_interventions
        run_interventions(args.captures.resolve(), args.model_id, args.model_family, args.output_dir.resolve())
    elif args.command == 'gen':
        config = json.loads(args.config.read_text())
        if args.dataset == 'topology':
            from .datasets.topology import generate_topology_transfer
            limits = config['split_counts']
            if args.split:
                limits = {args.split: limits[args.split]}
            print(generate_topology_transfer(args.output_dir.resolve(), split_limits=limits,
                                             master_seed=config['master_seed']))
        elif args.dataset == 'final-state':
            from .datasets.final_state import generate_final_state
            print(generate_final_state(config, args.output_dir.resolve()))
        else:
            from .datasets.k4 import generate_commuting_dataset
            print(generate_commuting_dataset(config, args.output_dir.resolve(), wording=args.wording))
    elif args.command == 'score':
        from .scoring import score_manifest, score_topology_manifest
        with args.manifest.open() as stream:
            protocol_id = json.loads(next(stream))['protocol_id']
        scorer = score_topology_manifest if protocol_id == 'commuting-topology-transfer-v1' else score_manifest
        scorer(args.manifest.resolve(), args.model_id, args.model_family,
               args.output.resolve(), greedy=args.greedy or protocol_id == 'commuting-topology-transfer-v1')
    else:
        if args.dataset == 'agreement':
            from .internal.agreement import geometry_from_captures, summarize_geometry
            result = (summarize_geometry(json.loads(args.effects_report.read_text())['site_results'])
                      if args.effects_report else geometry_from_captures(args.captures))
        elif args.dataset == 'internal':
            from .internal.selectivity import analyze_heldout, recompute_report
            if args.effects_report:
                result = recompute_report(args.effects_report)
            else:
                directory = args.observations_dir
                actual = [json.loads(line) for line in (directory / 'actual.jsonl').read_text().splitlines()]
                controls = [json.loads(line) for line in (directory / 'controls.jsonl').read_text().splitlines()]
                unavailable = json.loads((directory / 'unavailable.json').read_text())
                behavior = json.loads(args.behavior_report.read_text())['hypotheses']['H1_commuting']['panels']
                d = next(p['effect']['mean'] for p in behavior if p['model_family'] == args.model_family)
                result = analyze_heldout(actual, controls, unavailable, behavior_d=d)
        elif args.dataset == 'topology':
            from .analysis.topology import analyze_scores
            gates = json.loads(args.calibration_gates.read_text()) if args.calibration_gates else None
            result = analyze_scores(args.scores, args.split, gates)
        elif args.dataset == 'final-state':
            from .analysis.final_state import analyze_effects_report, analyze_scores
            result = analyze_effects_report(args.effects_report) if args.effects_report else analyze_scores(args.scores)
        else:
            from .analysis.k4 import analyze_effects_report, analyze_scores, analyze_wording_scores
            if args.dataset == 'k4-wording':
                result = analyze_wording_scores(args.scores_a, args.scores_b)
            else:
                result = analyze_effects_report(args.effects_report) if args.effects_report else analyze_scores(args.scores)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
