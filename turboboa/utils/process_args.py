import argparse
from pathlib import Path

import transformers


def get_turboboa_arguments(**parser_kwargs):
    parser = argparse.ArgumentParser(**parser_kwargs)

    parser.add_argument("--cache_dir", type=str, default='cache')
    parser.add_argument("--print_memory_usage", action='store_true')
    
    ## Model
    parser.add_argument("--llm_path", type=str, default='facebook/opt-125m')
    parser.add_argument("--tokenizer_path", type=str, default=None)
    parser.add_argument("--eval_fp", action='store_true', help='Whether to evaluate the original fp model performance')
    
    ## Calib. Data
    parser.add_argument('--calib_data', type=str, default="wikitext2", choices=["c4", "wikitext2", "redpajama"])
    parser.add_argument('--nsamples', type=int, default=128, help='Number of calibration data samples.')
    parser.add_argument('--seqlen', type=int, default=2048, help='Length of input sequences')
    parser.add_argument('--seed', type=int, default=0, help='Seed for sampling the calibration data.')

    ## Quant. Configs.
    parser.add_argument('--w_bits', type=int, default=2)
    parser.add_argument('--group_size', type=int, default=-1)
    parser.add_argument('--w_sym', action="store_true")
    
    ## TurboBoA Options
    parser.add_argument('--qparam_comput', type=str, default='Hessian', choices=['MinMax', 'MMSE', 'Hessian'], help="How to determine Quant. Params")
    parser.add_argument('--block_v', action="store_true", help="Whether to apply block-wise objective for the value projection. De-activate this option in memory-limited cases")
    parser.add_argument('--n_quant_rows', type=int, default=16, help="Number of jointly quantized out-channels (feature 1).")
    parser.add_argument('--consider_dX', action='store_true', help='Whether to consider the input deviation induced by the quantization of preceding layers (feature 2).')
    parser.add_argument('--alpha', type=float, default=.25, help='Percent of the residual term (feature 2). GPTAQ heuristic.')
    parser.add_argument('--adaptive_qparam', action='store_true', help='Whether to determine qparam adaptively to match the updated distribution (feature 3).')
    parser.add_argument('--refine_qparam', action='store_true', help='Whether to refine qparam after assigning integer weights (feature 3).')
    parser.add_argument('--n_iters', type=int, default=1, help='Number of iterations for coordinate descent-based scale refinement (feature 3).')
    parser.add_argument('--act_order_col', action='store_true')
    parser.add_argument('--act_order_row', action='store_true')

    parser.add_argument('--replace', type=float, default=1, help='Value to be replaced for the Hessian diagonal elements corresponding to dead neurons')

    ## Nested-lattice refinement (flag-guarded; 'none' => stock TurboBoA)
    parser.add_argument('--nested_arm', type=str, default='none', choices=['none', 'E3', 'E4', 'A', 'B', 'C', 'D', 'RCO'])
    parser.add_argument('--capture_nested', action='store_true')
    parser.add_argument('--mask_dir', type=str)
    parser.add_argument('--skip_eval', action='store_true')
    parser.add_argument('--nested_p', type=float, default=0.01, help='refined fraction target (arm A: per-tensor Fisher top-p; arm B: per-column top-k)')
    parser.add_argument('--nested_lambda', type=float, default=None, help='global threshold on gain/N_l (arms C, D)')
    parser.add_argument('--fisher_path', type=str, default=None, help='diagonal Fisher .pt (arms A, D)')
    parser.add_argument('--dump_dir', type=str, default=None, help='per-run output dir (codes, logs, result.json)')
    parser.add_argument('--log_percol', action='store_true', help='also store per-element gain/N_l (float16) in the dump')
    parser.add_argument('--per_tensor', action='store_true', help='one scale/zero per weight tensor (requires --group_size -1, no --refine_qparam)')
    
    ## RCO per-layer allocation (flag-guarded; unset => unchanged solver)
    parser.add_argument('--rco_db_options', type=str, default=None, help='JSON list of options; every layer is solved once per option on the same Hessians, the LAST option is propagated')
    parser.add_argument('--layer_options', type=str, default=None, help='JSON {layer key: option}; per-layer w_bits / nested arm / lambda')

    parser.add_argument('--start_block', type=int, default=0, help='skip solving blocks before this one; load their weights from --resume_dump')
    parser.add_argument('--resume_dump', type=str, default=None, help='native-grid dump dir providing the already-quantized weights of skipped blocks')

    parser.add_argument('--rtn_scales', action='store_true', help='no scale search: per-group min/max (RTN) scale/zero of the ORIGINAL weights, fixed for the whole solve')

    parser.add_argument('--scale_mult', type=float, default=None, help='after the usual per-group scale search, widen the step by this factor and centre the zero (2^(b-1)); trades error for lower code entropy')

    parser.add_argument('--rate_kappa', type=float, default=None, help='bit-counting nested rule: pick the level minimising e^2 d_j r_i + lam*bits(code), lam = kappa * mean(s^2 d_j r_i / 12); 2 ln2 = 1.386 is the high-rate optimum, 0 = plain rounding')
    parser.add_argument('--rate_ref_mult', type=float, default=1.0, help='scale_mult used by the --rate_ref run')
    parser.add_argument('--rate_ref', type=str, default=None, help='dump dir of a plain run whose per-tensor code histograms / scales define bits(code) and lam')

    # LM Eval Arguments
    parser.add_argument("--lm_eval", action="store_true", help="Evaluate the model on LM Eval tasks.")
    parser.add_argument('--tasks', nargs='+', default=["piqa", "hellaswag", "arc_easy", "arc_challenge", "winogrande", "lambada_openai", "lambada_standard", "openbookqa", "boolq"])
    parser.add_argument('--lm_eval_batch_size', default="auto", help='Batch size for evaluating with lm eval harness.')
    
    args = parser.parse_args()

    Path(args.cache_dir).mkdir(parents=True, exist_ok=True)

    if args.tokenizer_path is None:
        args.tokenizer_path = args.llm_path
    args.llm_name = args.tokenizer_path.split('/')[-1]
    args.llm_type = args.llm_name.split('-')[0]
    args.tokenizer_cls = transformers.AutoTokenizer

    if args.group_size != -1:
        args.act_order_col = False

    args.replace = 1 / args.seqlen

    return args


def get_turboboa_weight_quant_infos(args):
    qconfigs = {
        "w_bits": args.w_bits,
        "group_size": args.group_size,
        "w_sym": args.w_sym
    }
    turboboa_opts = {
        "qparam_comput": args.qparam_comput,
        "block_v": args.block_v,
        "n_quant_rows": args.n_quant_rows,
        "adaptive_qparam": args.adaptive_qparam,
        "refine_qparam": args.refine_qparam,
        "n_iters": args.n_iters,
        "consider_dX": args.consider_dX,
        "alpha": args.alpha,
        'act_order_col': args.act_order_col, 
        'act_order_row': args.act_order_row, 
        'per_tensor': args.per_tensor,
        'rtn_scales': args.rtn_scales,
        'scale_mult': args.scale_mult,
        'rate_kappa': args.rate_kappa,
        'rate_ref_mult': args.rate_ref_mult,
    }
    hyperparams = {"replace": args.replace}

    if args.nested_arm != 'none':
        from quantizers.nested import NestedRounder
        assert args.w_bits in (2, 3), "nested path: --w_bits is the coarse grid (2 or 3); fine grid is derived (s_c/2, 2 z_c)"
        turboboa_opts['nested'] = NestedRounder('A' if args.nested_arm == 'RCO' else args.nested_arm,
            p=args.nested_p, lam=args.nested_lambda, log_percol=args.log_percol)
        turboboa_opts['nested'].capture = args.capture_nested
        if args.capture_nested or args.nested_arm == 'RCO':
            assert args.w_bits == 3 and args.group_size == 128 and args.dump_dir
            assert not (args.act_order_row or args.act_order_col or args.rco_db_options or args.layer_options)
        if args.nested_arm == 'RCO':
            assert args.mask_dir
    
    return qconfigs, turboboa_opts, hyperparams


def set_qmodel_path(args, qmodel_dir="qmodels"):
    qmodel_dir += "/boa" if args.n_quant_rows == 1 else "/turboboa"
    qmodel_name = f"{args.llm_name}-w{args.w_bits}g{args.group_size}-{args.calib_data}-{args.qparam_comput.lower()}-n_quant_rows_{args.n_quant_rows}"
    if args.group_size == -1:
        qmodel_name = qmodel_name.replace("g-1", "")
    if args.consider_dX:
        qmodel_name += f"-F2-alpha_{args.alpha}"
    if not args.adaptive_qparam:
        qmodel_name += "-fixed_qparam"
    if args.refine_qparam:
        qmodel_name += "-F3"
    if args.act_order_col:
        qmodel_name += "-col"
    if args.act_order_row:
        qmodel_name += "-row"

    return f"{qmodel_dir}/{qmodel_name}"
