"""Training, evaluation and prediction commands."""
import argparse
from pathlib import Path
from .config import load_config


def main(argv=None):
    parser = argparse.ArgumentParser(prog="syndra-tcm")
    parser.add_argument("--config")
    parser.add_argument("--override")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("validate-config")
    subparsers.add_parser("train-stage1")
    second = subparsers.add_parser("train-stage2")
    second.add_argument("--stage1", required=True)
    second.add_argument("--device")
    for command in ("predict", "evaluate"):
        predict = subparsers.add_parser(command)
        predict.add_argument("--checkpoint", required=True)
        predict.add_argument("--input", required=True)
        predict.add_argument("--output", required=True)
        predict.add_argument("--device", required=True)
        if command == "evaluate":
            predict.add_argument("--stage1-baseline", action="store_true",
                                 help="Evaluate a stage-1 checkpoint without Gate (ablation only)")
    args = parser.parse_args(argv)
    if args.command in {"train-stage2", "predict", "evaluate"}:
        if args.config is not None or args.override is not None:
            parser.error("--config and --override apply only to validate-config and train-stage1; "
                         "this command uses its checkpoint configuration")
    else:
        if args.config is None:
            args.config = "config/default.yaml"
    if args.command == "validate-config":
        config = load_config(Path(args.config), args.override)
        print(f"valid configuration; seed={config['seed']}")
    elif args.command == "train-stage1":
        from .pipeline import train_stage1
        print(train_stage1(load_config(args.config, args.override)))
    elif args.command == "train-stage2":
        from .pipeline import train_stage2
        print(train_stage2(args.stage1, device_override=args.device))
    else:
        from .pipeline import predict
        print(predict(args.checkpoint, args.input, args.output, device=args.device,
                      labeled=args.command == "evaluate",
                      stage1_baseline=getattr(args, "stage1_baseline", False)))


if __name__ == "__main__":
    main()

