# README aul6gj4

`exp1` is an experiment bundle for running teacher response generation across multiple prepared datasets.

It contains:

- `exp/exp1/configs/`: one config per teacher-input dataset file
- `exp/exp1/run_teacher_gen_from_configs.sh`: batch runner that executes all configs in `exp/exp1/configs/`

The configs in `exp1` cover teacher-input sources from:

- MMLU
- GSM8K
- HumanEval
- tw-instruct-500k

Outputs are configured to be saved under `results/exp1/teacher_responses/<dataset>/`.
