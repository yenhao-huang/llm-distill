# llm-distill

LLM knowledge distillation toolkit.

## Project Structure

```
llm-distill/
├── core/       # Services — orchestration logic (imports from lib/)
├── lib/        # Library — reusable classes and utilities
├── ui/         # Frontend scripts
├── data/       # Input data
├── results/    # Output / experiment results
└── configs/    # Configuration files (YAML)
```

## Getting Started

```bash
pip install -r requirements.txt
```

## Usage

```bash
python core/<service>.py --config configs/<config>.yml
```
