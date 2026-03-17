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
source /tmp2/howard/venv_manager/llm-distill/bin/activate
pip install -r requirements.txt
```

## How to Use

1. Convert to teacher input format
2. Generate response by teacher

### 1. Convert to Teacher Input Format

Convert each dataset separately (formats differ by dataset):

```bash
python core/gen_teacherinput/convert_mmlu_to_teacherinput.py
python core/gen_teacherinput/convert_gsm8k_to_teacherinput.py
python core/gen_teacherinput/convert_humaneval_to_teacherinput.py
python core/gen_teacherinput/convert_tw_instruct_500k_to_teacherinput.py
```

Optional path arguments:

```bash
# mmlu / gsm8k
python core/gen_teacherinput/convert_mmlu_to_teacherinput.py --input-root <dataset_root> --output-dir <output_dir>
python core/gen_teacherinput/convert_gsm8k_to_teacherinput.py --input-root <dataset_root> --output-dir <output_dir>

# humaneval / tw-instruct-500k
python core/gen_teacherinput/convert_humaneval_to_teacherinput.py --input-file <input_parquet> --output-file <output_jsonl>
python core/gen_teacherinput/convert_tw_instruct_500k_to_teacherinput.py --input-file <input_jsonl> --output-file <output_jsonl>
```

Output format follows `TeacherInput` schema:

```json
{
  "id": "string",
  "question": "string",
  "image": null,
  "metadata": {}
}
```

Output Path
- `/mnt/share_data_78/howard/data/mmlu/teacher_input`
- `/mnt/share_data_78/howard/data/gsm8k/teacher_input`
- `/mnt/share_data_78/howard/data/humaneval/teacher_input`
- `/mnt/share_data_78/howard/data/tw-instruct-500k/teacher_input`

### 2. Generate response by teacher

Run teacher LLM generation from teacher-input JSONL:

```bash
python core/teacher_gen/run_teacher_gen.py --config configs/teacher.yml
```

Required config fields in `configs/teacher.yml` and `configs/prompt/default.yml`:

```yaml
dataset:
  data_path: /path/to/teacher_input.jsonl

teacher:
  platform: vllm # or llama_server
  model: /path/to/model_or_model_id
  url: http://localhost:3132/v1/chat/completions
  output_parser_mode: str # only: str, json
  prompt_config: configs/prompt/default.yml

output_path: results/teacher_responses.jsonl
```
### 3. Finetune Student

Convert teacher responses to student input format, then run SFT.

**Step 1 — Convert format:**

```bash
python -m core.student_sft.convert_to_student_format \
    --input results/teacher_responses.jsonl \
    --output data/student_inputs.jsonl
```

Output format follows `StudentInput` schema:


**Step 2 — Run SFT:**

```bash
python -m core.student_sft.unsloth_sft --config configs/sample_student.yml
```

See [`configs/sample_student.yml`](configs/sample_student.yml) for all available options.

