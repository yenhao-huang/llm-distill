# Dataset Overview

## MMLU

**Teacher input:** `/mnt/share_data_78/howard/data/mmlu/teacher_input/`

| File | Examples |
|---|---|
| mmlu_auxiliary_train_teacher_input.jsonl | 99,842 |
| mmlu_train_teacher_input.jsonl | 99,842 |
| mmlu_test_teacher_input.jsonl | 28,084 |
| mmlu_validation_teacher_input.jsonl | 3,062 |
| mmlu_dev_teacher_input.jsonl | 570 |
| **Total** | **231,400** |

> Note: test/validation/dev counts are 2x the raw split size — each question has 2 prompt variants.
> `auxiliary_train` 和 `train` 是同一份資料，只是生成時走的 code path 不同（metadata 中 subject/split 欄位有差異）。

---

## GSM8K

**Teacher input:** `/mnt/share_data_78/howard/data/gsm8k/teacher_input/`

| File | Examples |
|---|---|
| gsm8k_main_train_teacher_input.jsonl | 7,473 |
| gsm8k_socratic_train_teacher_input.jsonl | 7,473 |
| gsm8k_main_test_teacher_input.jsonl | 1,319 |
| gsm8k_socratic_test_teacher_input.jsonl | 1,319 |
| **Total** | **17,584** |

> Two configs: `main` and `socratic` (same questions, different prompt styles).

---

## tw-instruct-500k

**Teacher input:** `/mnt/share_data_78/howard/data/tw-instruct-500k/teacher_input/`

| File | Examples |
|---|---|
| tw_instruct_500k_teacher_input.jsonl | 500,000 |
