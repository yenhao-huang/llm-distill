lib/student/base_finetune.py

BaseFinetune() # abstract class
1. load_model_tokenizer
pass
2. load_data
pass
3. finetune
pass

lib/student/unsloth_finetune.py
load_model_tokenizer(), example

model, tokenizer = FastModel.from_pretrained(
    model_name = "unsloth/gemma-3-4b-it",
    max_seq_length = 2048, # Choose any for long context!
    load_in_4bit = True,  # 4 bit quantization to reduce memory
    load_in_8bit = False, # [NEW!] A bit more accurate, uses 2x memory
    full_finetuning = False, # [NEW!] We have full finetuning now!
    # token = "YOUR_HF_TOKEN", # HF Token for gated models
)

model = FastModel.get_peft_model(
    model,
    finetune_vision_layers     = False, # Turn off for just text!
    finetune_language_layers   = True,  # Should leave on!
    finetune_attention_modules = True,  # Attention good for GRPO
    finetune_mlp_modules       = True,  # Should leave on always!

    r = 8,           # Larger = higher accuracy, but might overfit
    lora_alpha = 8,  # Recommended alpha == r at least
    lora_dropout = 0,
    bias = "none",
    random_state = 3407,
)
if self.chat_template_name:
  tokenizer = get_chat_template(
    tokenizer,
    chat_template = chat_template_name, # e.g., "gemma-3"
)

return model, tokenizer

load_data()
input: StudentInput format
output: conversation format

def convert_to_conversation(sample):
    conversation = [
        { "role": "user",
          "content" : [
            {"type" : "text",  "text"  : sample.instruction},
            {"type" : "image", "image" : sample.image} ] # if self.mode == "vision"
        },
        { "role" : "assistant",
          "content" : [
            {"type" : "text",  "text"  : sample.label} ]
        },
    ]
    return { "messages" : conversation }



finetune()
a. _init_sft_cofnig()
from unsloth.trainer import UnslothVisionDataCollator
from trl import SFTTrainer, SFTConfig

FastVisionModel.for_training(model) # Enable for training!
if self.mode == "vision":
  vision_data_collecter = UnslothVisionDataCollator(model, tokenizer)

trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    data_collecter = vision_data_collecter(model, toknizer)
    train_dataset = train_dataset,
    eval_dataset = eval_Dataset,
    args = SFTConfig(
        dataset_text_field = "text",
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 4, # Use GA to mimic batch size!
        warmup_steps = 5,
        # num_train_epochs = 1, # Set this for 1 full training run.
        max_steps = 30,
        learning_rate = 2e-4, # Reduce to 2e-5 for long training runs
        logging_steps = 1,
        optim = "adamw_8bit",
        weight_decay = 0.001,
        lr_scheduler_type = "linear",
        seed = 3407,
        report_to = "none", # Use TrackIO/WandB etc
    ),
)
trainer_stats = trainer.train()