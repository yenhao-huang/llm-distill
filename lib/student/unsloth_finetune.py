from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple

from lib.student.base_finetune import BaseFinetune
from lib.schemas import StudentInput


Mode = Literal["text", "vision"]


@dataclass
class ModelInitPayload:
    model_name: str
    mode: Mode = "text"
    max_seq_length: int = 2048
    load_in_4bit: bool = True
    load_in_8bit: bool = False
    full_finetuning: bool = False
    chat_template_name: Optional[str] = None
    # LoRA
    r: int = 8
    lora_alpha: int = 8
    lora_dropout: float = 0.0


@dataclass
class SFTPayload:
    output_dir: str = "outputs"
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    warmup_steps: int = 5
    max_steps: int = -1
    num_train_epochs: int = 5
    learning_rate: float = 2e-4
    logging_steps: int = 1
    optim: str = "adamw_8bit"
    weight_decay: float = 0.001
    lr_scheduler_type: str = "linear"
    seed: int = 3407
    report_to: str = "none"


class UnslothFinetune(BaseFinetune):
    def __init__(self, model_payload: ModelInitPayload, sft_payload: Optional[SFTPayload] = None):
        self.model_payload = model_payload
        self.sft_payload = sft_payload

        self.model = None
        self.tokenizer = None
        self.train_dataset = None
        self.eval_dataset = None

    def load_model_tokenizer(self) -> Tuple[Any, Any]:
        if self.model_payload.mode == "vision":
            from unsloth import FastVisionModel
            model, tokenizer = FastVisionModel.from_pretrained(
                model_name=self.model_payload.model_name,
                max_seq_length=self.model_payload.max_seq_length,
                load_in_4bit=self.model_payload.load_in_4bit,
                load_in_8bit=self.model_payload.load_in_8bit,
                full_finetuning=self.model_payload.full_finetuning,
            )
            model = FastVisionModel.get_peft_model(
                model,
                finetune_vision_layers=True,
                finetune_language_layers=True,
                finetune_attention_modules=True,
                finetune_mlp_modules=True,
                r=self.model_payload.r,
                lora_alpha=self.model_payload.lora_alpha,
                lora_dropout=self.model_payload.lora_dropout,
                bias="none",
                random_state=self.sft_payload.seed,
            )
        else:
            from unsloth import FastModel
            model, tokenizer = FastModel.from_pretrained(
                model_name=self.model_payload.model_name,
                max_seq_length=self.model_payload.max_seq_length,
                load_in_4bit=self.model_payload.load_in_4bit,
                load_in_8bit=self.model_payload.load_in_8bit,
                full_finetuning=self.model_payload.full_finetuning,
            )
            model = FastModel.get_peft_model(
                model,
                finetune_vision_layers=False,
                finetune_language_layers=True,
                finetune_attention_modules=True,
                finetune_mlp_modules=True,
                r=self.model_payload.r,
                lora_alpha=self.model_payload.lora_alpha,
                lora_dropout=self.model_payload.lora_dropout,
                bias="none",
                random_state=self.sft_payload.seed,
            )

        if self.model_payload.chat_template_name:
            from unsloth.chat_templates import get_chat_template
            tokenizer = get_chat_template(tokenizer, chat_template=self.model_payload.chat_template_name)

        self.model = model
        self.tokenizer = tokenizer
        return model, tokenizer

    def load_model_tokenizer_inference(self) -> Tuple[Any, Any]:
        if self.model_payload.mode == "vision":
            from unsloth import FastVisionModel
            model, tokenizer = FastVisionModel.from_pretrained(
                model_name=self.model_payload.model_name,
                max_seq_length=self.model_payload.max_seq_length,
                load_in_4bit=self.model_payload.load_in_4bit,
                load_in_8bit=self.model_payload.load_in_8bit,
                full_finetuning=self.model_payload.full_finetuning,
            )
        else:
            from unsloth import FastModel
            model, tokenizer = FastModel.from_pretrained(
                model_name=self.model_payload.model_name,
                max_seq_length=self.model_payload.max_seq_length,
                load_in_4bit=self.model_payload.load_in_4bit,
                load_in_8bit=self.model_payload.load_in_8bit,
                full_finetuning=self.model_payload.full_finetuning,
            )

        if self.model_payload.chat_template_name:
            from unsloth.chat_templates import get_chat_template
            tokenizer = get_chat_template(tokenizer, chat_template=self.model_payload.chat_template_name)

        self.model = model
        self.tokenizer = tokenizer
        return model, tokenizer

    def _convert_to_sft_input(self, sample: StudentInput) -> Dict[str, Any]:
        user_content = [{"type": "text", "text": sample.instruction}]
        if self.model_payload.mode == "vision" and sample.image:
            user_content.append({"type": "image", "image": sample.image})
        messages = [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": [{"type": "text", "text": sample.label}]},
        ]
        return {"text": self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)}

    def load_data(self, samples: List[StudentInput], eval_samples: Optional[List[StudentInput]] = None) -> Any:
        from datasets import Dataset

        self.train_dataset = Dataset.from_list([self._convert_to_sft_input(s) for s in samples])
        if eval_samples:
            self.eval_dataset = Dataset.from_list([self._convert_to_sft_input(s) for s in eval_samples])
        return self.train_dataset

    def _init_sft_config(self) -> Any:
        from trl import SFTConfig
        return SFTConfig(
            dataset_text_field="text",
            per_device_train_batch_size=self.sft_payload.per_device_train_batch_size,
            gradient_accumulation_steps=self.sft_payload.gradient_accumulation_steps,
            warmup_steps=self.sft_payload.warmup_steps,
            max_steps=self.sft_payload.max_steps,
            num_train_epochs=self.sft_payload.num_train_epochs,
            learning_rate=self.sft_payload.learning_rate,
            logging_steps=self.sft_payload.logging_steps,
            optim=self.sft_payload.optim,
            weight_decay=self.sft_payload.weight_decay,
            lr_scheduler_type=self.sft_payload.lr_scheduler_type,
            seed=self.sft_payload.seed,
            report_to=self.sft_payload.report_to,
            output_dir=self.sft_payload.output_dir,
        )

    def finetune(self) -> Any:
        from trl import SFTTrainer

        if self.model_payload.mode == "vision":
            from unsloth import FastVisionModel
            from unsloth.trainer import UnslothVisionDataCollator
            FastVisionModel.for_training(self.model)
            data_collator = UnslothVisionDataCollator(self.model, self.tokenizer)
        else:
            from unsloth import FastModel
            FastModel.for_training(self.model)
            data_collator = None

        trainer = SFTTrainer(
            model=self.model,
            tokenizer=self.tokenizer,
            data_collator=data_collator,
            train_dataset=self.train_dataset,
            eval_dataset=self.eval_dataset,
            args=self._init_sft_config(),
        )
        return trainer.train()

    def inference(self, instruction: str, image: Any = None) -> Any:
        if self.model_payload.mode == "vision":
            return self.__inference_vision(instruction, image)
        else:
            return self.__inference_text(instruction)

    def __inference_text(self, instruction: str) -> List[str]:
        from unsloth import FastModel
        FastModel.for_inference(self.model)

        messages = [{
            "role": "user",
            "content": [{
                "type": "text",
                "text": instruction,
            }]
        }]
        inputs = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
            return_dict=True,
        )
        outputs = self.model.generate(
            **inputs.to("cuda"),
            max_new_tokens=4096,
            temperature=1.0, top_p=0.95, top_k=64,
        )
        return self.tokenizer.batch_decode(outputs)

    def __inference_vision(self, instruction: str, image: Any = None) -> None:
        from unsloth import FastVisionModel
        from transformers import TextStreamer
        FastVisionModel.for_inference(self.model)

        messages = [
            {"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": instruction}
            ]}
        ]
        input_text = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.tokenizer(
            image,
            input_text,
            add_special_tokens=False,
            return_tensors="pt",
        ).to("cuda")

        text_streamer = TextStreamer(self.tokenizer, skip_prompt=True)
        _ = self.model.generate(**inputs, streamer=text_streamer, max_new_tokens=4096,
                                use_cache=True, temperature=1.5, min_p=0.1)
