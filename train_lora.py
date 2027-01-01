import argparse, yaml
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig
import torch

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/training.yaml")
    args = p.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"], use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant = None
    if cfg.get("load_in_4bit", True):
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=cfg.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_compute_dtype=torch.bfloat16 if cfg.get("bnb_4bit_compute_dtype") == "bfloat16" else torch.float16,
        )
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_name"], quantization_config=quant, device_map="auto"
    )
    ds = load_dataset("json", data_files={
        "train": cfg["dataset_path"], "validation": cfg["validation_path"]
    })
    def format_row(row):
        return {"text": tokenizer.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=False)}
    ds = ds.map(format_row)
    lora = LoraConfig(
        r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"], bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]
    )
    train_args = SFTConfig(
        output_dir=cfg["output_dir"],
        num_train_epochs=cfg["num_train_epochs"],
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        learning_rate=cfg["learning_rate"],
        logging_steps=cfg["logging_steps"], save_steps=cfg["save_steps"],
        max_seq_length=cfg["max_seq_length"],
        dataset_text_field="text", packing=False,
        report_to="none"
    )
    trainer = SFTTrainer(
        model=model, args=train_args, train_dataset=ds["train"],
        eval_dataset=ds["validation"], peft_config=lora
    )
    trainer.train()
    trainer.save_model(cfg["output_dir"])
    tokenizer.save_pretrained(cfg["output_dir"])
    print("Training finished. Evaluate before deployment.")

if __name__ == "__main__":
    main()
