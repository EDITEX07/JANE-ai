import argparse
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

p = argparse.ArgumentParser()
p.add_argument("--base", default="Qwen/Qwen2.5-1.5B-Instruct")
p.add_argument("--adapter", default="./artifacts/jane-lora")
p.add_argument("--output", default="./artifacts/jane-merged")
a = p.parse_args()
base = AutoModelForCausalLM.from_pretrained(a.base, device_map="auto")
model = PeftModel.from_pretrained(base, a.adapter).merge_and_unload()
model.save_pretrained(a.output, safe_serialization=True)
AutoTokenizer.from_pretrained(a.base).save_pretrained(a.output)
print("Merged model saved. Verify license and run evaluation before serving.")
