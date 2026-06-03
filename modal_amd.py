#!/usr/bin/env python3
"""Modal.com GPU functions for AMD ROCm cloud inference."""
import modal

app = modal.App("amd-inference")

image = modal.Image.from_registry("rocm/dev-ubuntu-22.04:5.7").pip_install(
    "torch", "transformers", "accelerate"
)

@app.function(gpu="A10G", image=image, timeout=300)
def generate(prompt: str, model: str = "meta-llama/Llama-3-8B", max_tokens: int = 256):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    
    print(f"Loading {model}...")
    tokenizer = AutoTokenizer.from_pretrained(model)
    model = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.float16, device_map="auto")
    
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    outputs = model.generate(**inputs, max_new_tokens=max_tokens)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

@app.local_entrypoint()
def main(prompt: str = "Hello, how are you?"):
    result = generate.remote(prompt)
    print(result)

if __name__ == "__main__":
    print("Use: modal run modal_amd.py --prompt 'Your prompt'")
