import os
import argparse
import torch
import tiktoken
from config import ClownfishConfig
from model import Clownfish

def get_args():
    p = argparse.ArgumentParser(description="Clownfish (Kong) inference chat")
    p.add_argument("--ckpt", type=str, default=None)
    p.add_argument("--prompt", type=str, default=None)
    p.add_argument("--max-tokens", type=int, default=50)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-k", type=int, default=40)
    return p.parse_args()

def load_model(ckpt_path, device):
    if ckpt_path is None:
        ckpt_path = os.path.join("models", "clownfish_final.pt")
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = ClownfishConfig.from_dict(ckpt["config_dict"])
    model = Clownfish(cfg).to(device)
    model.load_state_dict(ckpt["model_state"], strict=False)
    model.convert_to_int8()
    print("INT8 weights loaded (FP16 compute, all opts enabled)")
    model.eval()
    return model, cfg

def chat(model, enc, device, args):
    print("Clownfish (Kong) ready. Enter query or empty line to exit.")
    while True:
        try:
            user = input("q> ").strip()
        except EOFError:
            break
        if not user:
            break
        prompt = f"q: {user}\na: "
        ids = enc.encode(prompt)
        x = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
        y = model.generate(x, args.max_tokens, temperature=args.temperature, top_k=args.top_k)
        text = enc.decode(y[0].tolist())
        if "a: " in text:
            ans = text.split("a: ", 1)[1].split("\n")[0].strip()
        else:
            ans = text[len(prompt):].split("\n")[0].strip()
        print("a> " + ans)

def main():
    args = get_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg = load_model(args.ckpt, device)
    enc = tiktoken.get_encoding(cfg.tokenizer_name)
    print(f"Clownfish (Kong) loaded | params {model.get_num_params()/1e6:.2f}M | block {cfg.block_size}")
    if args.prompt:
        prompt = args.prompt if args.prompt.startswith("q:") else f"q: {args.prompt}\na: "
        ids = enc.encode(prompt)
        x = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
        y = model.generate(x, args.max_tokens, temperature=args.temperature, top_k=args.top_k)
        text = enc.decode(y[0].tolist())
        print(text)
    else:
        chat(model, enc, device, args)

if __name__ == "__main__":
    main()
