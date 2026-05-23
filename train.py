import os
import time
import argparse
import torch
from torch.utils.data import DataLoader
from config import ClownfishConfig
from dataset import load_and_tokenize, ClownfishDataset
from model import Clownfish

def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--max-iters", type=int, default=None)
    return p.parse_args()

def main():
    args = get_args()
    cfg = ClownfishConfig()
    if args.max_iters is not None:
        cfg.max_iters = args.max_iters
    ids, enc, total_tokens = load_and_tokenize(cfg)
    print(f"Loaded {total_tokens} tokens, vocab {cfg.vocab_size}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Clownfish(cfg).to(device)
    print(f"Clownfish (Kong) params: {model.get_num_params()/1e6:.2f}M on {device}")
    ds = ClownfishDataset(ids, cfg.block_size)
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, betas=(cfg.beta1, cfg.beta2), weight_decay=cfg.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda"))
    model.train()
    start_time = time.time()
    data_iter = iter(loader)
    for step in range(cfg.max_iters):
        try:
            x, y = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            x, y = next(data_iter)
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=(device == "cuda"), dtype=torch.float16):
            _, loss = model(x, y)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        if step % cfg.log_interval == 0:
            elapsed = time.time() - start_time
            print(f"step {step} loss {loss.item():.4f} time {elapsed:.1f}s")
        if step > 0 and step % cfg.save_interval == 0:
            os.makedirs(cfg.model_dir, exist_ok=True)
            ckpt_path = os.path.join(cfg.model_dir, f"clownfish_step{step}.pt")
            torch.save({
                "model_state": model.state_dict(),
                "config_dict": cfg.to_dict(),
                "step": step,
                "loss": loss.item()
            }, ckpt_path)
            print(f"saved {ckpt_path}")
    os.makedirs(cfg.model_dir, exist_ok=True)
    final_path = os.path.join(cfg.model_dir, f"clownfish_final.pt")
    final_loss = loss.item() if 'loss' in locals() else 0.0
    torch.save({
        "model_state": model.state_dict(),
        "config_dict": cfg.to_dict(),
        "step": cfg.max_iters,
        "loss": final_loss
    }, final_path)
    print(f"final saved {final_path}")

if __name__ == "__main__":
    main()
