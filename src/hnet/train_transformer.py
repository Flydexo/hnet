"""Train the Transformer with the notebook's next-token training loop."""

import os
from pathlib import Path

import hydra
import torch
import trackio
from datasets import load_dataset
from dotenv import load_dotenv
from hydra.utils import get_original_cwd
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from hnet.transformer import Transformer

TOKENIZER = {"<pad>": 0, "A": 1, "T": 2, "C": 3, "G": 4, "N": 5}


@hydra.main(version_base="1.3", config_path="conf", config_name="transformer")
def main(cfg: DictConfig) -> None:
    load_dotenv(Path(get_original_cwd()) / ".env")
    device = torch.device(cfg.device)
    context_len = cfg.model.context_len
    model = Transformer(**cfg.model).to(device)
    dataset = load_dataset(
        cfg.data.name, split=cfg.data.split, token=os.getenv("HF_TOKEN") or None
    )
    dataset = dataset.shuffle(seed=cfg.data.shuffle_seed).with_format("torch")
    dataloader = DataLoader(
        dataset, num_workers=cfg.data.num_workers, batch_size=cfg.data.batch_size
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.optimizer.lr)
    loss = nn.CrossEntropyLoss()
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    trackio.init(
        project=cfg.trackio.project,
        name=cfg.trackio.run_name,
        config={
            **OmegaConf.to_container(cfg, resolve=True),
            "total_params": total_params,
            "trainable_params": trainable_params,
        },
    )
    try:
        for i, batch in enumerate(dataloader):
            sequences = batch["sequence"]
            encoded_sequences = [torch.tensor([TOKENIZER[c] for c in seq]) for seq in sequences]
            padded = pad_sequence(encoded_sequences, batch_first=True, padding_value=0)
            chunks_in_batch = len(sequences) * (encoded_sequences[0].shape[-1] // context_len)
            input_ids = padded.view(chunks_in_batch, -1)[..., :context_len].to(device)
            logits = model(input_ids)[:, :-1, :].transpose(-2, -1)
            target = input_ids[..., 1:]
            batch_loss = loss(logits, target)
            batch_loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            loss_value = batch_loss.item()
            trackio.log({"train/loss": loss_value}, step=i)
            print(loss_value, f"{i / len(dataloader) * 100}%")
    finally:
        trackio.finish()

    print(f"Total: {total_params:,} | Trainable: {trainable_params:,}")


if __name__ == "__main__":
    main()
