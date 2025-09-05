# pyright: basic
from typing import Iterable

import polars as pl
import torch
import zuko
from torch.utils.data import DataLoader, Dataset, random_split
from tqdm import tqdm, trange

DATASET_PATH = "data/dataset.parquet"
BATCH_SIZE = 2**9
CONTEXT_SIZE = 50
EPOCHS = 100
VAL_FRACTION = 0.2


class LightcurveDataset(Dataset[torch.Tensor]):
    def __init__(self):
        df = (
            pl.scan_parquet(DATASET_PATH)
            .select("hmjd", "mag")
            .filter(~pl.col("hmjd").list.contains(None))
            .with_columns(
                dt=pl.col("hmjd").list.diff().list.eval(pl.first().fill_null(0))
            )
            .filter(~pl.col("hmjd").list.contains(None))
            .select("dt", "mag")
        )

        stats = (
            df.select(
                dt_mean=pl.col("dt").explode().mean(),
                dt_std=pl.col("dt").explode().std(),
                mag_mean=pl.col("mag").explode().mean(),
                mag_std=pl.col("mag").explode().std(),
            )
            .collect(engine="streaming")
            .row(0, named=True)
        )

        self.df = (
            df.with_columns(
                dt=(pl.col("dt") - stats["dt_mean"]) / stats["dt_std"],
                mag=(pl.col("mag") - stats["mag_mean"]) / stats["mag_std"],
            )
            .select("dt", "mag")
            # .limit(100 * BATCH_SIZE)
            .collect(engine="streaming")
        )

        self.len = self.df.height

    def __len__(self):
        return self.len

    def __getitem__(self, index: int):
        row = self.df.row(index)
        return (
            torch.Tensor(row)
            .unfold(dimension=1, size=CONTEXT_SIZE, step=1)
            .permute(1, 2, 0)
        )


class MAF(torch.nn.Module):
    def __init__(
        self,
        features: int,
        passes: int,
        transforms: int,
        hidden_features: Iterable[int],
    ):
        super(MAF, self).__init__()
        self.flow = zuko.flows.MAF(
            features=features,
            passes=passes,
            transforms=transforms,
            hidden_features=hidden_features,
            activation=torch.nn.ReLU,
        )

    def forward(self, x):
        x = self.flow().log_prob(x)
        return x


def collate_fn(
    list_batch: list[torch.Tensor],
) -> torch.Tensor:
    batch = torch.cat(list_batch)
    batch_x = batch[:].flatten(start_dim=1)
    return batch_x


def main():
    torch.manual_seed(42)
    dataset = LightcurveDataset()
    val_size = int(len(dataset) * VAL_FRACTION)
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=8,
        pin_memory=True,
        persistent_workers=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=8,
        pin_memory=True,
        persistent_workers=True,
    )

    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)
    print(device)

    model = MAF(
        features=CONTEXT_SIZE * 2,
        passes=CONTEXT_SIZE,
        transforms=5,
        hidden_features=(128, 128),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

    print(model.flow)

    scaler = torch.amp.GradScaler(device_str)

    best_val_loss = float("inf")
    stop_current = 0
    stop_total = 6
    for epoch in trange(EPOCHS, desc="Epochs"):
        batch: torch.Tensor

        model.train()
        total_loss = 0.0
        total_samples = 0
        for batch in tqdm(train_loader, leave=False):
            batch = batch.to(device, non_blocking=True)

            optimizer.zero_grad()
            with torch.amp.autocast(device_str):
                y = model(batch)
                loss: torch.Tensor = -y.mean()  # pyright: ignore
            if not torch.isfinite(loss):
                print("Non-finite loss detected!")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item() * batch.size(0)
            total_samples += batch.size(0)
        avg_loss = total_loss / total_samples

        model.eval()
        val_loss = 0.0
        val_samples = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device, non_blocking=True)
                with torch.amp.autocast(device_str):
                    y = model(batch)
                    loss = -y.mean()
                val_loss += loss.item() * batch.size(0)
                val_samples += batch.size(0)
        avg_val_loss = val_loss / val_samples

        if avg_val_loss < best_val_loss:
            stop_current = 0
            best_val_loss = avg_val_loss
            best_state = model.state_dict()
            torch.save(best_state, f"data/best_maf3.pt")
        else:
            stop_current += 1
            print(f"Early stopping progress: {stop_current}/{stop_total}")
        print(
            f"\nEpoch {epoch + 1}/{EPOCHS} | Train Loss: {avg_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Best Val: {best_val_loss:.4f}"
        )

        if stop_current >= stop_total:
            best_state = model.state_dict()
            torch.save(best_state, f"data/best_maf3_{epoch + 1}.pt")
            exit()


if __name__ == "__main__":
    main()
