# pyright: basic
import polars as pl
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from csa_ad.train import MAF

DATASET_PATH = "data/dataset.parquet"
BATCH_SIZE = 2**11
# BATCH_SIZE = 2
CONTEXT_SIZE = 50


class LightcurveDataset(Dataset[torch.Tensor]):
    def __init__(self):
        df = (
            pl.scan_parquet(DATASET_PATH)
            .select("oid", "hmjd", "mag")
            .filter(~pl.col("hmjd").list.contains(None))
            .with_columns(
                dt=pl.col("hmjd").list.diff().list.eval(pl.first().fill_null(0))
            )
            .select("oid", "dt", "mag")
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

        print(stats)

        self.df = (
            df.with_columns(
                dt=(pl.col("dt") - stats["dt_mean"]) / stats["dt_std"],
                mag=(pl.col("mag") - stats["mag_mean"]) / stats["mag_std"],
            )
            .select("oid", "dt", "mag")
            # .limit(100 * BATCH_SIZE)
            .collect(engine="streaming")
        )
        self.len = self.df.height

    def __len__(self):
        return self.len

    def __getitem__(self, index: int):
        oid, *x = self.df.row(index)
        x = (
            torch.Tensor(x)
            .unfold(dimension=1, size=CONTEXT_SIZE, step=1)
            .permute(1, 2, 0)
        )
        oid = [oid] * len(x)

        return oid, x


def collate_fn(
    list_batch: list[tuple[list[int], torch.Tensor]],
) -> tuple[list[int], torch.Tensor]:
    batch_oid = [oid for oids, _ in list_batch for oid in oids]
    batch_x = torch.cat([x for _, x in list_batch]).flatten(start_dim=1)
    return batch_oid, batch_x


def main():
    torch.manual_seed(42)
    dataset = LightcurveDataset()
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=8,
        # num_workers=1,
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

    model.load_state_dict(torch.load("data/best_maf3_16.pt"))
    model = model.to(device)
    model.eval()

    results = []
    batch_oid: torch.Tensor
    batch_x: torch.Tensor
    with torch.no_grad():
        for batch_oid, batch_x in tqdm(loader):
            batch_x = batch_x.to(device, non_blocking=True)
            log_probs = model(batch_x)

            df = pl.DataFrame(
                {"oid": batch_oid, "log_probs": log_probs.detach().cpu().numpy()},
                {"oid": int, "log_probs": float},
            )
            results.append(df)
    df: pl.DataFrame = (
        pl.concat(results)
        .group_by("oid")
        .agg(
            mean_log_prob=pl.col("log_probs").mean(),
            min_log_prob=pl.col("log_probs").min(),
        )
    )
    print(df)

    df.write_parquet("data/eval_probs2.parquet")


if __name__ == "__main__":
    main()
