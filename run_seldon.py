from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl
import torch
from omegaconf import OmegaConf
from TAE.models.factory import get_module

filters = {"decam-g": "desg", "decam-r": "desr"}
colors = {"decam-g": "#7DDEB2", "decam-r": "#DC267F"}
fluxcal_per_ujy = 10 ** (0.4 * (27.5 - 23.9))


def load_model():
    torch.set_num_threads(2)
    run = Path(".venv/seldon-weights") / "ModularSELDON_l6_b256_e256_o256_d256_elasticc_version_5_seldon_v1.3.0"
    cfg = OmegaConf.load(run / "hparams.yaml")
    model_config = OmegaConf.to_container(cfg.model_params.config, resolve=True)
    model = get_module(cfg.model_params.name, model_config)
    weights = torch.load(run / "best.ckpt", map_location="cpu", weights_only=True)["state_dict"]
    model_weights = {
        key.removeprefix("model."): value
        for key, value in weights.items()
        if key.startswith("model.")
    }
    model.load_state_dict(model_weights)
    return model.eval()


def read_decam_curve(object_name):
    return (
        pl.read_parquet("data/shadow_light_curves.parquet")
        .filter(pl.col("name") == object_name)
        .select("mjd", "flux", "flux_err", "filter", "stream", "is_upper_limit")
        .explode(pl.all())
        .filter(
            pl.col("stream") == "portal_photometry",
            pl.col("filter").is_in(list(filters)),
            ~pl.col("is_upper_limit").fill_null(False),
            pl.all_horizontal(pl.col("mjd", "flux", "flux_err").is_finite()),
            pl.col("flux_err") >= 0,
        )
        .sort("mjd")
    )


@torch.inference_mode()
def encode_seldon(model, lc, band_ids, mjd0):
    time = torch.tensor(lc["mjd"].to_numpy() - mjd0, dtype=torch.float32)[None]
    flux = torch.tensor(lc["flux"].to_numpy() * fluxcal_per_ujy, dtype=torch.float32)[None]
    err = torch.tensor(lc["flux_err"].to_numpy() * fluxcal_per_ujy, dtype=torch.float32)[None]
    band = torch.tensor(lc["filter"].replace_strict(band_ids).to_list())[None]
    detection = torch.ones_like(band)
    inputs = model.preprocess(time, flux, err, band, detection)
    memory, _ = model.encode(*inputs, mask=torch.ones_like(band, dtype=torch.bool))
    z, _, _, _ = model.compute_approximate_posterior(memory)
    return z


if __name__ == "__main__":
    object_name = "SN2026jmu"
    model = load_model()
    band_ids = {name: model.band_embedding.bandpass[band] for name, band in filters.items()}
    lc = read_decam_curve(object_name)

    mjd = lc["mjd"].to_numpy()
    grid = torch.linspace(0, mjd[-1] - mjd[0], 250)[None]
    grid_mjd = mjd[0] + grid[0].double().numpy()

    fig, ax = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
    with torch.inference_mode():
        z = encode_seldon(model, lc, band_ids, mjd[0])
        for name, idx in band_ids.items():
            grid_band = torch.full_like(grid, idx, dtype=torch.long)
            pred, _, _ = model.decode(z, grid, grid_band)
            assert torch.isfinite(pred).all() and pred.numel() == grid.numel()

            points = lc.filter(pl.col("filter") == name)
            at_obs = torch.tensor(points["mjd"].to_numpy() - mjd[0], dtype=torch.float32)[None]
            obs_band = torch.full_like(at_obs, idx, dtype=torch.long)
            pred_obs, _, _ = model.decode(z, at_obs, obs_band)
            residual = points["flux"].to_numpy() - pred_obs.squeeze(0).numpy() / fluxcal_per_ujy
            rmse = (residual**2).mean() ** 0.5
            print(f"{name} ({points.height} points) reconstruction RMSE {rmse:.2f} µJy")

            ax.errorbar(
                points["mjd"], points["flux"], yerr=points["flux_err"],
                fmt="o", markersize=5, alpha=0.7, color=colors[name], label=name,
            )
            ax.plot(grid_mjd, pred[0].numpy() / fluxcal_per_ujy, color=colors[name])
    ax.set(xlabel="MJD", ylabel="Flux (µJy)", title=f"{object_name} · SELDON reconstruction")
    ax.grid(linestyle="--", linewidth=0.5)
    ax.legend()
    fig.savefig(f"{object_name}_seldon.png", dpi=180)
