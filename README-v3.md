# Shadow DECam similarity notebook

Open `shadow_decam_similarity_v3.ipynb` from the repository root. The notebook uses the committed cohort, latent vectors, and fit predictions under `data/shadow_similarity_v3`. These tables contain the inputs for the 1,189-object comparison. The SELDON checkpoint is used to evaluate uncertainty for the displayed light curves.

## Set up the notebook kernel

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-v3.txt
.venv/bin/python -m ipykernel install --user --name myenv --display-name venv-skai
```

Select `venv-skai` in Jupyter. Download the checkpoint and matching configuration from the pinned [SELDON weights release](https://huggingface.co/jackobrien/seldon/tree/7740deeef1750e2a54484cfa3caf2b6df9ed580c):

```sh
run=ModularSELDON_l6_b256_e256_o256_d256_elasticc_version_5_seldon_v1.3.0
dest=".venv/seldon-weights/$run"
source_url="https://huggingface.co/jackobrien/seldon/resolve/7740deeef1750e2a54484cfa3caf2b6df9ed580c/$run"
mkdir -p "$dest"
curl -fL "$source_url/hparams.yaml" -o "$dest/hparams.yaml"
curl -fL "$source_url/checkpoints/best.ckpt" -o "$dest/best.ckpt"
```

The first SELDON run may also download filter response curves through `sncosmo`.
