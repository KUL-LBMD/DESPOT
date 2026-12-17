# DESPOT

<img width="1787" height="950" alt="image" src="https://github.com/user-attachments/assets/622eb70e-68df-485c-bc76-ef8a5d943ac7" />

**Direction-Enhanced Scoring POTentials**

DESPOT is an anisotropic knowledge-based potential for scoring protein–ligand interactions. Unlike conventional isotropic approaches that capture only distance dependencies, DESPOT incorporates the directional preferences that govern molecular recognition. This enables both post-scoring of docking results and ligand-independent generation of molecular interaction fields (MIFs). On the CASF-2016 benchmark, DESPOT substantially outperforms isotropic knowledge-based potentials across all pose-discrimination and virtual screening tasks.

## Patch notes

### v1.1.0 (2026-12-17)

- **Bugfix for sulfonamides.** Atom typing of sulfonamide-containing molecules is fixed: These atom types were not properly parsed before, which meant they were not scored. Updated potentials and metadata are published as Zenodo version 1.1.0 (see [Download models and datasets](#3-download-models-and-datasets)). Scores for sulfonamide-containing ligands computed with earlier versions should be recomputed.
- **Migration from conda to [uv](https://docs.astral.sh/uv/).** `environment.yml` is replaced by `pyproject.toml` and a `uv.lock` file, so every user gets the same package versions. The environment is now one command (`uv sync`) and scripts run with `uv run`. OpenBabel is no longer installed with the environment; install it separately if you use `obabel` to prepare `.mol2` files.
- The 6HDT example files now live in `examples/`.

## Installation

### 1. Install uv

```bash
# Linux / macOS
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Open a new terminal afterwards. See the [uv documentation](https://docs.astral.sh/uv/getting-started/installation/) for other installation methods.

### 2. Clone and set up the environment

```bash
git clone https://github.com/KUL-LBMD/DESPOT.git
cd DESPOT
uv sync
```

`uv sync` creates a `.venv/` folder with the exact package versions from `uv.lock`, and installs DESPOT into it. If you have no suitable Python (3.10 or newer), uv downloads one. You do not need to activate the environment: run everything with `uv run` from the root of the repository, as shown below.

### 3. Download models and datasets

The pre-trained DESPOT models and datasets are on Zenodo: [10.5281/zenodo.25289901](https://zenodo.org/records/25289901) (version 1.1.0). Run the script from the **root of the repository**. It creates a `data/` directory and extracts the archives there, verifying each against its published MD5 checksum.

By default, only the two archives required to run DESPOT are downloaded: `metadata.tar.gz` and `potentials.tar.gz` (~3.1 GB).

```bash
# Essential only: metadata + potentials (~3.1 GB)
bash download_data.sh
```

To additionally download the optional benchmark and training sets (`casf_2016.tar.gz`, `crown_train.tar.gz` and `hiqbind_train.tar.gz`), pass the `--all` flag:

```bash
# All 5 archives (~32.6 GB download)
bash download_data.sh --all
```

If `data/` holds files from an older version, the script leaves them alone and warns you. Replace them with:

```bash
bash download_data.sh --force
```

| Archive | Contents | Download |
|---|---|---|
| `metadata.tar.gz` | Atom type definitions + training set metadata | default |
| `potentials.tar.gz` | Trained DESPOT models (DESPOT, DESPOT-iso and DESPOT-screen) | default |
| `casf_2016.tar.gz` | CASF-2016 benchmark set | `--all` |
| `crown_train.tar.gz` | CROWN training set | `--all` |
| `hiqbind_train.tar.gz` | HiQBind training set | `--all` |

The script requires Bash (on Windows, use WSL).

## Usage

All commands are run from the root of the repository.

### Inference

#### Pose scoring

Score a protein–ligand complex:

```bash
uv run python scripts/score_complex.py \
  -p examples/6hdt_receptor.mol2 \
  -l examples/6hdt_ligand.mol2 \
  -o my_score.csv \
  --bfac
```

| Option | Description |
|--------|-------------|
| `-p` / `--protein` | Path to receptor `.mol2` file **(required)** |
| `-l` / `--ligand` | Path to ligand (multi-)`.mol2` file **(required)** |
| `-o` / `--outpath` | Path to output CSV file **(required)** |
| `--bfac` | Write per-pose PDB files with atom-wise scores as B-factors |

The output CSV contains ligand identifiers and binding scores for DESPOT, DESPOT-iso, DESPOT-combo and DESPOT-screen, where lower (more negative) scores indicate stronger predicted binding affinity. The result for this example should match `examples/test_score.csv`.

#### MIF generation

Generate a molecular interaction field channel map:

```bash
uv run python scripts/make_voxel_channel.py \
  --protein examples/6hdt_receptor.mol2 \
  --pocket examples/6hdt_pocket.pqr \
  --channel O.co2_1 \
  --output my_voxel.pdb
```

| Option | Description |
|--------|-------------|
| `--protein` | Path to receptor `.mol2` file **(required)** |
| `--pocket` | Path to FPocket `.pqr` file for pocket definition **(required)** |
| `--channel` | Ligand atom type for the MIF channel (e.g., `O.co2_1`) **(required)** |
| `--output` | Path to output `.pdb` file, relative to the current directory **(required)** |

See the supplementary information of the paper for full atom type definitions.

#### Plotting interaction types

A Jupyter notebook is provided for plotting pairwise interactions. The notebook dependencies are an optional group, so start it with:

```bash
uv run --group notebook jupyter lab scripts/plot_interactions.ipynb
```

The `plot_anisotropy` function takes three arguments: a list of protein atom types, a list of ligand atom types, and a list of distances for creating Mollweide projections.

### Training

To retrain DESPOT from scratch (this needs the datasets from `bash download_data.sh --all`):

```bash
# 1. Count interactions and train models
uv run python scripts/train.py

# 2. Benchmark on CASF
uv run python scripts/benchmark_casf.py
```

## CROWN Dataset

DESPOT is trained on the [CROWN](https://github.com/KUL-LBMD/CROWN) (Curated Repository Of Well-resolved Non-covalent interactions) dataset, a curated collection of 193,374 protein–ligand complexes. The dataset can be browsed and searched interactively at [crown.lbmd.be](https://crown.lbmd.be), or downloaded in bulk from [Zenodo](https://zenodo.org/records/22828033) (version 2026-09).

## Citation

If you use DESPOT in your work, please cite:

Poelmans, R.; Bruncsics, B.; Arany, A.; Van Eynde, W.; Shemy, A.; Moreau, Y.; Voet, A. R. D. DESPOT: Direction-Enhanced Scoring POTentials for Scoring of Protein–Ligand Interactions. *J. Chem. Inf. Model.* **2026**. DOI: [10.1021/acs.jcim.6c02173](https://doi.org/10.1021/acs.jcim.6c02173)

```bibtex
@article{poelmans2026despot,
  author  = {Poelmans, Robin and Bruncsics, Bence and Arany, Adam and Van Eynde, Wout and Shemy, Ahmed and Moreau, Yves and Voet, Arnout R. D.},
  title   = {DESPOT: Direction-Enhanced Scoring POTentials for Scoring of Protein--Ligand Interactions},
  journal = {Journal of Chemical Information and Modeling},
  year    = {2026},
  doi     = {10.1021/acs.jcim.6c02173}
}
```

## License

DESPOT is licensed under the [MIT License](LICENSE). The CROWN dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Contact

Robin Poelmans

Laboratory for Biomolecular Modelling and Design, Department of Chemistry, KU Leuven

[robin.poelmans@kuleuven.be](mailto:robin.poelmans@kuleuven.be)
