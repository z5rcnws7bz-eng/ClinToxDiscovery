"""
Multi-seed stability analysis of the locked GINE evaluation.

WHAT THIS IS
------------
The pre-registered locked held-out evaluation (notebook 14) trained the GINE
graph network exactly once per partition, at a fixed epoch count, with a single
seed (42). On the random partition that run assigned probability 0.000 to all
ten CT_TOX-positive test molecules, giving AUPRC 0.064 - below prevalence.

This script holds the locked protocol completely fixed (same dataset, same
frozen partitions, same architecture, same hyperparameters, same fixed epoch
counts: 37 for random, 26 for scaffold) and varies ONLY the random seed. It
therefore measures how much of the locked GINE result is training-run variance.

This is a post-hoc stability analysis. It does NOT replace the locked result
and it is not model selection: no configuration is chosen using these numbers.
The pre-registered locked estimate remains the seed-42 run.

OUTPUTS
-------
results/gine_locked_multiseed_runs.csv      one row per (partition, seed)
results/gine_locked_multiseed_summary.csv   distribution per partition
figures/gine_locked_seed_variance.png       locked result against the spread

USAGE
-----
    ~/miniforge3/envs/clintox/bin/python3 src/multiseed_gine_locked.py [--seeds N]
"""

from pathlib import Path
import argparse
import random
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F

from rdkit import Chem, RDLogger
from sklearn.metrics import roc_auc_score, average_precision_score
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINEConv, global_mean_pool

RDLogger.DisableLog("rdApp.*")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"

# Locked configuration - copied from notebook 14, not re-derived here.
LOCKED_EPOCHS = {"Random": 37, "Scaffold": 26}
LOCKED_SEED = 42
HIDDEN_DIM = 64
DROPOUT = 0.30
LR = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 32

# CPU keeps this reproducible; MPS does not guarantee determinism and the
# whole point of this script is to measure variance that is not hardware noise.
DEVICE = torch.device("cpu")   # overridden by --device


# ---------------------------------------------------------------------------
# Featurization - identical to notebook 14
# ---------------------------------------------------------------------------

def atom_features(atom):
    hyb = atom.GetHybridization()
    return [
        atom.GetAtomicNum(),
        atom.GetDegree(),
        atom.GetFormalCharge(),
        atom.GetTotalNumHs(),
        int(atom.GetIsAromatic()),
        int(hyb == Chem.rdchem.HybridizationType.SP),
        int(hyb == Chem.rdchem.HybridizationType.SP2),
        int(hyb == Chem.rdchem.HybridizationType.SP3),
        int(atom.GetChiralTag() == Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW),
        int(atom.GetChiralTag() == Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW),
    ]


def bond_features(bond):
    bt = bond.GetBondType()
    return [
        int(bt == Chem.rdchem.BondType.SINGLE),
        int(bt == Chem.rdchem.BondType.DOUBLE),
        int(bt == Chem.rdchem.BondType.TRIPLE),
        int(bt == Chem.rdchem.BondType.AROMATIC),
        int(bond.GetIsConjugated()),
        int(bond.IsInRing()),
    ]


def smiles_to_graph(smiles, label):
    mol = Chem.MolFromSmiles(smiles)
    x = torch.tensor([atom_features(a) for a in mol.GetAtoms()],
                     dtype=torch.float)

    ei, ea = [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        f = bond_features(bond)
        ei.extend([[i, j], [j, i]])
        ea.extend([f, f])

    if ei:
        edge_index = torch.tensor(ei, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(ea, dtype=torch.float)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 6), dtype=torch.float)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr,
                y=torch.tensor([label], dtype=torch.float))


# ---------------------------------------------------------------------------
# Model - identical to notebook 14
# ---------------------------------------------------------------------------

class GINEToxicityModel(nn.Module):

    def __init__(self, node_dim=10, edge_dim=6,
                 hidden_dim=HIDDEN_DIM, dropout=DROPOUT):
        super().__init__()
        self.node_encoder = nn.Linear(node_dim, hidden_dim)

        def make_mlp():
            return nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )

        self.conv1 = GINEConv(make_mlp(), edge_dim=edge_dim)
        self.conv2 = GINEConv(make_mlp(), edge_dim=edge_dim)
        self.conv3 = GINEConv(make_mlp(), edge_dim=edge_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.bn3 = nn.BatchNorm1d(hidden_dim)
        self.dropout = dropout
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x, edge_index, edge_attr, batch):
        x = self.node_encoder(x)
        x = F.relu(self.bn1(self.conv1(x, edge_index, edge_attr)))
        x = F.relu(self.bn2(self.conv2(x, edge_index, edge_attr)))
        x = F.relu(self.bn3(self.conv3(x, edge_index, edge_attr)))
        x = global_mean_pool(x, batch)
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.classifier(x).view(-1)


def train_locked_gine(train_graphs, epochs, seed):
    """Identical to notebook 14's train_locked_gine, with the seed exposed."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    generator = torch.Generator()
    generator.manual_seed(seed)

    loader = DataLoader(train_graphs, batch_size=BATCH_SIZE,
                        shuffle=True, generator=generator)

    labels = np.array([int(g.y.item()) for g in train_graphs])
    pos_weight = (labels == 0).sum() / (labels == 1).sum()

    model = GINEToxicityModel().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR,
                                  weight_decay=WEIGHT_DECAY)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], dtype=torch.float,
                                device=DEVICE))

    for _ in range(epochs):
        model.train()
        for batch in loader:
            batch = batch.to(DEVICE)
            optimizer.zero_grad()
            logits = model(batch.x, batch.edge_index,
                           batch.edge_attr, batch.batch)
            loss = criterion(logits, batch.y.float())
            loss.backward()
            optimizer.step()

    return model


def predict_gine(model, graphs):
    loader = DataLoader(graphs, batch_size=64, shuffle=False)
    model.eval()
    probs = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(DEVICE)
            logits = model(batch.x, batch.edge_index,
                           batch.edge_attr, batch.batch)
            probs.extend(torch.sigmoid(logits).cpu().numpy())
    return np.asarray(probs)


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20,
                    help="number of seeds (0..N-1), plus the locked seed 42")
    ap.add_argument("--device", default="cpu", choices=["cpu", "mps"],
                    help="cpu is reproducible; mps reproduces the notebook's "
                         "original hardware")
    ap.add_argument("--repeats", type=int, default=0,
                    help="instead of varying the seed, run the LOCKED seed "
                         "this many times - measures backend nondeterminism")
    ap.add_argument("--plot-only", action="store_true",
                    help="redraw the figure from a saved runs CSV, no training")
    ap.add_argument("--tag", default="",
                    help="suffix for the output files, e.g. _mps")
    args = ap.parse_args()

    global DEVICE
    DEVICE = torch.device(args.device)
    print("Device:", DEVICE)

    structure_df = pd.read_csv(PROCESSED_DIR / "clintox_structure_consistent.csv")
    split_df = pd.read_csv(RESULTS_DIR / "structure_consistent_split_assignments.csv")
    assert len(structure_df) == len(split_df)
    assert np.all(structure_df["canonical_smiles"].to_numpy()
                  == split_df["canonical_smiles"].to_numpy())

    y = structure_df["CT_TOX"].to_numpy()

    partitions = {}
    for name, col in [("Random", "random_split"), ("Scaffold", "scaffold_split")]:
        dev = np.where(split_df[col].isin(["train", "validation"]))[0]
        test = np.where(split_df[col] == "test")[0]
        assert len(set(dev) & set(test)) == 0, f"{name}: dev/test overlap"
        partitions[name] = (dev, test)
        print(f"{name}: dev={len(dev)} test={len(test)} "
              f"test positives={int(y[test].sum())}")

    print("Building graphs...")
    graphs = [smiles_to_graph(s, int(l)) for s, l
              in zip(structure_df["canonical_smiles"], y)]
    print(f"Graphs: {len(graphs)}")

    if args.repeats:
        seeds = [LOCKED_SEED] * args.repeats
    else:
        seeds = list(range(args.seeds))
        if LOCKED_SEED not in seeds:
            seeds.append(LOCKED_SEED)

    runs_path = RESULTS_DIR / f"gine_locked_multiseed_runs{args.tag}.csv"

    if args.plot_only:
        runs = pd.read_csv(runs_path)
        print(f"Loaded {len(runs)} saved runs from {runs_path.name}")

    rows = []
    t0 = time.time()
    for name, (dev, test) in ({} if args.plot_only else partitions).items():
        epochs = LOCKED_EPOCHS[name]
        y_test = y[test]
        for run_i, seed in enumerate(seeds):
            t1 = time.time()
            model = train_locked_gine([graphs[i] for i in dev],
                                      epochs=epochs, seed=seed)
            p = predict_gine(model, [graphs[i] for i in test])

            pos_mean = float(p[y_test == 1].mean())
            # "collapsed" = the model put essentially no mass on any positive
            collapsed = bool(p[y_test == 1].max() < 0.01)

            rows.append({
                "Test_Strategy": name,
                "Seed": seed,
                "Run": run_i,
                "Locked_seed": (seed == LOCKED_SEED) and not args.repeats,
                "Epochs": epochs,
                "AUROC": roc_auc_score(y_test, p),
                "AUPRC": average_precision_score(y_test, p),
                "Mean_probability": float(p.mean()),
                "Max_probability": float(p.max()),
                "Mean_probability_positives": pos_mean,
                "Collapsed_run": collapsed,
                "Seconds": round(time.time() - t1, 1),
            })
            r = rows[-1]
            print(f"  {name:9s} seed {seed:3d} run {run_i:3d}  "
                  f"AUROC {r['AUROC']:.3f}  AUPRC {r['AUPRC']:.3f}  "
                  f"max p {r['Max_probability']:.3f}"
                  f"{'  COLLAPSED' if collapsed else ''}"
                  f"  [{r['Seconds']}s]")

    if not args.plot_only:
        runs = pd.DataFrame(rows)
        runs.to_csv(runs_path, index=False)

    # ---- summary -----------------------------------------------------------
    # The originally reported locked result, for comparison. It was produced on
    # the MPS backend in notebook 14 and is NOT one of these runs. Read from the
    # archive, because the live tables have since been corrected.
    published = pd.read_csv(RESULTS_DIR / "archive_original_mps_run"
                            / "publication_master_locked_test_table.csv")
    published = published[published["Model"] == "GINE"]
    pub = {r["Test_Strategy"]: r for _, r in published.iterrows()}

    summary = []
    for name, grp in runs.groupby("Test_Strategy", sort=False):
        var = grp                       # every run here is a rerun
        prevalence = float(y[partitions[name][1]].mean())
        summary.append({
            "Test_Strategy": name,
            "Device": str(DEVICE),
            "Mode": "fixed-seed repeats" if args.repeats else "seed-varied",
            "N_runs": len(var),
            "Prevalence": prevalence,
            "Published_locked_AUROC": float(pub[name]["AUROC"]),
            "Published_locked_AUPRC": float(pub[name]["AUPRC"]),
            "AUROC_mean": var["AUROC"].mean(),
            "AUROC_sd": var["AUROC"].std(ddof=1),
            "AUROC_min": var["AUROC"].min(),
            "AUROC_max": var["AUROC"].max(),
            "AUPRC_mean": var["AUPRC"].mean(),
            "AUPRC_sd": var["AUPRC"].std(ddof=1),
            "AUPRC_min": var["AUPRC"].min(),
            "AUPRC_max": var["AUPRC"].max(),
            "AUPRC_median": var["AUPRC"].median(),
            "Collapsed_runs": int(var["Collapsed_run"].sum()),
            "Runs_below_prevalence": int((var["AUPRC"] < prevalence).sum()),
            "Runs_at_or_below_published": int(
                (var["AUPRC"] <= float(pub[name]["AUPRC"])).sum()),
        })
    summary_df = pd.DataFrame(summary)
    if not args.plot_only:
        summary_df.to_csv(
            RESULTS_DIR / f"gine_locked_multiseed_summary{args.tag}.csv",
            index=False)

    print("\n" + summary_df.round(4).to_string(index=False))
    print(f"\nTotal time: {round(time.time() - t0, 1)}s")

    # ---- figure ------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.6, 4.8), dpi=240)
    names = list(partitions)
    rng = np.random.default_rng(0)
    rerun_label = ("Reruns, seed fixed at 42" if args.repeats
                   else "Reruns, seed varied")

    for k, name in enumerate(names):
        var = runs[runs["Test_Strategy"] == name]

        jitter = (rng.random(len(var)) - 0.5) * 0.26
        ax.scatter(np.full(len(var), k) + jitter, var["AUPRC"],
                   s=44, color="#2E5E8E", alpha=0.70, zorder=3,
                   edgecolors="white", linewidths=0.5,
                   label=rerun_label if k == 0 else None)

        # mean of the reruns
        ax.hlines(var["AUPRC"].mean(), k - 0.30, k + 0.30, color="#2E5E8E",
                  lw=2.4, zorder=4,
                  label="Rerun mean" if k == 0 else None)

        # the number actually reported in the manuscript tables
        ax.scatter([k], [float(pub[name]["AUPRC"])], s=240, marker="*",
                   color="#9D2235", zorder=6, edgecolors="white", linewidths=0.9,
                   label="Originally reported locked result" if k == 0 else None)

        prevalence = float(y[partitions[name][1]].mean())
        ax.hlines(prevalence, k - 0.38, k + 0.38, color="#555B66",
                  linestyles="--", lw=1.4, zorder=2,
                  label="CT_TOX prevalence" if k == 0 else None)

    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([f"{n} held-out test" for n in names])
    ax.set_ylabel("AUPRC")
    ax.set_title("Rerunning the locked GINE protocol does not reproduce the "
                 "reported result", fontsize=11)
    ax.set_ylim(0, max(0.7, runs["AUPRC"].max() * 1.22))
    ax.legend(frameon=True, fontsize=8, loc="upper center", ncol=2)
    fig.tight_layout()
    out_fig = FIGURES_DIR / f"gine_locked_seed_variance{args.tag}.png"
    fig.savefig(out_fig)
    print(f"Wrote {out_fig}")


if __name__ == "__main__":
    main()
