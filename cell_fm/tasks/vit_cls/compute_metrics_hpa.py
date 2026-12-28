# -*- coding: utf-8 -*-
"""Distributional metrics for sequence-to-image generation on HPA.

Every metric is computed separately for each held-out protein: the generated images of the protein are
compared with the experimental images of the same protein. There is one generated image per experimental
image, generated from the protein sequence and the nucleus, ER and microtubule channels of that cell.
Each violin in the figures shows the per-protein values of one model (one dot per protein), and the number
printed inside it is the median over proteins.

Feature spaces (--feature)
    vit        512-d embedding of the ViT trained on HPA (hpa/vit.bin in huggingface.co/BoHuangLab/CELL-FM)
    inception  2,048-d pool feature of Inception-v3 (torch-fidelity)

Metrics
    FID        Frechet distance between the Gaussians fitted to the real and to the generated features
    KID        squared MMD with the kernel k(x, y) = (x.y / d + 1)^3, biased estimator (V-statistic)
    precision  fraction of generated images that fall inside the manifold of the real images
    recall     fraction of real images that fall inside the manifold of the generated images
    F1         harmonic mean of precision and recall
    The manifold of a set of images is the union of balls centred on its features; the radius of a ball is the
    distance from its centre to the k-th nearest neighbour in the same set, k = 3 (Kynkaanniemi et al., 2019).

Input: the folder written by cell_fm/tasks/cell_fm/generate_img_hpa.py, one subfolder per protein
    <image_dir>/<protein>/real/img_*.png         experimental protein images
    <image_dir>/<protein>/generated/img_*.png    generated protein images; img_j is generated for the cell of real img_j
    <image_dir>/<protein>/cell/img_*.png         the cells, RGB = nucleus, ER, microtubules (only used by the ViT)

Output: a csv with one row per protein; the medians over proteins are printed.

Usage (the Inception features need `pip install torch-fidelity`)
    python cell_fm/tasks/vit_cls/compute_metrics_hpa.py --image_dir output/hpa/seq2img/cellfm_test --feature vit --vit_checkpoint hpa/vit.bin
    python cell_fm/tasks/vit_cls/compute_metrics_hpa.py --image_dir output/hpa/seq2img/cellfm_test --feature inception
"""
import argparse
import csv
import os
import sys
from glob import glob

sys.path.extend([".", ".."])

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm


# -----------------------------
# Features
# -----------------------------
def load_vit(checkpoint_path: str, device: str):
    from cell_fm.models.vit_cls.config import ViTConfig
    from cell_fm.models.vit_cls.model import ViTModel

    # Hyperparameters of scripts/vit_cls/pretrain.sh. The classification head (13,908 classes) is not used.
    config = ViTConfig(
        img_resize=256, patch_size=4, num_layers=12, num_heads=8, hidden_dim=512, mlp_dim=2048,
        num_classes=13908, cell_image='nucl,er,mt', loadcheck_path=checkpoint_path, infer=True,
    )
    return ViTModel(config=config).to(device).eval()


def load_inception(device: str):
    from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3

    return FeatureExtractorInceptionV3(name='inception-v3-compat', features_list=['2048']).to(device).eval()


@torch.no_grad()
def vit_features(model, protein_paths: list, cell_paths: list, device: str, batch_size: int) -> np.ndarray:
    """ViT embedding of protein images together with their cells. Returns [N, 512]."""
    features = []
    for start in range(0, len(protein_paths), batch_size):
        batch = []
        for protein_path, cell_path in zip(protein_paths[start:start + batch_size],
                                           cell_paths[start:start + batch_size]):
            cell_img = np.array(Image.open(cell_path).convert('RGB')).astype(np.float32) / 255.0     # [H, W, 3]
            prot_img = np.array(Image.open(protein_path).convert('RGB')).astype(np.float32) / 255.0
            prot_img = prot_img.mean(axis=2, keepdims=True)                                          # to grayscale

            # normalize the protein image to [0, 1]
            prot_img = (prot_img - prot_img.min()) / max((prot_img.max() - prot_img.min()), 1e-6)

            batch.append(np.concatenate([cell_img, prot_img], axis=2))        # nucleus, ER, microtubules, protein
        batch = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).to(device)                     # [B, 4, H, W]
        features.append(model.embed(batch).cpu().numpy())                     # average over the output tokens
    return np.concatenate(features, axis=0)


@torch.no_grad()
def inception_features(model, protein_paths: list, device: str, batch_size: int) -> np.ndarray:
    """Inception-v3 pool feature of protein images (8-bit, as saved). Returns [N, 2048]."""
    features = []
    for start in range(0, len(protein_paths), batch_size):
        batch = [np.array(Image.open(path).convert('RGB')) for path in protein_paths[start:start + batch_size]]
        batch = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).to(device)                     # uint8 [B, 3, H, W]
        features.append(model(batch)[0].cpu().numpy())
    return np.concatenate(features, axis=0)


# -----------------------------
# FID
# -----------------------------
def fid_from_embeddings(real: np.ndarray, gen: np.ndarray, eps: float = 1e-6) -> float:
    """
    real, gen: [N, D] embeddings (rows=samples)
    FID = |mu_r - mu_g|^2 + Tr(C_r + C_g - 2 (C_r C_g)^{1/2})
    """
    mu_r, mu_g = real.mean(axis=0), gen.mean(axis=0)
    cov_r = np.cov(real, rowvar=False)
    cov_g = np.cov(gen, rowvar=False)

    # Tr((C_r C_g)^{1/2}) = sum of the square roots of the eigenvalues of C_r^{1/2} C_g C_r^{1/2}.
    # eps regularizes the covariances, which are singular when a protein has fewer images than D.
    I = np.eye(cov_r.shape[0])
    s, U = np.linalg.eigh(cov_r + eps * I)
    sqrt_s = np.sqrt(np.clip(s, a_min=0.0, a_max=None))
    B = U.T @ (cov_g + eps * I) @ U
    B = (B + B.T) * 0.5
    evals = np.linalg.eigvalsh((sqrt_s[:, None] * B) * sqrt_s[None, :])
    tr_sqrt = np.sum(np.sqrt(np.clip(evals, a_min=0.0, a_max=None)))

    mean_diff = mu_r - mu_g
    fid = mean_diff @ mean_diff + np.trace(cov_r + cov_g) - 2.0 * tr_sqrt
    return float(max(fid, 0.0))


# -----------------------------
# KID (polynomial kernel, biased)
# -----------------------------
def kid_poly_biased(real: np.ndarray, gen: np.ndarray, degree: int = 3) -> float:
    """KID = mean k(real, real) + mean k(gen, gen) - 2 mean k(real, gen), with k(x, y) = (x.y / d + 1)^3."""
    d = real.shape[1]
    K_rr = ((real @ real.T) / d + 1.0) ** degree
    K_gg = ((gen @ gen.T) / d + 1.0) ** degree
    K_rg = ((real @ gen.T) / d + 1.0) ** degree
    kid = K_rr.mean() + K_gg.mean() - 2.0 * K_rg.mean()
    return float(max(kid, 0.0))


# -----------------------------
# Precision / Recall / F1
# (manifold estimation via k-NN, Kynkaanniemi et al. 2019)
# -----------------------------
def _pairwise_dists(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    aa = np.sum(A * A, axis=1, keepdims=True)
    bb = np.sum(B * B, axis=1, keepdims=True).T
    return np.sqrt(np.maximum(aa + bb - 2.0 * (A @ B.T), 0.0))


def _knn_radii(X: np.ndarray, k: int) -> np.ndarray:
    """Distance from each point in X to its k-th nearest neighbour (within X)."""
    D = _pairwise_dists(X, X)
    np.fill_diagonal(D, np.inf)
    return np.partition(D, k - 1, axis=1)[:, k - 1]


def precision_recall_f1(real: np.ndarray, gen: np.ndarray, k: int = 3) -> tuple:
    real = np.asarray(real, dtype=np.float32)
    gen = np.asarray(gen, dtype=np.float32)

    real_radii = _knn_radii(real, k)       # [N_real]
    gen_radii = _knn_radii(gen, k)         # [N_gen]
    D = _pairwise_dists(gen, real)         # [N_gen, N_real]

    # precision: a generated image is in the real manifold if it lies within the ball of ANY real image
    precision = float(np.any(D <= real_radii[None, :], axis=1).mean())

    # recall: a real image is in the generated manifold if it lies within the ball of ANY generated image
    recall = float(np.any(D <= gen_radii[:, None], axis=0).mean())

    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--image_dir', required=True, help='<image_dir>/<protein>/{real,generated,cell}/img_*.png')
    parser.add_argument('--cell_dir', default=None,
                        help='if the cell images are stored elsewhere: <cell_dir>/<protein>/img_*.png')
    parser.add_argument('--feature', default='vit', choices=['vit', 'inception'])
    parser.add_argument('--vit_checkpoint', default='pretrain_hpa/vit/checkpoint-16000/pytorch_model.bin')
    parser.add_argument('--output', default=None, help='csv file, default <image_dir>/metrics_<feature>.csv')
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--k', type=int, default=3, help='nearest neighbour used for precision and recall')
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_vit(args.vit_checkpoint, device) if args.feature == 'vit' else load_inception(device)

    proteins = sorted(p for p in os.listdir(args.image_dir) if os.path.isdir(os.path.join(args.image_dir, p, 'real')))

    rows = []
    for protein in tqdm(proteins, desc='Processing'):
        names = sorted(os.path.basename(p) for p in glob(os.path.join(args.image_dir, protein, 'real', '*.png')))
        assert len(names) > args.k, f'{protein}: {len(names)} images, more than k = {args.k} are needed'
        real_paths = [os.path.join(args.image_dir, protein, 'real', name) for name in names]
        gen_paths = [os.path.join(args.image_dir, protein, 'generated', name) for name in names]

        if args.feature == 'vit':
            # the real and the generated image of a cell are embedded with the same cell channels
            cell_dir = os.path.join(args.cell_dir, protein) if args.cell_dir else os.path.join(args.image_dir, protein, 'cell')
            cell_paths = [os.path.join(cell_dir, name) for name in names]
            real = vit_features(model, real_paths, cell_paths, device, args.batch_size)
            gen = vit_features(model, gen_paths, cell_paths, device, args.batch_size)
        else:
            real = inception_features(model, real_paths, device, args.batch_size)
            gen = inception_features(model, gen_paths, device, args.batch_size)

        # one value per protein: its generated images against its real images
        fid = fid_from_embeddings(real, gen)
        kid = kid_poly_biased(real, gen)
        precision, recall, f1 = precision_recall_f1(real, gen, k=args.k)
        rows.append({'protein': protein, 'n_images': len(names), 'fid': fid, 'kid': kid,
                     'precision': precision, 'recall': recall, 'f1': f1})

    output = args.output or os.path.join(args.image_dir, f'metrics_{args.feature}.csv')
    with open(output, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # summary: the median over proteins is the number printed inside each violin
    print(f"\n=== Median over {len(rows)} proteins ({args.feature} features) ===")
    for metric in ['fid', 'kid', 'precision', 'recall', 'f1']:
        print(f"{metric:10s}: {np.median([row[metric] for row in rows]):.3f}")
    print(f"Saved per-protein values to {output}")


if __name__ == "__main__":
    main()
