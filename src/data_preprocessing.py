"""
Builds point-cloud representations from THINGS-fMRI responses.
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
import h5py
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from ripser import ripser as ripser_cpu
import logging
logging.basicConfig(level=logging.INFO)

ICA_ROOT = "../derivatives/ICA-betas"
THINGS_ROOT = "../data/THINGS-database/osfstorage/object_images"
OUTPUT_DIR = "../data/output"

point_clouds_components_per_group = 5
number_roi_groups = 5 

ROI_GROUPS = {
    "early":    ["V1", "V2"],
    "mid":      ["V3", "hV4", "V3a", "V3b"],
    "lateral":  ["LO1 (prf)", "LO2 (prf)", "lLOC", "rLOC"],
    "ventral":  ["lFFA", "rFFA", "lOFA", "rOFA", "lEBA", "rEBA"],
    "scene":    ["lPPA", "rPPA", "lRSC", "rRSC"],
}
ROI_GROUP_NAMES = list(ROI_GROUPS.keys())


def load_betas(subject: str):
    h5_path = os.path.join(
        ICA_ROOT, subject, "voxel-metadata",
        f"{subject}_task-things_voxel-wise-responses.h5"
    )
    with h5py.File(h5_path, "r") as file:
        betas = file["ResponseData"]["block0_values"][:]
    logging.info(f"  Betas loaded: {betas.shape}  (voxels × trials)")
    return betas

def load_metadata(subject: str):
    meta_dir = os.path.join(ICA_ROOT, subject, "voxel-metadata")
    stimulus_df = pd.read_csv(os.path.join(meta_dir, f"{subject}_task-things_stimulus-metadata.tsv"))
    voxels_df = pd.read_csv(os.path.join(meta_dir, f"{subject}_task-things_voxel-metadata.tsv"))
    return stimulus_df, voxels_df

def build_roi_masks(voxels_df: pd.DataFrame):
    masks = {}
    for name, cols in ROI_GROUPS.items():
        mask = np.zeros(len(voxels_df), dtype=bool)
        for col in cols:
            if col in voxels_df.columns:
                mask |= (voxels_df[col] > 0).values
            else:
                logging.warning(f"column '{col}' not found in voxel metadata — skipped")
        n = mask.sum()
        if n == 0:
            raise ValueError(f"ROI group '{name}' has 0 voxels.")
        logging.info(f"  ROI group '{name}': {n} voxels  ({', '.join(cols)})")
        masks[name] = mask
    return masks

def fit_point_clouds(betas: np.ndarray, masks: dict, train_idx: np.ndarray):
    """
    Fit scaler + PCA on train trials only, reuse for val/test
    """
    fitted = {}
    for name in ROI_GROUP_NAMES:
        mask = masks[name]
        X = betas[mask, :][:, train_idx].T.astype(np.float32)
        scaler = StandardScaler()
        X_sc = scaler.fit_transform(X)
        point_clouds = PCA(n_components=point_clouds_components_per_group, random_state=42)
        point_clouds.fit(X_sc)
        var = point_clouds.explained_variance_ratio_.sum()
        logging.info(f"PCA '{name}': {X.shape[1]} voxels {point_clouds_components_per_group} PCs  "
                      f"({var*100:.1f}% variance on {len(train_idx)} train trials)")
        fitted[name] = (scaler, point_clouds)
    return fitted

def extract_point_cloud(betas: np.ndarray, trial_idx: int, masks: dict, fitted: dict):
    """
    Extract number_roi_groups and point_clouds_components_per_group point cloud for one trial.
    """
    rows = []
    for name in ROI_GROUP_NAMES:
        mask = masks[name]
        x = betas[mask, trial_idx].astype(np.float32).reshape(1, -1)
        scaler, point_clouds = fitted[name]
        x_sc = scaler.transform(x)
        z = point_clouds.transform(x_sc)[0]   
        rows.append(z)
    return np.stack(rows, axis=0).astype(np.float32)

def compute_loop_prob(point_clouds: np.ndarray):
    try:
        result = ripser_cpu(point_clouds, maxdim=1)
        dgm1 = result["dgms"][1]               
        dgm0 = result["dgms"][0]   

        h1_features = dgm1[np.isfinite(dgm1[:, 1])]
        if len(h1_features) == 0:
            return False, 0.0

        max_h1_pers = float(np.max(h1_features[:, 1] - h1_features[:, 0]))
        h0_features = dgm0[np.isfinite(dgm0[:, 1])]
        max_h0_pers = float(np.max(h0_features[:, 1] - h0_features[:, 0])) if len(h0_features) > 0 else 1e-8
        denom = max_h0_pers + max_h1_pers + 1e-8
        lp = max_h1_pers / denom
        has_loop = bool(max_h1_pers > max_h0_pers)
        return has_loop, lp
    except Exception as e:
        logging.warning(f"Ripser failed: {e}")
        return False, 0.0

def run(subject: str, output_dir: str, train_split: bool):
    logging.info(f"\n{'='*50}")
    logging.info(f"Subject: {subject}")
    logging.info(f"{'='*50}")

    point_cloud_dir = os.path.join(output_dir, "pointclouds", subject)
    os.makedirs(point_cloud_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    betas = load_betas(subject)
    stimulus_df, voxels_df = load_metadata(subject)

    if len(stimulus_df) != betas.shape[1]:
        logging.warning(f"Stimulus metadata: {len(stimulus_df)} rows (matches beta trials)")
    
    masks = build_roi_masks(voxels_df)
    train_idx = stimulus_df[stimulus_df["trial_type"] == "train"].index.values
    point_clouds = fit_point_clouds(betas, masks, train_idx)

    if train_split:
        process_df = stimulus_df[stimulus_df["trial_type"] == "train"].copy()
    else:
        process_df = stimulus_df.copy()

    logging.info(f"\n[4] Extracting point clouds for {len(process_df)} trials.")

    records = []
    for i, (_, row) in enumerate(process_df.iterrows()):
        trial_id = int(row["trial_id"])
        concept = str(row["concept"])
        stimulus = str(row["stimulus"])

        img_relative_path = f"{concept}/{stimulus}"
        img_absolute_path = os.path.join(THINGS_ROOT, img_relative_path)
        if not os.path.exists(img_absolute_path):
            logging.warning(f"Image isn't found: {img_absolute_path}, skipping trial {trial_id}")
            continue
        pc = extract_point_cloud(betas, trial_id, masks, point_clouds)
        point_clouds_fname = f"{subject}_trial{trial_id:05d}.npy"
        point_clouds_path = os.path.join(point_cloud_dir, point_clouds_fname)
        np.save(point_clouds_path, pc)

        has_loop, loop_prob = compute_loop_prob(pc)
        records.append({
            "trial_id":        trial_id,
            "trial_type":      row["trial_type"],
            "session":         row["session"],
            "run":             row["run"],
            "subject":         subject,
            "concept":         concept,
            "img_path":        img_relative_path,
            "pointcloud_path": point_clouds_path,
            "has_loop":        has_loop,
            "loop_prob":       loop_prob,
        })

    manifest = pd.DataFrame(records)
    manifest_path = os.path.join(output_dir, f"manifest_{subject}.csv")
    manifest.to_csv(manifest_path, index=False)
    logging.info(f"\n[5] Manifest saved → {manifest_path}")
    logging.info(f"Trials: {len(manifest)}  |  "
          f"has_loop: {manifest['has_loop'].sum()} ({manifest['has_loop'].mean()*100:.1f}%)")
    logging.info(f"loop_prob — min={manifest['loop_prob'].min():.3f}  "
          f"mean={manifest['loop_prob'].mean():.3f}  "
          f"max={manifest['loop_prob'].max():.3f}")

    config = {
        "subject":        subject,
        "n_point_clouds": point_clouds_components_per_group,
        "n_t":            number_roi_groups,
        "roi_groups":     ROI_GROUPS,
        "train_split":    train_split,
        "ica_root":       ICA_ROOT,
        "things_root":    THINGS_ROOT,
    }
    with open(os.path.join(output_dir, f"preprocess_config_{subject}.json"), "w") as f:
        json.dump(config, f, indent=2)

    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="THINGS-fMRI point-cloud preprocessing")
    parser.add_argument("--subjects",    nargs="+", default=["sub-01"],
                        help="Subject IDs to process (default: sub-01)")
    parser.add_argument("--output-dir",  default=OUTPUT_DIR)
    parser.add_argument("--all-trials",  action="store_true",
                        help="Process test trials too (default: train only)")
    args = parser.parse_args()

    all_manifests = []
    for subj in args.subjects:
        m = run(subj, args.output_dir, train_split=not args.all_trials)
        all_manifests.append(m)

    if len(all_manifests) > 1:
        combined = pd.concat(all_manifests, ignore_index=True)
        combined_path = os.path.join(args.output_dir, "manifest_all.csv")
        combined.to_csv(combined_path, index=False)
        logging.info(f"\nCombined manifest: {combined_path}  ({len(combined)} trials)")
    else:
        all_manifests[0].to_csv(os.path.join(args.output_dir, "manifest_all.csv"), index=False
)

    logging.info("\nDone.")
