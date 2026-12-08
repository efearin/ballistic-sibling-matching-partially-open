import ast
import base64
import io
import pickle
import threading
import webbrowser
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request
from PIL import Image

from Im2Match.usetrainedmodel.externalusedataloader import DataLoader

# =============================================================================
# 1. YAPILANDIRMA (PAKET VE PROJE KÖK YOLLARI)
# =============================================================================
PACKAGE_DIR = Path(__file__).resolve().parent       # <proje_koku>/heatmap_viewer
PROJECT_ROOT = PACKAGE_DIR.parent                   # <proje_koku>

DEFAULT_TRAINID = 99999
DEFAULT_ANALYSISID = 0

# Dosya adlandırma kuralı "{id1} {id2}.npy" ve "{id1} {id2}.pkl/.csv" için:
#   False -> id1 yamalanan (patch), id2 sabit tutulan (hold).
#            (Yüklediğin CSV doğrulaması bu düzendedir: caseid görseline "{caseid} {sister}",
#             sister görseline "{sister} {caseid}" gider.)
#   True  -> id1 sabit tutulan (hold), id2 yamalanan (patch).
#            (caseid görseline "{sister} {caseid}", sister görseline "{caseid} {sister}" gider.)
HEATMAP_FIRST_ID_IS_HOLD = True
PATCH_EMB_FIRST_ID_IS_HOLD = True

HOST = "127.0.0.1"
PORT = 5000

dataloader = DataLoader(trainid=DEFAULT_TRAINID, isfold=None)

# =============================================================================
# 2. GÖRSEL ÇEKME FONKSİYONU (BURAYI KENDİ DATALOADER'INA GÖRE DOLDURACAKSIN)
# =============================================================================
def load_pair_images(caseid: str, sister: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Seçilen satırdaki caseid ve sister görsellerini 3 kanallı NumPy dizisi (H, W, 3)
    olarak döndürmelidir. (uint8 [0..255] veya float [0..1] kabul edilir.)

    TODO: KENDİ GÖRSEL ÇEKME KODUNU AŞAĞIYA YAZ
          veya run_viewer(..., image_loader=benim_fonksiyonum) ile dışarıdan ver.
    """
    
    def _dummy_img(seed_text: str, size: int = 256) -> np.ndarray:
        rng = np.random.default_rng(abs(hash(seed_text)) % (2**32))
        y, x = np.mgrid[0:size, 0:size]
        grid = (((x // 32) + (y // 32)) % 2) * 28 + 38
        noise = rng.integers(-6, 7, size=(size, size))
        base = np.clip(grid + noise, 0, 255).astype(np.uint8)
        return np.stack([base, base, base], axis=-1)  # (H, W, 3)

    def imprep (im):
        if im.ndim == 4: im=im[0,:]
        if im.shape[0] > 3:
            im = im[:3]
        elif im.shape[0] < 3:
            im = np.pad(im, ((0, 3 - im.shape[0]), (0, 0), (0, 0)), mode='edge')
        im = im.transpose(1, 2, 0)
        im = (im * 255).astype(np.uint8)
        return im


    try:
        caseidim = imprep(dataloader([caseid])[0]["im"].item())
        sisim = imprep(dataloader([sister])[0]["im"].item())

        return caseidim,sisim
    except:
        return _dummy_img(caseid), _dummy_img(sister)



# =============================================================================
# 3. PARSE, HEATMAP VE GÖRSEL RENKLENDİRME YARDIMCILARI
# =============================================================================
def _load_dataframe(path: Path, is_dist_matrix: bool = False) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in (".pkl", ".pickle"):
        df = pd.read_pickle(path)
    elif suffix == ".csv":
        df = pd.read_csv(path, index_col=0 if is_dist_matrix else None)
    else:
        raise ValueError(f"Desteklenmeyen dosya uzantısı: {path}")

    if is_dist_matrix and "caseid" in df.columns:
        df = df.set_index("caseid")
    return df


def _find_existing_file(candidates: List[Path]) -> Optional[Path]:
    for p in candidates:
        if p.exists():
            return p
    return None


def _parse_id_list(val) -> List[str]:
    if val is None:
        return []
    if isinstance(val, (list, tuple, np.ndarray)):
        return [str(x) for x in val]
    if isinstance(val, float) and np.isnan(val):
        return []
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return []
    return [str(x) for x in ast.literal_eval(s)]


def _parse_embedding_vec(val) -> np.ndarray:
    """DataFrame içindeki embedding hücresini (ndarray, list veya string) 1D float32 vektöre çevirir."""
    if isinstance(val, np.ndarray):
        return val.astype(np.float32).reshape(-1)
    if isinstance(val, (list, tuple)):
        return np.asarray(val, dtype=np.float32).reshape(-1)
    if hasattr(val, "detach"):
        return val.detach().cpu().numpy().astype(np.float32).reshape(-1)
    s = str(val).strip()
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1]
    sep = "," if "," in s else " "
    return np.fromstring(s, sep=sep, dtype=np.float32).reshape(-1)


def _parse_pair_int(val) -> Tuple[int, int]:
    if isinstance(val, (list, tuple, np.ndarray)):
        return int(val[0]), int(val[1])
    parsed = ast.literal_eval(str(val))
    return int(parsed[0]), int(parsed[1])


def load_single_heatmap(
    heatmap_dir: Path, first_id: str, second_id: str
) -> Optional[np.ndarray]:
    path = heatmap_dir / f"{first_id} {second_id}.npy"
    if not path.exists():
        return None
    hm = np.load(path)
    hm = np.squeeze(hm).astype(np.float32)
    if hm.ndim != 2:
        raise ValueError(f"Heatmap 2D olmalı, gelen boyut: {hm.shape} ({path})")
    return hm


def load_pair_heatmaps(
    heatmap_dir: Path,
    caseid: str,
    sister: str,
    first_id_is_hold: bool = HEATMAP_FIRST_ID_IS_HOLD,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], str, str]:
    if first_id_is_hold:
        fname_caseid = f"{sister} {caseid}.npy"
        fname_sister = f"{caseid} {sister}.npy"
        hm_caseid = load_single_heatmap(heatmap_dir, sister, caseid)
        hm_sister = load_single_heatmap(heatmap_dir, caseid, sister)
    else:
        fname_caseid = f"{caseid} {sister}.npy"
        fname_sister = f"{sister} {caseid}.npy"
        hm_caseid = load_single_heatmap(heatmap_dir, caseid, sister)
        hm_sister = load_single_heatmap(heatmap_dir, sister, caseid)

    return hm_caseid, hm_sister, fname_caseid, fname_sister


def load_patch_embedding_df(
    spots_dir: Path, first_id: str, second_id: str
) -> Tuple[Optional[pd.DataFrame], str]:
    """'{first_id} {second_id}.pkl' veya '.csv' patch embedding tablosunu yükler."""
    stem = f"{first_id} {second_id}"
    found = _find_existing_file([spots_dir / f"{stem}.pkl", spots_dir / f"{stem}.csv"])
    if found is None:
        return None, f"{stem}.pkl/.csv"
    return _load_dataframe(found, is_dist_matrix=False), found.name


def rgb_numpy_to_png_b64(img_np: np.ndarray) -> Tuple[str, Tuple[int, int]]:
    arr = np.asarray(img_np)
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
        arr = np.transpose(arr, (1, 2, 0))
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"Görsel (H, W, 3) olmalı, gelen: {arr.shape}")

    arr = arr[:, :, :3]
    if np.issubdtype(arr.dtype, np.floating):
        if arr.max() <= 1.0 and arr.min() >= 0.0:
            arr = arr * 255.0
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    else:
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    pil_img = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii"), pil_img.size  # (W, H)


def heatmap_to_rgba_png_b64(
    hm: np.ndarray, target_size: Tuple[int, int]
) -> Tuple[str, float, float, float]:
    """Pozitif (+) giderek daha yoğun MAVİ, negatif (-) giderek daha yoğun KIRMIZI RGBA PNG."""
    hm_arr = np.asarray(hm, dtype=np.float32)
    hm_min = float(np.nanmin(hm_arr))
    hm_max = float(np.nanmax(hm_arr))
    vmax = float(max(abs(hm_min), abs(hm_max)))

    if vmax < 1e-12:
        norm = np.zeros_like(hm_arr, dtype=np.float32)
    else:
        norm = np.clip(np.nan_to_num(hm_arr, nan=0.0) / vmax, -1.0, 1.0)

    h, w = norm.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)

    pos_mask = norm > 0
    neg_mask = norm < 0

    pos_mag = norm[pos_mask]
    rgba[pos_mask, 0] = 0
    rgba[pos_mask, 1] = np.round(90.0 * (1.0 - pos_mag)).astype(np.uint8)
    rgba[pos_mask, 2] = 255
    rgba[pos_mask, 3] = np.round(pos_mag * 255.0).astype(np.uint8)

    neg_mag = -norm[neg_mask]
    rgba[neg_mask, 0] = 255
    rgba[neg_mask, 1] = np.round(70.0 * (1.0 - neg_mag)).astype(np.uint8)
    rgba[neg_mask, 2] = 0
    rgba[neg_mask, 3] = np.round(neg_mag * 255.0).astype(np.uint8)

    pil_hm = Image.fromarray(rgba, mode="RGBA")
    if pil_hm.size != target_size:
        pil_hm = pil_hm.resize(target_size, resample=Image.NEAREST)

    buf = io.BytesIO()
    pil_hm.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii"), hm_min, hm_max, vmax


# =============================================================================
# 4. EMBEDDING UZAYI KÜMELEME / YAKINSAMA ANALİZİ (YÜKSEK BOYUT + 2D PCA)
# =============================================================================
def analyze_patch_embeddings(
    df_patch: Optional[pd.DataFrame],
    filename: str,
    orig_id: str,
    hold_id: str,
    around_ids: List[str],
    emb_map: Dict[str, np.ndarray],
    all_ids: List[str],
    all_mat: Optional[np.ndarray],
    top_k: int = 10,
) -> dict:
    """
    Bir görselin yamalı embedding'lerini orijinal (patchsiz), hold, aroundothers ve
    tüm dataset embedding'leriyle birlikte yüksek boyutta analiz eder ve 2D PCA izdüşümü üretir.
    """
    if df_patch is None or len(df_patch) == 0:
        return {"found": False, "filename": filename, "reason": "Patch embedding dosyası bulunamadı."}

    orig_vec = emb_map.get(orig_id)
    hold_vec = emb_map.get(hold_id)
    if orig_vec is None or hold_vec is None or all_mat is None:
        return {
            "found": False,
            "filename": filename,
            "reason": "rankingsonembeddingdf bulunamadı veya caseid/sister içinde yok.",
        }

    patch_vecs = np.stack([_parse_embedding_vec(e) for e in df_patch["embedding"]], axis=0)
    dist_diffs = df_patch["dist_diff"].to_numpy(dtype=np.float64)
    patches_rc = [_parse_pair_int(v) for v in df_patch["patch"]]
    n_y = max(rc[0] for rc in patches_rc) + 1
    n_x = max(rc[1] for rc in patches_rc) + 1

    # Orijinal ve hold'a tam D-boyutlu L2 mesafeleri
    d_to_orig = np.linalg.norm(patch_vecs - orig_vec[None, :], axis=1)
    d_to_hold = np.linalg.norm(patch_vecs - hold_vec[None, :], axis=1)

    # Otomatik ters eşleşme uyarısı: yamalı embedding'ler hold'a daha yakınsa dosya sırası ters olabilir
    swap_warning = bool(np.mean(d_to_hold) < np.mean(d_to_orig))

    # # Top-K en pozitif (kritik) patch'leri seç
    # top_k = max(2, int(top_k))
    # pos_indices = np.where(dist_diffs > 0)[0]
    # if len(pos_indices) > 0:
    #     sorted_pos = pos_indices[np.argsort(dist_diffs[pos_indices])[::-1]]
    #     top_idx = sorted_pos[: min(top_k, len(sorted_pos))]
    # else:
    #     top_idx = np.argsort(dist_diffs)[::-1][: min(top_k, len(dist_diffs))]
    # top_set = set(top_idx.tolist())

    # Tüm yamaları dist_diff'e göre büyükten küçüğe sırala ve ilk top_k tanesini al
    # (Küçük K değerlerinde zaten en pozitif olanları seçer; K büyüdükçe tüm yamalara kadar genişler)
    top_k = max(2, int(top_k))
    pos_indices = np.where(dist_diffs > 0)[0]
    sorted_all = np.argsort(dist_diffs)[::-1]
    top_idx = sorted_all[: min(top_k, len(sorted_all))]
    top_set = set(top_idx.tolist())

    top_vecs = patch_vecs[top_idx]
    centroid = top_vecs.mean(axis=0)

    # 1) Shift Alignment: kritik patch'lerin orijinalden kayma vektörlerinin ort. kosinüs benzerliği
    shifts = top_vecs - orig_vec[None, :]
    shift_norms = np.linalg.norm(shifts, axis=1, keepdims=True)
    valid_shifts = shifts[shift_norms[:, 0] > 1e-12]
    if len(valid_shifts) >= 2:
        u = valid_shifts / np.linalg.norm(valid_shifts, axis=1, keepdims=True)
        cm = u @ u.T
        shift_alignment = float(np.mean(cm[np.triu_indices(len(u), k=1)]))
    else:
        shift_alignment = None

    # 2) Cohesion Ratio: (kritik patch'ler arası ort. mesafe) / (kritik patch -> orijinal ort. mesafe)
    mean_d_orig_top = float(np.mean(d_to_orig[top_idx]))
    if len(top_vecs) >= 2:
        pdist_top = np.linalg.norm(top_vecs[:, None, :] - top_vecs[None, :, :], axis=-1)
        mean_pdist_top = float(np.mean(pdist_top[np.triu_indices(len(top_vecs), k=1)]))
        cohesion_ratio = float(mean_pdist_top / (mean_d_orig_top + 1e-12))
    else:
        mean_pdist_top = 0.0
        cohesion_ratio = None

    # 3) Kritik olmayan (kalan) patch'lerin kendi iç yayılımı
    non_top_idx = [i for i in range(len(patch_vecs)) if i not in top_set]
    if len(non_top_idx) >= 2:
        nv = patch_vecs[non_top_idx]
        pdist_non = np.linalg.norm(nv[:, None, :] - nv[None, :, :], axis=-1)
        mean_pdist_non_top = float(np.mean(pdist_non[np.triu_indices(len(nv), k=1)]))
    else:
        mean_pdist_non_top = None

    # 4) Kritik ağırlık merkezine tüm dataset (rankingsonembeddingdf) içindeki en yakın gerçek örnek
    dists_all = np.linalg.norm(all_mat - centroid[None, :], axis=1)
    around_set = set(around_ids)
    centroid_nn = None
    for idx in np.argsort(dists_all):
        cid = all_ids[idx]
        if cid != orig_id:
            centroid_nn = {
                "id": cid,
                "dist": float(dists_all[idx]),
                "is_hold": cid == hold_id,
                "is_around": cid in around_set,
            }
            break

    # 5) 2D Lokal PCA izdüşümü ([patch_vecs, orig_vec, hold_vec] üzerine fit edilir)
    fit_pts = np.vstack([patch_vecs, orig_vec[None, :], hold_vec[None, :]])
    mu = fit_pts.mean(axis=0)
    _, s, vt = np.linalg.svd(fit_pts - mu, full_matrices=False)
    var = s ** 2
    var_ratio = var / (var.sum() + 1e-12)
    comps = vt[:2]
    if comps.shape[0] == 1:
        comps = np.vstack([comps, np.zeros_like(comps)])

    def _proj(X: np.ndarray) -> np.ndarray:
        return (X - mu) @ comps.T

    p_2d = _proj(patch_vecs)
    orig_2d = _proj(orig_vec[None, :])[0]
    hold_2d = _proj(hold_vec[None, :])[0]
    cent_2d = _proj(centroid[None, :])[0]
    all_2d = _proj(all_mat)

    # Top-K yayılım yarıçapı (2D çizim çemberi için)
    top_2d = p_2d[top_idx]
    cent_radius_2d = float(np.mean(np.linalg.norm(top_2d - cent_2d[None, :], axis=1))) if len(top_2d) > 0 else 0.0

    # aroundothers noktalarının 2D koordinatları
    around_pts = []
    for aid in around_ids:
        av = emb_map.get(aid)
        if av is not None:
            a2 = _proj(av[None, :])[0]
            around_pts.append({"id": aid, "x": float(a2[0]), "y": float(a2[1])})

    vmax_dd = float(max(abs(np.nanmin(dist_diffs)), abs(np.nanmax(dist_diffs)), 1e-12))

    patch_points = [
        {
            "x": float(p_2d[i, 0]),
            "y": float(p_2d[i, 1]),
            "r": int(patches_rc[i][0]),
            "c": int(patches_rc[i][1]),
            "dist_diff": float(dist_diffs[i]),
            "d_orig": float(d_to_orig[i]),
            "d_hold": float(d_to_hold[i]),
            "is_top": i in top_set,
        }
        for i in range(len(patch_vecs))
    ]

    # Global arka plan noktaları (orig, hold ve aroundothers zaten özel çizildiği için hariç)
    special_ids = {orig_id, hold_id} | around_set
    global_points = [
        {"id": all_ids[i], "x": float(all_2d[i, 0]), "y": float(all_2d[i, 1])}
        for i in range(len(all_ids))
        if all_ids[i] not in special_ids
    ]

    return {
        "found": True,
        "filename": filename,
        "swap_warning": swap_warning,
        "n_grid": [n_y, n_x],
        "n_total": int(len(patch_vecs)),
        "n_positive": int(len(pos_indices)),
        "top_k_used": int(len(top_idx)),
        "vmax_dd": vmax_dd,
        "metrics": {
            "shift_alignment": shift_alignment,
            "cohesion_ratio": cohesion_ratio,
            "mean_pdist_top": mean_pdist_top,
            "mean_d_orig_top": mean_d_orig_top,
            "mean_pdist_non_top": mean_pdist_non_top,
            "centroid_nn": centroid_nn,
            "explained_var_pct": [
                round(float(var_ratio[0] * 100.0), 1),
                round(float(var_ratio[1] * 100.0), 1) if len(var_ratio) > 1 else 0.0,
            ],
        },
        "orig": {"id": orig_id, "x": float(orig_2d[0]), "y": float(orig_2d[1])},
        "hold": {"id": hold_id, "x": float(hold_2d[0]), "y": float(hold_2d[1])},
        "centroid": {
            "x": float(cent_2d[0]),
            "y": float(cent_2d[1]),
            "radius": cent_radius_2d,
        },
        "around_points": around_pts,
        "patch_points": patch_points,
        "global_points": global_points,
    }


# =============================================================================
# 5. VERİ DEPOSU (DF, CONF, MESAFE MATRİSİ VE GLOBAL EMBEDDINGS)
# =============================================================================
class DataStore:
    def __init__(self, base_dir: Path):
        self.base_dir = base_dir
        self.parent_dir = base_dir.parent

        # 1) conf.conf
        conf_path = base_dir / "conf.conf"
        if conf_path.exists():
            with open(conf_path, "rb") as f:
                self.conf = pickle.load(f)
        else:
            self.conf = {}

        # 2) df.pkl (yoksa df.csv fallback)
        df_path = _find_existing_file([base_dir / "df.pkl", base_dir / "df.csv"])
        if df_path is None:
            raise FileNotFoundError(f"df.pkl veya df.csv bulunamadı: {base_dir}")
        self.df = _load_dataframe(df_path, is_dist_matrix=False).reset_index(drop=True)
        self.df["caseid"] = self.df["caseid"].astype(str)
        self.df["sister"] = self.df["sister"].astype(str)
        self.df["rank"] = self.df["rank"].astype(int)
        self.df["reverserank"] = self.df["reverserank"].astype(int)
        self.df["row_id"] = np.arange(len(self.df), dtype=int)

        self.ao_lists = [_parse_id_list(v) for v in self.df["aroundothers"]]
        self.rao_lists = [_parse_id_list(v) for v in self.df["reversearoundothers"]]

        # Hızlı satır lookup: (caseid, sister) -> row index
        self.pair_to_idx = {
            (cid, sis): i for i, (cid, sis) in enumerate(zip(self.df["caseid"], self.df["sister"]))
        }

        # 3) rankingsondistancematrix.pkl (yoksa .csv fallback)
        dist_path = _find_existing_file([
            self.parent_dir / "rankingsondistancematrix.pkl",
            self.parent_dir / "rankingsondistancematrix.csv",
            base_dir / "rankingsondistancematrix.pkl",
            base_dir / "rankingsondistancematrix.csv",
        ])
        if dist_path is None:
            raise FileNotFoundError(f"rankingsondistancematrix bulunamadı: {self.parent_dir}")
        dist_df = _load_dataframe(dist_path, is_dist_matrix=True)
        dist_df.index = dist_df.index.astype(str)
        dist_df.columns = dist_df.columns.astype(str)
        self.row_idx_map = {cid: i for i, cid in enumerate(dist_df.index)}
        self.col_idx_map = {cid: i for i, cid in enumerate(dist_df.columns)}
        self.dist_mat = dist_df.to_numpy(dtype=np.float64)

        # 4) rankingsonembeddingdf.pkl / .csv (opsiyonel ama embedding analizi için gerekli)
        emb_path = _find_existing_file([
            self.parent_dir / "rankingsonembeddingdf.pkl",
            self.parent_dir / "rankingsonembeddingdf.csv",
            self.parent_dir / "rankingsonembeddingsdf.pkl",
            self.parent_dir / "rankingsonembeddingsdf.csv",
            base_dir / "rankingsonembeddingdf.pkl",
            base_dir / "rankingsonembeddingdf.csv",
        ])
        self.emb_map: Dict[str, np.ndarray] = {}
        self.all_emb_ids: List[str] = []
        self.all_emb_mat: Optional[np.ndarray] = None
        if emb_path is not None:
            emb_df = _load_dataframe(emb_path, is_dist_matrix=False)
            for r in emb_df.itertuples(index=False):
                cid = str(r.caseid)
                self.emb_map[cid] = _parse_embedding_vec(r.embedding)
            self.all_emb_ids = list(self.emb_map.keys())
            if self.all_emb_ids:
                self.all_emb_mat = np.stack([self.emb_map[k] for k in self.all_emb_ids], axis=0)

        # Slider sınırları
        self.max_rank = int(self.df["rank"].max()) if len(self.df) > 0 else 1
        max_len_ao = max((len(x) for x in self.ao_lists), default=0)
        max_len_rao = max((len(x) for x in self.rao_lists), default=0)
        self.max_crowdn = int(max(max_len_ao, max_len_rao))

        conf_crowdn = int(self.conf.get("crowdn", 0))
        self.default_crowdn = max(0, min(conf_crowdn, self.max_crowdn))
        self._means_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

        # Rank histogram verisini bir kez hazırla (sabit dağılım)
        ranks = self.df["rank"].to_numpy(dtype=np.int64)
        self.rank_values = [int(v) for v in ranks]
        if self.max_rank <= 1:
            self.rank_hist_edges = [0.5, 1.5]
            self.rank_hist_counts = [int(len(ranks))]
        else:
            num_bins = min(36, max(10, self.max_rank))
            counts, edges = np.histogram(ranks, bins=num_bins, range=(1, self.max_rank))
            self.rank_hist_counts = [int(c) for c in counts]
            self.rank_hist_edges = [float(e) for e in edges]

    def get_means_for_crowdn(self, crowdn: int) -> Tuple[np.ndarray, np.ndarray]:
        crowdn = max(0, min(int(crowdn), self.max_crowdn))
        if crowdn in self._means_cache:
            return self._means_cache[crowdn]

        n = len(self.df)
        am = np.full(n, np.nan, dtype=np.float64)
        ram = np.full(n, np.nan, dtype=np.float64)

        if crowdn > 0:
            for idx, (cid, sis, ao, rao) in enumerate(
                zip(self.df["caseid"], self.df["sister"], self.ao_lists, self.rao_lists)
            ):
                c_i = self.row_idx_map.get(cid)
                ao_sub = ao[:crowdn]
                if c_i is not None and ao_sub:
                    cols = [self.col_idx_map[o] for o in ao_sub if o in self.col_idx_map]
                    if cols:
                        am[idx] = float(np.mean(self.dist_mat[c_i, cols]))

                s_i = self.row_idx_map.get(sis)
                rao_sub = rao[:crowdn]
                if s_i is not None and rao_sub:
                    cols = [self.col_idx_map[o] for o in rao_sub if o in self.col_idx_map]
                    if cols:
                        ram[idx] = float(np.mean(self.dist_mat[s_i, cols]))

        self._means_cache[crowdn] = (am, ram)
        return am, ram


# =============================================================================
# 6. FLASK UYGULAMASI VE API ENDPOINT'LERİ
# =============================================================================
def create_app(
    trainid: int = DEFAULT_TRAINID,
    analysisid: int = DEFAULT_ANALYSISID,
    image_loader: Callable[[str, str], Tuple[np.ndarray, np.ndarray]] = load_pair_images,
    heatmap_first_id_is_hold: bool = HEATMAP_FIRST_ID_IS_HOLD,
    patch_emb_first_id_is_hold: bool = PATCH_EMB_FIRST_ID_IS_HOLD,
) -> Flask:
    base_dir = PROJECT_ROOT / "results" / str(trainid) / "analysis" / str(analysisid) / "spots"
    store = DataStore(base_dir=base_dir)

    app = Flask(
        __name__,
        template_folder=str(PACKAGE_DIR / "templates"),
        static_folder=str(PACKAGE_DIR / "static"),
    )

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/api/init")
    def api_init():
        return jsonify(
            {
                "trainid": trainid,
                "analysisid": analysisid,
                "max_rank": store.max_rank,
                "max_crowdn": store.max_crowdn,
                "default_crowdn": store.default_crowdn,
                "total_rows": len(store.df),
                "has_global_embeddings": store.all_emb_mat is not None,
                "rank_stats": {
                    "min": 1,
                    "max": store.max_rank,
                    "all_values": store.rank_values,
                    "hist_counts": store.rank_hist_counts,
                    "hist_edges": store.rank_hist_edges,
                },
                "conf": {
                    "bestranklowerlimit": store.conf.get("bestranklowerlimit"),
                    "worstrankupperlimit": store.conf.get("worstrankupperlimit"),
                    "crowdn": store.conf.get("crowdn"),
                    "xynumofpatch": store.conf.get("xynumofpatch"),
                    "worstpercentinranking": store.conf.get("worstpercentinranking"),
                    "includedistancechangeagainstclosestother": store.conf.get(
                        "includedistancechangeagainstclosestother"
                    ),
                },
            }
        )

    @app.route("/api/crowdn_stats")
    def api_crowdn_stats():
        crowdn = request.args.get("crowdn", default=0, type=int)
        am, _ = store.get_means_for_crowdn(crowdn)

        if crowdn <= 0:
            return jsonify({"crowdn": 0, "enabled": False})

        valid = am[~np.isnan(am)]
        if len(valid) == 0:
            return jsonify({"crowdn": crowdn, "enabled": False})

        min_val = float(np.min(valid))
        max_val = float(np.max(valid))

        if max_val - min_val < 1e-12:
            hist_edges = [min_val - 0.5, max_val + 0.5]
            hist_counts = [int(len(valid))]
        else:
            num_bins = min(36, max(12, int(np.sqrt(len(valid)) * 1.5)))
            counts, edges = np.histogram(valid, bins=num_bins, range=(min_val, max_val))
            hist_counts = [int(c) for c in counts]
            hist_edges = [float(e) for e in edges]

        return jsonify(
            {
                "crowdn": crowdn,
                "enabled": True,
                "min": min_val,
                "max": max_val,
                "total_valid": int(len(valid)),
                "all_values": [float(v) for v in valid],
                "hist_counts": hist_counts,
                "hist_edges": hist_edges,
            }
        )

    @app.route("/api/filter")
    def api_filter():
        rank_min = request.args.get("rank_min", default=1, type=int)
        rank_max = request.args.get("rank_max", default=store.max_rank, type=int)
        reverse_rank_hold = request.args.get("reverserankhold", default="0") == "1"

        crowdn = request.args.get("crowdn", default=0, type=int)
        mean_min = request.args.get("mean_min", default=None, type=float)
        mean_max = request.args.get("mean_max", default=None, type=float)
        reverse_mean_hold = request.args.get("reversearoundmeanhold", default="0") == "1"

        df_work = store.df.copy()
        am, ram = store.get_means_for_crowdn(crowdn)
        df_work["aroundmean"] = am
        df_work["reversearoundmean"] = ram

        mask = (df_work["rank"] >= rank_min) & (df_work["rank"] <= rank_max)
        if reverse_rank_hold:
            mask &= (df_work["reverserank"] >= rank_min) & (
                df_work["reverserank"] <= rank_max
            )

        if crowdn > 0 and mean_min is not None and mean_max is not None:
            eps = 1e-9
            mask &= (df_work["aroundmean"] >= mean_min - eps) & (
                df_work["aroundmean"] <= mean_max + eps
            )
            if reverse_mean_hold:
                mask &= (df_work["reversearoundmean"] >= mean_min - eps) & (
                    df_work["reversearoundmean"] <= mean_max + eps
                )

        filtered = df_work.loc[mask]

        rows = [
            {
                "row_id": int(r.row_id),
                "caseid": r.caseid,
                "sister": r.sister,
                "rank": int(r.rank),
                "reverserank": int(r.reverserank),
                "aroundmean": None if pd.isna(r.aroundmean) else float(r.aroundmean),
                "reversearoundmean": None
                if pd.isna(r.reversearoundmean)
                else float(r.reversearoundmean),
            }
            for r in filtered.itertuples(index=False)
        ]

        return jsonify({"count": len(rows), "total": len(store.df), "rows": rows})

    @app.route("/api/pair_visuals")
    def api_pair_visuals():
        caseid = request.args.get("caseid", type=str)
        sister = request.args.get("sister", type=str)
        if not caseid or not sister:
            return jsonify({"error": "caseid ve sister gerekli"}), 400

        img_caseid, img_sister = image_loader(caseid, sister)
        caseid_b64, size_caseid = rgb_numpy_to_png_b64(img_caseid)
        sister_b64, size_sister = rgb_numpy_to_png_b64(img_sister)

        hm_caseid, hm_sister, fname_caseid, fname_sister = load_pair_heatmaps(
            base_dir, caseid, sister, first_id_is_hold=heatmap_first_id_is_hold
        )

        def _pack_hm(hm_arr, target_size, fname):
            if hm_arr is None:
                return {"found": False, "filename": fname}
            hm_b64, mn, mx, vmax = heatmap_to_rgba_png_b64(hm_arr, target_size=target_size)
            return {
                "found": True,
                "filename": fname,
                "png_b64": hm_b64,
                "min": mn,
                "max": mx,
                "vmax": vmax,
                "shape": list(hm_arr.shape),
            }

        return jsonify(
            {
                "caseid": {
                    "id": caseid,
                    "img_b64": caseid_b64,
                    "width": size_caseid[0],
                    "height": size_caseid[1],
                    "heatmap": _pack_hm(hm_caseid, size_caseid, fname_caseid),
                },
                "sister": {
                    "id": sister,
                    "img_b64": sister_b64,
                    "width": size_sister[0],
                    "height": size_sister[1],
                    "heatmap": _pack_hm(hm_sister, size_sister, fname_sister),
                },
            }
        )

    @app.route("/api/pair_embeddings")
    def api_pair_embeddings():
        """Hem caseid hem sister (normal + reverse) için patch embedding kümeleme analizini döner."""
        caseid = request.args.get("caseid", type=str)
        sister = request.args.get("sister", type=str)
        top_k = request.args.get("top_k", default=10, type=int)
        if not caseid or not sister:
            return jsonify({"error": "caseid ve sister gerekli"}), 400

        row_idx = store.pair_to_idx.get((caseid, sister))
        ao_caseid = store.ao_lists[row_idx] if row_idx is not None else []
        ao_sister = store.rao_lists[row_idx] if row_idx is not None else []

        if patch_emb_first_id_is_hold:
            df_caseid, fn_caseid = load_patch_embedding_df(base_dir, sister, caseid)
            df_sister, fn_sister = load_patch_embedding_df(base_dir, caseid, sister)
        else:
            df_caseid, fn_caseid = load_patch_embedding_df(base_dir, caseid, sister)
            df_sister, fn_sister = load_patch_embedding_df(base_dir, sister, caseid)

        res_caseid = analyze_patch_embeddings(
            df_patch=df_caseid,
            filename=fn_caseid,
            orig_id=caseid,
            hold_id=sister,
            around_ids=ao_caseid,
            emb_map=store.emb_map,
            all_ids=store.all_emb_ids,
            all_mat=store.all_emb_mat,
            top_k=top_k,
        )
        res_sister = analyze_patch_embeddings(
            df_patch=df_sister,
            filename=fn_sister,
            orig_id=sister,
            hold_id=caseid,
            around_ids=ao_sister,
            emb_map=store.emb_map,
            all_ids=store.all_emb_ids,
            all_mat=store.all_emb_mat,
            top_k=top_k,
        )

        return jsonify({"caseid": res_caseid, "sister": res_sister})

    return app


def run_viewer(
    trainid: int = DEFAULT_TRAINID,
    analysisid: int = DEFAULT_ANALYSISID,
    image_loader: Callable[[str, str], Tuple[np.ndarray, np.ndarray]] = load_pair_images,
    heatmap_first_id_is_hold: bool = HEATMAP_FIRST_ID_IS_HOLD,
    patch_emb_first_id_is_hold: bool = PATCH_EMB_FIRST_ID_IS_HOLD,
    host: str = HOST,
    port: int = PORT,
    open_browser: bool = True,
):
    app = create_app(
        trainid=trainid,
        analysisid=analysisid,
        image_loader=image_loader,
        heatmap_first_id_is_hold=heatmap_first_id_is_hold,
        patch_emb_first_id_is_hold=patch_emb_first_id_is_hold,
    )
    url = f"http://{host}:{port}"
    print(f"Arayüz başlatılıyor (trainid={trainid}, analysisid={analysisid}): {url}")
    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    app.run(host=host, port=port, debug=False, use_reloader=False)


if __name__ == "__main__":
    run_viewer(trainid=DEFAULT_TRAINID, analysisid=DEFAULT_ANALYSISID)