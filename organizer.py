#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
organizer.py
────────────
Organiza fotos y vídeos de un viaje multi-dispositivo agrupándolos
por LUGAR, fusionando:

    1) Sesiones temporales (gap configurable)
    2) Subdivisión visual CLIP dentro de cada sesión (DBSCAN)
    3) Fusión cross-sesión: une grupos de distintas sesiones cuyas
       fotos sean visualmente casi idénticas (mismo lugar, ≠ hora)
    4) Absorción de grupos pequeños

Estructura de salida:
    Organizado/
        {DISPOSITIVO}/
            {numUbi}_{nombreUbi}_{dispositivo}_{iter:03d}{ext}

Novedades:
    - Carpetas por dispositivo, no por lugar
    - Nombre de archivo incluye ubicación: {numUbi}_{nombreUbi}_{dev}_{iter:03d}

Dependencias:
    pip install pillow exifread numpy pandas scikit-learn tqdm
    pip install torch open_clip_torch   # CLIP
    pip install pillow-heif             # HEIC (opcional)

Uso:
    python organizer.py --no-copy
    python organizer.py --merge-threshold 0.12 --min-group-size 5
    python organizer.py --clear-cache --no-copy
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import io
import re
import shutil
import sys
import warnings
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import exifread
import numpy as np
import pandas as pd
from PIL import Image, ImageFile, UnidentifiedImageError
from sklearn.cluster import DBSCAN, AgglomerativeClustering
from sklearn.metrics.pairwise import cosine_distances
from tqdm import tqdm

warnings.filterwarnings("ignore")
ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

# ── Dependencias opcionales ───────────────────────────────────────────

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

try:
    import torch
    import open_clip
    CLIP_OK = True
except ImportError:
    CLIP_OK = False

# CONFIGURACIÓN
BASE_DIR   = Path(__file__).resolve().parent
OUT_DIR    = BASE_DIR / "Organizado"
CACHE_DIR  = BASE_DIR / ".cache_organizer"

DEVICE_MAP = {
    "Pixel 10 XL Pro": "GP10",
    "S25":             "S25",
    "S26":             "S26",
    "iPhone 17":       "IP17",
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".heic", ".heif"}
VIDEO_EXTS = {".mp4", ".mov"}
MEDIA_EXTS = IMAGE_EXTS | VIDEO_EXTS

PIXEL_UTC_OFFSET_H = -3  # Brasil UTC-3

# Etiquetas CLIP para naming (inglés → español)
SCENE_LABELS_EN = [
    "beach", "ocean coast", "waterfall", "rainforest", "jungle trail",
    "city street", "city skyline", "historic church",
    "colonial architecture", "market stall", "restaurant food",
    "hotel lobby", "hotel room", "boat on water", "river",
    "lagoon", "lake", "mountains", "hills panorama",
    "night city lights", "sunset", "park garden", "wildlife animal",
    "portrait people", "indoor shopping mall", "cafe",
    "highway road", "pool swimming", "aerial drone view",
]
SCENE_LABELS_ES = [
    "playa", "costa", "cascada", "selva", "sendero",
    "calle", "skyline", "iglesia",
    "colonial", "mercado", "comida",
    "hotel_lobby", "hotel_hab", "barco", "rio",
    "laguna", "lago", "montaña", "colinas",
    "noche", "atardecer", "parque", "fauna",
    "retrato", "centro_comercial", "cafe",
    "carretera", "piscina", "drone",
]

# UTILIDADES
def slug(text: str) -> str:
    t = text.strip().lower().replace(" ", "_")
    t = re.sub(r"[^a-z0-9_áéíóúñü\-]+", "", t)
    t = re.sub(r"_+", "_", t)
    return t.strip("_") or "varios"

def ext_low(p: Path) -> str:
    return p.suffix.lower()

def is_image(p: Path) -> bool:
    return ext_low(p) in IMAGE_EXTS

def is_video(p: Path) -> bool:
    return ext_low(p) in VIDEO_EXTS

def iter_media(folder: Path):
    for f in folder.rglob("*"):
        if f.is_file() and ext_low(f) in MEDIA_EXTS:
            yield f

def free_memory():
    gc.collect()
    if CLIP_OK and torch.cuda.is_available():
        torch.cuda.empty_cache()


# TIMESTAMP EXTRACTION
_DT_FMTS = [
    "%Y:%m:%d %H:%M:%S",
    "%Y-%m-%d %H:%M:%S",
    "%Y:%m:%d %H:%M:%S%z",
    "%Y-%m-%d %H:%M:%S%z",
]

def _parse_dt(text: str) -> Optional[datetime]:
    text = str(text).strip()
    for fmt in _DT_FMTS:
        try:
            dt = datetime.strptime(text, fmt)
            return dt.replace(tzinfo=None) if dt.tzinfo else dt
        except ValueError:
            pass
    return None

def _exif_pillow(path: Path) -> Optional[datetime]:
    try:
        with Image.open(path) as img:
            exif = getattr(img, "getexif", lambda: None)()
            if exif:
                for tag in (36867, 36868, 306):
                    v = exif.get(tag)
                    if v:
                        dt = _parse_dt(v)
                        if dt:
                            return dt
            info = getattr(img, "info", {}) or {}
            for k in ("exif_datetime", "datetime", "DateTimeOriginal"):
                v = info.get(k)
                if v:
                    dt = _parse_dt(v)
                    if dt:
                        return dt
    except Exception:
        pass
    return None

def _exif_exifread(path: Path) -> Optional[datetime]:
    old = sys.stderr
    sys.stderr = io.StringIO()
    try:
        with open(path, "rb") as f:
            tags = exifread.process_file(f, details=False)
    except Exception:
        tags = {}
    finally:
        sys.stderr = old
    for k in ("EXIF DateTimeOriginal", "EXIF DateTimeDigitized", "Image DateTime"):
        v = tags.get(k)
        if v:
            dt = _parse_dt(str(v))
            if dt:
                return dt
    return None

def _ts_pixel(name: str) -> Optional[datetime]:
    m = re.match(r"PXL_(\d{8})_(\d{6})", name, re.I)
    if not m:
        return None
    try:
        dt = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
        return dt + timedelta(hours=PIXEL_UTC_OFFSET_H)
    except ValueError:
        return None

def _ts_samsung(name: str) -> Optional[datetime]:
    m = re.match(r"(\d{8})_(\d{6})", name, re.I)
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
    except ValueError:
        return None

def best_timestamp(path: Path, dev: str) -> datetime:
    if is_image(path):
        dt = _exif_pillow(path) or _exif_exifread(path)
        if dt:
            return dt
    name = path.name
    if dev == "GP10":
        dt = _ts_pixel(name)
        if dt:
            return dt
    if dev in ("S25", "S26"):
        dt = _ts_samsung(name)
        if dt:
            return dt
    dt = _ts_samsung(name)
    if dt:
        return dt
    return datetime.fromtimestamp(path.stat().st_mtime)


# RECOLECCIÓN
def collect_media(base: Path) -> List[dict]:
    recs = []
    for folder_name, tag in DEVICE_MAP.items():
        folder = base / folder_name
        if not folder.exists():
            print(f"  [!] No encontrada: {folder}")
            continue
        n = 0
        for p in sorted(iter_media(folder)):
            recs.append({
                "path": p,
                "device": tag,
                "is_image": is_image(p),
                "is_video": is_video(p),
                "ts": best_timestamp(p, tag),
            })
            n += 1
        print(f"    {tag:>4}: {n} archivos")
    recs.sort(key=lambda r: (r["ts"], str(r["path"]).lower()))
    return recs


# CACHÉ CLIP
def _cache_key(paths: List[Path]) -> str:
    h = hashlib.md5()
    for p in sorted(paths):
        h.update(f"{p.name}:{p.stat().st_size}".encode())
    return h.hexdigest()[:12]

def save_clip_cache(embeddings: Dict[str, np.ndarray], label_embs: np.ndarray, cache_file: Path):
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    keys = list(embeddings.keys())
    values = np.array([embeddings[k] for k in keys])
    np.savez_compressed(cache_file, keys=np.array(keys, dtype=object),
                        values=values, label_embs=label_embs)
    print(f"    Cache guardado: {cache_file.name}")

def load_clip_cache(cache_file: Path) -> Optional[Tuple[Dict[str, np.ndarray], np.ndarray]]:
    if not cache_file.exists():
        return None
    try:
        data = np.load(cache_file, allow_pickle=True)
        keys = data["keys"]
        values = data["values"]
        label_embs = data["label_embs"]
        embeddings = {str(k): values[i] for i, k in enumerate(keys)}
        print(f"    Cache cargado: {len(embeddings)} embeddings desde {cache_file.name}")
        return embeddings, label_embs
    except Exception as e:
        print(f"    [!] Cache corrupto ({e}), recalculando...")
        return None

# EMBEDDINGS VISUALES (CLIP)
def load_clip_model():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"    Cargando CLIP ViT-B-32 en {dev}...")
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k",
    )
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    model.to(dev).eval()
    return model, preprocess, tokenizer, dev

def clip_embed_image(path: Path, model, preprocess, dev) -> Optional[np.ndarray]:
    try:
        with Image.open(path) as img:
            img = img.convert("RGB")
            w, h = img.size
            mx = 1536
            if max(w, h) > mx:
                s = mx / max(w, h)
                img = img.resize((int(w * s), int(h * s)), Image.LANCZOS)
            tensor = preprocess(img).unsqueeze(0).to(dev)
        with torch.no_grad():
            feat = model.encode_image(tensor)
            feat = feat / feat.norm(dim=-1, keepdim=True)
        return feat.cpu().numpy()[0].astype(np.float32)
    except Exception as e:
        print(f"    [!] CLIP falló en {path.name}: {e}")
        return None

def clip_embed_texts(labels: List[str], model, tokenizer, dev) -> np.ndarray:
    texts = tokenizer([f"a photo of {l}" for l in labels]).to(dev)
    with torch.no_grad():
        feat = model.encode_text(texts)
        feat = feat / feat.norm(dim=-1, keepdim=True)
    return feat.cpu().numpy().astype(np.float32)

# FALLBACK: HSV HISTOGRAM
def hsv_embed(path: Path, bins=(8, 8, 4)) -> Optional[np.ndarray]:
    try:
        with Image.open(path) as img:
            img = img.convert("RGB").resize((128, 128), Image.LANCZOS)
            a = np.asarray(img, dtype=np.float32) / 255.0
        r, g, b = a[..., 0], a[..., 1], a[..., 2]
        cmax = np.maximum(np.maximum(r, g), b)
        cmin = np.minimum(np.minimum(r, g), b)
        delta = cmax - cmin + 1e-8
        h = np.zeros_like(r)
        mr, mg, mb = (cmax == r), (cmax == g), (cmax == b)
        h[mr] = (60 * ((g[mr] - b[mr]) / delta[mr]) % 360)
        h[mg] = (60 * ((b[mg] - r[mg]) / delta[mg]) + 120)
        h[mb] = (60 * ((r[mb] - g[mb]) / delta[mb]) + 240)
        h /= 360.0
        s = np.where(cmax > 0, delta / (cmax + 1e-8), 0.0)
        v = cmax
        hist, _ = np.histogramdd(
            np.stack([h.ravel(), s.ravel(), v.ravel()], axis=1),
            bins=bins, range=[(0, 1), (0, 1), (0, 1)],
        )
        hist = hist.astype(np.float32).ravel()
        total = hist.sum()
        if total > 0:
            hist /= total
        return hist
    except Exception:
        return None

# PASO 1: SESIONES TEMPORALES
def split_sessions(records: List[dict], gap_min: int) -> List[List[dict]]:
    if not records:
        return []
    sessions, cur = [], [records[0]]
    for r in records[1:]:
        delta = (r["ts"] - cur[-1]["ts"]).total_seconds() / 60.0
        if delta > gap_min:
            sessions.append(cur)
            cur = [r]
        else:
            cur.append(r)
    sessions.append(cur)
    return sessions

# PASO 2: REFINADO VISUAL DENTRO DE SESIÓN
def refine_visual(
    session: List[dict],
    embeddings: Dict[str, np.ndarray],
    threshold: float,
    min_size: int = 2,
) -> List[List[dict]]:
    img_with_emb = [r for r in session if r["is_image"] and str(r["path"]) in embeddings]
    rest = [r for r in session if not (r["is_image"] and str(r["path"]) in embeddings)]

    if len(img_with_emb) < max(4, min_size * 2):
        return [session]

    embs = np.vstack([embeddings[str(r["path"])] for r in img_with_emb])
    dist = cosine_distances(embs)

    labels = DBSCAN(
        eps=threshold, min_samples=min_size, metric="precomputed",
    ).fit_predict(dist)

    clusters = sorted(set(l for l in labels if l >= 0))
    if len(clusters) <= 1:
        return [session]

    groups: Dict[int, List[dict]] = {}
    for rec, lbl in zip(img_with_emb, labels):
        groups.setdefault(int(lbl), []).append(rec)

    result = [groups[c] for c in sorted(groups.keys())]

    # Reasignar vídeos/imágenes sin embedding al grupo más cercano temporalmente
    for rec in rest:
        best_i, best_gap = 0, float("inf")
        t = rec["ts"].timestamp()
        for i, grp in enumerate(result):
            centroid = sum(x["ts"].timestamp() for x in grp) / len(grp)
            gap = abs(t - centroid)
            if gap < best_gap:
                best_gap = gap
                best_i = i
        result[best_i].append(rec)

    for grp in result:
        grp.sort(key=lambda r: (r["ts"], str(r["path"]).lower()))

    return result

# PASO 3: FUSIÓN CROSS-SESIÓN POR SIMILITUD VISUAL
def _group_centroid(grp: List[dict], embeddings: Dict[str, np.ndarray]) -> Optional[np.ndarray]:
    """Centroide visual normalizado de un grupo."""
    embs = [embeddings[str(r["path"])] for r in grp
            if r["is_image"] and str(r["path"]) in embeddings]
    if not embs:
        return None
    c = np.mean(np.vstack(embs), axis=0)
    norm = np.linalg.norm(c)
    if norm > 0:
        c = c / norm
    return c.astype(np.float32)


def merge_similar_groups(
    groups: List[List[dict]],
    embeddings: Dict[str, np.ndarray],
    merge_threshold: float = 0.12,
) -> List[List[dict]]:
    """
    Fusiona grupos cuyo centroide CLIP sea muy similar.
    Usa AgglomerativeClustering con distancia coseno.
    merge_threshold: distancia coseno máxima para fusionar (menor = más estricto).
      - 0.08 = solo fotos casi idénticas (mismo encuadre)
      - 0.12 = mismo lugar, distinto ángulo (recomendado)
      - 0.18 = misma zona general
    """
    if len(groups) < 2:
        return groups

    centroids = []
    has_centroid = []
    for i, grp in enumerate(groups):
        c = _group_centroid(grp, embeddings)
        centroids.append(c)
        has_centroid.append(c is not None)

    indexed = [(i, centroids[i]) for i in range(len(groups)) if has_centroid[i]]
    if len(indexed) < 2:
        return groups

    idxs = [x[0] for x in indexed]
    cent_matrix = np.vstack([x[1] for x in indexed])

    dist = cosine_distances(cent_matrix)

    clustering = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=merge_threshold,
        metric="precomputed",
        linkage="average",
    )
    labels = clustering.fit_predict(dist)

    merge_map: Dict[int, List[int]] = {}
    for original_idx, label in zip(idxs, labels):
        merge_map.setdefault(int(label), []).append(original_idx)

    merged = []
    used = set()
    for cluster_label in sorted(merge_map.keys()):
        member_idxs = merge_map[cluster_label]
        combined = []
        for mi in member_idxs:
            combined.extend(groups[mi])
            used.add(mi)
        combined.sort(key=lambda r: (r["ts"], str(r["path"]).lower()))
        merged.append(combined)

    for i, grp in enumerate(groups):
        if i not in used:
            merged.append(grp)

    merged.sort(key=lambda g: min(r["ts"] for r in g))
    return merged

# PASO 4: ABSORBER GRUPOS PEQUEÑOS
def absorb_tiny_groups(
    groups: List[List[dict]],
    embeddings: Dict[str, np.ndarray],
    min_files: int = 3,
) -> List[List[dict]]:
    if len(groups) <= 1:
        return groups

    big = [(i, g) for i, g in enumerate(groups) if len(g) > min_files]
    small = [(i, g) for i, g in enumerate(groups) if len(g) <= min_files]

    if not big or not small:
        return groups

    big_centroids = []
    for _, grp in big:
        c = _group_centroid(grp, embeddings)
        big_centroids.append(c)

    result_groups = [list(g) for _, g in big]

    for _, tiny in small:
        tiny_c = _group_centroid(tiny, embeddings)
        best_j = None

        if tiny_c is not None:
            best_sim, best_j = -1, 0
            for j, bc in enumerate(big_centroids):
                if bc is not None:
                    sim = float(np.dot(tiny_c, bc))
                    if sim > best_sim:
                        best_sim = sim
                        best_j = j

        if best_j is None:
            tiny_ts = np.mean([r["ts"].timestamp() for r in tiny])
            best_gap, best_j = float("inf"), 0
            for j, grp in enumerate(result_groups):
                grp_ts = np.mean([r["ts"].timestamp() for r in grp])
                gap = abs(tiny_ts - grp_ts)
                if gap < best_gap:
                    best_gap = gap
                    best_j = j

        result_groups[best_j].extend(tiny)

    for grp in result_groups:
        grp.sort(key=lambda r: (r["ts"], str(r["path"]).lower()))

    result_groups.sort(key=lambda g: min(r["ts"] for r in g))
    return result_groups

# NAMING
def scene_label(
    grp: List[dict],
    embeddings: Dict[str, np.ndarray],
    label_embs: Optional[np.ndarray],
) -> str:
    cent = _group_centroid(grp, embeddings)
    if cent is None:
        return "varios"
    if label_embs is not None:
        sims = label_embs @ cent
        idx = int(np.argmax(sims))
        return slug(SCENE_LABELS_ES[idx])
    return "varios"


def group_name(
    idx: int,
    grp: List[dict],
    embeddings: Dict[str, np.ndarray],
    label_embs: Optional[np.ndarray],
) -> str:
    """
    Devuelve el prefijo de ubicación: {numUbi:02d}_{nombreUbi}
    El nombre de archivo completo se construye en copy_groups añadiendo
    _{dispositivo}_{iter:03d}{ext}
    """
    escena = scene_label(grp, embeddings, label_embs)
    return f"{idx:02d}_{escena}"

# COPIA + INFORMES
def copy_groups(
    named: List[Tuple[str, List[dict]]],
    out_dir: Path,
    dry: bool,
) -> List[dict]:
    """
    Estructura de salida:
        out_dir/
            {DISPOSITIVO}/
                {numUbi}_{nombreUbi}_{dispositivo}_{iter:03d}{ext}

    El iter se reinicia para cada combinación (ubi_prefix, dispositivo).
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    # Contador de iteración por (ubi_prefix, dispositivo)
    iter_counters: Dict[Tuple[str, str], int] = defaultdict(int)

    rows = []
    for ubi_prefix, recs in named:
        n_devs = len(set(r["device"] for r in recs))
        print(f"    → {ubi_prefix}  ({len(recs)} arch, {n_devs} disp)")

        # Ordenar por timestamp para que iter sea cronológico
        recs_sorted = sorted(recs, key=lambda r: (r["ts"], str(r["path"]).lower()))

        for rec in recs_sorted:
            src  = rec["path"]
            dev  = rec["device"]
            ext  = ext_low(src)

            # Incrementar iterador para esta combinación
            iter_counters[(ubi_prefix, dev)] += 1
            n = iter_counters[(ubi_prefix, dev)]

            # Nuevo nombre: 01_playa_S25_001.jpg
            new_name = f"{ubi_prefix}_{dev}_{n:03d}{ext}"

            dev_dir = out_dir / dev
            if not dry:
                dev_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dev_dir / new_name)

            rows.append({
                "grupo":        ubi_prefix,
                "dispositivo":  dev,
                "archivo_orig": src.name,
                "archivo_dest": new_name,
                "fecha_hora":   rec["ts"].strftime("%Y-%m-%d %H:%M:%S"),
                "tipo":         "imagen" if rec["is_image"] else "video",
                "ruta_origen":  str(src),
                "ruta_destino": str(dev_dir / new_name),
            })

    return rows


def save_reports(rows: List[dict], out_dir: Path):
    df = pd.DataFrame(rows)
    f1 = out_dir / "detalle_archivos.csv"
    f2 = out_dir / "resumen_grupos.csv"
    f3 = out_dir / "resumen_cobertura.csv"

    df.to_csv(f1, index=False, encoding="utf-8-sig")

    summary = (
        df.groupby(["grupo", "dispositivo"])
        .size()
        .reset_index(name="num_archivos")
        .sort_values(["grupo", "dispositivo"])
    )
    summary.to_csv(f2, index=False, encoding="utf-8-sig")

    grp_summary = (
        df.groupby("grupo")
        .agg(
            archivos=("archivo_orig", "size"),
            dispositivos=("dispositivo", lambda x: ", ".join(sorted(x.unique()))),
            desde=("fecha_hora", "min"),
            hasta=("fecha_hora", "max"),
        )
        .reset_index()
    )
    grp_summary.to_csv(f3, index=False, encoding="utf-8-sig")

    print(f"    CSV detalle:    {f1}")
    print(f"    CSV resumen:    {f2}")
    print(f"    CSV cobertura:  {f3}")

# MAIN
def main():
    ap = argparse.ArgumentParser(
        description="Organizador — carpetas por dispositivo, nombres por ubicación",
    )
    ap.add_argument("--gap", type=int, default=60,
                    help="Gap en minutos para separar sesiones (def: 60)")
    ap.add_argument("--vis-threshold", type=float, default=0.22,
                    help="Umbral DBSCAN visual intra-sesión (def: 0.22)")
    ap.add_argument("--min-cluster", type=int, default=2,
                    help="Tamaño mínimo de cluster visual (def: 2)")
    ap.add_argument("--merge-threshold", type=float, default=0.12,
                    help="Umbral para fusionar grupos cross-sesión (def: 0.12). "
                         "Menor = más estricto. Rango útil: 0.08–0.20")
    ap.add_argument("--min-group-size", type=int, default=3,
                    help="Grupos con ≤N archivos se absorben (def: 3)")
    ap.add_argument("--no-copy", action="store_true",
                    help="No copiar, solo generar CSVs")
    ap.add_argument("--no-visual-split", action="store_true",
                    help="No subdividir visualmente dentro de sesiones")
    ap.add_argument("--no-merge", action="store_true",
                    help="No fusionar grupos cross-sesión")
    ap.add_argument("--no-absorb", action="store_true",
                    help="No absorber grupos pequeños")
    ap.add_argument("--clear-cache", action="store_true",
                    help="Borrar caché y recalcular CLIP")
    args = ap.parse_args()

    W = 72
    print("=" * W)
    print("  Organizador — carpetas por dispositivo, nombres por ubicación")
    print("=" * W)

    # Cache management
    if args.clear_cache and CACHE_DIR.exists():
        shutil.rmtree(CACHE_DIR)
        print("[!] Caché eliminado\n")

    # ── 1. Recolectar ──────────────────────────────────────────────────
    print(f"[1/6] Recolectando archivos de {BASE_DIR.name}...")
    records = collect_media(BASE_DIR)
    if not records:
        raise SystemExit("[ERROR] No encontré archivos.")
    imgs = [r for r in records if r["is_image"]]
    vids = [r for r in records if r["is_video"]]
    print(f"    Total: {len(records)} ({len(imgs)} imágenes, {len(vids)} vídeos)")

    img_paths = [r["path"] for r in imgs]
    ck = _cache_key(img_paths)
    clip_cache_file = CACHE_DIR / f"clip_{ck}.npz"

    # ── 2. CLIP embeddings (con caché) ─────────────────────────────────
    print("\n[2/6] Embeddings visuales (CLIP)...")
    embeddings: Dict[str, np.ndarray] = {}
    label_embs = None

    cached = load_clip_cache(clip_cache_file)
    if cached is not None:
        embeddings, label_embs = cached
        current_keys = {str(p) for p in img_paths}
        missing = current_keys - set(embeddings.keys())
        if missing:
            print(f"    {len(missing)} archivos nuevos detectados...")
            if CLIP_OK:
                model, preprocess, tokenizer, dev = load_clip_model()
                for rec in tqdm([r for r in imgs if str(r["path"]) in missing],
                                desc="    CLIP (nuevos)", ncols=80):
                    emb = clip_embed_image(rec["path"], model, preprocess, dev)
                    if emb is not None:
                        embeddings[str(rec["path"])] = emb
                del model, preprocess, tokenizer
                free_memory()
                save_clip_cache(embeddings, label_embs, clip_cache_file)
    elif CLIP_OK:
        model, preprocess, tokenizer, dev = load_clip_model()
        label_embs = clip_embed_texts(SCENE_LABELS_EN, model, tokenizer, dev)

        for rec in tqdm(imgs, desc="    CLIP", ncols=80):
            emb = clip_embed_image(rec["path"], model, preprocess, dev)
            if emb is not None:
                embeddings[str(rec["path"])] = emb

        save_clip_cache(embeddings, label_embs, clip_cache_file)
        del model, preprocess, tokenizer
        free_memory()
        print("    Modelo CLIP liberado de memoria")
    else:
        print("    [!] torch/open_clip no disponible → fallback HSV")
        for rec in tqdm(imgs, desc="    HSV", ncols=80):
            emb = hsv_embed(rec["path"])
            if emb is not None:
                embeddings[str(rec["path"])] = emb

    print(f"    Embeddings: {len(embeddings)}/{len(imgs)}")

    # ── 3. Sesiones temporales ─────────────────────────────────────────
    print(f"\n[3/6] Dividiendo por tiempo (gap={args.gap} min)...")
    sessions = split_sessions(records, args.gap)
    print(f"    Sesiones temporales: {len(sessions)}")

    # ── 4. Refinado visual + fusión ────────────────────────────────────
    print("\n[4/6] Refinando visualmente...")
    raw_groups: List[List[dict]] = []
    for ses in sessions:
        if args.no_visual_split:
            raw_groups.append(ses)
        else:
            subs = refine_visual(ses, embeddings, args.vis_threshold, args.min_cluster)
            raw_groups.extend(subs)
    raw_groups.sort(key=lambda g: min(r["ts"] for r in g))
    print(f"    Grupos tras refinado visual: {len(raw_groups)}")

    if not args.no_merge:
        n_before = len(raw_groups)
        print(f"\n    Fusionando grupos similares cross-sesión (umbral={args.merge_threshold})...")
        raw_groups = merge_similar_groups(raw_groups, embeddings, args.merge_threshold)
        print(f"    {n_before} → {len(raw_groups)} grupos")

    if not args.no_absorb:
        tiny = sum(1 for g in raw_groups if len(g) <= args.min_group_size)
        if tiny > 0:
            print(f"\n    Absorbiendo {tiny} grupos pequeños (≤{args.min_group_size} archivos)...")
            n_before = len(raw_groups)
            raw_groups = absorb_tiny_groups(raw_groups, embeddings, args.min_group_size)
            print(f"    {n_before} → {len(raw_groups)} grupos")

    # ── 5. Naming ──────────────────────────────────────────────────────
    print("\n[5/6] Nombrando grupos...")
    named: List[Tuple[str, List[dict]]] = []
    for idx, grp in enumerate(raw_groups, 1):
        grp.sort(key=lambda r: (r["ts"], str(r["path"]).lower()))
        ubi_prefix = group_name(idx, grp, embeddings, label_embs)
        named.append((ubi_prefix, grp))

        t0 = min(r["ts"] for r in grp).strftime("%m/%d %H:%M")
        t1 = max(r["ts"] for r in grp).strftime("%H:%M")
        devs = sorted(set(r["device"] for r in grp))
        print(f"    {ubi_prefix}  [{t0}-{t1}]  disp={','.join(devs)}  n={len(grp)}")

    # ── 6. Output ──────────────────────────────────────────────────────
    print(f"\n[6/6] {'DRY RUN — ' if args.no_copy else ''}Guardando...")
    rows = copy_groups(named, OUT_DIR, dry=args.no_copy)
    save_reports(rows, OUT_DIR)

    # Estadísticas finales
    multi_dev = sum(1 for _, recs in named if len(set(r["device"] for r in recs)) > 1)
    print("\n" + "=" * W)
    print(f"  ✓ {len(rows)} archivos → {len(named)} ubicaciones")
    print(f"  ✓ {multi_dev} ubicaciones con ≥2 dispositivos (para comparar cámaras)")
    print(f"  Salida: {OUT_DIR}")
    print("=" * W)


if __name__ == "__main__":
    main()
