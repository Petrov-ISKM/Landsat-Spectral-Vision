import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.features import shapes
from pathlib import Path
import re
import json
import tkinter as tk
from tkinter import filedialog, messagebox, ttk, colorchooser

def read_band(path):
    ds = rasterio.open(path)
    arr = ds.read(1, masked=True)
    profile = ds.profile
    ds.close()
    return arr, profile

def align_to_ref(arr_src, profile_src, profile_ref, resampling=Resampling.nearest):
    same_grid = (
        profile_src['transform'] == profile_ref['transform'] and
        profile_src['width'] == profile_ref['width'] and
        profile_src['height'] == profile_ref['height'] and
        profile_src['crs'] == profile_ref['crs']
    )
    if same_grid:
        return arr_src
    from rasterio.warp import reproject
    dst = np.ma.masked_array(
        data=np.zeros((profile_ref['height'], profile_ref['width']), dtype=arr_src.dtype),
        mask=np.ones((profile_ref['height'], profile_ref['width']), dtype=bool)
    )
    reproject(
        source=arr_src.filled(profile_src.get('nodata', 0)),
        destination=dst.data,
        src_transform=profile_src['transform'],
        src_crs=profile_src['crs'],
        dst_transform=profile_ref['transform'],
        dst_crs=profile_ref['crs'],
        dst_nodata=profile_ref.get('nodata', 0),
        resampling=resampling
    )
    dst.mask = (dst.data == profile_ref.get('nodata', 0))
    return dst

def save_mask_rgba(mask_bool, profile_ref, out_path, mask_color=(0, 0, 255, 255)):
    if len(mask_color) == 3:
        r, g, b = mask_color
        a = 255
    elif len(mask_color) == 4:
        r, g, b, a = mask_color
    else:
        raise ValueError("mask_color должен быть длиной 3 (RGB) или 4 (RGBA)")
    h, w = mask_bool.shape
    R = np.zeros((h, w), dtype=np.uint8)
    G = np.zeros((h, w), dtype=np.uint8)
    B = np.zeros((h, w), dtype=np.uint8)
    A = np.zeros((h, w), dtype=np.uint8)
    R[mask_bool] = r
    G[mask_bool] = g
    B[mask_bool] = b
    A[mask_bool] = a
    internal_mask = np.zeros((h, w), dtype=np.uint8)
    internal_mask[mask_bool] = 255
    out_profile = profile_ref.copy()
    out_profile.update(
        dtype=rasterio.uint8,
        count=4,
        nodata=None,
        compress='deflate',
        predictor=2
    )
    with rasterio.open(out_path, 'w', **out_profile) as dst:
        dst.write(R, 1)
        dst.write(G, 2)
        dst.write(B, 3)
        dst.write(A, 4)
        dst.write_mask(internal_mask)

def parse_mtl_scaling(mtl_path, band_num):
    scale = None
    offset = None
    if not mtl_path or not Path(mtl_path).exists():
        return scale, offset
    text = Path(mtl_path).read_text(encoding='utf-8', errors='ignore')
    mult_pat = re.compile(rf'REFLECTANCE_MULT_BAND_{band_num}\s=\s([0-9Ee\.\-]+)')
    add_pat = re.compile(rf'REFLECTANCE_ADD_BAND_{band_num}\s=\s([0-9Ee\.\-]+)')
    m = mult_pat.search(text)
    a = add_pat.search(text)
    if m:
        scale = float(m.group(1))
    if a:
        offset = float(a.group(1))
    return scale, offset

def apply_scaling(arr_masked, scale=None, offset=None, fallback_scale=0.0000275, mode='reflectance'):
    arr = arr_masked.astype('float32')
    if scale is None and offset is None:
        scale = fallback_scale
        offset = 0.0
    if offset is None:
        offset = 0.0
    arr = arr * scale + offset
    arr = np.ma.array(arr, mask=arr_masked.mask)
    arr = np.ma.clip(arr, 0.0, 1.0)
    return arr

def compute_water_mask_threshold(nir_arr, swir_arr, T_nir_ref=0.1, T_swir_ref=0.05, qa_mask=None):
    valid = ~(nir_arr.mask | swir_arr.mask)
    if qa_mask is not None:
        valid = valid & qa_mask
    water = (nir_arr < T_nir_ref) & (swir_arr < T_swir_ref) & valid
    return water

def quick_diagnostics(nir_ref, swir_ref, name=''):
    if isinstance(nir_ref, np.ma.MaskedArray):
        nir_data = nir_ref.compressed()
        swir_data = swir_ref.compressed()
    else:
        nir_data = nir_ref.ravel()
        swir_data = swir_ref.ravel()
    def q(x, p):
        return float(np.quantile(x, p)) if x.size > 0 else float('nan')
    print(f'[Diag{name}] NIR q1%..q99%:', q(nir_data, 0.01), q(nir_data, 0.5), q(nir_data, 0.99))
    print(f'[Diag{name}] SWIR q1%..q99%:', q(swir_data, 0.01), q(swir_data, 0.5), q(swir_data, 0.99))

def format_threshold_for_name(val):
    s = f"{float(val):.12f}"
    s = s.rstrip('0').rstrip('.')
    return s if s else "0"

def compute_mndwi(green_ref, swir_ref):
    valid = ~(green_ref.mask | swir_ref.mask)
    num = green_ref.astype('float32') - swir_ref.astype('float32')
    den = green_ref.astype('float32') + swir_ref.astype('float32')
    mndwi = np.ma.array(np.zeros_like(green_ref, dtype='float32'), mask=~valid)
    with np.errstate(divide='ignore', invalid='ignore'):
        val = num / den
    mndwi[valid] = val[valid]
    mndwi = np.ma.array(mndwi, mask=~valid | np.isnan(mndwi))
    return mndwi

def compute_ndvi(nir_ref, red_ref):
    valid = ~(nir_ref.mask | red_ref.mask)
    num = nir_ref.astype('float32') - red_ref.astype('float32')
    den = nir_ref.astype('float32') + red_ref.astype('float32')
    ndvi = np.ma.array(np.zeros_like(nir_ref, dtype='float32'), mask=~valid)
    with np.errstate(divide='ignore', invalid='ignore'):
        val = num / den
    ndvi[valid] = val[valid]
    ndvi = np.ma.array(ndvi, mask=~valid | np.isnan(ndvi))
    return ndvi

def compute_evi(nir_ref, red_ref, blue_ref, G=2.5, C1=6.0, C2=7.5, L=1.0):
    valid = ~(nir_ref.mask | red_ref.mask | blue_ref.mask)
    nir = nir_ref.astype('float32')
    red = red_ref.astype('float32')
    blue = blue_ref.astype('float32')
    num = nir - red
    den = nir + C1 * red - C2 * blue + L
    evi = np.ma.array(np.zeros_like(nir_ref, dtype='float32'), mask=~valid)
    with np.errstate(divide='ignore', invalid='ignore'):
        val = G * (num / den)
    evi[valid] = val[valid]
    evi = np.ma.array(evi, mask=~valid | np.isnan(evi))
    return evi

def compute_wri(green_ref, red_ref, nir_ref, swir_ref):
    valid = ~(green_ref.mask | red_ref.mask | nir_ref.mask | swir_ref.mask)
    green = green_ref.astype('float32')
    red = red_ref.astype('float32')
    nir = nir_ref.astype('float32')
    swir = swir_ref.astype('float32')
    num = green + red
    den = nir + swir
    wri = np.ma.array(np.zeros_like(green_ref, dtype='float32'), mask=~valid)
    with np.errstate(divide='ignore', invalid='ignore'):
        val = num / den
    wri[valid] = val[valid]
    wri = np.ma.array(wri, mask=~valid | np.isnan(wri))
    return wri

def compute_ndwi(green_ref, nir_ref):
    valid = ~(green_ref.mask | nir_ref.mask)
    num = green_ref.astype('float32') - nir_ref.astype('float32')
    den = green_ref.astype('float32') + nir_ref.astype('float32')
    ndwi = np.ma.array(np.zeros_like(green_ref, dtype='float32'), mask=~valid)
    with np.errstate(divide='ignore', invalid='ignore'):
        val = num / den
    ndwi[valid] = val[valid]
    ndwi = np.ma.array(ndwi, mask=~valid | np.isnan(ndwi))
    return ndwi

def find_band_file(scene_dir: Path, suffix_pattern: str):
    for p in scene_dir.glob(f'*{suffix_pattern}'):
        if p.is_file():
            return p
    return None

def find_scene_files(scene_dir: Path):
    path_red = find_band_file(scene_dir, 'B4.TIF')
    path_nir = find_band_file(scene_dir, 'B5.TIF')
    path_swir = find_band_file(scene_dir, 'B6.TIF')
    path_green = find_band_file(scene_dir, 'B3.TIF')
    path_blue = find_band_file(scene_dir, 'B2.TIF')
    mtl = None
    for p in scene_dir.glob('*MTL.txt'):
        if p.is_file():
            mtl = p
            break
    return {
        'red': path_red,
        'nir': path_nir,
        'swir': path_swir,
        'green': path_green,
        'blue': path_blue,
        'mtl': mtl
    }

def vectorize_mask(mask_path: Path, out_path: Path, min_area_pixels: int = 1):
    with rasterio.open(mask_path) as src:
        if src.count < 4:
            raise RuntimeError(f"Ожидался 4-канальный RGBA растр для маски: {mask_path}")
        alpha = src.read(4)
        transform = src.transform
        crs = src.crs
        mask_bool = alpha > 0
        shape_gen = shapes(mask_bool.astype(np.uint8), mask=None, transform=transform)
        features = []
        for geom, val in shape_gen:
            if val != 1:
                continue
            coords = geom.get("coordinates", [])
            if not coords:
                continue
            area_pixels = 0.0
            def poly_area(poly_coords):
                xs = [c[0] for c in poly_coords]
                ys = [c[1] for c in poly_coords]
                s = 0.0
                for i in range(len(xs) - 1):
                    s += xs[i] * ys[i + 1] - xs[i + 1] * ys[i]
                return abs(s) / 2.0
            if geom["type"] == "Polygon":
                area_pixels = poly_area(geom["coordinates"][0])
            elif geom["type"] == "MultiPolygon":
                for ring in geom["coordinates"]:
                    area_pixels += poly_area(ring[0])
            if area_pixels < min_area_pixels:
                continue
            feat = {
                "type": "Feature",
                "properties": {},
                "geometry": geom
            }
            features.append(feat)
        fc = {
            "type": "FeatureCollection",
            "features": features,
            "crs": {
                "type": "name",
                "properties": {"name": crs.to_string() if crs else ""}
            }
        }
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(fc, f, ensure_ascii=False)

def build_water_mask_threshold(scene_dir: Path,
                               T_NIR_REF: float,
                               T_SWIR_REF: float,
                               color=(255, 0, 0, 255)):
    files = find_scene_files(scene_dir)
    nir_path = files['nir']
    swir_path = files['swir']
    mtl_path = files['mtl']
    if nir_path is None or swir_path is None:
        raise RuntimeError("Не найдены необходимые каналы NIR (B5) и/или SWIR (B6).")
    nir_arr_raw, nir_prof = read_band(str(nir_path))
    swir_arr_raw, swir_prof = read_band(str(swir_path))
    nir_arr = align_to_ref(nir_arr_raw, nir_prof, swir_prof, resampling=Resampling.bilinear)
    swir_arr = swir_arr_raw
    nir_scale, nir_offset = parse_mtl_scaling(str(mtl_path), band_num=5)
    swir_scale, swir_offset = parse_mtl_scaling(str(mtl_path), band_num=6)
    nir_ref = apply_scaling(nir_arr, scale=nir_scale, offset=nir_offset, fallback_scale=0.0000275)
    swir_ref = apply_scaling(swir_arr, scale=swir_scale, offset=swir_offset, fallback_scale=0.0000275)
    quick_diagnostics(nir_ref, swir_ref, name=' SR')
    qa_valid = None
    water_mask = compute_water_mask_threshold(
        nir_ref,
        swir_ref,
        T_nir_ref=T_NIR_REF,
        T_swir_ref=T_SWIR_REF,
        qa_mask=qa_valid
    )
    pix_count = water_mask.sum()
    print(f'Water pixels (NIR/SWIR): {int(pix_count)} ({pix_count / water_mask.size * 100:.2f}%)')
    t_nir_str = format_threshold_for_name(T_NIR_REF)
    t_swir_str = format_threshold_for_name(T_SWIR_REF)
    out_path = scene_dir / f'water_mask_NIR_SWIR_{t_nir_str}_{t_swir_str}.tif'
    save_mask_rgba(water_mask, swir_prof, str(out_path), mask_color=color)
    return out_path

def build_water_mask_mndwi(scene_dir: Path,
                           mndwi_min: float,
                           mndwi_max: float,
                           color=(128, 0, 128, 255)):
    files = find_scene_files(scene_dir)
    green_path = files['green']
    swir_path = files['swir']
    mtl_path = files['mtl']
    if green_path is None or swir_path is None:
        raise RuntimeError("Не найдены необходимые каналы GREEN (B3) и/или SWIR (B6) для MNDWI.")
    green_arr_raw, green_prof = read_band(str(green_path))
    swir_arr_raw, swir_prof = read_band(str(swir_path))
    green_arr = align_to_ref(green_arr_raw, green_prof, swir_prof, resampling=Resampling.bilinear)
    swir_arr = swir_arr_raw
    green_scale, green_offset = parse_mtl_scaling(str(mtl_path), band_num=3)
    swir_scale, swir_offset = parse_mtl_scaling(str(mtl_path), band_num=6)
    green_ref = apply_scaling(green_arr, scale=green_scale, offset=green_offset, fallback_scale=0.0000275)
    swir_ref = apply_scaling(swir_arr, scale=swir_scale, offset=swir_offset, fallback_scale=0.0000275)
    mndwi = compute_mndwi(green_ref, swir_ref)
    water_mndwi = (mndwi >= mndwi_min) & (mndwi <= mndwi_max) & ~mndwi.mask
    pix_count = water_mndwi.sum()
    print(f'Water pixels (MNDWI): {int(pix_count)} ({pix_count / water_mndwi.size * 100:.2f}%)')
    mn_str = format_threshold_for_name(mndwi_min)
    mx_str = format_threshold_for_name(mndwi_max)
    out_path = scene_dir / f'water_mask_MNDWI_{mn_str}_{mx_str}.tif'
    save_mask_rgba(water_mndwi, swir_prof, str(out_path), mask_color=color)
    return out_path

def build_veg_mask_ndvi(scene_dir: Path,
                        ndvi_min: float,
                        ndvi_max: float,
                        color=(0, 255, 0, 255)):
    files = find_scene_files(scene_dir)
    red_path = files['red']
    nir_path = files['nir']
    mtl_path = files['mtl']
    if red_path is None or nir_path is None:
        raise RuntimeError("Не найдены необходимые каналы RED (B4) и/или NIR (B5) для NDVI.")
    red_arr_raw, red_prof = read_band(str(red_path))
    nir_arr_raw, nir_prof = read_band(str(nir_path))
    red_arr = align_to_ref(red_arr_raw, red_prof, nir_prof, resampling=Resampling.bilinear)
    nir_arr = nir_arr_raw
    red_scale, red_offset = parse_mtl_scaling(str(mtl_path), band_num=4)
    nir_scale, nir_offset = parse_mtl_scaling(str(mtl_path), band_num=5)
    red_ref = apply_scaling(red_arr, scale=red_scale, offset=red_offset, fallback_scale=0.0000275)
    nir_ref = apply_scaling(nir_arr, scale=nir_scale, offset=nir_offset, fallback_scale=0.0000275)
    ndvi = compute_ndvi(nir_ref, red_ref)
    veg_mask = (ndvi >= ndvi_min) & (ndvi <= ndvi_max) & ~ndvi.mask
    pix_count = veg_mask.sum()
    print(f'Vegetation pixels (NDVI): {int(pix_count)} ({pix_count / veg_mask.size * 100:.2f}%)')
    mn_str = format_threshold_for_name(ndvi_min)
    mx_str = format_threshold_for_name(ndvi_max)
    out_path = scene_dir / f'vegetation_mask_NDVI_{mn_str}_{mx_str}.tif'
    save_mask_rgba(veg_mask, nir_prof, str(out_path), mask_color=color)
    return out_path

def build_veg_mask_evi(scene_dir: Path,
                       evi_min: float,
                       evi_max: float,
                       color=(255, 165, 0, 255)):
    files = find_scene_files(scene_dir)
    red_path = files['red']
    nir_path = files['nir']
    blue_path = files['blue']
    mtl_path = files['mtl']
    if red_path is None or nir_path is None or blue_path is None:
        raise RuntimeError("Не найдены необходимые каналы RED (B4), NIR (B5) и/или BLUE (B2) для EVI.")
    red_arr_raw, red_prof = read_band(str(red_path))
    nir_arr_raw, nir_prof = read_band(str(nir_path))
    blue_arr_raw, blue_prof = read_band(str(blue_path))
    red_arr = align_to_ref(red_arr_raw, red_prof, nir_prof, resampling=Resampling.bilinear)
    blue_arr = align_to_ref(blue_arr_raw, blue_prof, nir_prof, resampling=Resampling.bilinear)
    nir_arr = nir_arr_raw
    red_scale, red_offset = parse_mtl_scaling(str(mtl_path), band_num=4)
    nir_scale, nir_offset = parse_mtl_scaling(str(mtl_path), band_num=5)
    blue_scale, blue_offset = parse_mtl_scaling(str(mtl_path), band_num=2)
    red_ref = apply_scaling(red_arr, scale=red_scale, offset=red_offset, fallback_scale=0.0000275)
    nir_ref = apply_scaling(nir_arr, scale=nir_scale, offset=nir_offset, fallback_scale=0.0000275)
    blue_ref = apply_scaling(blue_arr, scale=blue_scale, offset=blue_offset, fallback_scale=0.0000275)
    evi = compute_evi(nir_ref, red_ref, blue_ref)
    veg_mask = (evi >= evi_min) & (evi <= evi_max) & ~evi.mask
    pix_count = veg_mask.sum()
    print(f'Vegetation pixels (EVI): {int(pix_count)} ({pix_count / veg_mask.size * 100:.2f}%)')
    mn_str = format_threshold_for_name(evi_min)
    mx_str = format_threshold_for_name(evi_max)
    out_path = scene_dir / f'vegetation_mask_EVI_{mn_str}_{mx_str}.tif'
    save_mask_rgba(veg_mask, nir_prof, str(out_path), mask_color=color)
    return out_path

def build_water_mask_wri(scene_dir: Path,
                         wri_min: float,
                         wri_max: float,
                         color=(0, 255, 255, 255)):
    files = find_scene_files(scene_dir)
    green_path = files['green']
    red_path = files['red']
    nir_path = files['nir']
    swir_path = files['swir']
    mtl_path = files['mtl']
    if green_path is None or red_path is None or nir_path is None or swir_path is None:
        raise RuntimeError("Не найдены необходимые каналы GREEN (B3), RED (B4), NIR (B5) и/или SWIR (B6) для WRI.")
    green_arr_raw, green_prof = read_band(str(green_path))
    red_arr_raw, red_prof = read_band(str(red_path))
    nir_arr_raw, nir_prof = read_band(str(nir_path))
    swir_arr_raw, swir_prof = read_band(str(swir_path))
    green_arr = align_to_ref(green_arr_raw, green_prof, swir_prof, resampling=Resampling.bilinear)
    red_arr = align_to_ref(red_arr_raw, red_prof, swir_prof, resampling=Resampling.bilinear)
    nir_arr = align_to_ref(nir_arr_raw, nir_prof, swir_prof, resampling=Resampling.bilinear)
    swir_arr = swir_arr_raw
    green_scale, green_offset = parse_mtl_scaling(str(mtl_path), band_num=3)
    red_scale, red_offset = parse_mtl_scaling(str(mtl_path), band_num=4)
    nir_scale, nir_offset = parse_mtl_scaling(str(mtl_path), band_num=5)
    swir_scale, swir_offset = parse_mtl_scaling(str(mtl_path), band_num=6)
    green_ref = apply_scaling(green_arr, scale=green_scale, offset=green_offset, fallback_scale=0.0000275)
    red_ref = apply_scaling(red_arr, scale=red_scale, offset=red_offset, fallback_scale=0.0000275)
    nir_ref = apply_scaling(nir_arr, scale=nir_scale, offset=nir_offset, fallback_scale=0.0000275)
    swir_ref = apply_scaling(swir_arr, scale=swir_scale, offset=swir_offset, fallback_scale=0.0000275)
    wri = compute_wri(green_ref, red_ref, nir_ref, swir_ref)
    water_wri = (wri >= wri_min) & (wri <= wri_max) & ~wri.mask
    pix_count = water_wri.sum()
    print(f'Water pixels (WRI): {int(pix_count)} ({pix_count / water_wri.size * 100:.2f}%)')
    mn_str = format_threshold_for_name(wri_min)
    mx_str = format_threshold_for_name(wri_max)
    out_path = scene_dir / f'water_mask_WRI_{mn_str}_{mx_str}.tif'
    save_mask_rgba(water_wri, swir_prof, str(out_path), mask_color=color)
    return out_path

def build_water_mask_ndwi(scene_dir: Path,
                          ndwi_min: float,
                          ndwi_max: float,
                          color=(0, 0, 255, 255)):
    files = find_scene_files(scene_dir)
    green_path = files['green']
    nir_path = files['nir']
    mtl_path = files['mtl']
    if green_path is None or nir_path is None:
        raise RuntimeError("Не найдены необходимые каналы GREEN (B3) и/или NIR (B5) для NDWI.")
    green_arr_raw, green_prof = read_band(str(green_path))
    nir_arr_raw, nir_prof = read_band(str(nir_path))
    green_arr = align_to_ref(green_arr_raw, green_prof, nir_prof, resampling=Resampling.bilinear)
    nir_arr = nir_arr_raw
    green_scale, green_offset = parse_mtl_scaling(str(mtl_path), band_num=3)
    nir_scale, nir_offset = parse_mtl_scaling(str(mtl_path), band_num=5)
    green_ref = apply_scaling(green_arr, scale=green_scale, offset=green_offset, fallback_scale=0.0000275)
    nir_ref = apply_scaling(nir_arr, scale=nir_scale, offset=nir_offset, fallback_scale=0.0000275)
    ndwi = compute_ndwi(green_ref, nir_ref)
    water_ndwi = (ndwi >= ndwi_min) & (ndwi <= ndwi_max) & ~ndwi.mask
    pix_count = water_ndwi.sum()
    print(f'Water pixels (NDWI): {int(pix_count)} ({pix_count / water_ndwi.size * 100:.2f}%)')
    mn_str = format_threshold_for_name(ndwi_min)
    mx_str = format_threshold_for_name(ndwi_max)
    out_path = scene_dir / f'water_mask_NDWI_{mn_str}_{mx_str}.tif'
    save_mask_rgba(water_ndwi, nir_prof, str(out_path), mask_color=color)
    return out_path

def build_water_mask_hybrid(scene_dir: Path,
                            use_wri: bool,
                            use_ndwi: bool,
                            use_mndwi: bool,
                            use_nir_swir: bool,
                            wri_min: float,
                            wri_max: float,
                            ndwi_min: float,
                            ndwi_max: float,
                            mndwi_min: float,
                            mndwi_max: float,
                            T_NIR: float,
                            T_SWIR: float,
                            color=(0, 128, 255, 255)):
    methods_selected = [use_wri, use_ndwi, use_mndwi, use_nir_swir]
    if sum(methods_selected) < 2:
        raise RuntimeError("Для HYBRID необходимо выбрать не менее двух методов (WRI, NDWI, MNDWI, NIR/SWIR).")
    files = find_scene_files(scene_dir)
    nir_path = files['nir']
    swir_path = files['swir']
    green_path = files['green']
    red_path = files['red']
    mtl_path = files['mtl']
    if nir_path is None or swir_path is None or green_path is None or red_path is None:
        raise RuntimeError("Для HYBRID требуется наличие каналов B3 (GREEN), B4 (RED), B5 (NIR), B6 (SWIR).")
    nir_arr_raw, nir_prof = read_band(str(nir_path))
    swir_arr_raw, swir_prof = read_band(str(swir_path))
    green_arr_raw, green_prof = read_band(str(green_path))
    red_arr_raw, red_prof = read_band(str(red_path))
    nir_arr = align_to_ref(nir_arr_raw, nir_prof, swir_prof, resampling=Resampling.bilinear)
    green_arr = align_to_ref(green_arr_raw, green_prof, swir_prof, resampling=Resampling.bilinear)
    red_arr = align_to_ref(red_arr_raw, red_prof, swir_prof, resampling=Resampling.bilinear)
    swir_arr = swir_arr_raw
    nir_scale, nir_offset = parse_mtl_scaling(str(mtl_path), band_num=5)
    swir_scale, swir_offset = parse_mtl_scaling(str(mtl_path), band_num=6)
    green_scale, green_offset = parse_mtl_scaling(str(mtl_path), band_num=3)
    red_scale, red_offset = parse_mtl_scaling(str(mtl_path), band_num=4)
    nir_ref = apply_scaling(nir_arr, scale=nir_scale, offset=nir_offset, fallback_scale=0.0000275)
    swir_ref = apply_scaling(swir_arr, scale=swir_scale, offset=swir_offset, fallback_scale=0.0000275)
    green_ref = apply_scaling(green_arr, scale=green_scale, offset=green_offset, fallback_scale=0.0000275)
    red_ref = apply_scaling(red_arr, scale=red_scale, offset=red_offset, fallback_scale=0.0000275)
    mask_list = []
    if use_wri:
        wri = compute_wri(green_ref, red_ref, nir_ref, swir_ref)
        mask_wri = (wri >= wri_min) & (wri <= wri_max) & ~wri.mask
        mask_list.append(mask_wri)
        print(f'HYBRID: WRI water pixels: {int(mask_wri.sum())} ({mask_wri.sum() / mask_wri.size * 100:.2f}%)')
    if use_ndwi:
        ndwi = compute_ndwi(green_ref, nir_ref)
        mask_ndwi = (ndwi >= ndwi_min) & (ndwi <= ndwi_max) & ~ndwi.mask
        mask_list.append(mask_ndwi)
        print(f'HYBRID: NDWI water pixels: {int(mask_ndwi.sum())} ({mask_ndwi.sum() / mask_ndwi.size * 100:.2f}%)')
    if use_mndwi:
        mndwi = compute_mndwi(green_ref, swir_ref)
        mask_mndwi = (mndwi >= mndwi_min) & (mndwi <= mndwi_max) & ~mndwi.mask
        mask_list.append(mask_mndwi)
        print(f'HYBRID: MNDWI water pixels: {int(mask_mndwi.sum())} ({mask_mndwi.sum() / mask_mndwi.size * 100:.2f}%)')
    if use_nir_swir:
        mask_thr = compute_water_mask_threshold(nir_ref, swir_ref, T_nir_ref=T_NIR, T_swir_ref=T_SWIR)
        mask_list.append(mask_thr)
        print(f'HYBRID: NIR/SWIR water pixels: {int(mask_thr.sum())} ({mask_thr.sum() / mask_thr.size * 100:.2f}%)')
    candidate = np.zeros_like(nir_ref, dtype=bool)
    for m in mask_list:
        candidate |= m
    print(f'Hybrid water candidate pixels: {int(candidate.sum())} '
          f'({candidate.sum() / candidate.size * 100:.2f}%)')
    water_mask = candidate
    pix_count = water_mask.sum()
    print(f'Water pixels (HYBRID): {int(pix_count)} ({pix_count / water_mask.size * 100:.2f}%)')
    used_methods_tags = []
    if use_wri:
        used_methods_tags.append(f"WRI_{format_threshold_for_name(wri_min)}_{format_threshold_for_name(wri_max)}")
    if use_ndwi:
        used_methods_tags.append(f"NDWI_{format_threshold_for_name(ndwi_min)}_{format_threshold_for_name(ndwi_max)}")
    if use_mndwi:
        used_methods_tags.append(f"MNDWI_{format_threshold_for_name(mndwi_min)}_{format_threshold_for_name(mndwi_max)}")
    if use_nir_swir:
        used_methods_tags.append(f"NIRSWIR_{format_threshold_for_name(T_NIR)}_{format_threshold_for_name(T_SWIR)}")
    methods_part = "__".join(used_methods_tags) if used_methods_tags else "NONE"
    out_path = scene_dir / f'water_mask_HYBRID_{methods_part}.tif'
    save_mask_rgba(water_mask, swir_prof, str(out_path), mask_color=color)
    return out_path

def stretch_to_255(band):
    data = band.filled(0.0)
    positive = data > 0
    if np.any(positive):
        vmin = np.quantile(data[positive], 0.02)
        vmax = np.quantile(data[positive], 0.98)
    else:
        vmin = 0.0
        vmax = 1.0
    if vmax <= vmin:
        vmax = vmin + 1e-6
    scaled = (data - vmin) / (vmax - vmin)
    scaled = np.clip(scaled, 0.0, 1.0)
    return (scaled * 255).astype(np.uint8)

def apply_contrast_rgb(R, G, B, contrast_value):
    if contrast_value == 0:
        return R, G, B
    factor = 1.0 + (contrast_value / 100.0)
    factor = max(0.0, factor)
    def adj(ch):
        ch_f = ch.astype(np.float32)
        ch_c = 128.0 + (ch_f - 128.0) * factor
        ch_c = np.clip(ch_c, 0, 255)
        return ch_c.astype(np.uint8)
    return adj(R), adj(G), adj(B)

def apply_warmth_rgb(R, G, B, warmth_value):
    if warmth_value == 0:
        return R, G, B
    t = max(-1.0, min(1.0, warmth_value / 100.0))
    R_f = R.astype(np.float32)
    G_f = G.astype(np.float32)
    B_f = B.astype(np.float32)
    max_delta = 40.0
    if t > 0:
        d = max_delta * t
        R_f = R_f + d
        B_f = B_f - d
    else:
        d = max_delta * (-t)
        B_f = B_f + d
        R_f = R_f - d
    R_f = np.clip(R_f, 0, 255)
    G_f = np.clip(G_f, 0, 255)
    B_f = np.clip(B_f, 0, 255)
    return R_f.astype(np.uint8), G_f.astype(np.uint8), B_f.astype(np.uint8)

def build_rgb_base(scene_dir: Path,
                   contrast_value: float = 0.0,
                   warmth_value: float = 0.0) -> Path:
    files = find_scene_files(scene_dir)
    red_path = files['red']
    green_path = files['green']
    blue_path = files['blue']
    mtl_path = files['mtl']
    if red_path is None or green_path is None or blue_path is None:
        raise RuntimeError("Для RGB базы нужны каналы B4 (RED), B3 (GREEN), B2 (BLUE).")
    red_arr_raw, red_prof = read_band(str(red_path))
    green_arr_raw, green_prof = read_band(str(green_path))
    blue_arr_raw, blue_prof = read_band(str(blue_path))
    ref_prof = red_prof
    green_arr = align_to_ref(green_arr_raw, green_prof, ref_prof, resampling=Resampling.bilinear)
    blue_arr = align_to_ref(blue_arr_raw, blue_prof, ref_prof, resampling=Resampling.bilinear)
    red_arr = red_arr_raw
    red_scale, red_offset = parse_mtl_scaling(str(mtl_path), band_num=4)
    green_scale, green_offset = parse_mtl_scaling(str(mtl_path), band_num=3)
    blue_scale, blue_offset = parse_mtl_scaling(str(mtl_path), band_num=2)
    red_ref = apply_scaling(red_arr, scale=red_scale, offset=red_offset, fallback_scale=0.0000275)
    green_ref = apply_scaling(green_arr, scale=green_scale, offset=green_offset, fallback_scale=0.0000275)
    blue_ref = apply_scaling(blue_arr, scale=blue_scale, offset=blue_offset, fallback_scale=0.0000275)
    R = stretch_to_255(red_ref)
    G = stretch_to_255(green_ref)
    B = stretch_to_255(blue_ref)
    mask_nodata = red_ref.mask | green_ref.mask | blue_ref.mask
    A = np.where(mask_nodata, 0, 255).astype(np.uint8)
    R = np.where(mask_nodata, 0, R).astype(np.uint8)
    G = np.where(mask_nodata, 0, G).astype(np.uint8)
    B = np.where(mask_nodata, 0, B).astype(np.uint8)
    R, G, B = apply_contrast_rgb(R, G, B, contrast_value)
    R, G, B = apply_warmth_rgb(R, G, B, warmth_value)
    out_profile = ref_prof.copy()
    out_profile.update(
        dtype=rasterio.uint8,
        count=4,
        nodata=None,
        compress='deflate',
        predictor=2
    )
    c_str = f"{contrast_value:.1f}"
    w_str = f"{warmth_value:.1f}"
    out_name = f"RGB_C{c_str}_W{w_str}.tif"
    out_path = scene_dir / out_name
    with rasterio.open(out_path, 'w', **out_profile) as dst:
        dst.write(R, 1)
        dst.write(G, 2)
        dst.write(B, 3)
        dst.write(A, 4)
        internal_mask = np.where(mask_nodata, 255, 0).astype(np.uint8)
        dst.write_mask(internal_mask)
    print(f'RGB база сохранена: {out_path}')
    return out_path

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Landsat-8 Spectral Vision Pro")
        self.geometry("370x617")
        self.resizable(False, False)
        self.configure(bg="#CCFFCC")
        style = ttk.Style(self)
        style.configure("Bold.TLabelframe.Label", font=("TkDefaultFont", 9, "bold"), background="#DDEEFF")
        style.configure("TLabelframe", background="#CCFFCC")
        style.configure("Bold.TLabelframe", background="#DDEEFF")
        style.configure("TFrame", background="#CCFFCC")
        style.configure("TLabel", background="#DDEEFF")
        style.configure("TCheckbutton", background="#DDEEFF")
        self.scene_dir: Path | None = None
        self.default_NDVI_MIN = 0.5
        self.default_NDVI_MAX = 0.7
        self.default_EVI_MIN = 0.3
        self.default_EVI_MAX = 0.5
        self.default_WRI_MIN = 1.0
        self.default_WRI_MAX = 100.0
        self.default_NDWI_MIN = 0.0
        self.default_NDWI_MAX = 1.0
        self.default_MNDWI_MIN = 0.0
        self.default_MNDWI_MAX = 1.0
        self.default_T_NIR = 0.1
        self.default_T_SWIR = 0.05
        self.default_RGB_CONTRAST = 0.0
        self.default_RGB_WARMTH = 0.0
        self.color_ndvi = (0, 255, 0, 255)
        self.color_evi = (255, 165, 0, 255)
        self.color_wri = (0, 255, 255, 255)
        self.color_ndwi = (0, 0, 255, 255)
        self.color_mndwi = (128, 0, 128, 255)
        self.color_water_thr = (255, 0, 0, 255)
        self.color_hybrid = (0, 128, 255, 255)
        self.canvas_ndvi = None
        self.canvas_evi = None
        self.canvas_wri = None
        self.canvas_ndwi = None
        self.canvas_mndwi = None
        self.canvas_water_thr = None
        self.canvas_hybrid = None
        self.rgb_contrast_var = None
        self.rgb_warmth_var = None
        self.var_hyb_wri = tk.BooleanVar(value=True)
        self.var_hyb_ndwi = tk.BooleanVar(value=True)
        self.var_hyb_mndwi = tk.BooleanVar(value=True)
        self.var_hyb_nir_swir = tk.BooleanVar(value=True)
        self.create_widgets()

    @staticmethod
    def rgba_to_hex(color):
        r, g, b = color[:3]
        return f'#{r:02x}{g:02x}{b:02x}'

    @staticmethod
    def hex_to_rgba(hex_color, alpha=255):
        hex_color = hex_color.lstrip('#')
        if len(hex_color) != 6:
            raise ValueError("Ожидался цвет в формате #RRGGBB")
        r = int(hex_color[0:2], 16)
        g = int(hex_color[2:4], 16)
        b = int(hex_color[4:6], 16)
        return (r, g, b, alpha)

    def choose_color(self, which):
        if which == 'ndvi':
            current_hex = self.rgba_to_hex(self.color_ndvi)
        elif which == 'evi':
            current_hex = self.rgba_to_hex(self.color_evi)
        elif which == 'wri':
            current_hex = self.rgba_to_hex(self.color_wri)
        elif which == 'ndwi':
            current_hex = self.rgba_to_hex(self.color_ndwi)
        elif which == 'mndwi':
            current_hex = self.rgba_to_hex(self.color_mndwi)
        elif which == 'water_thr':
            current_hex = self.rgba_to_hex(self.color_water_thr)
        elif which == 'hybrid':
            current_hex = self.rgba_to_hex(self.color_hybrid)
        else:
            return
        color_code = colorchooser.askcolor(color=current_hex, title="Выбор цвета маски")
        if not color_code or not color_code[1]:
            return
        new_hex = color_code[1]
        new_rgba = self.hex_to_rgba(new_hex, 255)
        if which == 'ndvi':
            self.color_ndvi = new_rgba
            self.update_color_square(self.canvas_ndvi, new_hex)
        elif which == 'evi':
            self.color_evi = new_rgba
            self.update_color_square(self.canvas_evi, new_hex)
        elif which == 'wri':
            self.color_wri = new_rgba
            self.update_color_square(self.canvas_wri, new_hex)
        elif which == 'ndwi':
            self.color_ndwi = new_rgba
            self.update_color_square(self.canvas_ndwi, new_hex)
        elif which == 'mndwi':
            self.color_mndwi = new_rgba
            self.update_color_square(self.canvas_mndwi, new_hex)
        elif which == 'water_thr':
            self.color_water_thr = new_rgba
            self.update_color_square(self.canvas_water_thr, new_hex)
        elif which == 'hybrid':
            self.color_hybrid = new_rgba
            self.update_color_square(self.canvas_hybrid, new_hex)

    @staticmethod
    def create_color_square(parent, hex_color, command):
        c = tk.Canvas(parent, width=109, height=16, highlightthickness=1, highlightbackground="black")
        c.create_rectangle(2, 2, 108, 15, fill=hex_color, outline="")
        c.bind("<Button-1>", lambda e: command())
        return c

    @staticmethod
    def update_color_square(canvas, hex_color):
        if canvas is None:
            return
        canvas.delete("all")
        canvas.create_rectangle(2, 2, 108, 15, fill=hex_color, outline="")

    def create_widgets(self):
        padx = 8
        pady = 4
        frm_scene = ttk.Frame(self)
        frm_scene.pack(fill='x', padx=padx, pady=pady)
        ttk.Label(frm_scene)
        self.lbl_scene = ttk.Label(frm_scene, text="  Папка не выбрана", width=45, anchor='w')
        self.lbl_scene.pack(side='left', padx=(0, 5), pady=(4, 0))
        ttk.Button(frm_scene, text="Выбрать", command=self.choose_scene_dir).pack(side='left', pady=(4, 0))
        sep = ttk.Separator(self, orient='horizontal')
        sep.pack(fill='x', padx=padx, pady=(pady, pady))
        frm_ops = ttk.LabelFrame(self, text="Выбор результатов")
        frm_ops.pack(fill='x', padx=padx, pady=pady)
        frm_ops.configure(style="Bold.TLabelframe")
        self.var_ndvi = tk.BooleanVar(value=False)
        self.var_evi = tk.BooleanVar(value=False)
        self.var_wri = tk.BooleanVar(value=False)
        self.var_ndwi = tk.BooleanVar(value=False)
        self.var_mndwi = tk.BooleanVar(value=False)
        self.var_water_thr = tk.BooleanVar(value=False)
        self.var_hybrid = tk.BooleanVar(value=False)
        self.var_rgb_base = tk.BooleanVar(value=False)
        self.var_vectorize = tk.BooleanVar(value=False)
        cb_rgb = ttk.Checkbutton(
            frm_ops,
            text="Цветное изображение снимка (RGB)",
            variable=self.var_rgb_base
        )
        cb_rgb.grid(row=0, column=0, sticky='w')
        cb_ndvi = ttk.Checkbutton(
            frm_ops,
            text="Маска объектов вегетации (NDVI)",
            variable=self.var_ndvi
        )
        cb_ndvi.grid(row=1, column=0, sticky='w')
        self.canvas_ndvi = self.create_color_square(
            frm_ops,
            self.rgba_to_hex(self.color_ndvi),
            lambda: self.choose_color('ndvi')
        )
        self.canvas_ndvi.grid(row=1, column=1, padx=(10, 0), sticky='w')
        cb_evi = ttk.Checkbutton(
            frm_ops,
            text="Маска объектов вегетации (EVI)",
            variable=self.var_evi
        )
        cb_evi.grid(row=2, column=0, sticky='w')
        self.canvas_evi = self.create_color_square(
            frm_ops,
            self.rgba_to_hex(self.color_evi),
            lambda: self.choose_color('evi')
        )
        self.canvas_evi.grid(row=2, column=1, padx=(10, 0), sticky='w')
        cb_wri = ttk.Checkbutton(
            frm_ops,
            text="Маска водных объектов (WRI)",
            variable=self.var_wri
        )
        cb_wri.grid(row=3, column=0, sticky='w')
        self.canvas_wri = self.create_color_square(
            frm_ops,
            self.rgba_to_hex(self.color_wri),
            lambda: self.choose_color('wri')
        )
        self.canvas_wri.grid(row=3, column=1, padx=(10, 0), sticky='w')
        cb_ndwi = ttk.Checkbutton(
            frm_ops,
            text="Маска водных объектов (NDWI)",
            variable=self.var_ndwi
        )
        cb_ndwi.grid(row=4, column=0, sticky='w')
        self.canvas_ndwi = self.create_color_square(
            frm_ops,
            self.rgba_to_hex(self.color_ndwi),
            lambda: self.choose_color('ndwi')
        )
        self.canvas_ndwi.grid(row=4, column=1, padx=(10, 0), sticky='w')
        cb_mndwi = ttk.Checkbutton(
            frm_ops,
            text="Маска водных объектов (MNDWI)",
            variable=self.var_mndwi
        )
        cb_mndwi.grid(row=5, column=0, sticky='w')
        self.canvas_mndwi = self.create_color_square(
            frm_ops,
            self.rgba_to_hex(self.color_mndwi),
            lambda: self.choose_color('mndwi')
        )
        self.canvas_mndwi.grid(row=5, column=1, padx=(10, 0), sticky='w')
        cb_water = ttk.Checkbutton(
            frm_ops,
            text="Маска водных объектов (NIR/SWIR)",
            variable=self.var_water_thr
        )
        cb_water.grid(row=6, column=0, sticky='w')
        self.canvas_water_thr = self.create_color_square(
            frm_ops,
            self.rgba_to_hex(self.color_water_thr),
            lambda: self.choose_color('water_thr')
        )
        self.canvas_water_thr.grid(row=6, column=1, padx=(10, 0), sticky='w')
        cb_hybrid = ttk.Checkbutton(
            frm_ops,
            text="Маска водных объектов (HYBRID)",
            variable=self.var_hybrid
        )
        cb_hybrid.grid(row=7, column=0, sticky='w')
        self.canvas_hybrid = self.create_color_square(
            frm_ops,
            self.rgba_to_hex(self.color_hybrid),
            lambda: self.choose_color('hybrid')
        )
        self.canvas_hybrid.grid(row=7, column=1, padx=(10, 0), sticky='w')
        cb_vec = ttk.Checkbutton(
            frm_ops,
            text="Векторизовать выбранные маски",
            variable=self.var_vectorize
        )
        cb_vec.grid(row=8, column=0, sticky='w')
        frm_params = ttk.Frame(self)
        frm_params.pack(fill='both', expand=True, padx=padx, pady=pady)
        lf_rgb = ttk.LabelFrame(frm_params, text="RGB")
        lf_rgb.grid(row=0, column=0, columnspan=3, sticky='nsew', padx=(0, 0), pady=(2, 5))
        lf_rgb.configure(style="Bold.TLabelframe")
        ttk.Label(lf_rgb, text=" контраст (-100..100):").grid(row=0, column=0, sticky='e', pady=(4, 10))
        self.entry_RGB_CONTRAST = ttk.Entry(lf_rgb, width=7)
        self.entry_RGB_CONTRAST.grid(row=0, column=1, sticky='w', padx=(4, 4), pady=(4, 10))
        self.entry_RGB_CONTRAST.insert(0, str(self.default_RGB_CONTRAST))
        ttk.Label(lf_rgb, text=" теплота (-100..100):").grid(row=0, column=2, sticky='e', pady=(4, 10))
        self.entry_RGB_WARMTH = ttk.Entry(lf_rgb, width=7)
        self.entry_RGB_WARMTH.grid(row=0, column=3, sticky='w', padx=(4, 4), pady=(4, 10))
        self.entry_RGB_WARMTH.insert(0, str(self.default_RGB_WARMTH))
        lf_ndvi = ttk.LabelFrame(frm_params, text="NDVI")
        lf_ndvi.grid(row=1, column=0, sticky='nsew', padx=(0, 5), pady=(5, 5))
        lf_ndvi.configure(style="Bold.TLabelframe")
        ttk.Label(lf_ndvi, text=" min:").grid(row=0, column=0, sticky='e', pady=(4, 10))
        self.entry_NDVI_MIN = ttk.Entry(lf_ndvi, width=10)
        self.entry_NDVI_MIN.grid(row=0, column=1, sticky='w', padx=(4, 4), pady=(4, 10))
        self.entry_NDVI_MIN.insert(0, str(self.default_NDVI_MIN))
        ttk.Label(lf_ndvi, text=" max:").grid(row=1, column=0, sticky='e', pady=(4, 10))
        self.entry_NDVI_MAX = ttk.Entry(lf_ndvi, width=10)
        self.entry_NDVI_MAX.grid(row=1, column=1, sticky='w', padx=(4, 4), pady=(4, 10))
        self.entry_NDVI_MAX.insert(0, str(self.default_NDVI_MAX))
        lf_evi = ttk.LabelFrame(frm_params, text="EVI")
        lf_evi.grid(row=1, column=1, sticky='nsew', padx=(5, 5), pady=(5, 5))
        lf_evi.configure(style="Bold.TLabelframe")
        ttk.Label(lf_evi, text=" min:").grid(row=0, column=0, sticky='e', pady=(4, 10))
        self.entry_EVI_MIN = ttk.Entry(lf_evi, width=10)
        self.entry_EVI_MIN.grid(row=0, column=1, sticky='w', padx=(4, 4), pady=(4, 10))
        self.entry_EVI_MIN.insert(0, str(self.default_EVI_MIN))
        ttk.Label(lf_evi, text=" max:").grid(row=1, column=0, sticky='e', pady=(4, 10))
        self.entry_EVI_MAX = ttk.Entry(lf_evi, width=10)
        self.entry_EVI_MAX.grid(row=1, column=1, sticky='w', padx=(4, 4), pady=(4, 10))
        self.entry_EVI_MAX.insert(0, str(self.default_EVI_MAX))
        lf_wri = ttk.LabelFrame(frm_params, text="WRI")
        lf_wri.grid(row=1, column=2, sticky='nsew', padx=(5, 0), pady=(5, 5))
        lf_wri.configure(style="Bold.TLabelframe")
        ttk.Label(lf_wri, text=" min:").grid(row=0, column=0, sticky='e', pady=(4, 10))
        self.entry_WRI_MIN = ttk.Entry(lf_wri, width=10)
        self.entry_WRI_MIN.grid(row=0, column=1, sticky='w', padx=(4, 4), pady=(4, 10))
        self.entry_WRI_MIN.insert(0, str(self.default_WRI_MIN))
        ttk.Label(lf_wri, text=" max:").grid(row=1, column=0, sticky='e', pady=(4, 10))
        self.entry_WRI_MAX = ttk.Entry(lf_wri, width=10)
        self.entry_WRI_MAX.grid(row=1, column=1, sticky='w', padx=(4, 4), pady=(4, 10))
        self.entry_WRI_MAX.insert(0, str(self.default_WRI_MAX))
        lf_ndwi = ttk.LabelFrame(frm_params, text="NDWI")
        lf_ndwi.grid(row=2, column=0, sticky='nsew', padx=(0, 5), pady=(5, 5))
        lf_ndwi.configure(style="Bold.TLabelframe")
        ttk.Label(lf_ndwi, text=" min:").grid(row=0, column=0, sticky='e', pady=(4, 10))
        self.entry_NDWI_MIN = ttk.Entry(lf_ndwi, width=10)
        self.entry_NDWI_MIN.grid(row=0, column=1, sticky='w', padx=(4, 4), pady=(4, 10))
        self.entry_NDWI_MIN.insert(0, str(self.default_NDWI_MIN))
        ttk.Label(lf_ndwi, text=" max:").grid(row=1, column=0, sticky='e', pady=(4, 10))
        self.entry_NDWI_MAX = ttk.Entry(lf_ndwi, width=10)
        self.entry_NDWI_MAX.grid(row=1, column=1, sticky='w', padx=(4, 4), pady=(4, 10))
        self.entry_NDWI_MAX.insert(0, str(self.default_NDWI_MAX))
        lf_mndwi = ttk.LabelFrame(frm_params, text="MNDWI")
        lf_mndwi.grid(row=2, column=1, sticky='nsew', padx=(5, 5), pady=(5, 5))
        lf_mndwi.configure(style="Bold.TLabelframe")
        ttk.Label(lf_mndwi, text=" min:").grid(row=0, column=0, sticky='e', pady=(4, 10))
        self.entry_MNDWI_MIN = ttk.Entry(lf_mndwi, width=10)
        self.entry_MNDWI_MIN.grid(row=0, column=1, sticky='w', padx=(4, 4), pady=(4, 10))
        self.entry_MNDWI_MIN.insert(0, str(self.default_MNDWI_MIN))
        ttk.Label(lf_mndwi, text=" max:").grid(row=1, column=0, sticky='e', pady=(4, 10))
        self.entry_MNDWI_MAX = ttk.Entry(lf_mndwi, width=10)
        self.entry_MNDWI_MAX.grid(row=1, column=1, sticky='w', padx=(4, 4), pady=(4, 10))
        self.entry_MNDWI_MAX.insert(0, str(self.default_MNDWI_MAX))
        lf_water_thr = ttk.LabelFrame(frm_params, text="NIR/SWIR")
        lf_water_thr.grid(row=2, column=2, sticky='nsew', padx=(5, 0), pady=(5, 5))
        lf_water_thr.configure(style="Bold.TLabelframe")
        ttk.Label(lf_water_thr, text="NIR:").grid(row=0, column=0, sticky='e', pady=(4, 10))
        self.entry_T_NIR = ttk.Entry(lf_water_thr, width=10)
        self.entry_T_NIR.grid(row=0, column=1, sticky='w', padx=(4, 4), pady=(4, 10))
        self.entry_T_NIR.insert(0, str(self.default_T_NIR))
        ttk.Label(lf_water_thr, text="SWIR:").grid(row=1, column=0, sticky='e', pady=(4, 10))
        self.entry_T_SWIR = ttk.Entry(lf_water_thr, width=10)
        self.entry_T_SWIR.grid(row=1, column=1, sticky='w', padx=(4, 4), pady=(4, 10))
        self.entry_T_SWIR.insert(0, str(self.default_T_SWIR))
        lf_hybrid = ttk.LabelFrame(frm_params, text="HYBRID")
        lf_hybrid.grid(row=3, column=0, columnspan=3, sticky='nsew', padx=(0, 0), pady=(5, 0))
        lf_hybrid.configure(style="Bold.TLabelframe")
        cb_hyb_wri = ttk.Checkbutton(
            lf_hybrid,
            text="WRI",
            variable=self.var_hyb_wri
        )
        cb_hyb_wri.grid(row=1, column=0, sticky='w', padx=(4, 4), pady=(2, 2))
        cb_hyb_ndwi = ttk.Checkbutton(
            lf_hybrid,
            text="NDWI",
            variable=self.var_hyb_ndwi
        )
        cb_hyb_ndwi.grid(row=1, column=1, sticky='w', padx=(4, 4), pady=(2, 2))
        cb_hyb_mndwi = ttk.Checkbutton(
            lf_hybrid,
            text="MNDWI",
            variable=self.var_hyb_mndwi
        )
        cb_hyb_mndwi.grid(row=1, column=2, sticky='w', padx=(4, 4), pady=(2, 2))
        cb_hyb_nir_swir = ttk.Checkbutton(
            lf_hybrid,
            text="NIR/SWIR",
            variable=self.var_hyb_nir_swir
        )
        cb_hyb_nir_swir.grid(row=1, column=3, sticky='w', padx=(4, 4), pady=(2, 2))
        frm_run = ttk.Frame(self)
        frm_run.pack(fill='x', padx=padx, pady=(pady, pady))
        ttk.Button(frm_run, text="Получить все выбранные результаты", command=self.run_processing).pack(
            side='bottom', fill='x', pady=(0, 5)
        )

    def choose_scene_dir(self):
        dirname = filedialog.askdirectory(title="Выберите папку сцены")
        if not dirname:
            return
        self.scene_dir = Path(dirname)
        self.lbl_scene.config(text=str(self.scene_dir))

    def run_processing(self):
        if self.scene_dir is None:
            messagebox.showerror("Ошибка", "Не выбрана папка сцены.")
            return
        if not (
            self.var_ndvi.get()
            or self.var_evi.get()
            or self.var_wri.get()
            or self.var_ndwi.get()
            or self.var_mndwi.get()
            or self.var_water_thr.get()
            or self.var_hybrid.get()
            or self.var_rgb_base.get()
        ):
            messagebox.showerror("Ошибка", "Не выбрана ни одна операция (RGB или маски).")
            return
        try:
            NDVI_MIN = float(self.entry_NDVI_MIN.get())
            NDVI_MAX = float(self.entry_NDVI_MAX.get())
            EVI_MIN = float(self.entry_EVI_MIN.get())
            EVI_MAX = float(self.entry_EVI_MAX.get())
            WRI_MIN = float(self.entry_WRI_MIN.get())
            WRI_MAX = float(self.entry_WRI_MAX.get())
            NDWI_MIN = float(self.entry_NDWI_MAX.get())
            NDWI_MIN = float(self.entry_NDWI_MIN.get())
            NDWI_MAX = float(self.entry_NDWI_MAX.get())
            MNDWI_MIN = float(self.entry_MNDWI_MIN.get())
            MNDWI_MAX = float(self.entry_MNDWI_MAX.get())
            T_NIR = float(self.entry_T_NIR.get())
            T_SWIR = float(self.entry_T_SWIR.get())
            RGB_CONTRAST = float(self.entry_RGB_CONTRAST.get())
            RGB_WARMTH = float(self.entry_RGB_WARMTH.get())
        except ValueError:
            messagebox.showerror("Ошибка", "Некорректный формат числовых параметров.")
            return
        outputs = []
        mask_paths_for_vectorize = []
        try:
            if self.var_ndvi.get():
                p = build_veg_mask_ndvi(
                    self.scene_dir,
                    ndvi_min=NDVI_MIN,
                    ndvi_max=NDVI_MAX,
                    color=self.color_ndvi
                )
                outputs.append(p)
                mask_paths_for_vectorize.append(p)
            if self.var_evi.get():
                p = build_veg_mask_evi(
                    self.scene_dir,
                    evi_min=EVI_MIN,
                    evi_max=EVI_MAX,
                    color=self.color_evi
                )
                outputs.append(p)
                mask_paths_for_vectorize.append(p)
            if self.var_wri.get():
                p = build_water_mask_wri(
                    self.scene_dir,
                    wri_min=WRI_MIN,
                    wri_max=WRI_MAX,
                    color=self.color_wri
                )
                outputs.append(p)
                mask_paths_for_vectorize.append(p)
            if self.var_ndwi.get():
                p = build_water_mask_ndwi(
                    self.scene_dir,
                    ndwi_min=NDWI_MIN,
                    ndwi_max=NDWI_MAX,
                    color=self.color_ndwi
                )
                outputs.append(p)
                mask_paths_for_vectorize.append(p)
            if self.var_mndwi.get():
                p = build_water_mask_mndwi(
                    self.scene_dir,
                    mndwi_min=MNDWI_MIN,
                    mndwi_max=MNDWI_MAX,
                    color=self.color_mndwi
                )
                outputs.append(p)
                mask_paths_for_vectorize.append(p)
            if self.var_water_thr.get():
                p = build_water_mask_threshold(
                    self.scene_dir,
                    T_NIR_REF=T_NIR,
                    T_SWIR_REF=T_SWIR,
                    color=self.color_water_thr
                )
                outputs.append(p)
                mask_paths_for_vectorize.append(p)
            if self.var_hybrid.get():
                use_wri = self.var_hyb_wri.get()
                use_ndwi = self.var_hyb_ndwi.get()
                use_mndwi = self.var_hyb_mndwi.get()
                use_nir_swir = self.var_hyb_nir_swir.get()
                if sum([use_wri, use_ndwi, use_mndwi, use_nir_swir]) < 2:
                    raise RuntimeError("Для HYBRID необходимо отметить как минимум два метода.")
                p = build_water_mask_hybrid(
                    self.scene_dir,
                    use_wri=use_wri,
                    use_ndwi=use_ndwi,
                    use_mndwi=use_mndwi,
                    use_nir_swir=use_nir_swir,
                    wri_min=WRI_MIN,
                    wri_max=WRI_MAX,
                    ndwi_min=NDWI_MIN,
                    ndwi_max=NDWI_MAX,
                    mndwi_min=MNDWI_MIN,
                    mndwi_max=MNDWI_MAX,
                    T_NIR=T_NIR,
                    T_SWIR=T_SWIR,
                    color=self.color_hybrid
                )
                outputs.append(p)
                mask_paths_for_vectorize.append(p)
            if self.var_rgb_base.get():
                p = build_rgb_base(
                    self.scene_dir,
                    contrast_value=RGB_CONTRAST,
                    warmth_value=RGB_WARMTH
                )
                outputs.append(p)
            if self.var_vectorize.get():
                for mpath in mask_paths_for_vectorize:
                    mpath = Path(mpath)
                    out_geojson = mpath.with_suffix('.geojson')
                    print(f"Векторизация маски {mpath} -> {out_geojson}")
                    vectorize_mask(mpath, out_geojson, min_area_pixels=1)
                    outputs.append(out_geojson)
        except Exception as e:
            messagebox.showerror("Ошибка при обработке", str(e))
            return
        if outputs:
            msg = "Созданы файлы:\n" + "\n".join(str(p) for p in outputs)
            messagebox.showinfo("Готово", msg)
        else:
            messagebox.showinfo("Готово", "Обработка завершена, но выходных файлов нет.")

if __name__ == '__main__':
    app = App()
    app.mainloop()