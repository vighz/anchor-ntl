# -*- coding: utf-8 -*-
"""
updated on Wed Jun 21 16:24:50 2023

@author: Tan Xiaoyue

"""

import numpy as np
import crystal
import earthpy.plot as ep
import os

## paramters and file paths
dailyNTL_fn = '<HOME>/mae/CRYSTAL_Code/sample_data/Columbus_DNB_BRDF-Corrected_NTL_2014.tif'
dailyGapfilled_fn = '<HOME>/mae/CRYSTAL_Code/sample_data/Columbus_Gap_Filled_DNB_BRDF-Corrected_NTL_2014.tif'
dailyQualityFlag_fn = '<HOME>/mae/CRYSTAL_Code/sample_data/Columbus_Mandatory_Quality_Flag_2014.tif'
target_mask_fn = '<HOME>/mae/CRYSTAL_Code/sample_data/target_mask_columbus30_2014.tif'

band_target = 183 # indicate band number of target image in the time series (start from 0)
input_imgs_n = 5 # number of input images (N) 
similar_pix_num_min = 7 # number of similar pixel （M）
max_windowsize = 0.3 # search window size 
ts_cluster = 3 # number of classes in long-term temporal pattern clustering 
NTL_cluster = 4 # number of classes in NTL brightness clustering

## set output path 
outpath = '<HOME>/mae/CRYSTAL_Code/sample_data'
outfn = 'Columbus_CRYSTAL_result70_2019_02_04.tif'

# ## daily NTL 
# dailyNTL = crystal.read_tif(dailyNTL_fn)
# dailyNTL_meta = dailyNTL.meta
# dailyNTL = np.where(dailyNTL.value == 65535, np.nan, dailyNTL.value)
# dailyNTL = dailyNTL*0.1

# ## Black Marble quality control layer
# dailyQualityFlag = crystal.read_tif(dailyQualityFlag_fn).value


# ## filter dailyGapfilled data for long-term temporal trend clustering 
# dailyGapfilled = crystal.read_tif(dailyGapfilled_fn)
# dailyGapfilled = np.where(dailyGapfilled.value == 65535, np.nan, dailyGapfilled.value)
# dailyGapfilled = dailyGapfilled*0.1
# dailyGP_smooth = crystal.smooth_daily(dailyGapfilled)

# ## annual NTL for clustering
# NTL_annual = np.nanmean(dailyGapfilled, axis= 0)    


# ## create cloud mask based on Black Marble Quality Control Layer
# ## 0 - high quality presistent lights; 1-high quality ephemeral lights; 2-poor quality; 255-no retrival
# ## 3 - cloudy pixels to be estimate
# maskset = crystal.read_tif(target_mask_fn).value[0]
# daily_mask = dailyQualityFlag.copy()
# daily_mask[band_target] = np.where(maskset==1, 3, daily_mask[band_target])
# ep.plot_bands(daily_mask[band_target], figsize = (5,5),vmax = 3)


# ## clustering 
# class_img = crystal.create_cluster_img(dailyGP_smooth, NTL_annual, ts_cluster = ts_cluster, NTL_cluster = NTL_cluster)

# ## filter out low quality observations 
# daily_mask = crystal.add_outlier_to_dailymask(dailyNTL, daily_mask, t = 2) # mask values exceed mean±2std
# daily_mask = crystal.mask_mostly_cloudy_img(daily_mask, pct=0.8)# mask imgs that are mostly cloudy

# ## run CRYSTAL, predict pixels labeled as 3 in daily_mask
# target_result = crystal.crystal_multi_input(dailyNTL, class_img,
#                         band_target, daily_mask, 
#                         similar_pix_num_min = similar_pix_num_min, 
#                         max_windowsize = max_windowsize, input_imgs_n = input_imgs_n)   

# ## export 
# crystal.export_tif(target_result[0], dailyNTL_meta, outpath + '\\' + outfn)

# — 1. Load the yearly NTL stack — 
daily_ntl_obj = crystal.read_tif(dailyNTL_fn)
dailyNTL_meta = daily_ntl_obj.meta

# extract the NumPy array and cast to float32
daily_ntl = daily_ntl_obj.value.astype(np.float32)

# — 2. Load the quality‐flag stack — 
daily_qf = crystal.read_tif(dailyQualityFlag_fn).value.astype(np.uint8)

# — 3. Load the gap‐filled for clustering — 
daily_gap = crystal.read_tif(dailyGapfilled_fn).value.astype(np.float32)

# smooth for temporal clustering
dailyGP_smooth = crystal.smooth_daily(daily_gap)

# annual mean for brightness clustering
NTL_annual = np.nanmean(daily_gap, axis=0)

# — 4. Incorporate your mask —
maskset    = crystal.read_tif(target_mask_fn).value[0].astype(bool)
daily_mask = daily_qf.copy()
daily_mask[band_target][maskset] = 3   # force those pixels to “cloudy”

# quick plot
ep.plot_bands(daily_mask[band_target], figsize=(5,5), vmax=3)

# — 5. Create cluster image —
class_img = crystal.create_cluster_img(
    dailyGP_smooth, NTL_annual,
    ts_cluster=ts_cluster,
    NTL_cluster=NTL_cluster
)
print("Hi")
# — 6. Refine mask as before —
daily_mask = crystal.add_outlier_to_dailymask(daily_ntl, daily_mask, t=2)
daily_mask = crystal.mask_mostly_cloudy_img(daily_mask, pct=0.8)

# — 7. Run CRYSTAL —
target_result = crystal.crystal_multi_input(
    daily_ntl,
    class_img,
    band_target,
    daily_mask,
    similar_pix_num_min=similar_pix_num_min,
    max_windowsize=max_windowsize,
    input_imgs_n=input_imgs_n
)
print("Bye")
# — 8. Export result —
os.makedirs(outpath, exist_ok=True)
# replace write_tif with export_tif
crystal.export_tif(
    target_result,           # if target_result is a list/tuple and the first element is the 2D array
    dailyNTL_meta,              # reuse the original metadata
    os.path.join(outpath, outfn)
)
