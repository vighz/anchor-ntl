# -*- coding: utf-8 -*-
"""
updated on Wed Jun 21 16:26:21 2023

@author: Tan Xiaoyue

"""

import rasterio as rio
import numpy as np
from tqdm import tqdm

class read_tif:
    def __init__(self, fname):
        with rio.open(fname) as f_src:
            self.meta = f_src.profile
            self.value = f_src.read()

def export_tif(data, ref_meta, outfile):
    ref_meta['dtype'] = data.dtype
    if len(data.shape)==2:    
        ref_meta['count'] = 1
        with rio.open(outfile, 'w', **ref_meta) as dst:
            dst.write(data, indexes=1) 
    else:
        ref_meta['count'] = data.shape[0]
        # 3. write raster 
        with rio.open(outfile, 'w', **ref_meta) as dst:
            for i in range (data.shape[0]):
                dst.write(data[i],  indexes=i+1)
# ## ---------------------------------------
# ## clustering
# ##----------------------------------------
def cluster_temporal_pattern(ts, n_clusters=4):
    ## reshape to interplot nan 
    ts = ts.reshape(ts.shape[0],-1)
    ts_interpolate_nans = interpolate_nans_in_2darray_column(ts, nan_limit=0.5, nan_fill=0)
    
    ## standardize 
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    scaler = scaler.fit(ts_interpolate_nans)
    ts_normalized = scaler.transform(ts_interpolate_nans)

    ## transform dataset for clustering 
    from tslearn.utils import to_time_series_dataset
    ts_X = to_time_series_dataset(ts_normalized.T)
    
    ## execute clustering  
    from tslearn.clustering import TimeSeriesKMeans
    km = TimeSeriesKMeans(n_clusters=n_clusters, max_iter=5, random_state=0,
                           metric="euclidean")
    
    ts_Y = km.fit_predict(ts_X)
    return ts_Y

from sklearn.cluster import KMeans
def cluster_radiance(annualNTL, n_clusters=8):
    ## if annualNTL contains nan 
    annualNTL_fillnan = np.where(annualNTL!=annualNTL, 0, annualNTL)
    
    ## reshape NTL annual to meet requirement for KMeans
    annualNTL_reshape = annualNTL_fillnan.reshape(-1)
    temp0 = np.full_like(annualNTL_reshape, 0)
    NTL_annual_array = np.array([annualNTL_reshape,temp0]).T
    
    ## execute clustering  
    kmeans = KMeans(n_clusters=n_clusters, random_state=0).fit(NTL_annual_array)
    
    ## plot clustering result 
    annual_Y_plot = kmeans.labels_.reshape(annualNTL.shape[0], -1)
    return annual_Y_plot


def create_cluster_img(monthlyNTL, NTL_annual, ts_cluster, NTL_cluster):   
    ts_Y_plot = cluster_temporal_pattern(monthlyNTL, n_clusters=ts_cluster).reshape(monthlyNTL.shape[1], -1)
    annual_Y_plot = cluster_radiance(NTL_annual, n_clusters=NTL_cluster) +1  # clustering2: annual NTL
    class_img = annual_Y_plot*10 + ts_Y_plot
    return class_img


# ## ---------------------------------------
# ## main function
# ##----------------------------------------
def get_band_n_near_target(daily_mask, band_target, n, pix_loc,):
    vaild_bands = np.where(daily_mask[:, pix_loc[0], pix_loc[1]]==0)[0] ## daily_mask =0 : high quality 
    order = np.argsort(np.abs(vaild_bands- band_target))
    return vaild_bands[order[:n]]

def get_min_search_window(target_mask, pix_loc): 
    j_min = np.where(target_mask[pix_loc[0], :]==3)[0][0]
    j_max = np.where(target_mask[pix_loc[0], :]==3)[0][-1]   
    dis_h = min(np.abs(pix_loc[1]-j_min), np.abs(pix_loc[1]-j_max))
    
    i_min = np.where(target_mask[:, pix_loc[1]]==3)[0][0]
    i_max = np.where(target_mask[:, pix_loc[1]]==3)[0][-1]
    dis_v = min(np.abs(pix_loc[0]-i_min), np.abs(pix_loc[0]-i_max))   
    return min(dis_h, dis_v)+1



## open_window
def open_window(pix_i, pix_j, halfsize, img2d):
    '''
    calculate i,j range after "open a window" of certain halfsize.
    since when slicing array in python, the range is 左开右闭，so + 1
    ----------
    pix_i : center pixel of the window
    pix_j : center pixel of the window
    halfsize : 
    img2d : 
    -------

    '''
    if len(img2d.shape) == 2:
        rowmax, colmax = img2d.shape[0], img2d.shape[1]
    if len(img2d.shape) == 3:
        rowmax, colmax = img2d.shape[1], img2d.shape[2]
    pix_i_start = int(max(0, pix_i-halfsize))
    pix_i_end = int(min (pix_i + halfsize +1, rowmax +1) )
    pix_j_start = int(max(0, pix_j-halfsize))
    pix_j_end = int(min (pix_j + halfsize +1, colmax +1))
    
    win_mask = np.zeros_like(img2d)
    win_mask[pix_i_start: pix_i_end, pix_j_start : pix_j_end] = 1
    
    return win_mask

def open_window_ij(pix_i, pix_j, halfsize, img2d):
    if len(img2d.shape) == 2:
        rowmax, colmax = img2d.shape[0], img2d.shape[1]
    if len(img2d.shape) == 3:
        rowmax, colmax = img2d.shape[1], img2d.shape[2]
    pix_i_start = int(max(0, pix_i-halfsize))
    pix_i_end = int(min (pix_i + halfsize +1, rowmax +1) )
    pix_j_start = int(max(0, pix_j-halfsize))
    pix_j_end = int(min (pix_j + halfsize +1, colmax +1))
    return [pix_i_start, pix_i_end, pix_j_start, pix_j_end]


def get_common_pixel_mask_ij(class_img, input_mask, target_mask, min_window, max_window, similar_pix_num_min, pix_loc, m=4):
    '''
    ## 0 - high quality presistent lights; 1-high quality ephemeral lights; 2-poor quality; 255-no retrival
    ## 3 - cloudy pixels to be estimate
    ## 255 - block valid imgaes in estimation experiments: use 255
    '''
    # m = 4 ## times of similar_pix_num_min
    target_class = class_img[pix_loc[0], pix_loc[1]]
    
    ## first try: minimum window 
    # min_window = min_window + np.ceil( (np.sqrt(similar_pix_num_min) - 1))
    [i_s,i_e, j_s, j_e] = open_window_ij(pix_loc[0], pix_loc[1] , min_window, class_img)
    
    ## get sub image using the minimum window 
    sub_input_mask = input_mask[i_s:i_e, j_s: j_e]  ## possible similar pixel: quality = 0 in input image 
    sub_target_mask = target_mask[i_s:i_e, j_s: j_e] ## possible similar pixel: quality = 0 in target image ()
    sub_class_img = class_img[i_s:i_e, j_s: j_e] ## possible similar pixel: same class with target pixel
    
    ## get common pixel in the sub image 
    sub_common_pix = np.where((sub_input_mask==0) & (sub_target_mask==0) & (sub_class_img==target_class))
    sub_common_pix_num = len(sub_common_pix[0])
    
    if sub_common_pix_num >= m * similar_pix_num_min:
        return [sub_common_pix[0] + i_s, sub_common_pix[1] + j_s]
    
    if sub_common_pix_num < m * similar_pix_num_min:
        ## try common_pix in largerst window 
        [i_s,i_e, j_s, j_e] = open_window_ij(pix_loc[0], pix_loc[1] , max_window, class_img)
        ## get sub image using the minimum window 
        sub_input_mask = input_mask[i_s:i_e, j_s: j_e]  ## possible similar pixel: quality = 0 in input image 
        sub_target_mask = target_mask[i_s:i_e, j_s: j_e] ## possible similar pixel: quality = 0 in target image ()
        sub_class_img = class_img[i_s:i_e, j_s: j_e] ## possible similar pixel: same class with target pixel
        
        ## get common pixel in the sub image 
        sub_common_pix = np.where((sub_input_mask==0) & (sub_target_mask==0) & (sub_class_img==target_class))
        sub_common_pix_num = len(sub_common_pix[0])
        if sub_common_pix_num<= m * similar_pix_num_min: ## 最大窗口还<4x
            return [sub_common_pix[0] + i_s, sub_common_pix[1] + j_s]
        
        else: ## use binary search to find the best window size  
            wind_start = min_window
            wind_end = max_window
            wind_success = 0
            while wind_success == 0 and wind_start <= wind_end:
                mid = np.floor(wind_start + (wind_end - wind_start) / 2)
                [i_s,i_e, j_s, j_e] = open_window_ij(pix_loc[0], pix_loc[1] , mid, class_img)
                ## get sub image using the minimum window 
                sub_input_mask = input_mask[i_s:i_e, j_s: j_e]  ## possible similar pixel: quality = 0 in input image 
                sub_target_mask = target_mask[i_s:i_e, j_s: j_e] ## possible similar pixel: quality = 0 in target image ()
                sub_class_img = class_img[i_s:i_e, j_s: j_e] ## possible similar pixel: same class with target pixel
                
                ## get common pixel in the sub image 
                sub_common_pix = np.where((sub_input_mask==0) & (sub_target_mask==0) & (sub_class_img==target_class))
                sub_common_pix_num = len(sub_common_pix[0])
                if sub_common_pix_num > (m+1) * similar_pix_num_min:
                    wind_end = mid - 1
                else:
                    if  sub_common_pix_num < m * similar_pix_num_min:
                        wind_start = mid + 1
                    else:
                        wind_success = 1
        return [sub_common_pix[0] + i_s, sub_common_pix[1] + j_s]
    


def get_common_pixel_mask_ij_maxwind(class_img, input_mask, target_mask, max_window, similar_pix_num_min, pix_loc, ):
    target_class = class_img[pix_loc[0], pix_loc[1]]
    
    ## first try: minimum window 
    [i_s,i_e, j_s, j_e] = open_window_ij(pix_loc[0], pix_loc[1] , max_window, class_img)
    
    ## get sub image using the minimum window 
    sub_input_mask = input_mask[i_s:i_e, j_s: j_e]  ## possible similar pixel: quality = 0 in input image 
    sub_target_mask = target_mask[i_s:i_e, j_s: j_e] ## possible similar pixel: quality = 0 in target image ()
    sub_class_img = class_img[i_s:i_e, j_s: j_e] ## possible similar pixel: same class with target pixel
    
    ## get common pixel in the sub image 
    sub_common_pix = np.where((sub_input_mask==0) & (sub_target_mask==0) & (sub_class_img==target_class))
    return [sub_common_pix[0] + i_s, sub_common_pix[1] + j_s]



def get_common_pixel_mask(class_img, validpix_mask, min_window, max_window, similar_pix_num_min, pix_loc, ):
    m = 4 ## times of similar_pix_num_min
    
    min_window = min_window + np.ceil( (np.sqrt(similar_pix_num_min) - 1))   
    # initial window
    win_mask = open_window(pix_loc[0], pix_loc[1] , min_window, class_img)
    common_pix = win_mask * (class_img==class_img[pix_loc[0], pix_loc[1]]) * validpix_mask
    common_pix_num = np.sum(common_pix == 1) 
    
    if common_pix_num >= m * similar_pix_num_min:
        common_pix = np.where(common_pix==0, np.nan, common_pix)
        return common_pix
    
    if common_pix_num < m * similar_pix_num_min:
        ## common_pix in largerst window 
        win_mask = open_window(pix_loc[0], pix_loc[1] , max_window, class_img)
        common_pix = win_mask * (class_img==class_img[pix_loc[0], pix_loc[1]]) * validpix_mask
        common_pix_num = np.sum(common_pix == 1) 
        if common_pix_num< m * similar_pix_num_min: ## 最大窗口还<4x
            common_pix = np.where(common_pix==0, np.nan, common_pix)
            return common_pix
        else: ## use binary search to find the best window size  
            wind_start = min_window
            wind_end = max_window
            wind_success = 0
            while wind_success == 0 and wind_start <= wind_end:
                mid = np.floor(wind_start + (wind_end - wind_start) / 2)
                win_mask = open_window(pix_loc[0], pix_loc[1] , mid, class_img)
                common_pix = win_mask * (class_img==class_img[pix_loc[0], pix_loc[1]])* validpix_mask
                common_pix_num = np.sum(common_pix == 1) 
                if common_pix_num > (m+1) * similar_pix_num_min:
                    wind_end = mid - 1
                else:
                    if  common_pix_num < m * similar_pix_num_min:
                        wind_start = mid + 1
                    else:
                        wind_success = 1
                        
            common_pix = np.where(common_pix==0, np.nan, common_pix)
        return common_pix
                
def crystal_multi_input(dailyNTL, class_img,
                         band_target, daily_mask, 
                        similar_pix_num_min=20, 
                        max_windowsize = 0.25, input_imgs_n = 5):
    ## step 1. classify monthly time-series by k-means  --> class_img
    ## step 2. filter the outliers in the raw NTL time series  -->dailyNTL_filter
    
    ##
    DN_min = 0
    DN_max = max(1000, np.nanmax(dailyNTL))
    
    ## array prepare 
    target_img = dailyNTL[band_target].copy()
    target_mask = daily_mask[band_target]  ## 0-high quality. 3=cloudy pixel to be estimate(target pixels). 255 = invalid observation
    target_i = np.where(daily_mask[band_target] == 3)[0]
    target_j = np.where(daily_mask[band_target] == 3)[1]    

    
    ## output 
    target_img_result = target_img.copy()
    target_img_result_P1 = target_img.copy()
    target_img_result_P2 = target_img.copy()
    common_pix_num = np.zeros_like(target_img)    

    ## locate the target pixel
    target_num = len(target_i) ## number of target pixels
    
    ## search window 
    max_window = int(np.round(max(target_img.shape) * max_windowsize))
    
    ## process target pixels
    for pix_n in tqdm(range (target_num)):
        target_pix_i, target_pix_j  = target_i[pix_n], target_j[pix_n]
        ## step 3.  find n nearest target-clear images 
        input_bands = get_band_n_near_target(daily_mask, band_target, n = input_imgs_n, pix_loc = [target_pix_i, target_pix_j ],)
        
        if len(input_bands)>0:
            
            input_imgs = dailyNTL[input_bands]
            input_masks = daily_mask[input_bands]
            
            ### ---------------- searching similar pixel ------------------------
            # min_window = get_min_search_window(target_mask, pix_loc = [target_pix_i, target_pix_j])
            common_pixs_ij = []
            
            ### search common pixel for each input img
            for input_img_i in range(len(input_bands)):
                input_mask = input_masks[input_img_i]
                ## use all common pixel in max window
                common_pixs_ij.extend(get_common_pixel_mask_ij_maxwind(class_img, input_mask, target_mask, max_window, similar_pix_num_min, 
                                          pix_loc = [target_pix_i, target_pix_j], ))
                  
            ### Step 5: common pixels from all input images  
            validobs = len(input_bands)-1
            
            common_pix = np.zeros_like(target_img)
            common_pix[common_pixs_ij[0], common_pixs_ij[1]] = 1
            for i in range(1, len(input_bands)):           
                common_pix[common_pixs_ij[2*i], common_pixs_ij[2*i+1]] = common_pix[common_pixs_ij[2*i], common_pixs_ij[2*i+1]] + 1
            common_pix_num[target_pix_i, target_pix_j] = (common_pix > validobs).sum()
    
          
            ### if insercted common pixels more than required sample size
            if common_pix_num[target_pix_i, target_pix_j]>3:
                common_pix_i = np.where(common_pix > validobs)[0]
                common_pix_j = np.where(common_pix > validobs)[1]
                
                ## cal TRMSD
                diff = np.zeros([len(input_bands),len(common_pix_i)])
                for i in range(len(input_imgs)):
                    diff[i] = input_imgs[i, common_pix_i, common_pix_j] - input_imgs[i,target_pix_i, target_pix_j]
                TRMSD = np.nanmean(diff**2, axis=0)**0.5+0.00001
                 
                ## cal spatial distance 
                distance =((common_pix_i-target_pix_i)**2 + (common_pix_j-target_pix_j)**2)**0.5
                
                ## Step 7: temporal (P2) prediction from each input image
                Predictor_2s = np.zeros(len(input_bands))
                Predictor_1s = np.zeros(len(input_bands))
                input_reliable = np.zeros(len(input_bands))
                
                           
                if len(common_pix_i)> similar_pix_num_min: 
                        
                        ## find similar pixels with smallest TRMSD
                        similar_threshold = np.sort(TRMSD)[similar_pix_num_min-1]
                        similar_ind = TRMSD<similar_threshold
                        similar_pix_i = common_pix_i[similar_ind]
                        similar_pix_j = common_pix_j[similar_ind]
                        ## compute the weight W of similar pixels
                        weight_TS_vers = 1/(TRMSD[similar_ind] * distance[similar_ind]) 
                        weights_TS = weight_TS_vers/np.nansum(weight_TS_vers)     
                        
                else:
                        similar_pix_i = common_pix_i
                        similar_pix_j = common_pix_j
                        ## compute the weight W of similar pixels
                        weight_TS_vers = 1/(TRMSD * distance) 
                        weights_TS = weight_TS_vers/np.nansum(weight_TS_vers)     

                for i in range(len(input_bands)): 
                    ## Step 7: temporal (P2) and spatial (P1) prediction from each input image
                    Predictor_2s[i] = input_imgs[i, target_pix_i, target_pix_j] + np.nansum(weights_TS*((input_imgs[i,similar_pix_i,similar_pix_j] ) - (target_img[similar_pix_i,similar_pix_j])))
                    Predictor_1s[i] = np.nansum(weights_TS * target_img[similar_pix_i,similar_pix_j])
                    input_reliable[i]= np.nanstd((input_imgs[i,similar_pix_i,similar_pix_j]) - (target_img[similar_pix_i,similar_pix_j]))+0.00001 
                    if ((Predictor_2s[i] < DN_min) or (Predictor_2s[i] > DN_max)):
                        Predictor_2s[i] = input_imgs[i, target_pix_i, target_pix_j]
                        input_reliable[i] = input_imgs[i, target_pix_i, target_pix_j] + 0.00001
                
                ## combine all temporal predictions
                T_weight=(1.0/input_reliable)/(np.nansum(1.0/input_reliable))
                Predictor_2 = np.nansum(T_weight * Predictor_2s)
                Predictor_1 = np.nansum(T_weight * Predictor_1s)
                           
                ## Step 8: combine temporal and spatial prediction
                R1 = np.nanmean(np.sort(TRMSD)[:int(min(similar_pix_num_min-1, len(common_pix_i)))]) # R1: pixel similarity between similar pix and target pix
                R2 = np.nanmean(input_reliable) # R2: temporal similarity between input images and target image
                spatial_weight =  R2/(R1+R2)
                temporal_weight = R1/(R1+R2)
                
                Predictor = spatial_weight*Predictor_1 + temporal_weight * Predictor_2
        
            ### if insercted common pixels less than 3 when reaching the maximum window, directly replace the pixel by average of all input images   
            else:
                Predictor_1 = input_imgs[:, target_pix_i, target_pix_j].mean()
                Predictor_2 = input_imgs[:, target_pix_i, target_pix_j].mean()
                Predictor = input_imgs[:, target_pix_i, target_pix_j].mean()

        else:
            Predictor_1 = np.nan
            Predictor_2 = np.nan
            Predictor = np.nan
        
        # ### -------------------
        # end of target pixel estimation 
        target_img_result[target_pix_i, target_pix_j] = Predictor
        target_img_result_P1[target_pix_i, target_pix_j] = Predictor_1
        target_img_result_P2[target_pix_i, target_pix_j] = Predictor_2
        
        result = np.stack([target_img_result, target_img_result_P1, target_img_result_P2, common_pix_num])
    return result



# ## ---------------------------------------
# ## utilities
# ##----------------------------------------

def interpolate_nans_in_2darray_column(X, nan_limit=0.5, nan_fill=np.nan):
    """Overwrite NaNs with column value interpolations."""
    for j in range(X.shape[1]):
        mask_j = np.isnan(X[:,j])
        if mask_j.sum() > X.shape[0]*nan_limit: ## number of nan > 50%, then all data turn to nan
            X[:,j] = nan_fill
        else:
            X[mask_j,j] = np.interp(np.flatnonzero(mask_j), np.flatnonzero(~mask_j), X[~mask_j,j])
    return X

from tsmoothie.smoother import PolynomialSmoother

def smooth_daily(dailyGapfilled):    
    ### smooting all pixels 
    # reshape to meet shape requirement 
    dailyGapfilled_reshape = dailyGapfilled.reshape(dailyGapfilled.shape[0], -1)
    dailyGapfilled_reshape_itp = interpolate_nans_in_2darray_column(dailyGapfilled_reshape, nan_limit=0.5, nan_fill=0)
    dailyGapfilled_reshape = dailyGapfilled_reshape_itp.T
    # apply smooth
    smoother = PolynomialSmoother(degree=3)
    smoother.smooth(dailyGapfilled_reshape)
    
    # reshape back to 3d array
    dailyGP_smooth = smoother.smooth_data.T
    dailyGP_smooth = dailyGP_smooth.reshape(dailyGapfilled.shape[0], dailyGapfilled.shape[1], -1)
    return dailyGP_smooth

def add_outlier_to_dailymask(dailyNTL,daily_mask, t=2):
    std = np.nanstd(dailyNTL, axis = 0)
    mean = np.nanmedian(dailyNTL, axis= 0)  
    daily_mask = np.where(dailyNTL > mean+t*std, 255, daily_mask)
    daily_mask = np.where(dailyNTL < mean-t*std, 255, daily_mask)
    return daily_mask
    
def mask_mostly_cloudy_img(daily_mask, pct=0.8):
    cloudypct = np.sum(np.sum(daily_mask==255, axis=1), axis=1)/daily_mask.shape[1]/daily_mask.shape[2]
    cloudybands = np.where(cloudypct>pct)
    daily_mask[cloudybands] = 255
    return daily_mask



# 测试数据.
if __name__ == '__main__':
    fname = '2010128055614_21420_CS_2B-GEOPROF_GRANULE_P1_R05_E03_F00.hdf'
    f = read_tif(fname)
    f.close()
    