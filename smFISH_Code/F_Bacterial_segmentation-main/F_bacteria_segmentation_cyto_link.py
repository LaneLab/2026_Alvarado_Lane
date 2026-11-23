import os 
from utils_bacteria_segmentation import n4_illum_correction, background_subtraction_wavelet_hazen, curvature_anisotropic_smooth
from skimage.io import imread, imsave
from utils_bacteria_segmentation import segment_bacteria_cyto_link, whitetophat_filter

## This code is used for segmenting bacterial objects and linking them to single macrophages using the cytoplasm masks

### user needs to set the following inputs:

# Experiment date in the NAS
date = ''

# Path of backgound subtracted bacteria image
parent_path = ''

# Path of the filtered cyto masks 
cyto_mask_path = ''

# Path for where to create subfolders for the final masks and for checking each step of the processing 
analysis_path = '' 

# Channel name that identifies the bacterial images
bacteria_channel = 'CFP'

# Parameters for functions
threshold_1 = 150    # this is for the background_subtraction_wavelet_hazen function
minera = 5          # this is for the segment_bacteria_cyto_link function
threshold_2 = 75    # this is for the segment_bacteria_cyto_link function
assign = True        # this is for the segment_bacteria_cyto_link function

# This is for where to save the preprocessing images
preprocessing_folder = f'Filtered_{bacteria_channel}_channel'
preprocessing_path = os.path.join(analysis_path, preprocessing_folder)
if not os.path.exists(preprocessing_path):
    os.makedirs(preprocessing_path)

# This is for where to save the final bacterial masks within the 
segmentation_folder = 'Masks_STm'
segmentation_path = os.path.join(analysis_path, segmentation_folder)
if not os.path.exists(segmentation_path):
    os.makedirs(segmentation_path)

# Finding positions to loop through in the parent path (location with raw images on scope folder)
positions = [p.split('_')[1] for p in os.listdir(parent_path) if not p.startswith('.') and not p.endswith('.npy')]
# print(positions)

for pos in positions:
    
    pos_number = int(pos.split('s')[1])

    if pos_number > 0:     # This is in case the processing is prematurely aborted you can start where you left off

        print(f'Processing {pos}.')
        # find all images and cyto masks
        img_name = [i for i in os.listdir(os.path.join(parent_path)) if pos in i][0] 
        cyto_mask_name = [m for m in os.listdir(os.path.join(cyto_mask_path)) if pos in m and not m.startswith('.')]
        # print(cyto_mask_name)
        
        # Since I'm starting by analyzing only a subset of positions, need to make sure that a given postion was selected
        if cyto_mask_name:
            # read the image
            img_path = os.path.join(parent_path, img_name)
            img = imread(img_path)
            # print(img_path)

            # read the cytoplasm mask file
            pos_cyto_mask_path = os.path.join(cyto_mask_path, cyto_mask_name[0])
            cyto = imread(pos_cyto_mask_path)

            # run background correction
            img = n4_illum_correction(img)
            img = background_subtraction_wavelet_hazen(img, THRES=threshold_1)
            img = curvature_anisotropic_smooth(img)

            # Save background-corrected image
            new_image_name = f'{date}_{pos}_background_corrected.tif'
            imsave(os.path.join(preprocessing_path, new_image_name), img)
            
            # run some filtering to get rid of out of focus bacteria
            img_filtered = whitetophat_filter(img)
            new_image_name = f'{date}_{pos}_outoffocus_removal.tif'
            imsave(os.path.join(preprocessing_path, new_image_name), img_filtered)
        
            # segment the bacteria - set assign to False if you don't want to assign to cytoplasm. Change distance as needed 
            seg = segment_bacteria_cyto_link(cyto, img_filtered , THRES=threshold_2, CLOSE=3, MINAREA=minera, ASSIGN=assign)
            seg_image_name = f'{date}_{pos}_bact_seg.tif' 
            imsave(os.path.join(segmentation_path, seg_image_name), seg, check_contrast=False)