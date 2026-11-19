#!/usr/bin/env python
# coding: utf-8

# # Nuclear Dilation for Cytorings
# 
# This code is for creating cytoplasmic rings using dilation of the nucleus. I've attempted to make this as general as possible. 
# You first define the path of the parent folder that contains all the subdirectories for datasets, each containing the images and 
# nuclear masks in their own direcotries, not all of which are called here but they can all co-exist.
# 
# Example: the parent folder named 'IF_tiffs' contains the directories '2hr' and '22hr'. The directory 2hr contains the 
# directories 'Images', 'Masks_Nuclear, 'Masks_STm', 'Masks_Cytoplasmic_Ring', 'Sanity_Plots", etc. Here, 'Masks_STm' isn't 
# needed but that's okay, it won't impede this code. 
# 
# I have set this up so that all files of the same type exist in the same folder, i.e. all merges are in a single folder, all nuclear
# masks are in single folder, and all cytorings are saved to the same folder. You input those names, since they may vary.
# 
# I always have images saved as merges, it makes it easier for me when running cellpose, so I use those same merged images here. The 
# merges have to be of 2, 3, or 4 channels. Any more or any less will break the cv2.split function used. If you want to feed in the 
# individual channel file than some restucturing of how files are called will be necissary. You define which channeles are for nuclear and 
# cytoplasmic/background fluorescence based on the index.
# 
# The rings produced here are based on the CellTK function ring_dilation_above_offset_buffer and each parameter of the function can be 
# input at the top. If you want a different function for yourself, that can be swapped out and you just need to adjust the parameters needed 
# here at the top. The function requires an intensity image to be used for determining what is background and what is a cell, usually some 
# sort of cell/membrane stain. 
# 
# Finally, you have the option of saving a sanity plot as a PDF of the resulting rings for each image. The final plot will have the cytorings, 
# the cytorings overlaid on the nuclear channe, and the cytorings overlaid on the cytoplasm/background channel.
# 

import os
import numpy as np
import cv2
import pandas as pd
import skimage.io as io
import SimpleITK as sitk
import matplotlib.pyplot as plt
from scipy.ndimage import find_objects
from scipy.ndimage import distance_transform_edt
from skimage.segmentation import watershed as skiwatershed
from scipy.ndimage import minimum_filter
from skimage.measure import regionprops

from skimage import color


import matplotlib as mpl
mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype'] = 42


############## Data structure parameters that you need to input

# The parent directory containing subdirectories if the images to be analyzed from the microscope folder 
parent_dir = ''

# Names of directories for various files needed in timepoint directories
images_dir_name = 'Images'
nuclear_masks_dir_name = 'Masks_Nuclear'
cytoplasmic_ring_dir_name = 'Masks_Cytoplasmic_Ring'
sanity_plots_dir_name = 'Sanity_Plots'

# Date of experiement, generally the date on the NAS, used in the file name when saving them
experiment_date = ''

# Channel for determining the background, usually the cytoplasm
channel_for_background = 1 # Options depend on the number of channels, based on index: 0, 1, 2, 3

# Channel for nuclei
channel_for_nuclei = 2 # Options depend on the number of channels, based on index: 0, 1, 2, 3

# Parameters for cytoring dilation with offset and buffer
margin = 1    
ringwidth = 5    
buffer = 2      
offset = 200   
fillsize = 50    

# Choose if you want sanity plots of cytoplasmic rings
save_sanity_plots = True


############## The following functions are from CellTK, I've annotated specifically where in the source code 
    ### They are mostly untouched except I changed the all caps parameter names to lowercase.

# celltk.utils.subdetect_utils.py
def dilate_sitk(mask, dilation):
    """
    mask: image with labeled objects, np.array
    radius: the number of pixels to dilate objects
    """
    labels = sitk.GetImageFromArray(mask)
    dilate = sitk.GrayscaleDilateImageFilter()
    dilate.SetKernelRadius(dilation)
    return sitk.GetArrayFromImage(dilate.Execute(labels))

# celltk.utils.subdetect_utils.py
def voronoi_expand(labels, return_line=False):
    """
    I did not look to much into this function but it is used in the dilate to cytoring buffer function.
    I assume it has to do with adding the buffer space only between masks that touch.
    """
    dist = distance_transform_edt(labels)

    vor = skiwatershed(-dist, markers=labels)
    if not return_line:
        return vor
    else:
        mask = skiwatershed(-dist, markers=labels, watershed_line=True)
        lines = mask == 0
        return vor, lines

# celltk.utils.subdetect_utils.py
def dilate_to_cytoring_buffer(labels, ringwdth, margin, buffer):
    """
    Part of other functions below. Like the margin excludes a number of pixels on the inside of the ring,
    here the buffer excludes a number of pixels on the outside of the ring when in proximity with other rings.
    
    Examples:
        >>> template = np.zeros((10, 10))
        >>> template[3, 3] = 1
        >>> template[-3, -3] = 2
        >>> dilate_to_cytoring_buffer(template, 3, 0, 1)
        array([[0, 0, 1, 1, 1, 0, 0, 0, 0, 0],
               [0, 1, 1, 1, 1, 1, 0, 0, 0, 0],
               [1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
               [1, 1, 1, 0, 1, 0, 0, 0, 0, 0],
               [1, 1, 1, 1, 0, 0, 0, 0, 0, 0],
               [0, 1, 1, 0, 0, 0, 0, 0, 2, 2],
               [0, 0, 0, 0, 0, 0, 0, 2, 2, 2],
               [0, 0, 0, 0, 0, 0, 2, 0, 2, 2],
               [0, 0, 0, 0, 0, 2, 2, 2, 2, 2],
               [0, 0, 0, 0, 0, 2, 2, 2, 2, 2]], dtype=uint16)
    """
    dilated_nuc = dilate_sitk(labels.astype(np.int32), ringwidth)
    comp_dilated_nuc = 1e4 - labels
    comp_dilated_nuc[comp_dilated_nuc == 1e4] = 0
    comp_dilated_nuc = dilate_sitk(comp_dilated_nuc.astype(np.int32), ringwidth)
    comp_dilated_nuc = 1e4 - comp_dilated_nuc
    comp_dilated_nuc[comp_dilated_nuc == 1e4] = 0

    vor, vlines = voronoi_expand(labels, return_line=True)
    vor0, vor1 = vor.copy(), vor.copy()
    vor0[comp_dilated_nuc != vor0.copy()] = False
    vor1[dilated_nuc != vor1.copy()] = False
    dilated_nuc = np.max(np.dstack((vor0, vor1)), axis=2)

    if margin == 0:
        antinucmask = labels
    else:
        antinucmask = dilate_sitk(np.int32(labels), margin)
    dilated_nuc[antinucmask.astype(bool)] = 0

    if buffer:
        vlines = dilate_sitk(vlines.astype(np.uint32), buffer)
        dilated_nuc[vlines > 0] = 0
    return dilated_nuc.astype(np.uint16)


# celltk.subdetect_operation.py
def ring_dilation_above_offset_buffer(labels, image, margin=1, ringwidth=2, buffer=2, offset=100, fillsize=50):
    """
    Dilate from label to make a ring.
    Calculate the local minimum as a background, and if image is less brighter
    than background + offset, remove the region from the ring.
    
    This is similar to the function using a threshold except that the threshold is not 100% user input.
    A minimum filter from scipy is used on the intensity image. The fillsize here serves as a kernal.
    If a pixel in the original image has an intensity higher than the minimum + the offset, its kept
    The buffer is the number of pixels on the outside of the ring that are exlcuded from the mask adjacent to other masks.
    
    """
    sub_label = dilate_to_cytoring_buffer(labels, ringwidth, margin, buffer)
    minimg = minimum_filter(image, size=fillsize)
    sub_label[image < (minimg + offset)] = 0
    return sub_label


############## Dilating nuclei to make cytoplasmic rings

data_directories = [d for d in os.listdir(parent_dir) if os.path.isdir(os.path.join(parent_dir, d)) and not d.startswith('.')]

# Loop through individual timepoints
for directory in data_directories:

    print(f'\nWorking on data in: {directory}.')
            
    # Define the timepoint directory containing all the various subdirs 
    directory_dir = os.path.join(parent_dir, directory)

    # Define the subdirectories for the current directory
    images_dir = os.path.join(directory_dir, images_dir_name)
    nuclear_masks_dir = os.path.join(directory_dir, nuclear_masks_dir_name)
    cytoplasmic_ring_dir = os.path.join(directory_dir, cytoplasmic_ring_dir_name)
    sanity_plots_dir = os.path.join(directory_dir, sanity_plots_dir_name)

    # Make list of position names to find corresponding files in each directory
    image_names = []
    image_files = [f for f in os.listdir(images_dir) if '.tif' in f and not f.startswith('.')]
    for file in image_files:
        image_name = file.split('_')[1]
        image_names.append(image_name)
            
    # Loop through images in the directory
    for name in image_names:
        print(f'\n    {name}')
        
        # Find and read the image to be analyzed
        image_file_name = [i for i in os.listdir(images_dir) if name in i and '.tif' in i and not i.startswith('.')][0]
        image_path = os.path.join(images_dir, image_file_name)
        image = io.imread(image_path)

        # Find and read the corresponding nuclear mask
        nuclear_mask_name = [i for i in os.listdir(nuclear_masks_dir) if name in i and not i.startswith('.')][0]
        nuclear_mask_path = os.path.join(nuclear_masks_dir, nuclear_mask_name)
        nuclear = io.imread(nuclear_mask_path)

        # Split the merge and map using a dictionary
        channel0, channel1, channel2, channel3 = cv2.split(image)  
        channels = {'channel0': channel0,
                    'channel1': channel1,
                    'channel2': channel2,
                    'channel3': channel3}
        
        # Assemble the name of the channel to be used for determining the background and assign a variable
        background_channel_name = 'channel' + str(channel_for_background)
        background_channel = channels[background_channel_name]
        
        # Dilate nucleus and make ring of the cytoplasm 
        cytoplasm_ring = ring_dilation_above_offset_buffer(nuclear, 
                                                           background_channel, 
                                                           margin=margin, 
                                                           ringwidth=ringwidth, 
                                                           buffer=buffer, 
                                                           offset=offset, 
                                                           fillsize=fillsize)

        # Save the resulting cytoplasmic ring 
        cytoplasm_ring_path = os.path.join(cytoplasmic_ring_dir, f'{experiment_date}_{name}_cytoring.tif')
        io.imsave(cytoplasm_ring_path, cytoplasm_ring, check_contrast=False)
        

        # If you want sanity plots, define this to be true above
            # You'll get a PDF with the cytoring mask, the rings over nuclei, and over the background channel
        if save_sanity_plots == True:
            
            print('        Saving sanity slot.')
            
            # Assemble the name of the channel with nuclear stain and assign a variable
            nuclear_channel_name = 'channel' + str(channel_for_nuclei)
            nuclear_channel = channels[nuclear_channel_name]
    
            # Grab the labels and centroids for plotting labels
            nuclear_props = regionprops(nuclear)

            # Format sanity plot
            fig, ax = plt.subplots(nrows=1, ncols=3, figsize=(15, 5))

            # Plot the cytoring by themselves
            ax[0].imshow(cytoplasm_ring, cmap=plt.cm.nipy_spectral)
            for prop in nuclear_props:
                y, x = prop.centroid
                ax[0].text(x, y, prop.label, color='c', ha='left', va='top', fontsize=2)
            ax[0].set_title(f'Cytoplasm Ring - {name}')

            # Make outlines of cytorings
            outlines = np.zeros(cytoplasm_ring.shape, bool)
            slices = find_objects(cytoplasm_ring.astype(int))
            for i,si in enumerate(slices):
                if si is not None:
                    sr,sc = si
                    mask = (cytoplasm_ring[sr, sc] == (i+1)).astype(np.uint8)
                    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                    pvc, pvr = np.concatenate(contours[-2], axis=0).squeeze().T            
                    vr, vc = pvr + sr.start, pvc + sc.start 
                    outlines[vr, vc] = 1

            # Plot mask outlines overlid on the nuclear channel
            nuclear_with_outlines = nuclear_channel.copy()
            nuclear_with_outlines[outlines] = nuclear_channel[outlines] * 10000
            ax[1].imshow(nuclear_with_outlines, vmin=500, vmax=35000, cmap=plt.cm.gray)
            for prop in nuclear_props:
                y, x = prop.centroid
                ax[1].text(x, y, prop.label, color='c', ha='left', va='top', fontsize=2)
            ax[1].set_title('Cytoring Overlaid on Nuclei')


            # Plot mask outlines overlaid on the background channel
            background_with_outlines = background_channel.copy()
            background_with_outlines[outlines] = background_channel[outlines] * 10000
            ax[2].imshow(background_with_outlines, vmin=625, vmax=2400, cmap=plt.cm.gray)
            for prop in nuclear_props:
                y, x = prop.centroid
                ax[2].text(x, y, prop.label, color='c', ha='left', va='top', fontsize=2)
            ax[2].set_title('Cytoring Overlaid on Background Channel')


            # Save sanity plot
            path = os.path.join(sanity_plots_dir, f'{experiment_date}_{name}_cytorings.pdf')
            plt.savefig(path, dpi=300)
            plt.close(fig)





