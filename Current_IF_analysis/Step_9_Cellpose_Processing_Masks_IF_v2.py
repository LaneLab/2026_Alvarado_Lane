#!/usr/bin/env python
# coding: utf-8

# # Cellpose Processing Masks for IF
# 
# This code is for processing cellular masks for use in IF experiments. This code differs fom the code used for smFISH in a few ways. 
# 
# in v2:
# This has been stripped down to just saving the data in the seg.npy files as tifs. The filtering of multiple nuclei and rebaling 
# of nuclei will be its own seperte notebook to be run after the ring dilation. 


import os
import numpy as np
from cellpose import utils
from cellpose import io as cpio


############## Data structure parameters that you need to input

# Parent directory housing individual directories of datasets with the images to be analyzed
parent_dir = ''

# Names of directories for various files needed within dataset directories
dataframes_dir_name = 'Dataframes'
images_dir_name = 'Images'
cyto_masks_dir_name = 'Masks_Cytoplasmic'


############## Process cytoplasmic and nuclear masks for each directory in the parent path

data_directories = [d for d in os.listdir(parent_dir) if os.path.isdir(os.path.join(parent_dir, d))]

# Loop through individual timepoints
for directory in data_directories:

    print(f'\nWorking on data in: {directory}.')

    # Define the timepoint directory containing all the various subdirs 
    directory_dir = os.path.join(parent_dir, directory)

    # Define the directories for the current timepoint
    images_dir = os.path.join(directory_dir, images_dir_name)
    cyto_masks_dir = os.path.join(directory_dir, cyto_masks_dir_name)

    ############## Remove cytoplasmic masks on edges and save as tifs

    # Find the seg.npy files, which should have already been adusted in the GUI
    raw_mask_data_file_names = [f for f in os.listdir(images_dir) if f.endswith('_seg.npy') and not f.startswith('.')]   # When preprocessing data on a harddrive, sometimes random files have a hidden file also saved so we need to filter those out because they are not needed and throw an error when trying to read them in

    for raw_mask_data_file in raw_mask_data_file_names:
        print(f'    Converting {raw_mask_data_file} to a .tif')
        # Read each _seg.npy file
        raw_mask_data_file_path = os.path.join(images_dir, raw_mask_data_file)
        raw_mask_data = np.load(raw_mask_data_file_path, allow_pickle=True).item()

        # Pull fields from _seg.npy file
        image_name = raw_mask_data['filename']
        image = raw_mask_data['img']
        mask = raw_mask_data['masks']
        flow = raw_mask_data['flows']
        channels = raw_mask_data['chan_choose']

        # Make sure all masks on the edges of the images are removed
            # This can run even if no_edges was specified on the command line
        no_edges_mask = utils.remove_edge_masks(mask, change_index=True)

        # Save masks as tif files
        cpio.save_masks(image,
                        no_edges_mask,
                        flow,
                        image_name,
                        channels=channels,
                        png=False, # save masks as PNGs and save example image
                        tif=True, # save masks as TIFFs
                        save_txt=False, # save txt outlines for ImageJ
                        save_flows=False, # save flows as TIFFs
                        save_outlines=False, # save outlines as TIFFs
                        savedir=cyto_masks_dir)

    print(f'\n    Finished saving masks in _seg.npy files as .tif files.')





