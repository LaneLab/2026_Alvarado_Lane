#!/usr/bin/env python
# coding: utf-8

# # Cellpose Processing Masks for smFISH
# 
# This code is for processing cellular masks for use in smFISH experiments. 
# This has been heavily updated to combine several steps.
# 
# Updates in v2:
# Step 1. Export seg.npy files as tiff files ensuring to exclude cells on edges
# Step 2. Make list of cytoplasm labels that contain nuclei
# Step 3. Filter out any anucleate cytoplasm lables (flyers and anything I didn't take time to remove manually)

import os
import numpy as np
import skimage.io as io
import pandas as pd
import shutil
from skimage.measure import regionprops
from cellpose import utils
from cellpose import io as cpio


############## Data structure parameters that you need to input

# Parent directory housing individual directories of datasets with the images to be analyzed
parent_dir = ''

# Names of directories for various files needed within dataset directories
dataframes_dir_name = 'Dataframes'
images_dir_name = 'Images'
cyto_masks_dir_name = 'Masks_Cytoplasmic'
nuc_masks_dir_name = 'Masks_Nuclear'

# Experiment Date and mask identifier
exp_date = ''
mask_id = ''

# Save labels data for each individual postition, set to True
save_labels_data = False

############## Process cytoplasmic and nuclear masks for each directory in the parent path

# Keep count of the number of masks without a nucleus
total_anucleate_cells = 0
anucleate_data = []
total_empty_files = 0
empty_files = []
empty_file_names = []

data_directories = [d for d in os.listdir(parent_dir) if os.path.isdir(os.path.join(parent_dir, d))]

# Loop through individual timepoints
for directory in data_directories:

    print(f'\nWorking on exporting tifs in: {directory}.')

    # Define the directories for the current timepoint
    images_dir = os.path.join(parent_dir, directory, images_dir_name)
    cyto_masks_dir = os.path.join(parent_dir, directory, cyto_masks_dir_name)
    dataframes_dir = os.path.join(parent_dir, directory, dataframes_dir_name)
    nuclear_masks_dir = os.path.join(parent_dir, directory, nuc_masks_dir_name)

    # This is for where to save the final cytoplasm masks within the directory
    filtered_cyto_masks_dir = 'Masks_Cytoplasmic_Filtered'
    filtered_cyto_masks_path = os.path.join(parent_dir, directory, filtered_cyto_masks_dir)
    if not os.path.exists(filtered_cyto_masks_path):
        os.makedirs(filtered_cyto_masks_path)

    # This is for where to save the final cytoplasm masks within the directory
    filtered_nuclear_masks_dir = 'Masks_Nuclear_Filtered'
    filtered_nuclear_masks_path = os.path.join(parent_dir, directory, filtered_nuclear_masks_dir)
    if not os.path.exists(filtered_nuclear_masks_path):
        os.makedirs(filtered_nuclear_masks_path)


    ############## Remove cytoplasmic masks on edges and save as tifs

    # Find the seg.npy files, which should have already been adusted in the GUI
    raw_mask_data_file_names = [f for f in os.listdir(images_dir) if f.endswith('_seg.npy') and not f.startswith('.')]   # When preprocessing data on a harddrive, sometimes random files have a hidden file also saved so we need to filter those out because they are not needed and throw an error when trying to read them in

    for raw_mask_data_file in raw_mask_data_file_names:
        print(f'    {raw_mask_data_file}')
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
   
    ############## Filter out annucleate cytoplasm masks, move images without nuclear masks and relabel nuclei to coorespond to cytoplasm mask labels

    # Find the unique name of images
    image_names = []
    image_files = [f for f in os.listdir(images_dir) if '.tif' in f and not f.startswith('.') and not f.endswith('.npy')]
    for file in image_files:
        image_name = file.split('_')[1]
        image_names.append(image_name)

    # Keep count of the number of masks without a nucleus
    total_anucleate_cells = 0
    anucleate_data = []
    total_empty_files = 0
    empty_files = []
    empty_file_names = []
            
    # Loop through the directories to find cooresponding files for each image name
    for name in image_names:
        print(f'Processing masks for: {name}')
        # Find and read the corresponding cytoplasmic mask
        cytoplasmic_name = [i for i in os.listdir(cyto_masks_dir) if name in i and not i.startswith('.')][0]
        cytoplasmic_path = os.path.join(cyto_masks_dir, cytoplasmic_name)
        cytoplasm = io.imread(cytoplasmic_path)
        
        # Define the cell number in the image, i.e. number of ROIs
        cell_number = len(np.unique(cytoplasm[cytoplasm != 0]))
        
        # Find and read the corresponding nuclear mask
        nuclear_mask_name = [i for i in os.listdir(nuclear_masks_dir) if name in i and not i.startswith('.')][0]
        nuclear_mask_path = os.path.join(nuclear_masks_dir, nuclear_mask_name)
        nuclear = io.imread(nuclear_mask_path)
    
        # Make a dataframe of the nuclear label/s and their corresponding cytoplasmic labels 
        # Pull the properties associated with the nuclear mask
        nuc_props = regionprops(nuclear)

        # Define empty list to store all the labels from the cytoplasm and nucleus
        labels_data = []
        
        # Use nuclei centroids to find the cytoplamsic and nuclear labels at those spots
            # This will include nuclei that do not have a mask at all or that share a mask
        for prop in nuc_props:
            centroid = tuple(round(val) for val in prop.centroid)
            y = int(centroid[0])
            x = int(centroid[1])
            cytoplasm_label = cytoplasm[y,x]
            nucleus_label = prop.label
            area = prop.area
        
            labels = {'Image': name,
                      'Cell Number': cell_number,
                      'Cytoplasmic Label': cytoplasm_label,
                      'Nuclear Label': nucleus_label, 
                      'Nuclear Centroid (y,x)': centroid, 
                      'Nuclear Area': area}
            labels_data.append(labels) 
            
        original_labels_data_df = pd.DataFrame(labels_data)

        if save_labels_data == True:
            original_labels_data_df_path = os.path.join(dataframes_dir, f'{exp_date}_{name}_Labels_Data.csv')
            original_labels_data_df.to_csv(original_labels_data_df_path) 
        
        # Cross-check that there are not any cytoplasmic masks without nuclei, and get rid of any that don't
        if len(original_labels_data_df) != 0:
            # Make a list of the unique cell labels in the dataframe, i.e. all cell labels with a nucleus
            existing_cytoplasmic_labels = set(original_labels_data_df['Cytoplasmic Label'])

            # Make an empty np.array to add the cytoplasmic labels only of masks that contain a nucleus and copy original
            new_cytoplasm = np.zeros(cytoplasm.shape, dtype=np.int32)
            cytoplasm_copy = cytoplasm.copy()

            # Define the properties of the cytoplasmic masks
            cytoplasm_props = regionprops(cytoplasm)

            # Loop through all cytoplasmic masks and pull their labels
            for prop in cytoplasm_props:
                mask_label = prop.label

                # Identify any mask labels missing in the dataframe, i.e. they are missing a nucleus
                if mask_label not in existing_cytoplasmic_labels:
                    total_anucleate_cells += 1
                    labels = {'Image': name, 'Cytoplasmic Label': mask_label}
                    anucleate_data.append(labels)

                    # Remove the cell mask from the cytoplamic mask file by setting it to 0, i.e. background
                    new_cytoplasm[cytoplasm_copy == mask_label] = 0

                # If the mask does have a nucleus, add it back into the new cytoplasmic mask
                else:
                    new_cytoplasm[cytoplasm_copy == mask_label] = mask_label     
        
            # Save the cleaned up cytoplasm mask
            new_cytoplasm_path = os.path.join(filtered_cyto_masks_path, f'{exp_date}_{name}_{mask_id}_cp_masks_filtered.tif')
            io.imsave(new_cytoplasm_path, new_cytoplasm, check_contrast=False)
            print(f'    Saving new cytoplasm mask.')

            # Make and define an empty np.array to add the new labels to
            new_nuclear = np.zeros(nuclear.shape, dtype=np.int32)
            nuclear_copy = nuclear.copy()

            # Itterate through the rows in labels_data_df and pull linked cytoplasmic and nuclear labels
            filtered_labels_data_df = original_labels_data_df.loc[original_labels_data_df.groupby('Cytoplasmic Label')['Nuclear Area'].idxmax()]
            
            for index, row in filtered_labels_data_df.iterrows():
                original_nuclear_label = row['Nuclear Label']
                new_nuclear_label = row['Cytoplasmic Label']

                # Make the new nuclear mask with labels corresponding to their cytoplasmic labels
                new_nuclear[nuclear_copy == original_nuclear_label] = new_nuclear_label
            
            # Save the relabeled nuclear mask
            new_nuclear_path = os.path.join(filtered_nuclear_masks_path, f'{exp_date}_{name}_{mask_id}_cp_masks_relabeled.tif')
            io.imsave(new_nuclear_path, new_nuclear, check_contrast=False)
            print(f'    Saving new nuclear mask.')


        # If there are cytoplasm masks without nuclei, then move image to unused image folder
        elif len(original_labels_data_df) == 0:
            print(f'    Nuclear mask was empty.')
            total_empty_files += 1
            labels = {'Image': name, 'Cytoplasmic Label': 'No Nuclear Masks Available'}
            empty_files.append(labels)
            empty_file_names.append(name)
    
            # Make an unused/notanalyzed images folder
            unused_notanalyzed_images_path = os.path.join(parent_dir, directory, 'Unused_NotAnalyzed_Images')
            if not os.path.exists(unused_notanalyzed_images_path):
                os.makedirs(unused_notanalyzed_images_path)
                
            # Move the image file and its seg file to unused images dir
            image_name_files = [i for i in os.listdir(images_dir) if name in i and not i.startswith('.')]
            if image_name_files:
                for name in image_name_files:
                    print(f'    Moving images to unused images folder.')
                    image_path = os.path.join(images_dir, name)
                    new_image_path = os.path.join(unused_notanalyzed_images_path, name)
                    shutil.move(image_path, new_image_path)

    if total_empty_files != 0:
        print(f'There are {total_empty_files} empty mask files')
        empty_files_df = pd.DataFrame(empty_files)
        empty_files_df_path = os.path.join(dataframes_dir, f'{total_empty_files}_MASK_FILES_ARE_EMPTY.csv')
        empty_files_df.to_csv(empty_files_df_path)
