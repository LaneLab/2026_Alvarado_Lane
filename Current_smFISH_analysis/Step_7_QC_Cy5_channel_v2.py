#!/usr/bin/env python
# coding: utf-8

# # QC of Nuclear Masks
# Sometimes when running Cellpose for nuclear masks I get files that do not contain nuclear masks when there is clearly nuclei in the position. 
# Here I will run a quick check on the nucelar masks, check to see if there is empty masks, move data for those positions into an 'Unused/Unanalyzed Images' folder.
# I'll also move images over that do not meet a minimum nuclei threhsold in order to reduce the time it takes to check the cytoplasm masks.
# 
# 
# 
# Note: removed th eprobe specific info

import os
import cv2
import pandas as pd
import skimage.io as io
import shutil
import numpy as np
from skimage.measure import regionprops


############## Data structure parameters that you need to input

# The parent directory containing subdirecteries for each data set containing masks
parent_dir = ''

# Names of directories for various files needed in timepoint directories
images_dir_name = 'Images'
dataframes_dir_name = 'Dataframes'
masks_dir_name = 'Masks_Cytoplasmic_Filtered'

# Date of experiement, generally the date on the NAS
experiment_date = ''

# Channel to Check, assumes there are 4 channels in this order: 'DAPI', 'CFP', 'YFP', 'Cy5'
    # Names are jsut what I hard coded but they can really be whatever channel/color
channel = 'Cy5'

############## Check saturation within masks

# Find the directories
data_directories = [d for d in os.listdir(parent_dir) if os.path.isdir(os.path.join(parent_dir, d)) and not d.startswith('.')]
print(f'Directories included: {data_directories}.')

# Loop through individual directories
for directory in data_directories:

    print(f'Working on data in: {directory}.')
    
    # Make empty lists for data storage
    empty = [] 
    saturated = [] 
    
    # Define the subdirectories for the current dataset
    images_dir = os.path.join(parent_dir, directory, images_dir_name)
    dataframes_dir = os.path.join(parent_dir, directory, dataframes_dir_name)
    masks_dir = os.path.join(parent_dir, directory, masks_dir_name)
    
    # Load the full dataframe containing condition information
    conditions_df_name = [d for d in os.listdir(dataframes_dir) if 'conditions' in d and not d.startswith('.')][0]
    conditions_df_path = os.path.join(dataframes_dir, conditions_df_name)
    conditions_df = pd.read_csv(conditions_df_path, index_col=0, header=0)

    # Make list of position names to find corresponding files in each directory
    image_names = []
    image_files = [f for f in os.listdir(images_dir) if '.tif' in f and not f.startswith('.') and not f.endswith('.npy')]
    for file in image_files:
        image_name = file.split('_')[1]
        image_names.append(image_name)

    # Loop through the directories to find cooresponding files for each image name
    for name in image_names:
        
        print(f'    {name}')

        # Define and read the mask of the current position
        mask_name = [f for f in os.listdir(masks_dir) if name in f and not f.startswith('.')][0]
        mask_path = os.path.join(masks_dir, mask_name)
        mask = io.imread(mask_path)
        object_number = len(np.unique(mask[mask != 0]))
        
        image_conditions_df = conditions_df.loc[conditions_df['Position'] == name]
        image_condition = image_conditions_df['Condition'].values[0]
        
        # Check to see if the mask is empty, and move it if it is
        if object_number == 0:
            print(f'      {name} has an empty mask.')

            # Make an unused/notanalyzed images folder
            unused_notanalyzed_images_path = os.path.join(parent_dir, directory, 'Unused_NotAnalyzed_Images')
            if not os.path.exists(unused_notanalyzed_images_path):
                os.makedirs(unused_notanalyzed_images_path)
                
            # Move the image file and its seg file to unused images dir
            image_name_files = [i for i in os.listdir(images_dir) if name in i and not i.startswith('.')]
            if image_name_files:
                for name in image_name_files:
                    image_path = os.path.join(images_dir, name)
                    new_image_path = os.path.join(unused_notanalyzed_images_path, name)
                    shutil.move(image_path, new_image_path)
            
            # Log image info in empty list
            data = {'Position': name, 'Condition': image_condition}
            empty.append(data)  

            conditions_df.loc[conditions_df['Position'] == name, 'Max Intensity'] = np.nan
            conditions_df.loc[conditions_df['Position'] == name, 'In-Ex'] = 'Excluded'
        
        else:
            image_file_name = [i for i in os.listdir(images_dir) if name in i and '.tif' in i and not i.startswith('.')][0]
            image_path = os.path.join(images_dir, image_file_name)
            image = io.imread(image_path)

            DAPI, CFP, YFP, Cy5 = cv2.split(image) 
            channels = {'DAPI': DAPI,'CFP': CFP,'YFP': YFP, 'Cy5': Cy5}
            object_props = regionprops(mask, channels[channel])

            max_intensities = []

            for prop in object_props:
                max_int = prop.intensity_max
                max_intensities.append(max_int)

            position_max_int = max(max_intensities)
            conditions_df.loc[conditions_df['Position'] == name, 'Max Intensity'] = position_max_int

            if position_max_int == 65535:
                conditions_df.loc[conditions_df['Position'] == name, 'In-Ex'] = 'Excluded'

                data = {'Position': name, 'Condition': image_condition}
                saturated.append(data)  

                # Make an unused/notanalyzed images folder
                unused_notanalyzed_images_path = os.path.join(parent_dir, directory, 'Unused_NotAnalyzed_Images')
                if not os.path.exists(unused_notanalyzed_images_path):
                    os.makedirs(unused_notanalyzed_images_path)
                    
                # Move the image file and its seg file to unused images dir
                image_name_files = [i for i in os.listdir(images_dir) if name in i and not i.startswith('.')]
                if image_name_files:
                    for name in image_name_files:
                        image_path = os.path.join(images_dir, name)
                        new_image_path = os.path.join(unused_notanalyzed_images_path, name)
                        shutil.move(image_path, new_image_path)  
            else: 
                conditions_df.loc[conditions_df['Position'] == name, 'In-Ex'] = 'Included'
    
    # Save dataframes 
    conditions_df.to_csv(conditions_df_path)

    empty_df = pd.DataFrame(empty)
    if len(empty_df) > 0: 
        print('Saving empty dataframe.')
        df_path = os.path.join(dataframes_dir, f'{experiment_date}_{directory}_has_{len(empty_df)}_empty_positions.csv')
        empty_df.to_csv(df_path)
    
    saturated_df = pd.DataFrame(saturated)
    if len(saturated_df) > 0:
        print('Saving saturated objects dataframe')
        df_path = os.path.join(dataframes_dir, f'{experiment_date}_{directory}_has_{len(saturated_df)}_positions_saturated.csv')
        saturated_df.to_csv(df_path)

    
    print(f'    Finished {directory}.\n')
