#!/usr/bin/env python
# coding: utf-8

# This is a quality control step to make sure that the bacterial segmentation is working as expected, i.e. detecting bacteria in 
# STm-exposed positions and not in non-exposed positions. It will save a csv for reference but will also print out number of 
# infected cells for each position in the terminal window.

import os
import pandas as pd
import skimage.io as io
import numpy as np


############## Data structure parameters that you need to input

# The parent directory containing subdirecteries for each data set containing masks
parent_dir = ''

# Names of directories for various files needed in timepoint directories
images_dir_name = 'Images'
dataframes_dir_name = 'Dataframes'
bacterial_masks_dir_name = 'Masks_STm'

# Date of experiement, generally the date on the NAS
experiment_date = ''

# Threshold for infected cells 
infected_cell_threshold = 2


############## Check which positions have infected cells

# Find the directories
data_directories = [d for d in os.listdir(parent_dir) if os.path.isdir(os.path.join(parent_dir, d)) and not d.startswith('.')]
print(f'Directories included: {data_directories}.\n')

# Loop through individual directories
for directory in data_directories:

    print(f'Working on data in: {directory}.')
    
    # Make empty lists for data storage
    all_positions = []
    
    # Define the subdirectories for the current dataset
    images_dir = os.path.join(parent_dir, directory, images_dir_name)
    dataframes_dir = os.path.join(parent_dir, directory, dataframes_dir_name)
    bacterial_masks_dir = os.path.join(parent_dir, directory, bacterial_masks_dir_name)
    
    # Load the full dataframe containing condition information
    conditions_df_name = [d for d in os.listdir(dataframes_dir) if 'conditions' in d and not d.startswith('.')][0]
    conditions_df_path = os.path.join(dataframes_dir, conditions_df_name)
    conditions_df = pd.read_csv(conditions_df_path, index_col=0, header=0)

    # Make list of position names to find corresponding files in each directory
    image_names = []
    image_files = [f for f in os.listdir(images_dir) if '.tif' in f and not f.startswith('.')]
    for file in image_files:
        image_name = file.split('_')[1]
        image_names.append(image_name)

    # Loop through the directories to find cooresponding files for each image name
    for name in image_names:
        
        print(f'    {name}')

        # Define and read the nuclear mask of the current position
        bacterial_mask_name = [f for f in os.listdir(bacterial_masks_dir) if name in f and not f.startswith('.')][0]
        bacterial_mask_path = os.path.join(bacterial_masks_dir, bacterial_mask_name)
        bacterial = io.imread(bacterial_mask_path)
        bacterial_number = len(np.unique(bacterial))
        
        if bacterial_number > infected_cell_threshold:
            
            image_conditions_df = conditions_df.loc[conditions_df['Position'] == name]
            image_condition = image_conditions_df['Condition'].values[0]
        
            data = {'Position': name, 'Condition': image_condition, '# of STm Labels': bacterial_number}
            all_positions.append(data)
               
            print(f'        {image_condition}: {name} has {bacterial_number} infected cells') 
            
    # Save the logged data for images 
    all_positions_df = pd.DataFrame(all_positions)
    
    # Make sure the final dataframe is in position order
    all_positions_df['Position Number'] = all_positions_df['Position'].str.extract('(\d+)').astype(int)
    all_positions_df = all_positions_df.sort_values(by='Position Number').drop(columns='Position Number').reset_index(drop=True)
    
    # Save the all positions datarame to reference when checking images            
    df_path = os.path.join(dataframes_dir, f'{experiment_date}_{directory}_infected_cells.csv')
    all_positions_df.to_csv(df_path)
    
    print(f'    Finished {directory}.\n')

