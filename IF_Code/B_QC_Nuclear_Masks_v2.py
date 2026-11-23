#!/usr/bin/env python
# coding: utf-8

# # QC of Nuclear Masks
# Sometimes when running Cellpose for nuclear masks I get files that do not contain nuclear masks when there is clearly nuclei in the position. 
# Here I will run a quick check on the nucelar masks, check to see if there are empty masks, and move data for those positions into an 'Unused/Unanalyzed Images' folder.
# I'll also move images over that do not meet a minimum nuclei threhsold in order to reduce the number of images that need to be checked and,
# therefore, the time it takes to check the cytoplasm masks.
# 
# 
# 
# Note: removed th eprobe specific info

import os
import pandas as pd
import skimage.io as io
import shutil


############## Data structure parameters that you need to input

# The parent directory containing subdirecteries for each data set containing masks
parent_dir = ''

# Names of directories for various files needed in timepoint directories
images_dir_name = 'Images'
dataframes_dir_name = 'Dataframes'
nuclear_masks_dir_name = 'Masks_Nuclear'

# Date of experiement, generally the date on the NAS
experiment_date = ''

# Minimim thresholds for nuclear masks, set to False if you don't want various a threshold
threshold_1 = 5
threshold_2 = 10
threshold_3 = 15

# Nuclei threshold for including positions
total_nuclei_wanted = 500


############## Check nuclear masks

# Find the directories
data_directories = [d for d in os.listdir(parent_dir) if os.path.isdir(os.path.join(parent_dir, d)) and not d.startswith('.')]
print(f'Directories included: {data_directories}.')

# Loop through individual directories
for directory in data_directories:

    print(f'Working on data in: {directory}.')
    
    # Make empty lists for data storage
    all_positions = []
    empty = [] 
    under_threshold_1 = [] 
    under_threshold_2 = []
    under_threshold_3 = []
    
    # Define the subdirectories for the current dataset
    images_dir = os.path.join(parent_dir, directory, images_dir_name)
    dataframes_dir = os.path.join(parent_dir, directory, dataframes_dir_name)
    nuclear_masks_dir = os.path.join(parent_dir, directory, nuclear_masks_dir_name)
    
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
        nuclear_mask_name = [f for f in os.listdir(nuclear_masks_dir) if name in f and not f.startswith('.')][0]
        nuclear_mask_path = os.path.join(nuclear_masks_dir, nuclear_mask_name)
        nuclear = io.imread(nuclear_mask_path)
        nucleus_number = nuclear.max()
        
        image_conditions_df = conditions_df.loc[conditions_df['Position'] == name]
        image_condition = image_conditions_df['Condition'].values[0]
        
        data = {'Position': name, 'Condition': image_condition, '# of Nuclei': nucleus_number, 'Threshold': '', 'Included': 'no'}
        all_positions.append(data)
        
        # Check to see if the nuclear mask is empty, and move it if it is
        if nucleus_number == 0:
            
            print(f'      {name} has an empty nuclear mask.')
            
            # Make an unused/notanalyzed images folder
            unused_notanalyzed_images_path = os.path.join(parent_dir, directory, 'Unused_NotAnalyzed_Images')
            if not os.path.exists(unused_notanalyzed_images_path):
                os.makedirs(unused_notanalyzed_images_path)
                
            # Move the image file and its seg file if there to unused images dir
            image_name_files = [i for i in os.listdir(images_dir) if name in i and not i.startswith('.')]
            if image_name_files:
                for name in image_name_files:
                    image_path = os.path.join(images_dir, name)
                    new_image_path = os.path.join(unused_notanalyzed_images_path, name)
                    shutil.move(image_path, new_image_path)
            
            # Log image info in 
            data = {'Position': name, 'Condition': image_condition}
            empty.append(data)  

            all_positions[-1]['Threshold'] = 'empty'
        
        # Log images with a number of nuclei under threshold 1
        if threshold_1 != False: 
            if nucleus_number <= threshold_1:
                print(f'      {name} has {threshold_1} or less nuclear masks.')
                data = {'Position': name, 'Condition': image_condition, '# of Nuclei': nucleus_number}
                under_threshold_1.append(data)
                
                all_positions[-1]['Threshold'] = f'under {threshold_1}'
                
        # Log images with a number of nuclei under threshold 2
        if threshold_2 != False: 
            if nucleus_number <= threshold_2:
                print(f'      {name} has {threshold_2} or less nuclear masks.')
                data = {'Position': name, 'Condition': image_condition, '# of Nuclei': nucleus_number}
                under_threshold_2.append(data)
                
                all_positions[-1]['Threshold'] = f'under {threshold_2}'
                
        # Log images with a number of nuclei under threshold 3
        if threshold_3 != False: 
            if nucleus_number <= threshold_3:
                print(f'      {name} has {threshold_3} or less nuclear masks.')
                data = {'Position': name, 'Condition': image_condition, '# of Nuclei': nucleus_number}
                under_threshold_3.append(data)
                
                all_positions[-1]['Threshold'] = f'under {threshold_3}'

    # Save the logged data for images 
    all_positions_df = pd.DataFrame(all_positions)
    empty_df = pd.DataFrame(empty)
    under_threshold_1_df = pd.DataFrame(under_threshold_1)
    under_threshold_2_df = pd.DataFrame(under_threshold_2)
    under_threshold_3_df = pd.DataFrame(under_threshold_3)
    
    # Save dataframes of images in specific 
    if len(empty_df) > 0: 
        df_path = os.path.join(dataframes_dir, f'{experiment_date}_{directory}_has_{len(empty_df)}_empty_positions.csv')
        empty_df.to_csv(df_path)
    if len(under_threshold_1_df) > 0:
        df_path = os.path.join(dataframes_dir, f'{experiment_date}_{directory}_has_{len(under_threshold_1_df)}_positions_under_{threshold_1}_masks.csv')
        under_threshold_1_df.to_csv(df_path)
    if len(under_threshold_2_df) > 0:
        df_path = os.path.join(dataframes_dir, f'{experiment_date}_{directory}_has_{len(under_threshold_2_df)}_positions_under_{threshold_2}_masks.csv')
        under_threshold_2_df.to_csv(df_path)
    if len(under_threshold_3_df) > 0:
        df_path = os.path.join(dataframes_dir, f'{experiment_date}_{directory}_has_{len(under_threshold_3_df)}_positions_under_{threshold_3}_masks.csv')
        under_threshold_3_df.to_csv(df_path)
    
    # Sort through the conditions and determine what images to include or exclude based on staggered positions
    conditions = conditions_df['Condition'].unique().tolist()
    
    for condition in conditions:
        print(f'\nChoosing positions in: {condition}')

        # Isolate just the positions part of a given condition
        single_condition_df = all_positions_df.loc[all_positions_df['Condition'] == condition].reset_index(drop=True) 

        # Make sure that the positions are in numerical order
        single_condition_df['Position Number'] = single_condition_df['Position'].str.extract('(\d+)').astype(int)
        single_condition_df = single_condition_df.sort_values(by='Position Number').drop(columns='Position Number').reset_index(drop=True)

        # Isolate 2 sets of positions that are staggered
        positions_set1 = single_condition_df.iloc[::2]
        positions_set2 = single_condition_df.iloc[1::2] 

        # Bring them back together into a single dataframe 
        staggered_positions_df = pd.concat([positions_set1, positions_set2], axis=0, ignore_index=True)

        # Iterrate through the staggered dataframe and include positions until reaching a desired nuclei number
        total_nuclei = 0   
        for index, row in staggered_positions_df.iterrows():
            
            name = row['Position']
            print(name)

            # Check if you are still under the desired nuclei number
            if total_nuclei < total_nuclei_wanted:

                # If still under the desired nuclei number, change included from no to yes in the all positions df
                all_positions_df.loc[all_positions_df['Position'] == name, 'Included'] = 'yes'

                # Count the number of nuceli in the total
                total_nuclei += row['# of Nuclei']
                all_positions_df.loc[all_positions_df['Position'] == name, 'Running Total Nuclei'] = total_nuclei
                print(f'    After {name}, total nuclei is {total_nuclei}')
           
            # If you are past the threshold, move remaining images out
            else:
                # Make an unused/notanalyzed images folder if there were no empty nuclear masks
                unused_notanalyzed_images_path = os.path.join(parent_dir, directory, 'Unused_NotAnalyzed_Images')
                if not os.path.exists(unused_notanalyzed_images_path):
                    os.makedirs(unused_notanalyzed_images_path)
    
    # Make sure the final dataframe is in position order
    all_positions_df['Position Number'] = all_positions_df['Position'].str.extract('(\d+)').astype(int)
    all_positions_df = all_positions_df.sort_values(by='Position Number').drop(columns='Position Number').reset_index(drop=True)
    
    # Save the all positions datarame to reference when checking images            
    df_path = os.path.join(dataframes_dir, f'{experiment_date}_{directory}_included_excluded_positions.csv')
    all_positions_df.to_csv(df_path)
    
    print(f'    Finished {directory}.\n')
