#!/usr/bin/env python
# coding: utf-8

# At its core, this code uses the macrophage and bacterial masks to classify single macrophages as infected or not.
# However, there are additional features and metrics that are logged including the number of bacterial objects, the 
# intensity of the bacterial objects, and further classifying cells based on their bacterial levels.

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import skimage.io as io
from skimage.measure import regionprops


# Define total intensity function to use in regionprops - From Keara
def total_intensity(mask, image):
    return np.sum(image[mask])

# Define median intensity function to use in regionprops - From Anika
def median_intensity(mask, image):
    return np.median(image[mask])


############## Data structure parameters that you need to input

# Directory for the images to be analyzed
parent_dir = ''

# Names of directories for various files needed in timepoint directories
images_dir_name = 'Images'
dataframes_dir_name = 'Dataframes'
bacteria_masks_dir_name = 'Masks_STm'
cytoplasmic_masks_dir_name = 'Masks_Cytoplasmic_Filtered'

# Date of experiement, generally the date on the NAS
experiment_date = ''


############## Classifying cells as infected or uninfected for each dataset

# Find the directories
data_directories = [d for d in os.listdir(parent_dir) if os.path.isdir(os.path.join(parent_dir, d)) and not d.startswith('.')]
print(f'Directories included: {data_directories}.')


# Loop through individual directories
for directory in data_directories:

    print(f'Working on data in: {directory}.')
        
    # Define empty dataframe to store main infection classification data
    main_infection_df = pd.DataFrame()

    # Define empty list to store cells that were not classified 
    non_classified = []
    
    # Define the subdirectories for the current dataset
    images_dir = os.path.join(parent_dir, directory, images_dir_name)
    dataframes_dir = os.path.join(parent_dir, directory, dataframes_dir_name)
    bacterial_masks_dir = os.path.join(parent_dir, directory, bacteria_masks_dir_name)
    cytoplasmic_masks_dir = os.path.join(parent_dir, directory, cytoplasmic_masks_dir_name)
    
    # Make list of position names to find corresponding files in each directory
    image_names = []
    image_files = [f for f in os.listdir(images_dir) if '.tif' in f and not f.startswith('.')]
    for file in image_files:
        image_name = file.split('_')[1]
        image_names.append(image_name)

    # Loop through the directories to find cooresponding files for each image name
    print('Getting Salmonella regionprops data.') 
    for name in image_names:
        
        print(f'    {name}')
    
        # Define empty list for image specific infection classification data
        image_infection_data = []
        
        # Find and call the image
        image_name = [i for i in os.listdir(images_dir) if name in i and 'tif' in i and not i.startswith('.')][0]
        image_path = os.path.join(images_dir, image_name)
        image = io.imread(image_path)
        bacteria_channel, _, _, _ = cv2.split(image) 

        # Find and call the corresponding cell mask
        cytoplasmic_mask_name = [i for i in os.listdir(cytoplasmic_masks_dir) if name in i and not i.startswith('.')][0]
        cytoplasmic_mask_path = os.path.join(cytoplasmic_masks_dir, cytoplasmic_mask_name)
        cytoplasmic = io.imread(cytoplasmic_mask_path)

        # Find and read the corresponding bacterial mask
        bacterial_mask_file_name = [i for i in os.listdir(bacterial_masks_dir) if name in i and not i.startswith('.')][0]
        bacterial_mask_path = os.path.join(bacterial_masks_dir, bacterial_mask_file_name)
        bacterial = io.imread(bacterial_mask_path)

        # Determine if there are any bacterial masks by finding the max, should should be over 0 if there area
        bacterial_number = len(np.unique(bacterial))

        # Pull properties associated with the cell mask to identify uninfected cells
        cell_props = regionprops(cytoplasmic)
        for prop in cell_props:
            cell_label = prop.label

            # Add infection class to basic cell infection classification list
            cell_data = {'Position': name, 
                         'Label': cell_label, 
                         'Infection Class': 0, 
                         '# of Bacterial Spots': 0,
                         'Total Bacterial Area': 0, 
                         'Total Bacterial Intensity': 0, 
                         'Mean Bacterial Intensity': 0, 
                         'Median Bacterial Intensity': 0, 
                         'Total Bacterial Area Convex': 0, 
                         'Total Bacterial Perimeter': 0, 
                         'Total Bacterial Solidity': 0}
            image_infection_data.append(cell_data)

        image_infection_df = pd.DataFrame(image_infection_data)

        if bacterial_number > 1 :

            print(f'        {name} has {bacterial_number} infected cells')

            # Pull the properties associated with the bacterial mask
            bacterial_copy = bacterial.copy()
            bacterial_props = regionprops(bacterial_copy, bacteria_channel, extra_properties=(total_intensity,median_intensity,))

            # Use the centroid in bacterial_props to find labels at those coordinates in the cell masks, i.e. identify infected cells
            for prop in bacterial_props:
                bacterial_label = prop.label
                
                # Add bacterial data for the cell
                image_infection_df.loc[image_infection_df['Label'] == bacterial_label, 'Infection Class'] = 1
                image_infection_df.loc[image_infection_df['Label'] == bacterial_label, 'Total Bacterial Area'] = prop.area
                image_infection_df.loc[image_infection_df['Label'] == bacterial_label, 'Total Bacterial Intensity'] = prop.total_intensity
                image_infection_df.loc[image_infection_df['Label'] == bacterial_label, 'Mean Bacterial Intensity'] = prop.intensity_mean
                image_infection_df.loc[image_infection_df['Label'] == bacterial_label, 'Median Bacterial Intensity'] = prop.median_intensity
                image_infection_df.loc[image_infection_df['Label'] == bacterial_label, 'Total Bacterial Area Convex'] = prop.area_convex
                image_infection_df.loc[image_infection_df['Label'] == bacterial_label, 'Total Bacterial Perimeter'] = prop.perimeter
                image_infection_df.loc[image_infection_df['Label'] == bacterial_label, 'Total Bacterial Solidity'] = prop.solidity

                # Determine the number of bacterial spots in a cell
                single_label_bacterial_mask = np.zeros(bacterial_copy.shape, dtype=np.int32)
                single_label_bacterial_mask[bacterial_copy == bacterial_label] = bacterial_label
                single_label_bacterial_mask_props = regionprops(single_label_bacterial_mask)
                spot_number = len(single_label_bacterial_mask_props)

                image_infection_df.loc[image_infection_df['Label'] == bacterial_label, '# of Bacterial Spots'] = spot_number

        # Add complete infection classification data for the position into the main dataframe
        main_infection_df = pd.concat([main_infection_df, image_infection_df], axis=0, ignore_index=True)

    print('Classfying infection levels.')
    for i, row in main_infection_df.iterrows():
        position = row['Position']
        cell_label = row['Label']

        print(f'    {position}')
        
        area = row['Total Bacterial Area']
        total_spots = row['# of Bacterial Spots']
        total_intensity_value = row['Total Bacterial Intensity']
        
        if area == 0:
            main_infection_df.loc[i, 'Un/L/M/H Level'] = 'Uninfected'
            main_infection_df.loc[i, 'Un/L/H Level'] = 'Uninfected'
            main_infection_df.loc[i, 'Replication'] = 'Uninfected'
        
        elif area <= 25 and total_intensity_value <= 200000 and total_spots <=2:
            main_infection_df.loc[i, 'Un/L/M/H Level'] = 'Low'
            main_infection_df.loc[i, 'Un/L/H Level'] = 'Low'
            main_infection_df.loc[i, 'Replication'] = 'Non-replicating'
            
        elif (25 < area < 150) or (total_intensity_value > 200000 and area < 150):
            main_infection_df.loc[i, 'Un/L/M/H Level'] = 'Medium'
            main_infection_df.loc[i, 'Un/L/H Level'] = 'Low'
            main_infection_df.loc[i, 'Replication'] = 'Replicating'
        
        elif area >= 150 or total_intensity_value >= 1500000:
            main_infection_df.loc[i, 'Un/L/M/H Level'] = 'High'
            main_infection_df.loc[i, 'Un/L/H Level'] = 'High'
            main_infection_df.loc[i, 'Replication'] = 'Replicating'
            
        else:
            main_infection_df.loc[i, 'Un/L/M/H Level'] = 'Not Classified'
            main_infection_df.loc[i, 'Un/L/H Level'] = 'Not Classified'
            main_infection_df.loc[i, 'Replication'] = 'Not Classified'

            non_classified.append(row)
            print(f'        {directory} {position}: cell-{cell_label}')     
            print('            DOES NOT FALL IN A CATEGORY')

    # Save the dataset as a dataframe with cell labels and their infection classification
    print(f'Saving {directory} Infection Class Dataframe')
    main_infection_classification_df_name = 'Infected_cell_classification'
    main_infection_labels_df_path = os.path.join(dataframes_dir, f'{experiment_date}_{directory}_infected_cell_classification.csv')
    main_infection_df.to_csv(main_infection_labels_df_path)

    # Saving non classified cells dataframes
    non_classified_df = pd.DataFrame(non_classified)
    if len(non_classified_df) > 0:
        print(f'Saving {directory} Non-classified Cells Dataframe')
        non_class_path = os.path.join(dataframes_dir, f'{experiment_date}_{directory}_not_classified_cells.csv')
        non_classified_df.to_csv(non_class_path)
    else:
        print(f'All cells in {directory} were classified.')
