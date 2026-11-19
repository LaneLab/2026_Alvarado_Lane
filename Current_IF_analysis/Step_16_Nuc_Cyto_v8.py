#!/usr/bin/env python
# coding: utf-8

# # Nuc /Cyto
# 
# This code is for processing immunofluorescence data. The major goal of this code is to calculate the nuclear to cytoplasmic ratio. Some preliminary processing required is listed below. 
# 
# Updates in v5: 
# See verion 4 for details on differences in prior versions. While this is version 5, it is a complete resturcturing from version 4, more resembleing version 1. I took out all the code dealing with processing masks from seg.npy files and classifying cells as infected or not. Keara has made new code for infection classification that I will be working on incorporating into my workflow. She also did not like everything being together in a single peice of code.  
# 
# Here I will try to make it as generalized as possible so that anyone can use this. I'm also going to incorporate code from Keara that takes into account when a dilated mask goes into the background. 

# # List of changes:
# 1. Stripped down code to just the nuclear and cytoplasmic calculations
# 2. Removed the need for a conditions dataframe. Here values will just be spit out for each cell for each image. People can then modify those dataframes based on their individual experimental conditions
# 3. Made it so that values are pulled from the raw images in the microscope, this way people can designate what channels they want to grab values from
# 4. Added lines of code to deal with the fact that the raw images will be full sized while the masks may be cropped. This may not be an issue for everyone, and if its not then nothing will change. There is just an if statement giving the option to use an internally cropped image for analysis.
# 5. Added additional code from CellTK to deal with the fact that some nuclear masks will bleed into the background
# 6. Added using eroded nuclie for nuclear region props
# 7. Added a 'whole cell' combining the non-eroded and the cytoring into a single object
# 8. Saving regionprops data to general dataframes folder 

# Updates in v6:
# I figured out a way to filter out the balled up cells. I can use the area and a roundness. Napari has both roundness and circularity. I have not been able to find what the difference is between them, they seem to be used interchangably a lot. I know there must be one beccasue the plots output in Napari are slightly different. I will just use the formula I found the most which is 4 x pi x area / perimeter^2. Regionprops does not have. prop already available for roundness but you can use the other properties to calcualte it. I will use regionprops here to get that value, then filter out the small rouded cells in a seperate piece of code.

# v7: added additional features to log

# v8: added a nuc only option

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import skimage.io as io
from skimage.measure import regionprops


############## Data structure parameters that you need to input

# The parent directory containing subdirecteries for each data set containing masks
parent_dir = ''

# Sometimes I only have the nuclear mask
nuc_only = False

# Names of directories for various files needed in timepoint directories
images_dir_name = 'Images'
nuclear_masks_dir_name = 'Masks_Nuclear_Filtered'
nuclear_masks_eroded_dir_name = 'Masks_Nuclear_Filtered_Eroded'
cytoplasmic_masks_dir_name = 'Masks_Cytoplasmic_Filtered'
cytoplasmic_ring_dir_name = 'Masks_Cytoplasmic_Ring_Filtered'
dataframes_dir_name = 'Dataframes'

# Date of experiement, generally the date on the NAS
experiment_date = ''

# Channel for quantifing IF
channel_for_antibody = 3 # Options depend on the number of channels, based on index: 0, 1, 2, 3



############## Function definitions 

# Define total intensity function to use in regionprops - From Keara
def intensity_total(mask, image):
    return np.sum(image[mask])

# Define median intensity function to use in regionprops - From Anika
def intensity_median(mask, image):
    return np.median(image[mask])


############## Calculating nuclear:cytoplasmic ratio

data_directories = [d for d in os.listdir(parent_dir) if os.path.isdir(os.path.join(parent_dir, d)) and not d.startswith('.')]

# Loop through individual timepoints
for directory in data_directories:

    print(f'Working on data in: {directory}.')

    images_dir = os.path.join(parent_dir, directory, images_dir_name)
    nuclear_masks_eroded_dir = os.path.join(parent_dir, directory, nuclear_masks_eroded_dir_name)
    dataframes_dir = os.path.join(parent_dir, directory, dataframes_dir_name)

    # Make list of position names to find corresponding files in each directory
    image_names = []
    image_files = [f for f in os.listdir(images_dir) if '.tif' in f and not f.startswith('.')]
    for file in image_files:
        image_name = file.split('_')[1]
        image_names.append(image_name)

    # Define list for single cell data to be stored    
    single_cell_df = pd.DataFrame()

     # Loop through images in dataset
    for name in image_names:
        
        print(f'    {name}')
        
        # Find and read the image to be analyzed
        image_file_name = [i for i in os.listdir(images_dir) if name in i and '.tif' in i and not i.startswith('.')][0]
        image_path = os.path.join(images_dir, image_file_name)
        image = io.imread(image_path)
        
        # Find and read the corresponding nuclear mask eroded
        nuclear_mask_eroded_name = [i for i in os.listdir(nuclear_masks_eroded_dir) if name in i and not i.startswith('.')][0]
        nuclear_mask_eroded_path = os.path.join(nuclear_masks_eroded_dir, nuclear_mask_eroded_name)
        nuclear_eroded = io.imread(nuclear_mask_eroded_path)

        # Split the merge and map using a dictionary
        channel0, channel1, channel2, channel3 = cv2.split(image)  
        channels = {'channel0': channel0,
                    'channel1': channel1,
                    'channel2': channel2,
                    'channel3': channel3}
        
        # Assemble the name of the secondary antibody channel
        antibody_channel_name = 'channel' + str(channel_for_antibody)
        antibody_channel = channels[antibody_channel_name]

        # Grab regionprops features of the nucleus_eroded from the Cy5 channel
        nuclear_props = regionprops(nuclear_eroded, antibody_channel, extra_properties=[intensity_total, intensity_median,])
    
        # Define empty list of nuclear data
        nuclear_data = []

        # Grab data for each nucleus in the image
        for prop in nuclear_props:
            label = prop.label
            median = prop.intensity_median
            mean = prop.intensity_mean
            area = prop.area
            maximum = prop.intensity_max
            total = prop.intensity_total

            # Add nuclear data to nuclear list
            data = {'Position': name,
                    'Label': label, 
                    'Nuclear Median Intensity': median,
                    'Nuclear Mean Intensity': mean, 
                    'Nuclear Max Intensity': maximum, 
                    'Nuclear Total Intensity': total,
                    'Nuclear Area': area}
            nuclear_data.append(data)

        # Make dataframe of image data so far
        nuclear_df = pd.DataFrame(nuclear_data)       

        if nuc_only == True:
            single_cell_df = pd.concat([single_cell_df, nuclear_df], ignore_index=True)

        elif nuc_only == False:
            # Define the subdirectories for the current dataset
            nuclear_masks_dir = os.path.join(parent_dir, directory, nuclear_masks_dir_name)
            cytoplasmic_masks_dir = os.path.join(parent_dir, directory, cytoplasmic_masks_dir_name)
            cytoplasmic_ring_dir = os.path.join(parent_dir, directory, cytoplasmic_ring_dir_name)

            # Find and read the corresponding nuclear mask
            nuclear_mask_name = [i for i in os.listdir(nuclear_masks_dir) if name in i and not i.startswith('.')][0]
            nuclear_mask_path = os.path.join(nuclear_masks_dir, nuclear_mask_name)
            nuclear = io.imread(nuclear_mask_path)
        
            # Find and read the corresponding nuclear mask
            cytoplasmic_ring_name = [i for i in os.listdir(cytoplasmic_ring_dir) if name in i and not i.startswith('.')][0]
            cytoplasmic_ring_path = os.path.join(cytoplasmic_ring_dir, cytoplasmic_ring_name)
            cytoplasm_ring = io.imread(cytoplasmic_ring_path)
            
            # Find and read the corresponding cytoplasmic mask
            cytoplasmic_name = [i for i in os.listdir(cytoplasmic_masks_dir) if name in i and not i.startswith('.')][0]
            cytoplasmic_path = os.path.join(cytoplasmic_masks_dir, cytoplasmic_name)
            cytoplasm = io.imread(cytoplasmic_path)
            
            # Combine in the ring and the nucleus to get a 'whole cell'
            if nuclear.shape == cytoplasm_ring.shape:
                nuc_ring = np.zeros(nuclear.shape, dtype=np.int32)
                nuc_ring[nuclear > 0] = nuclear[nuclear > 0]
                nuc_ring[cytoplasm_ring > 0] = cytoplasm_ring[cytoplasm_ring > 0]

            # Grab regionprops features of the nuclear mask and cytoplasm rings combined
            nuc_ring_props = regionprops(nuc_ring, antibody_channel, extra_properties=[intensity_total, intensity_median,])       
            
            # Define empty list of total cell data
            nuc_ring_data = []

            # Grab data for each 'whole cell' in the image, i.e. the merge of the ring and the nucleus masks
            for prop in nuc_ring_props:
                label = prop.label
                median = prop.intensity_median
                mean = prop.intensity_mean
                area = prop.area
                maximum = prop.intensity_max
                total = prop.intensity_total

                # Add nuclear data to nuclear list
                data = {'Position': name, 
                        'Label': label, 
                        'Nuc+Ring Median Intensity': median,
                        'Nuc+Ring Mean Intensity': mean, 
                        'Nuc+Ring Max Intensity': maximum, 
                        'Nuc+Ring Total Intensity': total,
                        'Nuc+Ring Area': area}
                nuc_ring_data.append(data)

            # Make dataframe of image data so far
            nuc_ring_df = pd.DataFrame(nuc_ring_data)
        
            # Grab regionprops freatures of the cytoplasm mask from the Cy5 channel
            cytoplasm_props = regionprops(cytoplasm, antibody_channel, extra_properties=[intensity_total, intensity_median,])  
                
            # Define empty list of cytoplasmic data
            cytoplasmic_data = []

            # Grab data for each 'whole cell' in the image
            for prop in cytoplasm_props:
                label = prop.label
                median = prop.intensity_median
                mean = prop.intensity_mean
                area = prop.area
                perimeter = prop.perimeter
                roundness = (4 * np.pi * area ) / (perimeter ** 2)
                maximum = prop.intensity_max
                total = prop.intensity_total
                

                # Add nuclear data to nuclear list
                data = {'Position': name,
                        'Label': label, 
                        'Full Cell Median Intensity': median,
                        'Full Cell Mean Intensity': mean, 
                        'Full Cell Max Intensity': maximum, 
                        'Full Cell Total Intensity': total,
                        'Full Cell Area': area, 
                        'Full Cell Perimeter': perimeter, 
                        'Full Cell Roundness': roundness}
                cytoplasmic_data.append(data)

            # Make dataframe of image data so far
            cytoplasmic_df = pd.DataFrame(cytoplasmic_data)        
                
            # Check that there is data in all the dataframes
            if nuclear_df.empty or nuc_ring_df.empty or cytoplasmic_df.empty:
                continue

            # Grab regionprops features of the cytoplasm ring from the Cy5 channel
            cytoplasm_ring_props = regionprops(cytoplasm_ring, antibody_channel, extra_properties=[intensity_total, intensity_median,])
        
            # Make dataframe of the intensity ratios
            ratio_data = []
            
            # Grab data for each cytoplasm ring
            for prop in cytoplasm_ring_props:
                label = prop.label
                cytoplasm_ring_median = prop.intensity_median
                cytoplasm_ring_mean = prop.intensity_mean
                    
                # Grab the nuclear data for the current cell
                single_nucleus_data = nuclear_df.loc[nuclear_df['Label'] == label]             
                nuclear_median = single_nucleus_data['Nuclear Median Intensity'].values[0]
                nuclear_mean = single_nucleus_data['Nuclear Mean Intensity'].values[0]

                # Calcuclate nuclear/cytoplasm ratio
                median_ratio = nuclear_median / cytoplasm_ring_median
                mean_ratio = nuclear_mean / cytoplasm_ring_mean
                
                # Add data to main single cell data list for the experiment
                data = {'Position': name,
                        'Label': label, 
                        'Cytoplasm Ring Mean Intensity': cytoplasm_ring_mean,
                        'Cytoplasm Ring Median Intensity': cytoplasm_ring_median,
                        'Median Nucleus/Cytoplasm Ring': median_ratio,
                        'Mean Nucleus/Cytoplasm Ring': mean_ratio} 

                # Add all cell data to single cell data list for all timepoints
                ratio_data.append(data)
            
            ratio_df = pd.DataFrame(ratio_data)   
                    
            # Merge the nuclear, cytoplasm ring and ratio, nuc+cyto, and full cell dataframes
            intermediate_df1 = pd.merge(nuclear_df, nuc_ring_df, on=['Position', 'Label'])
            intermediate_df2 = pd.merge(intermediate_df1, cytoplasmic_df, on=['Position', 'Label'])
            position_df = pd.merge(intermediate_df2, ratio_df, on=['Position', 'Label'])
            
            # Add the regionprops data from the current image to the single cell dataframe fro the current directory
            single_cell_df = pd.concat([single_cell_df, position_df], ignore_index=True)

    # Save single cell data as a dataframe with nuc/cyto ratio along with all other relavent data 
    print(f'Saving single cell nuclear/cytoplasmic ratio dataframe for data in: {directory}.\n')
    single_cell_path = os.path.join(dataframes_dir, f'{experiment_date}_{directory}_IF_regionprops.csv')
    single_cell_df.to_csv(single_cell_path)

