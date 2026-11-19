#!/usr/bin/env python
# coding: utf-8

# # Objective
# Code here is for spot detection of mRNA smFISH in CIMs, currently don't see why it wouldn't be possible to use on other cell types.
# 
# Assumptions:
# 1. Raw images are processed as merges and max intensity projections. Since I usually make merges of TRITC/CFP, GFP, DAPI, and Cy5 for ppts, I account for that in the code. It is CURENTLY HARDCODED to pull the last channel, channel 4, as the smFISH channel.
# 2. Images have unique itentifiers after the first hyphen (ex: 20220809_Pos001_iNOS.tiff)
# 3. Cytoplasmic, Nuclear, and STm masks are made. NOTE: Nuclear analysis is not incorporated yet
# 4. There is a parent folder all other files are in subdirectories.
# 5. Any additional filtering prior to the built in LoG filter of the detection function has already been done
# 
# The major steps in Spot Detection:
# 1. Gather automatic thresholds assigned to each image in individual expiraments in the probe data
# 2. Use specified metric to calculate detection threshold based on automatic thresholds of probe
# 3. Use calculated detection threshold to gather spot intensities in background images
# 4. Use specified metric to calculate intensity threshold based on background spot intensity distribution
# 5. Decompose spots to find overlapping spots
# 6. Save spot coordinates and feed into extract cell function for single cell analysis
# 
# Updates in v4 (MultiExp):
# 1. Added ability to process multiple timepointsA
# 2. Added ability to select and process multiple experiments, each with multiple probes
# 3. Removed any probe specificy probes, can now process multiple probes at once, in line with #2
# 4. No longer use the parent path name to pull date and probe used, since there is no probe specificity.
# 5. Added parameter for the experiment date, can input anything, but lab convention is using YYYYMMDD structure
# 6. I have fixed the code so that if an image does not have spots to decompose, there is no longer an error thrown
# 
# Updates in v5 (post image aquisition adjustment):
# 1. Added additional paramters to input to reduce some hard coding, mainly with directory names
# 2. Added the option to filter detection thresholds
# 3. Added the option to pick a metric for selecting detection threshold
# 4. Added the option to pick metric for selecting intensity threshold
# 5. Removed spot ovelays on GFP channel. its not helpful at all, replaced it with cell outlines
# 
# Updates in v6:
# 
# Made some minor edits to the code, mainly;
# 1. Removing the check for max intensity since I added a Cy5 QC step
# 2. Adding qualifiers when calling file names to exclude any npy files or any stupid . files
# 3. Removed the addition of infection information here. I'll merge the spot dataframe with the infection dataframe afterwards.
#    


import os
import cv2
import math
import random
import numpy as np
import pandas as pd
from pathlib import Path
import skimage.io
from skimage.measure import regionprops
import scipy
from scipy.ndimage import find_objects
import matplotlib.pyplot as plt
import matplotlib.patches as patches

import bigfish
import bigfish.stack as stack
import bigfish.detection as detection
import bigfish.multistack as multistack


print("Big-FISH version: {0}".format(bigfish.__version__))

# Define function for region props to calculate total intensity of a masked region
def total_intensity(mask, image):
    return np.sum(image[mask])


######### Data structure parameters that you need to input

# Parent directory for the probe to be analyzed
parent_dir = ''

# Directories of each timepoint
tp_4hr_dir = os.path.join(parent_dir, '4hr')
tp_24hr_dir = os.path.join(parent_dir, '24hr')

tp_dirs = [tp_4hr_dir, tp_24hr_dir]  #adjust based on all the timepoints in in the experiment

# Names of directories for various files needed for analysis
tp_dataframe_dir_name = 'Dataframes'
tp_images_dir_name = 'Images'
tp_cyto_masks_dir_name = 'Masks_Cytoplasmic_Filtered'
tp_nuc_masks_dir_name = 'Masks_Nuclear_Filtered'

# Directory where the final single cell data will be stored for final figures
analysis_dir = ''

# Names of directories for where to save files from the current analysis
analysis_dataframe_dir_name = 'Dataframes'
analysis_fovresults_dir_name = 'FoV_Results'
analysis_sanityplots_dir_name = 'Sanity_Plots' 
analysis_singlecell_dir_name = 'Single_Cell_Data'

# Identifiers for various essential files
condition_df_identifier = 'conditions'   # This dataframe is made using the image_intensities_conditions code used to assign info to images
    # Many names from this dataframe are currently hardcoded
infection_classification_df_identifier = 'infected_cell_classification'  # This dataframe is made using the macrophage_ingection_classifications code
    # Many name from this dataframe are currently hardcoded. It is only used if you list experiments in infected_exps below

# Date of experiement, generally the date on the NAS
exp_date = ''

# Run number
run_number = ''

# Number of Background wells on plate
background_well_number = 3

# Number of Images per well for Sanity Plots for Background Spot Detection Overlays
background_sanity_number = 3

# Number of Images per well for Sanity Plots for Probed wells
probe_sanity_number = 3      # Images will be selected randomly from the available images of each probe in an individual experiment

#Experiments to be analyzed, name from conditions dataframe
experiments = ['']    # Ex: ['Exp1', 'Exp2']

# Experiments that are infected
infected_exps = ['']   # ['Exp1', 'Exp2']

# Do you want to fins spots in the nucleus?
check_nucleus = False

# Do you want to filter automatic thresholds?
filter_auto_thresholds = True

# What metric to use for setting detection threshold 
detection_thr_metric = 'bottom_10'   # options: median, mean, bottom_1, bottom_5, bottom_10, avg_bottom_5
        # I would like to make this an option midway throught that you input based on the distribution but idk how to yet

# What metric to use for setting intesnity threshold
intensity_thr_metric = 'median' # options: median, mean, percent_95, percent_90, percent_85, mean_sd1, mean_sd2, mean_sd3
        # Option names refer to 95th, 90th, and 85th percentiles, and 1, 2, or 3 standard deviations from the mean


######### BigFISH analysis parameters that you need to input 

# Number of dimensions, 2 for 2D and 3 for 3D
dimensions = 2

# Magnification: used when determining voxel size for the decomposition 
magnification = '40x'  ### Right now, only have sizes for 20x (650 nm) and 40x (325 nm)

# Spot detection can use voxel size and the calculated spot radius, but those numbers are just used to estimate kernal size and min distance
    # So here, I opted for defining the kernal size and min distance for more control

# LoG Kernal Size for the gaussian filter when using spot detection, decomposition functions, and calculation spot radius
kernal_size = 1.3  ### Right now, you will have to determine this depending on your images

# Minimum distance to consider as two seperate spots
min_distance = 1.0  ### Right now, you will have to determine this depending on your images

# Spot decomposition uses additional perameters besides what is used in spot detection
    # Here, you can specify the specific decompostion parameters you want. Look at BigFISH documentation for more details on these.

# Alpha impacts the number of spots per candidate region, higher=fewer
alpha = 0.7

# Beta impacts the number of candidate regions to decompose
beta = 1

# Gamma the filtering step to denoise the image
gamma = 5


### Parameter calculations from the parameters you input

# Determine voxel size depending from magnification
if magnification == '100x':
    raise ValueError('Voxel size for 100x is currently not available in this code.')
if magnification == '60x':
    raise ValueError('Voxel size for 60x is currently not available in this code.')
if magnification == '40x':
    voxel_size = 325
if magnification == '20x':
    voxel_size = 650

# Calculate spot radius from voxel size, kernal size, and number of dimensions
spot_radius_tuple = detection.get_object_radius_nm(voxel_size, kernal_size, dimensions)
spot_radius = round(spot_radius_tuple[0])

calculated_kernal_size = detection.get_object_radius_pixel(voxel_size, spot_radius, dimensions)

print(f'Voxel size: {voxel_size}.')
print(f'Spot sadius: {spot_radius}.')

print(f'Ensure that the voxel size and spot radius return a kernal size that matches your input!')
print(f'     Calculated kernal size: {calculated_kernal_size}\nInput kernal size: {kernal_size}')


### Directories for where to save things
dataframes_dir_analysis = os.path.join(analysis_dir, analysis_dataframe_dir_name)
sanity_plots_dir_analysis = os.path.join(analysis_dir, analysis_sanityplots_dir_name)
spots_dir_analysis = os.path.join(analysis_dir, analysis_singlecell_dir_name)
extraction_dir_analysis = os.path.join(analysis_dir, analysis_fovresults_dir_name)

print(f'Analyzing experiment from {exp_date}.')


### Run full analysis on each individual experiment for both timepoints in one huge for loop

for e in experiments:
    print(f'Analyzing {e} from {exp_date}.')
    
    # Define the path to the directory with the conditions information dataframes to grab probe info for the experiment
    cond_df_dir_path = os.path.join(tp_dirs[0], tp_dataframe_dir_name) 
        # While dataframes may different because they contain different images (if some were exluded for one reason or another), 
        # the experiment names and probes used should be the same across timepoints. 
        # I might add a sanity check here and cross reference the various lists, if any, to make sure they match. (maybe use range function)
    
    # Load the dataframe containing condition information for each image
    cond_df_name = [d for d in os.listdir(cond_df_dir_path) if condition_df_identifier in d and not d.startswith('.')][0]
    cond_df_path = os.path.join(cond_df_dir_path, cond_df_name)
    cond_df = pd.read_csv(cond_df_path, index_col=0, header=0)

    # Generate a dataframe containing just the rows involved in this experiment
    cond_exp_df = cond_df[cond_df['Experiment'] == e] 

    # Generate list of probes used in the experiment, assuming there is always also a background
    probes = cond_exp_df['Probe'].unique().tolist()

    print(f'Probes in {exp_date} {e}: {probes}')

    probes_condition_numbers = cond_exp_df.groupby('Probe')['Condition'].unique().apply(len)
    max_probe_well_number = int(probes_condition_numbers.max())
    
    # Analyze each probe individually
    for p in probes: 
       
        # Filter out the background images since that is the negative control, not an actual probe
        if p != 'Background':

            # Figure out the total number of images analyzed in current probe across all timepoints
            exp_probe_image_names = cond_exp_df[(cond_exp_df['Probe'] == p)]['Position'].tolist()
            exp_probe_image_number = len(exp_probe_image_names)
            
            probe_image_number = exp_probe_image_number * len(tp_dirs)

            ### Get automatic threshold values to calculate detection threhsold, 
                ### Calculate scaling values for sanity plots, and 
                ### Sanity elbow plots
            
            auto_thresholds = []
            
             # Define empty lists to calculate image scaling and detection threshold
            max_list_Cy5 = []  
            min_list_Cy5 = []

            # Structure subplot for sanity elbow curves
            elbow_row_column_num =  math.ceil(math.sqrt(probe_image_number))
            elbow_height_width = elbow_row_column_num * 5
            elbow_fig, elbow_ax = plt.subplots(nrows=elbow_row_column_num, ncols=elbow_row_column_num, figsize=(elbow_height_width, elbow_height_width))
            elbow_ax = elbow_ax.flatten()
            ax_num = 0

            for tp_dir in tp_dirs: 
                
                tp = tp_dir.split('/')[-1]
                print(f'Retrieving autothesholds for {exp_date} {e} {tp} {p}.')
        
                # Directories with images/masks/data for the probe to be analyzed
                images_dir = os.path.join(tp_dir, tp_images_dir_name)
                cytoplasmic_masks_dir = os.path.join(tp_dir, tp_cyto_masks_dir_name)
                dataframes_dir = os.path.join(tp_dir, tp_dataframe_dir_name)
                
                # Load the dataframe containing condition information for each image in this specific timepoint
                conditions_df_name = [d for d in os.listdir(dataframes_dir) if condition_df_identifier in d and not d.startswith('.')]
                conditions_df_path = os.path.join(dataframes_dir, conditions_df_name[0])
                conditions_df = pd.read_csv(conditions_df_path, index_col=0, header=0)

                # Generate a dataframe containing just the rows involved in this experiment
                tp_exp_df = conditions_df[conditions_df['Experiment'] == e] 

                # Genereate list of images included in the probe that are not saturated
                        # Note: For any image at 65535, I look to see whats going on, is there small debri outside cells or some high intensity inside
                probe_image_names = tp_exp_df[tp_exp_df['Probe'] == p]['Position'].tolist()

                # This loop probed images set and grab scaling info and the assigned automatic threshold 
                for name in probe_image_names:

                    # Find and read the image to be analyzed
                    image_file_name = [i for i in os.listdir(images_dir) if name in i and not i.startswith('.') and not i.endswith('.npy')]
                    
                    if image_file_name:
                        
                        image_path = os.path.join(images_dir, image_file_name[0])
                        image = stack.read_image(image_path)
                                                 
                        # Call the smFISH channel, usually Cy5, usually the last channel
                        _, _, _, Cy5 = cv2.split(image)
                        Cy5_LoG = stack.log_filter(image=Cy5, sigma=kernal_size)
                        
                        # Image saturation for scaling of Cy5 for sanity plots
                        Cy5_maximum = Cy5_LoG.max()
                        max_list_Cy5.append(Cy5_maximum)
                        Cy5_minimum = Cy5_LoG.min()
                        min_list_Cy5.append(Cy5_minimum)
                                                 
                        # Get the automatic threshold
                        thresholds, count_spots, threshold = detection.get_elbow_values(Cy5, log_kernel_size=(kernal_size, kernal_size), minimum_distance=(min_distance, min_distance))
    
                        # Add the automatic threshold to a list
                        auto_thresholds.append(threshold)
    
                        # Plot a zoomed in elbow curve
                        elbow_ax[ax_num].plot(thresholds, count_spots, c='#810f7c', lw=2)
                        elbow_xlim = threshold * 2
                        if threshold is not None:
                            i_threshold = np.argmax(thresholds == threshold)
                            elbow_ax[ax_num].scatter(threshold, count_spots[i_threshold], marker='D', c='#43a2ca', s=50, label='Automatic threshold')
                        elbow_ax[ax_num].set_title(f'{tp} {name}\nAutomatic threshold: {threshold}', fontweight='bold', fontsize=16)
                        elbow_ax[ax_num].set_xlabel('Thresholds', fontweight='bold', fontsize=14)
                        elbow_ax[ax_num].set_ylim(0,20)  
                        elbow_ax[ax_num].set_xlim(0, elbow_xlim)
                        elbow_ax[ax_num].set_ylabel('Number of mRNAs (log scale)', fontweight='bold', fontsize=14)    
                        ax_num += 1
                
            # Calculate the detection threshold to use based on selected metric
            total_auto_thresholds = len(auto_thresholds)

            # Filter thresholds if filter_auto_thresholds == True in parameters, before calculating detection threshold
            if filter_auto_thresholds == True:
                thrs_max = np.percentile(auto_thresholds, 90)
                filtered_auto_thresholds = [t for t in auto_thresholds if t > 8 and t < thrs_max]
                final_total_thresholds = len(filtered_auto_thresholds)
                
                if detection_thr_metric == 'bottom_1':
                    detection_threshold = round(np.percentile(filtered_auto_thresholds, 1))

                elif detection_thr_metric == 'bottom_5':
                    detection_threshold = round(np.percentile(filtered_auto_thresholds, 5))
                    
                elif detection_thr_metric == 'bottom_10':
                    detection_threshold = round(np.percentile(filtered_auto_thresholds, 10))
                
                elif detection_thr_metric == 'median': 
                    detection_threshold = round(np.median(filtered_auto_thresholds))
                
                elif detection_thr_metric == 'mean': 
                    detection_threshold = round(np.mean(filtered_auto_thresholds))

                elif detection_thr_metric == 'avg_bottom_5':
                    thrs_5 = round(np.percentile(filtered_auto_thresholds, 5))
                    detection_threshold = round(np.mean([t for t in filtered_auto_thresholds if t <= thrs_5]))

                # Plot detection threshold distribution for sanity plot
                font_size = 6
                font_weight = 'bold'
                detect_hist_xmax = detection_threshold * 2
                plt.hist(filtered_auto_thresholds, bins=25, density=True, color='#810f7c', histtype='step')
                plt.title(f'{exp_date} {e} {p}\nFiltered Automatic Threshold Distribution\nTotal Pre-Filtering: {total_auto_thresholds}\nTotal Post-Filtering: {final_total_thresholds}')
                plt.xlim(0, detect_hist_xmax)
                plt.xlabel('Threshold')
                plt.ylabel('Probability Density')
                plt.axvline(x=detection_threshold, color='hotpink', label='Intensity Threshold')
                plt.legend(loc='upper right', prop={'size': font_size, 'weight': font_weight})
                plt.tight_layout()
                
                # Save background spot intensity distribution
                print(f'Saving {exp_date} {e} {p} filtered automatic threshold distribution.')
                plotted_auto_thr_distribution_path = os.path.join(sanity_plots_dir_analysis, f'{exp_date}_{e}_{p}_filtered_auto_threshold_distribution_{detection_thr_metric}_{detection_threshold}.pdf')
                plt.savefig(plotted_auto_thr_distribution_path, dpi=300)
                plt.close()
           
            # Just calculate the detection threshold if filter_auto_thresholds == false in parameters
            elif filter_auto_thresholds == False:
                final_total_thresholds = total_auto_thresholds
                
                if detection_thr_metric == 'bottom_1':
                    detection_threshold = round(np.percentile(auto_thresholds, 1))

                elif detection_thr_metric == 'bottom_5':
                    detection_threshold = round(np.percentile(auto_thresholds, 5))

                elif detection_thr_metric == 'bottom_10':
                    detection_threshold = round(np.percentile(auto_thresholds, 10))
                
                elif detection_thr_metric == 'median': 
                    detection_threshold = round(np.median(auto_thresholds))

                elif detection_thr_metric == 'mean': 
                    detection_threshold = round(np.mean(auto_thresholds))

                elif detection_thr_metric == 'avg_bottom_5':
                    thrs_5 = round(np.percentile(auto_thresholds, 5))
                    detection_threshold = round(np.mean([t for t in auto_thresholds if t <= thrs_5]))

                # Plot detection threshold distribution for sanity plot
                font_size = 6
                font_weight = 'bold'
                detect_hist_xmax = detection_threshold * 2
                plt.hist(auto_thresholds, bins=25, density=True, color='#810f7c', histtype='step')
                plt.title(f'{exp_date} {e} {p}\nAutomatic Threshold Distribution\nTotal Thresholds: {final_total_thresholds}')
                plt.xlim(0, detect_hist_xmax)
                plt.xlabel('Threshold')
                plt.ylabel('Probability Density')
                plt.axvline(x=detection_threshold, color='hotpink', label='Intensity Threshold')
                plt.legend(loc='upper right', prop={'size': font_size, 'weight': font_weight})
                plt.tight_layout()
                
                # Save background spot intensity distribution
                print(f'Saving {exp_date} {e} {p} automatic threshold distribution.\n')
                plotted_auto_thr_distribution_path = os.path.join(sanity_plots_dir_analysis, f'{exp_date}_{e}_{p}_auto_threshold_distribution_{detection_thr_metric}_{detection_threshold}.pdf')
                plt.savefig(plotted_auto_thr_distribution_path, dpi=300)
                plt.close()
        
            # Finish sanity elbow curve plot
            font_size = 12
            font_weight = 'bold'
            xaxis_limit = round(detection_threshold * 1.75)
            for f in elbow_ax:
                f.set_xlim(0,xaxis_limit)
                f.text(2.5, 0.5, f'Detection Threshold: {detection_threshold}', fontsize = 12, fontweight='bold')
                f.axvline(x=detection_threshold, color='k', label='Detection Threshold')
                f.legend(loc='upper right', prop={'size': font_size, 'weight': font_weight})
            plt.suptitle(f'Total Auto Thresholds: { total_auto_thresholds}\nFinal Auto Thresholds Plotted: {final_total_thresholds}')
            plt.tight_layout()
            
            # Save elbow plots
            print(f'Saving {exp_date} {e} {p} sanity elbow plots.\n')
            elbows_path = os.path.join(sanity_plots_dir_analysis, f'{exp_date}_{e}_{p}_elbow_curves_detection_thr_{detection_thr_metric}_{detection_threshold}.pdf')
            plt.savefig(elbows_path, dpi=300)
            plt.close()

            # Print calcualted detection threshold
            print(f'{exp_date} {e} {p}:')
            print(f'    Detection threshold metric input: {detection_thr_metric}')
            print(f'    Detection threshold: {detection_threshold}')
            
            # Define the scaling for sanity plot images
            mean_max_Cy5 = np.mean(max_list_Cy5)
            max_scaling_Cy5 = round(mean_max_Cy5 * 0.5)
            min_scaling_Cy5 = round(np.min(min_list_Cy5))
            print(f'    Cy5 image scaling: {min_scaling_Cy5}, {max_scaling_Cy5}')
            
            ### Get pixel intensities of background negative control, 
                ### Calculate the intensity threshold for the probe, and 
                ### Plot background spots' intensity distribution

            # Grab file names of ALL Background images regardless of whether they are tied to the specific experiment
            background_image_names = cond_df[cond_df['Probe'] == 'Background']['Position'].tolist()  ## Using master conditions_df for this

            # Calcuate the total number of Background images to use detection overlay sanity plot
            background_sanity_check_total = background_well_number * background_sanity_number

            # Make a list with a randome sample of background images 
            background_sanity_plot_images = random.sample(background_image_names, background_sanity_check_total)
            
            # Empty list for all background spot data
            background_pixel_intensity_data = []
            
            # Empty list for total pixel intensity values of background dataset for calculating intensity threshold
            histogram_pixel_vals = []

            # Go through individual timepoints and combine all values in pixel_vals list above
            for tp_dir in tp_dirs: 
                
                tp = tp_dir.split('/')[-1]
                print(f'Retrieving background spot intensities for {exp_date} {e} {tp} {p}.')
        
                # Directories with images/masks/data for the probe to be analyzed
                images_dir = os.path.join(tp_dir, tp_images_dir_name)
                cytoplasmic_masks_dir = os.path.join(tp_dir, tp_cyto_masks_dir_name)
                dataframes_dir = os.path.join(tp_dir, tp_dataframe_dir_name)
                    
                # Loop through images in background dataset
                for name in background_image_names:
             
                    # Find background image to be analyzed
                    image_name = [i for i in os.listdir(images_dir) if name in i and not i.startswith('.') and not i.endswith('.npy')]

                    # Make sure that the name is actually still in the images dataframe and not manually removed for reasons
                    if image_name:

                        # Read image to be analyzed
                        image_path = os.path.join(images_dir, image_name[0])
                        image = stack.read_image(image_path)
                
                        # Find and read the corresponding cell mask and define total number of cells
                        cell_mask_file_name = [i for i in os.listdir(cytoplasmic_masks_dir) if name in i and not i.startswith('.')][0]
                        cell_mask_path = os.path.join(cytoplasmic_masks_dir, cell_mask_file_name)
                        cell_mask = stack.read_image(cell_mask_path)
                        
                        cell_number = cell_mask.max()
                        # print(f'    Total Background {name} Cell Number: {cell_number}')
                                                     
                        # Call the smFISH channel, usually the last channel
                        _, _, _, Cy5 = cv2.split(image)
                        
                        # LoG Filter the Cy5 image
                        Cy5_LoG = stack.log_filter(image=Cy5, sigma=kernal_size)
                        
                        # Spot detection 
                        spots, threshold = detection.detect_spots(
                            images=Cy5, 
                            threshold=detection_threshold,
                            return_threshold=True,
                            log_kernel_size=(kernal_size, kernal_size), 
                            minimum_distance=(min_distance, min_distance))
                        total_spot_number = len(spots) 
                        # print(f'    Total Background {name} Spot Number: {total_spot_number}')
    
                        # Making sure to run code looking for spot intensities in background only if there are spots detected
                        if total_spot_number > 0:
    
                            # I only want to consider anything detected inside of cells in calculating the intensity threshold
                                # Coordinates of spots inside cells
                            inside_spots = []
    
                            # Grab regionprops features from the cell masks to grab labels
                            cells = regionprops(cell_mask)
                            
                            # Get binary masks of the cell
                            for cell in cells:
                                label = cell.label  
                                mask = cell_mask.copy()
                                mask = (mask == label)
                                
                                # Get coordinates of the spots detected in the cell
                                rna_in_cell, _ = multistack.identify_objects_in_region(
                                    mask=mask,
                                    coord=spots,
                                    ndim=2)
                                
                                # Add the spots in the cell to list of inside spots for the image
                                inside_spots.append(rna_in_cell)
                                
                            # print(f'    Total {name} Inside Spots: {len(inside_spots)}')
                            
                            # Make a list of the spots to itterate over them
                            spots_list = spots.tolist()
    
                            # Get total spot pixel intensity values 
                            total_spots_yx = spots.copy() 
                            total_pixel_vals = []
                            for s in range(len(total_spots_yx)): 
                                y, x = total_spots_yx[s]
                                pixel_val = Cy5_LoG[y, x]
                                total_pixel_vals.append(pixel_val)
                            
                            # Make into a single cohesive array if any inside spots remain
                            if len(inside_spots) > 0:
                                inside_spots = np.concatenate(inside_spots)
                    
                                # Coordinates of spots outside of cells
                                inside_spots_list = inside_spots.tolist()
                                outside_spots_list = [spot for spot in spots_list if spot not in inside_spots_list]
                                outside_spots = np.array(outside_spots_list)
                                
                                # Find number of spots in and out of cells
                                number_inside_spots = len(inside_spots)
                                number_outside_spots = len(outside_spots)
                    
                                # Get inside spot pixel intensity values
                                inside_spots_yx = inside_spots.copy()
                                inside_pixel_vals = []
                                for s in range(len(inside_spots_yx)): 
                                    y, x = inside_spots_yx[s]
                                    pixel_val = Cy5_LoG[y, x]
                                    inside_pixel_vals.append(pixel_val)
                                    histogram_pixel_vals.append(pixel_val)
                                    
                                # Get outside spot pixel intensity values
                                outside_spots_yx = outside_spots.copy()
                                outside_pixel_vals = []
                                for s in range(len(outside_spots_yx)): 
                                    y, x = outside_spots_yx[s]
                                    pixel_val = Cy5_LoG[y, x]
                                    outside_pixel_vals.append(pixel_val)
                        
                                # Compile spot data for current image in a dataframe 
                                data = {'Experiment Number': exp_date, 
                                        'Timepoint': tp,
                                        'Probe': p,
                                        'Position': name, 
                                        'Cell Number': cell_number,
                                        'Detection Threshold': threshold, 
                                        'Total Spot Number': total_spot_number,
                                        'Total Spot Coordinates': spots,
                                        'Total Spot Intensities': total_pixel_vals,
                                        'Inside Spot Number': number_inside_spots,
                                        'Inside Spot Coordinates': inside_spots, 
                                        'Inside Spot Intensities': inside_pixel_vals,
                                        'Outside Spot Number': number_outside_spots, 
                                        'Outside Spot Coordinates': outside_spots,
                                        'Outside Spot Intensities': outside_pixel_vals} 
                                background_pixel_intensity_data.append(data)
                            
                            elif len(inside_spots) == 0:
                    
                                # Coordinates of spots outside of cells
                                outside_spots = total_spots_yx
                                
                                # Find number of spots in and out of cells
                                number_inside_spots = len(inside_spots)
                                number_outside_spots = len(outside_spots)
                            
                                # Get inside spot pixel intensity values
                                inside_pixel_vals = []
                                
                                # Get outside spot pixel intensity values
                                outside_spots_yx = outside_spots.copy()
                                outside_pixel_vals = []
                                for s in range(len(outside_spots_yx)): 
                                    y, x = outside_spots_yx[s]
                                    pixel_val = Cy5_LoG[y, x]
                                    outside_pixel_vals.append(pixel_val)
                        
                                # Compile spot data for current image in a dataframe 
                                data = {'Experiment Number': exp_date, 
                                        'Timepoint': tp,
                                        'Probe': p,
                                        'Position': name, 
                                        'Cell Number': cell_number,
                                        'Detection Threshold': threshold, 
                                        'Total Spot Number': total_spot_number,
                                        'Total Spot Coordinates': spots,
                                        'Total Spot Intensities': total_pixel_vals,
                                        'Inside Spot Number': number_inside_spots,
                                        'Inside Spot Coordinates': inside_spots, 
                                        'Inside Spot Intensities': inside_pixel_vals,
                                        'Outside Spot Number': number_outside_spots, 
                                        'Outside Spot Coordinates': outside_spots,
                                        'Outside Spot Intensities': outside_pixel_vals} 
                                background_pixel_intensity_data.append(data)
                        
                        # If there are no spots detected, still log that info in the dataframe
                        elif total_spot_number == 0:
    
                            data = {'Experiment Number': exp_date, 
                                    'Timepoint': tp,
                                    'Probe': p,
                                    'Position': name, 
                                    'Cell Number': cell_number,
                                    'Detection Threshold': threshold, 
                                    'Total Spot Number': 0,
                                    'Total Spot Coordinates': np.nan,
                                    'Total Spot Intensities': np.nan,
                                    'Inside Spot Number': np.nan,
                                    'Inside Spot Coordinates': np.nan, 
                                    'Inside Spot Intensities': np.nan,
                                    'Outside Spot Number': np.nan, 
                                    'Outside Spot Coordinates': np.nan,
                                    'Outside Spot Intensities': np.nan} 

            # Make background pixel data into a dataframe compiled for all timepoints
            background_pixel_intensity_df = pd.DataFrame(background_pixel_intensity_data)

            # Calcualte the total spot number in the background dataset
            total_histogram_spot_number = len(histogram_pixel_vals)
            
            # Calculate the intensity threshold to use based on selected metric
            if intensity_thr_metric == 'median':
                intensity_threshold = round(np.median(histogram_pixel_vals))
                
            elif intensity_thr_metric == 'mean': 
                intensity_threshold = round(np.mean(histogram_pixel_vals))
                
            elif intensity_thr_metric == 'percent_95': 
                intensity_threshold = round(np.percentile(histogram_pixel_vals, 95))
                
            elif intensity_thr_metric == 'percent_90': 
                intensity_threshold = round(np.percentile(histogram_pixel_vals, 90))
                
            elif intensity_thr_metric == 'percent_85': 
                intensity_threshold = round(np.percentile(histogram_pixel_vals, 85))
                
            elif intensity_thr_metric == 'mean_sd1': 
                mean = np.mean(histogram_pixel_vals)
                standard_deviation = np.std(histogram_pixel_vals)
                intensity_threshold = mean + standard_deviation
                
            elif intensity_thr_metric == 'mean_sd2': 
                mean = np.mean(histogram_pixel_vals)
                standard_deviation = np.std(histogram_pixel_vals)
                intensity_threshold = mean + (standard_deviation * 2)
                
            elif intensity_thr_metric == 'mean_sd3':
                mean = np.mean(histogram_pixel_vals)
                standard_deviation = np.std(histogram_pixel_vals)
                intensity_threshold = mean + (standard_deviation * 3)

            print(f'{exp_date} {e} {p}:')
            print(f'    Intensity threshold metric input: {intensity_thr_metric}')
            print(f'    Intensity threshold: {intensity_threshold}')
            
            # Plot background intensity distribution
            font_size = 6
            font_weight = 'bold'

            back_hist_xmax = intensity_threshold * 2
            plt.hist(histogram_pixel_vals, bins=50, density=True, color='#810f7c')
            plt.title(f'{exp_date} {e} {p}\nBackground Intracellular Spot Intensity Distribution\nTotal Spot Number: {total_histogram_spot_number}\nDetection Threshold: {threshold} Intensity Threshold: {intensity_threshold}')
            plt.xlim(0, back_hist_xmax)
            plt.xlabel('Pixel Intensity')
            plt.ylabel('Probability Density')
            plt.axvline(x=intensity_threshold, color='hotpink', label='Intensity Threshold')
            plt.legend(loc='upper right', prop={'size': font_size, 'weight': font_weight})
            plt.tight_layout()
            
            # Save background spot intensity distribution
            print(f'Saving {exp_date} {e} {p} background spots intensity distribution.')
            plotted_background_distribution_path = os.path.join(sanity_plots_dir_analysis, f'{exp_date}_{e}_{p}_background_intensity_distribution_{intensity_thr_metric}_{intensity_threshold}.pdf')
            plt.savefig(plotted_background_distribution_path, dpi=300)
            plt.close()


            ### Save sanity plots of the background intracellular spots that were
                ### Retained/excluded after intensity threhsolding and
                ### Save a complete background pixel intensity dataframe
        
            # Structure subplot for background spot overlay sanity plot
            background_image_number_plotted = background_sanity_check_total * len(tp_dirs)
            bkgnd_row_column_num =  math.ceil(math.sqrt(background_image_number_plotted))
            bkgnd_fig_height_width = bkgnd_row_column_num * 5
            bkgnd_fig, bkgnd_ax = plt.subplots(nrows=bkgnd_row_column_num, ncols=bkgnd_row_column_num, figsize=(bkgnd_fig_height_width, bkgnd_fig_height_width))
            bkgnd_ax = bkgnd_ax.flatten()
            bkgnd_ax_num = 0
            
            # Empty lists for adding filtered data to background pixel dataframe
            background_num_retained = []
            background_yx_retained = []
            background_vals_retained = []
            
            background_num_excluded = []
            background_yx_excluded = []
            background_vals_excluded = []
            
            # Scan through the background pixels dataframe and grab inside spots info for each image
            for i, row in background_pixel_intensity_df.iterrows():
                pos_name = row['Position']
                fix_tp = row['Timepoint']
                spots_yx = row['Inside Spot Coordinates']
                spots_vals = row['Inside Spot Intensities']
                
                yx_under_thr = []
                val_under_thr = []
                yx_over_thr = []
                val_over_thr = []
            
                # Filter spots as over(retained) or under(excluded) the intensity threshold and add them to image-specific lists
                for spot, val in zip(spots_yx, spots_vals):
                    y, x = spot
                    if val >= intensity_threshold:
                        retained_spot = [y, x]
                        yx_over_thr.append(retained_spot)
                        val_over_thr.append(val)
                    elif val < intensity_threshold:
                        excluded_spot = [y, x]
                        yx_under_thr.append(excluded_spot)
                        val_under_thr.append(val)
                
                # Add spot data for the image to corresponding empty lists that will be added to the background pixel dataframe
                retained_spots = np.array(yx_over_thr)
                total_retained = len(retained_spots)
                background_num_retained.append(total_retained)
                background_yx_retained.append(retained_spots)
                background_vals_retained.append(val_over_thr)
                
                excluded_spots = np.array(yx_under_thr)
                total_excluded = len(excluded_spots)
                background_num_excluded.append(total_excluded)
                background_yx_excluded.append(excluded_spots)
                background_vals_excluded.append(val_under_thr)

                # Set up background spot overlay sanity plots
                if pos_name in background_sanity_plot_images:
                    # Define the timepoint directory path
                    pos_name_tp_dir = os.path.join(parent_dir, fix_tp)
    
                    # Find and read the image to overlay spots
                    image_file_dir = os.path.join(pos_name_tp_dir, tp_images_dir_name)
                    image_file_name = [i for i in os.listdir(image_file_dir) if pos_name in i and not i.startswith('.') and not i.endswith('.npy')][0] # Since pos_name is derived from the background dataframe just make it must exist so we can index it here
                    image_path = os.path.join(image_file_dir, image_file_name)
                    image = stack.read_image(image_path)
    
                     # Find and read the cell mask to overlay spots
                    cell_mask_file_dir = os.path.join(pos_name_tp_dir, tp_cyto_masks_dir_name)
                    cell_mask_file_name = [i for i in os.listdir(cell_mask_file_dir) if pos_name in i and not i.startswith('.')][0] # Since pos_name is derived from the background dataframe just make it must exist so we can index it here
                    cell_mask_path = os.path.join(cell_mask_file_dir, cell_mask_file_name)
                    cell_mask = stack.read_image(cell_mask_path)
        
                    # Call the smFISH channel, usually the last channel
                    _, _, _, Cy5 = cv2.split(image)
                
                    # LoG Filter the Cy5 image with the current kernal size
                    Cy5_LoG = stack.log_filter(image=Cy5, sigma=kernal_size)
                    
                    # Overlay cell outlines onto the LoG filtered image
                    outlines = np.zeros(cell_mask.shape, bool)
                        
                    slices = find_objects(cell_mask.astype(int))
                    for i,si in enumerate(slices):
                        if si is not None:
                            sr,sc = si
                            mask = (cell_mask[sr, sc] == (i+1)).astype(np.uint8)
                            contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                            pvc, pvr = np.concatenate(contours[-2], axis=0).squeeze().T            
                            vr, vc = pvr + sr.start, pvc + sc.start 
                            outlines[vr, vc] = 1
                
                    Cy5_LoG_with_outlines = Cy5_LoG.copy()
                
                    Cy5_LoG_with_outlines[outlines] = Cy5_LoG[outlines] + 20000
                    
                    # Plot retained and excluded spots over Cy5 channel with cell outlines 
                    bkgnd_ax[bkgnd_ax_num].imshow(Cy5_LoG_with_outlines, vmin=min_scaling_Cy5, vmax=max_scaling_Cy5, cmap=plt.cm.gray)
                    bkgnd_ax[bkgnd_ax_num].set_title(f'{pos_name}, Cy5\nIntensity-filtered Inside Spot Detection\nSpots Retained: {total_retained}, Cyan & Spots Excluded: {total_excluded}, Magenta')
                    for coordinates in retained_spots:
                        y, x = coordinates
                        spot = plt.Circle((x, y), radius=kernal_size, color='cyan', linewidth=0.1, fill=False)
                        bkgnd_ax[bkgnd_ax_num].add_patch(spot)
                    for coordinates in excluded_spots:
                        y, x = coordinates
                        spot = plt.Circle((x, y), radius=kernal_size, color='magenta', linewidth=0.1, fill=False)
                        bkgnd_ax[bkgnd_ax_num].add_patch(spot)
                    bkgnd_ax_num += 1
                
            plt.tight_layout()
            
            # Save background spot sanity plots
            print(f'Saving {exp_date} {e} {p} background spot detection overlay sanity plot.')
            plotted_background_spots_path = os.path.join(sanity_plots_dir_analysis, f'{exp_date}_{e}_{p}_background_spot_detection_overlays.pdf')
            plt.savefig(plotted_background_spots_path, dpi=300)
            plt.close()
            
            background_pixel_intensity_df['Intensity Threshold'] = intensity_threshold
            background_pixel_intensity_df['Total Retained Spots'] = background_num_retained
            background_pixel_intensity_df['Retained Spot Coordinates'] = background_yx_retained
            background_pixel_intensity_df['Retained Spot Intensities'] = background_vals_retained
            background_pixel_intensity_df['Total Excluded Spots'] = background_num_excluded
            background_pixel_intensity_df['Excluded Spot Coordinates'] = background_yx_excluded
            background_pixel_intensity_df['Excluded Spot Intensities'] = background_vals_excluded
            
            # Save background pixel intensity dataframes
            print(f'Saving {exp_date} {e} {p} background pixel intensity dataframe.\n')
            background_pixel_intensity_path = os.path.join(dataframes_dir_analysis, f'{exp_date}_{e}_{p}_background_pixel_intensities_data.csv')
            background_pixel_intensity_df.to_csv(background_pixel_intensity_path)

            
            ### Analyzing probed images 
                ### Using detection threshold and 
                ### Intensity threshold calculated above
            
            # Empty list for probe pixel data
            probe_pixel_intensity_data = []
            
            # Empty list to save probe single cell data into. I use a modified version of the summerize extraction results code.
            probe_single_cell_data = []
            
            # Empty list to save raw fov data
            fov_data = []

            # Setting up plots for filtered spot detection over Cy5 and GFP
            for tp_dir in tp_dirs: 
                
                tp = tp_dir.split('/')[-1]
                print(f'Spot detection for {exp_date} {e} {tp} {p} .')
                
                # Directories with images/masks/data for the probe to be analyzed
                images_dir = os.path.join(tp_dir, tp_images_dir_name)
                cytoplasmic_masks_dir = os.path.join(tp_dir, tp_cyto_masks_dir_name)
                dataframes_dir = os.path.join(tp_dir, tp_dataframe_dir_name)
                
                # Load the dataframe containing condition information for each image
                conditions_df_name = [d for d in os.listdir(dataframes_dir) if condition_df_identifier in d and not d.startswith('.')][0]
                conditions_df_path = os.path.join(dataframes_dir, conditions_df_name)
                conditions_df = pd.read_csv(conditions_df_path, index_col=0, header=0)

                # Generate a dataframe containing just the rows involved in this experiment
                exp_df = conditions_df[conditions_df['Experiment'] == e] 

                # Genereate list of images included in the probe that are not saturated
                probe_image_names = exp_df[(exp_df['Probe'] == p) & (exp_df['Max Intensity'] != 'SATURATED')]['Position'].tolist()

                # Make a subset of probe image names that will be included in a sanity plot
                # Calcuate the total number of Background images to use detection overlay sanity plot
                probe_sanity_check_total = max_probe_well_number * probe_sanity_number

                # Make a list with a random sample of background images 
                probe_sanity_plot_images = random.sample(probe_image_names, probe_sanity_check_total)
                                         
                print(f'{exp_date} {e} {tp} {p} images plotted in sanity plot:')
                print(f'    {probe_sanity_plot_images}')

                # Set up the sanity plot
                probe_row_num =  len(probe_sanity_plot_images)
                probe_fig_height = probe_row_num * 5
                probe_fig, probe_ax = plt.subplots(nrows=probe_row_num, ncols=3, figsize=(30, probe_fig_height))
                probe_ax = probe_ax.flatten()
                probe_ax_num = 0
                
                # Loop through images in probed image dataset
                for name in probe_image_names:
                    
                    # Find and the image to be analyzed
                    image_file_name = [i for i in os.listdir(images_dir) if name in i and not i.startswith('.') and not i.endswith('.npy')]

                    # Make sure that the name is actually still in the images dataframe and not manually removed for reasons
                    if image_file_name:
                        print(f'Spot Detection of {exp_date} {e} {p} {name}.')
                    
                        # Read the image to be analyzed
                        image_path = os.path.join(images_dir, image_file_name[0])
                        image = stack.read_image(image_path)
                        
                        # Find and read the corresponding cell mask and define total number of cells
                        cell_mask_file_name = [i for i in os.listdir(cytoplasmic_masks_dir) if name in i and not i.startswith('.')][0]
                        cell_mask_path = os.path.join(cytoplasmic_masks_dir, cell_mask_file_name)
                        cell_mask = stack.read_image(cell_mask_path)
                    
                        cell_number = cell_mask.max()
                        
                        # Use the conditions dataframe to retrieve image condition data
                        image_conditions_df = exp_df.loc[exp_df['Position'] == name]
                        image_max_intensity = image_conditions_df['Max Intensity'].values[0]
                        image_condition = image_conditions_df['Condition'].values[0]
                        image_fixation_timepoint = image_conditions_df['Fixation Timepoint'].values[0]
                        image_ligand_addition_timepoint = image_conditions_df['Ligand Addition Timepoint'].values[0]
                        
                        # Call the smFISH channel, usually the last channel, and GFP channel, usually the second channel
                        _, _, _, Cy5 = cv2.split(image) 
                    
                        # LoG Filter the Cy5 image with the current kernal size
                        Cy5_LoG = stack.log_filter(image=Cy5, sigma=kernal_size)
                    
                        # Spot detection 
                        spots, threshold = detection.detect_spots(
                            images=Cy5, 
                            threshold=detection_threshold,
                            return_threshold=True,
                            log_kernel_size=(kernal_size, kernal_size), 
                            minimum_distance=(min_distance, min_distance))
                        total_spot_number = len(spots)
                    
                        # Make new lists with the coordinates of spots over and under intensitiy threshold, as well as the total 
                            # I am not going to bother filtering spots based on whether they are inside or outside cells here
                            # When extracting single-cell data, extracellular spots will be filtered out
                        total_pixel_vals = []
                    
                        yx_under_thr = []
                        vals_under_thr = []
                        yx_over_thr = []
                        vals_over_thr = [] 
                    
                        spots_yx = spots.copy() 
                        
                        for s in range(len(spots_yx)): 
                            y, x = spots_yx[s]
                            val = Cy5_LoG[y, x]
                            total_pixel_vals.append(val)
                            if val >= intensity_threshold:
                                retained_spot = [y, x]
                                yx_over_thr.append(retained_spot)
                                vals_over_thr.append(val)
                            elif val < intensity_threshold:
                                excluded_spot = [y, x]
                                yx_under_thr.append(excluded_spot)
                                vals_under_thr.append(val)
                        
                        retained_spots = np.array(yx_over_thr)
                        total_retained = len(retained_spots)
                        # print(f'    {name} retained spot number: {total_retained}')
                        
                        excluded_spots = np.array(yx_under_thr)
                        total_excluded = len(excluded_spots)
                        
                        # Decompose function only works on images that actually haves spots detected, which may not always be the case
                        if total_retained > 0:
                            spots_in_image = 1
                            
                            # Decompose spots
                            spots_decomposed, dense_regions, reference_spot = detection.decompose_dense(
                                image=Cy5, 
                                spots=retained_spots,
                                voxel_size=(voxel_size, voxel_size),
                                spot_radius=(spot_radius, spot_radius),
                                kernel_size=(kernal_size, kernal_size),
                                alpha=alpha,
                                beta=beta,
                                gamma=gamma) 
                            spots_decomp_number = len(spots_decomposed)
                            # print(f'    {name} decomposed number: {spots_decomp_number}')
                        
                            # Save pixel data of the image
                            data = {'Experiment Number': exp_date, 
                                    'Timepoint': tp, 
                                    'Experiment': e,
                                    'Probe': p,
                                    'Position': name, 
                                    'Cell Number': cell_number,
                                    'Detection Threshold': threshold, 
                                    'Total Spot Number': total_spot_number,
                                    'Total Spot Coordinates': spots,
                                    'Total Spot Intensities': total_pixel_vals,
                                    'Intensity Threshold': intensity_threshold,
                                    'Total Retained Spots': total_retained, 
                                    'Retained Spot Coordinates': retained_spots,
                                    'Retained Spot Intensities': vals_over_thr, 
                                    'Total Excluded Spots': total_excluded,
                                    'Excluded Spot Coordinates': excluded_spots, 
                                    'Excluded Spot Intensities': vals_under_thr, 
                                    'Total Spots Post Decomp': spots_decomp_number, 
                                    'Spot Post Decompose Coordinates': spots_decomposed} 
                            probe_pixel_intensity_data.append(data)

                        else:
                            spots_decomposed = None    # If set to None, extract_cell returns an empty dataframe so there will be no key rna_coord
                            spots_in_image = 0         # This is used as checkpoint below so that rna_coord is called only when rna_coord is there
                            reference_spot = 0 
                            rna_coordiantes = np.nan   
                            rna_number = np.nan
                            expression_class = 0       
                    
                            # Save pixel data of the image
                            data = {'Experiment Number': exp_date, 
                                    'Timepoint': tp, 
                                    'Experiment': e,
                                    'Probe': p,
                                    'Position': name, 
                                    'Cell Number': cell_number,
                                    'Detection Threshold': threshold, 
                                    'Total Spot Number': total_spot_number,
                                    'Total Spot Coordinates': spots,
                                    'Total Spot Intensities': total_pixel_vals,
                                    'Intensity Threshold': intensity_threshold,
                                    'Total Retained Spots': total_retained, 
                                    'Retained Spot Coordinates': retained_spots,
                                    'Retained Spot Intensities': vals_over_thr, 
                                    'Total Excluded Spots': total_excluded,
                                    'Excluded Spot Coordinates': excluded_spots, 
                                    'Excluded Spot Intensities': vals_under_thr, 
                                    'Total Spots Post Decomp': np.nan, 
                                    'Spot Post Decompose Coordinates': np.nan} 
                            probe_pixel_intensity_data.append(data)      

                        # Extract single-cell data and append data to fov dataframe
                        fov_results = multistack.extract_cell(
                            cell_label=cell_mask, 
                            ndim=2,
                            rna_coord=spots_decomposed,
                            image=Cy5, 
                            check_nuc_in_cell=check_nucleus) 
                        number_of_cells = (len(fov_results))
                        print(f'    Number of cells identified in {name}: {number_of_cells}\n')
                        fov_data.append(fov_results)
                        
                        # Save image fov results in case we want to manipuate the raw data without having to run analysis again
                        image_fov_df = pd.DataFrame(fov_results)
                        image_fov_path = os.path.join(extraction_dir_analysis, f'{exp_date}_{e}_{p}_{name}_fov_results.csv')
                        image_fov_df.to_csv(image_fov_path)
                    
                        # Grab regionprops features from the Cy5 channel
                        Cy5_LoG_props = regionprops(cell_mask, Cy5_LoG, extra_properties=[total_intensity,])
                    
                        # Compile single-cell data in a summary table     
                        for cell_results in fov_results:
                    
                            # Get cell label
                            cell_label = cell_results['cell_id']
                            # print(cell_label)
                        
                            # Get cell area
                            mask = cell_results["cell_mask"]
                            area = int(mask.sum())
                    
                            # Get rna coordinates and total number of rna in the cell
                            if spots_in_image != 0:
                                rna_coord = cell_results["rna_coord"]
                                rna_num = len(rna_coord)
                                
                                if rna_num == 0:
                                    rna_coordiantes = np.nan
                                    rna_number = np.nan
                                    expression_class = 0
                                else:
                                    rna_coordiantes = rna_coord
                                    rna_number = rna_num
                                    expression_class = 1
                            
                            for prop in Cy5_LoG_props:
                                if prop.label == cell_label:
                                    mean = prop.intensity_mean
                                    total = prop.total_intensity
                    
                                    cell_data = {'Experiment Number': exp_date, 
                                                 'Timepoint': tp, 
                                                 'Experiment': e,
                                                 'Probe': p,
                                                 'Position': name, 
                                                 'Image Max Intensity': image_max_intensity, 
                                                 'Condition': image_condition, 
                                                 'Fixation Timepoint': image_fixation_timepoint, 
                                                 'Ligand Addition Timepoint': image_ligand_addition_timepoint,
                                                 'Label': cell_label, 
                                                 'Cell Mean Intensity': mean, 
                                                 'Cell Total Intensity': total,
                                                 'Cell Boundries': cell_results['cell_coord'], 
                                                 'Cell Area': area, 
                                                 'Expression Class': expression_class,
                                                 'Spot Coordinates': rna_coordiantes, 
                                                 'Spot Number': rna_number}
                            
                            # Find and read the dataframe with infection classifications then isolate data for the image being analyzed
                            if e in infected_exps:
                                probe_infection_class_file_name = [d for d in os.listdir(dataframes_dir) if infection_classification_df_identifier in d and not d.startswith('.')][0]
                                probe_infection_class_path = os.path.join(dataframes_dir, probe_infection_class_file_name)
                                probe_infection_class_df = pd.read_csv(probe_infection_class_path, index_col=0, header=0)
                        
                                image_infection_class_df = probe_infection_class_df.loc[probe_infection_class_df['Position'] == name]
                        
                                # Add infection classification to each cell label
                                cell_infection_data = image_infection_class_df.loc[(image_infection_class_df['Position'] == name) & (image_infection_class_df['Label'] == cell_label)]
                                cell_data['Infection Class'] = cell_infection_data['Infection Class'].values[0]
                                cell_data['# of Bacterial Spots'] = cell_infection_data['# of Bacterial Spots'].values[0]
                                cell_data['Total Bacterial Area'] = cell_infection_data['Total Bacterial Area'].values[0]
                                cell_data['Total Bacterial Intensity'] = cell_infection_data['Total Bacterial Intensity'].values[0]
                                cell_data['Mean Bacterial Intensity'] = cell_infection_data['Mean Bacterial Intensity'].values[0]
                                cell_data['Median Bacterial Intensity'] = cell_infection_data['Median Bacterial Intensity'].values[0]
                                cell_data['Total Bacterial Area Convex'] = cell_infection_data['Total Bacterial Area Convex'].values[0]
                                cell_data['Total Bacterial Perimeter'] = cell_infection_data['Total Bacterial Perimeter'].values[0]
                                cell_data['Total Bacterial Solidity'] = cell_infection_data['Total Bacterial Solidity'].values[0]
                                cell_data['Un/L/M/H Level'] = cell_infection_data['Un/L/M/H Level'].values[0]
                                cell_data['Un/L/H Level'] = cell_infection_data['Un/L/H Level'].values[0]
                                cell_data['Replication'] = cell_infection_data['Replication'].values[0]
                           
                            # Add cell data to single cell dataframe
                            probe_single_cell_data.append(cell_data)
                              
                        # Plot a subset of images in a sanity plots of detection and a reference spot
                        if name in probe_sanity_plot_images:

                            # Overlay cell outlines onto the LoG filtered image
                            outlines = np.zeros(cell_mask.shape, bool)
                                
                            slices = find_objects(cell_mask.astype(int))
                            for i,si in enumerate(slices):
                                if si is not None:
                                    sr,sc = si
                                    mask = (cell_mask[sr, sc] == (i+1)).astype(np.uint8)
                                    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                                    pvc, pvr = np.concatenate(contours[-2], axis=0).squeeze().T            
                                    vr, vc = pvr + sr.start, pvc + sc.start 
                                    outlines[vr, vc] = 1
                        
                            Cy5_LoG_with_outlines = Cy5_LoG.copy()
                        
                            Cy5_LoG_with_outlines[outlines] = Cy5_LoG[outlines] + 20000
                    
                            # Plot retained and excluded spots over Cy5 channel with cell outlines
                            probe_ax[probe_ax_num].imshow(Cy5_LoG_with_outlines, vmin=min_scaling_Cy5, vmax=max_scaling_Cy5, cmap=plt.cm.gray)
                            probe_ax[probe_ax_num].set_title(f'{name}: {image_condition}, Cy5\nIntensity-filtered Inside Spot Detection\nSpots Retained: {total_retained}, Cyan & Spots Excluded: {total_excluded}, Magenta')
                            for coordinates in retained_spots:
                                y, x = coordinates
                                spot = plt.Circle((x, y), radius=kernal_size, color='cyan', linewidth=0.1, fill=False)
                                probe_ax[probe_ax_num].add_patch(spot)
                            for coordinates in excluded_spots:
                                y, x = coordinates
                                spot = plt.Circle((x, y), radius=kernal_size, color='magenta', linewidth=0.1, fill=False)
                                probe_ax[probe_ax_num].add_patch(spot)
                            probe_ax_num += 1
                    
                            # If decomposition ran, plot decomposed spots over Cy5
                            if spots_decomposed is not None:
                                if len(spots_decomposed) > total_retained:  # Note sure I need this line. I remember starting with the if referene_spot.ndim line and still getting an error sometimes. 
                                    if reference_spot.ndim == 2:    
                                        spots_decomposed_yx = spots_decomposed.copy()
                                        probe_ax[probe_ax_num].imshow(Cy5_LoG_with_outlines, vmin=min_scaling_Cy5, vmax=max_scaling_Cy5, cmap=plt.cm.gray)
                                        probe_ax[probe_ax_num].set_title(f'{name}: {image_condition}, Cy5\nSpots Post-Decompostion: {spots_decomp_number}, Cyan')
                                        for s in range(len(spots_decomposed_yx)):
                                            y, x = spots_decomposed_yx[s]
                                            spot = plt.Circle((x, y), radius=kernal_size, color='cyan', linewidth=0.1, fill=False)
                                            probe_ax[probe_ax_num].add_patch(spot)
                                        probe_ax_num += 1
                                    
                                        # Plot reference spot; have to break down the plot reference spot function so it can be incorporated into a subplot
                                        reference_spot = stack.rescale(reference_spot, channel_to_stretch=0)
                                        probe_ax[probe_ax_num].set_title(f'{name} Reference Spot')
                                        probe_ax[probe_ax_num].imshow(reference_spot)
                                        probe_ax_num += 1
                            else:
                                probe_ax[probe_ax_num].set_title(f'{name} {image_condition} had no spots to decompose')
                                probe_ax_num += 1
                                probe_ax[probe_ax_num].set_title(f'{name} {image_condition} has no reference spot available')
                                probe_ax_num += 1
                        
                # Save probe spot detection, decomposed spots, and referense spot sanity plots
                plt.tight_layout()
                print(f'Saving {exp_date} {e} {p} sanity plots.')
                plotted_probe_spots_path = os.path.join(sanity_plots_dir_analysis, f'{exp_date}_{e}_{tp}_{p}_spot_detection_overlays.pdf')
                plt.savefig(plotted_probe_spots_path, dpi=300)
                plt.close()
                
            # Save pixle intensity data from the full probe image dataset
            probe_pixel_intensity_df = pd.DataFrame(probe_pixel_intensity_data)
            print(f'Saving {exp_date} {e} {p} pixel intensity dataframe.')
            probe_pixel_intensity_path = os.path.join(dataframes_dir_analysis, f'{exp_date}_{e}_{p}_pixel_intensities_data.csv')
            probe_pixel_intensity_df.to_csv(probe_pixel_intensity_path)
            # probe_pixel_intensity_df
            
            # Save single cell data from full probe image dataset
            probe_single_cell_df = pd.DataFrame(probe_single_cell_data)
            print(f'Saving {exp_date} {e} {p} single cell dataframe.')
            probe_single_cell_path = os.path.join(spots_dir_analysis, f'{exp_date}_{e}_{p}_single_cell_data.csv')
            probe_single_cell_df.to_csv(probe_single_cell_path)
            # probe_single_cell_df
            
            # Save compiled fov results in case we want to manipuate the raw data without having to run analysis again; ex: adjusting infection score
            fov_df = pd.DataFrame(fov_data)
            print(f'Saving {exp_date} {e} {p} image set fov dataframe.\n')
            fov_path = os.path.join(extraction_dir_analysis, f'{exp_date}_{e}_{p}_fov_results.csv')
            fov_df.to_csv(fov_path)
                
