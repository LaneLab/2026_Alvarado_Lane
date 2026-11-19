#!/usr/bin/env python
# coding: utf-8

# # Nuclei Filtering
# 
# This code is for filtering nuclear masks and cytorings that may be duplicated or part of cytoplasmic masks on the edge. Cellpose mask processing will filter out cytoplasmic masks that are on the boarder but nuclear masks will still be retained if nucleus is fully in the fov even if the cytoplasm is not. This is made with immunofluorescence analysis in mind but can be used for anything else.
# 
# I originally had this step tied to the cellpose mask processing code but realized that nuclei should be filtered out after the creation of the cytoplasm rings so that buffers can be retained. Otherwise, a cytoplasm ring has the potential of going into a seperate nucleus that has had its mask removed.
# 
# 
# Updates in v2:
# Added an erosion step for nuclei. I could erode right after the cellpose segmentation, however, I would then need to run this set of code on both the original nuclear masks file and the eroded nuclear masks file based on the original nuclear masks file. Instead here, I will run this code on just the original nuclear masks file and then use the nuclear masks output for makeing an eroded nuclear masks file.
# 
# Updates in v3:
# Added an if statement for instances where cytorings are not used. For example, for TNF IF, I plan on using the full 

import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import skimage.io as io
from skimage.measure import regionprops
from scipy.ndimage import binary_erosion

# From anika
def erode_labels(label_image, structure=None):
    """Erodes the outermost pixels of all labeled objects in the image.

    Args:
        label_image (numpy.ndarray): The labeled image.
        structure (numpy.ndarray): The structuring element to use for erosion. 
                                    If None, a 3x3 cross-shaped structuring element is used.

    Returns:
        numpy.ndarray: The eroded label image.
    """
    # Default structuring element
    if structure is None:
        structure = np.array([[0, 1, 0],
                              [1, 1, 1],
                              [0, 1, 0]])

    # Make an empty array to saved erroded data in
    eroded_image = np.zeros_like(label_image)

    for label in np.unique(label_image):
        if label == 0:  # Skip the background
            continue

        mask = label_image == label
        eroded_mask = binary_erosion(mask, structure)
        eroded_image[eroded_mask] = label

    return eroded_image


############## Data structure parameters that you need to input

# The parent directory containing subdirecteries for each data set containing masks
parent_dir = ''

# Some IF does not use cytorings, like TNF where I will use the full cell mask
rings = True  # Set to True or False if you have rings. 

cytoplasmic_masks = True

# Names of directories for various files needed in timepoint directories
images_dir_name = 'Images'
cytoplasmic_masks_dir_name = 'Masks_Cytoplasmic' # This line is independent from cytoplasmic_masks = False
nuclear_masks_dir_name = 'Masks_Nuclear'
cytoplasmic_ring_dir_name = 'Masks_Cytoplasmic_Ring' # This line is independent from rings = False
sanity_plots_dir_name = 'Sanity_Plots'

cytoplasmic_masks_filtered_dir_name = 'Masks_Cytoplasmic_Filtered' # This line is independent from cytoplasmic_masks = False
nuclear_masks_filtered_dir_name = 'Masks_Nuclear_Filtered' # This line is independent from cytoplasmic_masks = False
cytoplasmic_ring_filtered_dir_name = 'Masks_Cytoplasmic_Ring_Filtered' # This line is independent from rings = False
nuclear_masks_erroded_dir_name = 'Masks_Nuclear_Filtered_Eroded'

# Date of experiement, generally the date on the NAS
experiment_date = ''


############## Filter nuclear masks for each dataset

data_directories = [d for d in os.listdir(parent_dir) if os.path.isdir(os.path.join(parent_dir, d)) and not d.startswith('.')]

# Loop through individual timepoints
for directory in data_directories:

    print(f'Working on data in: {directory}.')
    
    # Define the subdirectories for the current dataset
    images_dir = os.path.join(parent_dir, directory, images_dir_name)
    nuclear_masks_dir = os.path.join(parent_dir, directory, nuclear_masks_dir_name)
    sanity_plots_dir = os.path.join(parent_dir, directory, sanity_plots_dir_name)
    
    nuclear_masks_eroded_dir = os.path.join(parent_dir, directory, nuclear_masks_erroded_dir_name)
    
    if rings == True: 
        cytoplasmic_ring_dir = os.path.join(parent_dir, directory, cytoplasmic_ring_dir_name)
        cytoplasmic_ring_filtered_dir = os.path.join(parent_dir, directory, cytoplasmic_ring_filtered_dir_name)

    if cytoplasmic_masks == True:
        cytoplasmic_masks_dir = os.path.join(parent_dir, directory, cytoplasmic_masks_dir_name)
        cytoplasmic_masks_filtered_dir = os.path.join(parent_dir, directory, cytoplasmic_masks_filtered_dir_name)
        nuclear_masks_filtered_dir = os.path.join(parent_dir, directory, nuclear_masks_filtered_dir_name)

    
    # Make list of position names to find corresponding files in each directory
    image_names = []
    image_files = [f for f in os.listdir(images_dir) if '.tif' in f and not f.startswith('.')]
    for file in image_files:
        image_name = file.split('_')[1]
        image_names.append(image_name)

    # Loop through the directories to find cooresponding files for each image name
    for name in image_names:
        
        print(f'    {name}')

        if cytoplasmic_masks == False:
            # Define and read the nuclear mask of the current image
            nuclear_mask_name = [f for f in os.listdir(nuclear_masks_dir) if name in f and not f.startswith('.')][0]
            nuclear_mask_path = os.path.join(nuclear_masks_dir, nuclear_mask_name)
            nuclear = io.imread(nuclear_mask_path)

            # Erode the nuclei and save in its own folder
            eroded_nuclear = erode_labels(nuclear)
            eroded_nuclear_path = os.path.join(nuclear_masks_eroded_dir, f'{experiment_date}_{name}_nuclear_filtered_eroded.tif')
            io.imsave(eroded_nuclear_path, eroded_nuclear, check_contrast=False)


        elif cytoplasmic_masks == True:
            # Define and read the cytoplasmic mask of the current image
            cytoplasmic_mask_name = [f for f in os.listdir(cytoplasmic_masks_dir) if name in f and not f.startswith('.')][0]
            cytoplasmic_mask_path = os.path.join(cytoplasmic_masks_dir, cytoplasmic_mask_name)
            cytoplasmic = io.imread(cytoplasmic_mask_path)

            cell_number = cytoplasmic.max()
            
            # Check to make sure the cytoplasmic mask is not empty. If not empty grab nuclear props
            if cell_number > 0:

                # Define and read the nuclear mask of the current image
                nuclear_mask_name = [f for f in os.listdir(nuclear_masks_dir) if name in f and not f.startswith('.')][0]
                nuclear_mask_path = os.path.join(nuclear_masks_dir, nuclear_mask_name)
                nuclear = io.imread(nuclear_mask_path)
                
                if rings == True:
                    # Define and read the cytoplasmic ring of the current image
                    cytoplasmic_ring_name = [f for f in os.listdir(cytoplasmic_ring_dir) if name in f and not f.startswith('.')][0]
                    cytoplasmic_ring_path = os.path.join(cytoplasmic_ring_dir, cytoplasmic_ring_name)
                    cytoring = io.imread(cytoplasmic_ring_path)
                
                # Pull the properties associated with the nuclear mask
                nuclear_props = regionprops(nuclear)

                # Define empty list to store all the labels from the cytoplasm and nucleus
                labels_data = []

                # Use nuclei centroids to find the cytoplamsic and nuclear labels at those spots
                    # This will include nuclei that do not have a mask at all or that share a mask
                for prop in nuclear_props:
                    centroid = tuple(round(val) for val in prop.centroid)
                    area = prop.area
                    y = int(centroid[0])
                    x = int(centroid[1])
                    cytoplasm_label = cytoplasmic[y,x]
                    nucleus_label = prop.label

                    # Add data to labels data list
                    labels = {'Image': name,
                            'Cytoplasmic Label': cytoplasm_label,
                            'Nuclear Label': nucleus_label, 
                            'Nuclear Centroid (y,x)': centroid, 
                            'Nuclear Area': area}
                    labels_data.append(labels) 

                # Turn all labels data into a dataframe
                original_labels_data_df = pd.DataFrame(labels_data)  

                # Loop through the cytoplasmic labels, if any, to idenitify masks without nuclei, 
                    # Sometimes some sneak by even after double checking, we they'll get removed in this loop
                if len(original_labels_data_df) != 0:

                    # Make an empty np.array to add the cytoplasmic labels only of masks that contain a nucleus and copy original
                    new_cytoplasmic = np.zeros(cytoplasmic.shape, dtype=np.int32)
                    cytoplasmic_copy = cytoplasmic.copy()

                    # Make a list of the unique cell labels in the dataframe, i.e. all cell labels with at least one nucleus
                    existing_cytoplasmic_labels = set(original_labels_data_df['Cytoplasmic Label'])

                    # Define the properties of the cytoplasmic masks
                    cytoplasmic_props = regionprops(cytoplasmic)

                    # Loop through all cytoplasmic masks and pull their labels
                    for prop in cytoplasmic_props:
                        mask_label = prop.label

                        # Identify any mask labels missing in the dataframe, i.e. they are missing a nucleus
                        if mask_label not in existing_cytoplasmic_labels:

                            # Remove the cell mask from the cytoplamic mask file by setting it to 0, i.e. background
                            new_cytoplasmic[cytoplasmic_copy == mask_label] = 0

                        # If the mask does have a nucleus, add it back into the new cytoplasmic mask
                        else:
                            new_cytoplasmic[cytoplasmic_copy == mask_label] = mask_label

                    # Save the new cytoplasmic mask with anucleated masks removed
                    new_cytoplasmic_path = os.path.join(cytoplasmic_masks_filtered_dir, f'{experiment_date}_{name}_cytoplasm_filtered.tif')
                    io.imsave(new_cytoplasmic_path, new_cytoplasmic, check_contrast=False)

                    # Now that we have a filtered cytoplasmic mask, match nuclei and cytoplasm rings to their cell
                        # Make an empty np.array to add the new nuclear labels to
                    new_nuclear = np.zeros(nuclear.shape, dtype=np.int32)
                    nuclear_copy = nuclear.copy()
                    
                    if rings == True:
                        new_cytoring = np.zeros(cytoring.shape, dtype=np.int32)
                        cytoring_copy = cytoring.copy()

                    # Filter out nuclei from cells that are multinucleated, keeping only the nucleus with the largest area
                        # I'm keeping the largest because sometimes a small nuclear reminant is present from phagocytosed cells
                        # When healthy looking cells have more than one nuclei, usually two, they appear similar in size
                    filtered_labels_data_df = original_labels_data_df.loc[original_labels_data_df.groupby('Cytoplasmic Label')['Nuclear Area'].idxmax()]

                    # Iterate through the rows in filtered_labels_data_df and pull linked cytoplasmic and nuclear labels
                    for index, row in filtered_labels_data_df.iterrows():
                        original_nuclear_label = row['Nuclear Label']
                        new_nuclear_label = row['Cytoplasmic Label']

                        # Make the new nuclear mask with labels corresponding to their cytoplasmic labels
                        new_nuclear[nuclear_copy == original_nuclear_label] = new_nuclear_label
                        
                        if rings == True:
                            # Make new cytoplasm rings with labels corresponding to their cytoplasmic labels
                                # These labels will match the nuclear mask labels since they were used for making them
                            new_cytoring[cytoring_copy == original_nuclear_label] = new_nuclear_label

                    # Save the relabeled nuclear mask
                    new_nuclear_path = os.path.join(nuclear_masks_filtered_dir, f'{experiment_date}_{name}_nuclear_filtered.tif')
                    io.imsave(new_nuclear_path, new_nuclear, check_contrast=False) 
                    
                    if rings == True:
                        # Save the relabeled cytoplasm rings
                        new_cytoring_path = os.path.join(cytoplasmic_ring_filtered_dir, f'{experiment_date}_{name}_cytoring_filtered.tif')
                        io.imsave(new_cytoring_path, new_cytoring, check_contrast=False) 

                    # Erode the nuclei and save in its own folder
                    eroded_new_nuclear = erode_labels(new_nuclear)
                    eroded_new_nuclear_path = os.path.join(nuclear_masks_eroded_dir, f'{experiment_date}_{name}_nuclear_filtered_eroded.tif')
                    io.imsave(eroded_new_nuclear_path, eroded_new_nuclear, check_contrast=False)

                    # Overlay the labels on the new nuclear mask and saving plots as a sanity check 
                    fig, ax = plt.subplots(3, 2, figsize=(15, 10))
                    ax = ax.flatten()

                    # Original Cytoplasmic Mask
                    ax[0].imshow(cytoplasmic, cmap=plt.cm.nipy_spectral)
                    ax[0].set_title(f'Original {name} Cytoplasmic Mask')
                    for prop in cytoplasmic_props:
                        y, x = prop.centroid
                        ax[0].text(x, y, prop.label, color='w', ha='left', va='top', fontsize=10)

                    # New Cytoplasmic Mask
                    new_cyto_props = regionprops(new_cytoplasmic)
                    ax[1].imshow(new_cytoplasmic, cmap=plt.cm.nipy_spectral)
                    ax[1].set_title(f'New {name} Cytoplasmic Mask')
                    for prop in new_cyto_props:
                        y, x = prop.centroid
                        ax[1].text(x, y, prop.label, color='w', ha='left', va='top', fontsize=10)

                    # New Nuclear Mask
                    new_nuc_props = regionprops(new_nuclear)
                    ax[2].imshow(new_nuclear, cmap=plt.cm.nipy_spectral)
                    ax[2].set_title(f'New {name} Nuclear Mask')
                    for prop in new_nuc_props:
                        y, x = prop.centroid
                        ax[2].text(x, y, prop.label, color='w', ha='left', va='top', fontsize=10)
                    
                    if rings == True:
                        # New Cytoplasm Rings 
                        new_cytoring_props = regionprops(new_cytoring)
                        ax[3].imshow(new_cytoring, cmap=plt.cm.nipy_spectral)
                        ax[3].set_title(f'New {name} Cytoplasm Rings')
                        for prop in new_nuc_props:
                            y, x = prop.centroid
                            ax[3].text(x, y, prop.label, color='w', ha='left', va='top', fontsize=10)
                    else: 
                        ax[3].set_title(f'Did not provide Cytoplasm Rings')
                        
                    # Eroded Nuclear Masks based on New Nuclear Mask
                    eroded_new_nuc_props = regionprops(eroded_new_nuclear)
                    ax[4].imshow(eroded_new_nuclear, cmap=plt.cm.nipy_spectral)
                    ax[4].set_title(f'New {name} Nuclear Mask Eroded')
                    for prop in eroded_new_nuc_props:
                        y, x = prop.centroid
                        ax[4].text(x, y, prop.label, color='w', ha='left', va='top', fontsize=10)    
                    

                    # Save the overlay plots 
                    fig.tight_layout()
                    relabeled_masks_path = os.path.join(sanity_plots_dir, f'Filtered_and_relabeled_{name}_masks.pdf')
                    plt.savefig(relabeled_masks_path, dpi=300) # Nature asks for 300-600

                    plt.close(fig)

                # If there are no masks at all to account for stll make the empty masks
                elif len(original_labels_data_df) == 0:

                    
                    # Make an empty np.array to add the cytoplasmic labels only of masks that contain a nucleus and copy original
                    new_cytoplasmic = np.zeros(cytoplasmic.shape, dtype=np.int32)
                    new_cytoplasmic_path = os.path.join(cytoplasmic_masks_filtered_dir, f'{experiment_date}_{name}_cytoplasm_filtered.tif')
                    io.imsave(new_cytoplasmic_path, new_cytoplasmic, check_contrast=False)
                    
                    new_nuclear = np.zeros(nuclear.shape, dtype=np.int32)
                    new_nuclear_path = os.path.join(nuclear_masks_filtered_dir, f'{experiment_date}_{name}_nuclear_filtered.tif')
                    io.imsave(new_nuclear_path, new_nuclear, check_contrast=False) 
                    
                    if rings == True:
                        new_cytoring = np.zeros(cytoring.shape, dtype=np.int32)
                        new_cytoring_path = os.path.join(cytoplasmic_ring_filtered_dir, f'{experiment_date}_{name}_cytoring_filtered.tif')
                        io.imsave(new_cytoring_path, new_cytoring, check_contrast=False)

            else:
                print(f'        {name} is empty.')

                # Make an empty np.array to add the cytoplasmic labels only of masks that contain a nucleus and copy original
                new_cytoplasmic = np.zeros(cytoplasmic.shape, dtype=np.int32)
                new_cytoplasmic_path = os.path.join(cytoplasmic_masks_filtered_dir, f'{experiment_date}_{name}_cytoplasm_filtered.tif')
                io.imsave(new_cytoplasmic_path, new_cytoplasmic, check_contrast=False)

                new_nuclear = np.zeros(nuclear.shape, dtype=np.int32)
                new_nuclear_path = os.path.join(nuclear_masks_filtered_dir, f'{experiment_date}_{name}_nuclear_filtered.tif')
                io.imsave(new_nuclear_path, new_nuclear, check_contrast=False) 

                if rings == True:
                    new_cytoring = np.zeros(cytoring.shape, dtype=np.int32)
                    new_cytoring_path = os.path.join(cytoplasmic_ring_filtered_dir, f'{experiment_date}_{name}_cytoring_filtered.tif')
                    io.imsave(new_cytoring_path, new_cytoring, check_contrast=False)

    print(f'    Finished {directory}.\n')


