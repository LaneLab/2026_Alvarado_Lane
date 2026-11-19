import os
import numpy as np
import skimage.io as io


input_directory = '/Volumes/microscope/scope1/datadrive_G/users/GA/2025/20250724_smFISH_iNOS_LPSOnly/smFISH_tiffs/24hr/'

output_directory = '/Volumes/salmonella/users/gloria/20250724_smFISH_iNOS_LPSOnly/smFISH_Data/24hr/Images/'

date = '20250724'

timepoint = '24hr'

run_number = 'rep1'

channels = ['CFP', 'YFP', 'DAPI', 'Cy5']

crop = True

pixels_to_cut = 10

newsize = 1024 - pixels_to_cut

folders = [f for f in os.listdir(input_directory) if os.path.isdir(os.path.join(input_directory, f))]

for folder in folders:
    print(folder)
    pos_number = folder.split('s')[1]

    pos_number_number = int(pos_number)
        
    if pos_number_number > 0:

        folder_path = os.path.join(input_directory, folder)

        pos_images = [i for i in os.listdir(folder_path)]

        # Initialize an array to store the MIPs for each channel
        mip_stack = np.zeros((1024, 1024, 4), dtype=np.uint16)

        # Loop through each channel
        for i, channel in enumerate(channels):
            # Initialize an array to store the MIP for the current channel
            channel_mip = np.zeros((1024, 1024), dtype=np.uint16)

            # Loop through each z-slice
            for z_slice in range(11):
                # Read the TIFF image for the current channel and z-slice
                z_num = z_slice + 1
                z_number = '{:02d}'.format(z_num)
                image_path = os.path.join(folder_path, f'{timepoint}_{channel}_XY{pos_number}_Z{z_number}.tif')
                image = io.imread(image_path)

                # Compute the maximum intensity projection along the z-axis for the current channel and z-slice
                channel_mip = np.maximum(channel_mip, image)

            # Store the MIP for the current channel in the mip_stack array
            mip_stack[:, :, i] = channel_mip

        merge_name = f'{date}_{folder}_{run_number}.tif'
        merge_path = os.path.join(output_directory, merge_name)

        # Crop the stack if set to true and save
        if crop == True:
            cropped_stack = mip_stack[pixels_to_cut:1024, :, :]   
            io.imsave(merge_path, cropped_stack, check_contrast=False)
       
       # Skip the cropping if set to false and just save
        elif crop == False:
            io.imsave(merge_path, mip_stack, check_contrast=False)
