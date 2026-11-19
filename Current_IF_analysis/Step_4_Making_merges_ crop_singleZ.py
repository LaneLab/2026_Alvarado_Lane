import os
import numpy as np
import skimage.io as io


input_directory = '/Volumes/microscope/scope1/datadrive_F/users/GA/20240613_IF_p65_run2/IF_tiffs/2hr/'

output_directory = '/Volumes/salmonella/users/gloria/20240613_IF_p65_run2/IF/2hr/SegFiles/'

date = '20240613'

nd2_file_name = '2hr_run2'

channels = ['YFP', 'DAPI', 'Cy5']  # This needs to be 3 or 4 channels, does not work with 2, see skimage.io.imsave documentation

crop = True

pixels_to_cut = 10

newsize = 1024 - pixels_to_cut


# Make list of all the position folders
pos_folders = [f for f in os.listdir(input_directory) if os.path.isdir(os.path.join(input_directory, f))]

# Loop though all the position folders
for position in pos_folders:

    # Print the position current folder being merged
    print(position)

    # Grab the position folder number, this is a string
    pos_number = position.split('s')[1]

    # Convert the position number string to an integer
    pos_number_number = int(pos_number)

    # Pick a position starting point for where to start making merges, usually 0 so all are merged  
    if pos_number_number > 0:   # This is so that you can retart this code in the middle of possitions if it stopped

        # Define the path to the position folder
        position_folder_path = os.path.join(input_directory, position)

        # Make a list of the images in the position folder
        pos_images = [i for i in os.listdir(position_folder_path)]

        # Define the new name for the merged image
        stack_name = f'{date}_{position}_{nd2_file_name}.tif'

        # Define the save path for the merged image
        stack_path = os.path.join(output_directory, stack_name)

        # Initialize an array to store the image for each channel
        stack = np.zeros((1024, 1024, len(channels)), dtype=np.uint16)

        # Loop through each channel
        for i, channel in enumerate(channels):

             # Read the TIFF image for the current channel
            image_path = os.path.join(position_folder_path, f'{nd2_file_name}_{channel}_XY{pos_number}.tif')
            image = io.imread(image_path)

            # Store the image for the current channel in the stack array
            stack[:, :, i] = image

        # Crop the stack if set to true and save
        if crop == True:
            cropped_stack = stack[pixels_to_cut:1024, :, :]   
            io.imsave(stack_path, cropped_stack, check_contrast=False)
       
       # Skip the cropping if set to false and just save
        elif crop == False:
            io.imsave(stack_path, stack, check_contrast=False)
