import os
import numpy as np
import skimage.io as io

# For sanity, I merge the bacterial channel files into a max intensity projection that can be used for background subtracted.

input_directory = ''

output_directory = ''

date = ''

timepoint = ''

run_number = ''

channel = 'CFP'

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

        channel_mip = np.zeros((1024, 1024), dtype=np.uint16)

        # Loop through each z-slice
        for z_slice in range(11):
            # Read the TIFF image for the current channel and z-slice
            z_num = z_slice + 1
            z_number = '{:02d}'.format(z_num)
            image_path = os.path.join(folder_path, f'{timepoint}_{channel}_XY{pos_number}_Z{z_number}.tif')
            # print(image_path)
            image = io.imread(image_path)

        # Compute the maximum intensity projection along the z-axis for the current channel and z-slice
        channel_mip = np.maximum(channel_mip, image)

        name = f'{date}_{folder}_{run_number}.tiff'
        path = os.path.join(output_directory, name)

        # Crop the stack if set to true and save
        if crop == True:
            cropped_image = channel_mip[pixels_to_cut:1024, :]   
            if cropped_image.shape[0] == newsize:
                io.imsave(path, cropped_image, check_contrast=False)
            else:
                print(f'Shape is wrong: {cropped_image.shape}')
    
        # Skip the cropping if set to false and just save
        elif crop == False:
            io.imsave(path, channel_mip, check_contrast=False)
