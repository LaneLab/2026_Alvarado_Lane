#!/usr/bin/env python
# coding: utf-8

# # Merging DataFrames
# I have simplifed my code so that all the different data can tbe independently saved and then merged at the end. So for example, 
# I'll have a conditions dataframe with each position and the condition information, an infection classification dataframe with each 
# cell classified as infected or not, and an immunofluorescence dataframe where the regionprops values will be saved for each cell.

import pandas as pd
import os


# # The next cell is an example from Keara

# # Example dataframe 1: conditions dataframe
# df1_dict = {'Date': [20240819, 20240819, 20240819, 20240819],
#             'Probe': ['p65', 'p65', 'pSTAT6', 'pSTAT6'],
#             'Position': [1, 2, 3, 4],
#             'Condition': ['unstimulated', 'Salmonella', 'unstimulated', 'Salmonella'],
#             'Timepoint': [10, 10, 10, 10],
#             'Ligand_timepoint': [1, 1, 8, 8]}
# df1 = pd.DataFrame(df1_dict)

# # Example dataframe 2: single cell infection classifcation dataframe
# df2_dict = {'Position': [1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4],
#        'Label': [1, 2, 3, 4, 1, 2, 3, 4, 5, 6, 1, 2, 3, 1, 2, 3, 4, 5, 6, 7, 8],
#        'Infection': [0, 0, 0, 0, 1, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 1],
#        'Total_bact_area': [0, 0, 0, 0, 100, 0, 0, 140, 500, 50, 0, 0, 0, 900, 87, 0, 0, 65, 30, 0, 40],
#        'Total_bact_intensity': [0, 0, 0, 0, 5000, 0, 0, 7000, 6000, 3000, 0, 0, 0, 8700, 650, 0, 0, 6500, 3200, 0, 500],
#        'Mean_bact_intensity': [0, 0, 0, 0, 500, 0, 0, 700, 600, 300, 0, 0, 0, 870, 765, 0, 0, 650, 320, 0, 50]}
# df2 = pd.DataFrame(df2_dict)

# # Example dataframe 3: single cell regionprops dataframe
# df3_dict = {'Position': [1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4],
#        'Label': [1, 2, 3, 4, 1, 2, 3, 4, 5, 6, 1, 2, 3, 1, 2, 3, 4, 5, 6, 7, 8],
#        'Nuclear_median': [56, 57,58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76],
#        'Cytoplasm_median': [650, 651, 652, 653, 654, 655, 656, 657, 658, 659, 660, 661, 662, 663, 664, 665, 666, 667, 668, 669, 670],
#        'N/C_median': [0.086153846, 0.087557604, 0.088957055, 0.090352221, 0.091743119, 0.093129771, 0.094512195, 0.095890411, 0.097264438, 0.098634294, 0.1, 0.101361573, 0.102719033, 0.104072398, 0.105421687, 0.106766917, 0.108108108, 0.109445277, 0.110778443, 0.112107623, 0.113432836],
#        'Nuclear_mean': [79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99],
#        'Cytoplasm_mean': [32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52],
#        'N/C_mean': [2.46875, 2.424242424, 2.382352941, 2.342857143, 2.305555556, 2.27027027, 2.236842105, 2.205128205, 2.175, 2.146341463, 2.119047619, 2.093023256, 2.068181818, 2.044444444, 2.02173913, 2.0, 1.979166667, 1.959183673, 1.94, 1.921568627, 1.903846154]}
# df3 = pd.DataFrame(df3_dict)

# # Merge the conditions dataframe with one of the single cell dataframes into an intermediate dataframe
#     # This uses the position name as the key identifier
# temp = pd.merge(df1, df2, on='Position')

# # Merge the intermediate dataframe with the second single cell dataframe
#     # This uses both the position name and the cell label as identifiers 
# final = pd.merge(temp, df3, on=['Position', 'Label'])

# final


# # The next cell merges your dataframes, more can be added as needed
# User inputs

data_dir = ''
save_dir = ''
experiment_date = ''
probe = ''


####################### Merge Dataframes
all_single_cell_data_df = pd.DataFrame()

data_directories = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d)) and not d.startswith('.')]

# Loop through individual directories
for directory in data_directories:
    
    # Define the sub directories where the dataframes are
    dataframes_dir = os.path.join(data_dir, directory, 'Dataframes')
    single_cell_data_dir = os.path.join(data_dir, directory, 'Single_Cell_Data')

    # Define the conditions dataframe
    conditions_df_name = [d for d in os.listdir(dataframes_dir) if 'conditions' in d and not d.startswith('.')][0]
    conditions_df = pd.read_csv(os.path.join(dataframes_dir, conditions_df_name), index_col=0, header=0)
    
    # Define the infection classification dataframe
    infection_df_name = [d for d in os.listdir(dataframes_dir) if 'infected_cell_classification' in d and not d.startswith('.')][0]
    infection_df = pd.read_csv(os.path.join(dataframes_dir, infection_df_name), index_col=0, header=0)
    
    # Define the IF regionprops dataframe
    regionprops_df_name = [d for d in os.listdir(dataframes_dir) if 'IF_regionprops' in d and not d.startswith('.')][0]
    regionprops_df = pd.read_csv(os.path.join(dataframes_dir, regionprops_df_name), index_col=0, header=0)

    # Combine the conditions dataframe and the infection dataframe into an intermediate dataframe
    intermediate_df = pd.merge(conditions_df, infection_df, on='Position')

    # Combine the intermediate dataframe with the IF regionprops dataframe to have a complete dataframe for the given directory
    directory_df = pd.merge(intermediate_df, regionprops_df, on=['Position', 'Label'])

    # Save the full data dataframe from the given directory
    directory_df_path = os.path.join(single_cell_data_dir, f'{experiment_date}_{probe}_{directory}_single_cell_data.csv')
    directory_df.to_csv(directory_df_path)
    
    # Combine the given directory dataframe with the alll single cell data dataframe for the specified probe
    all_single_cell_data_df = pd.concat([all_single_cell_data_df, directory_df], axis=0, ignore_index=True)

# Save the all fully compiled dataframe for the probe
all_single_cell_data_df_path = os.path.join(save_dir, f'{experiment_date}_{probe}_all_single_cell_data.csv')
all_single_cell_data_df.to_csv(all_single_cell_data_df_path)




