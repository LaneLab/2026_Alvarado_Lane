#!/usr/bin/env python
# coding: utf-8

# # Filtering out small round cells
# 
# In my images, I see these balled up cells that end up being super bright throughout the whole cell. I want to filter those out since they are likely in the process of diving and end up skewing my data.
# 
# This is just to filter out those small cells based on input put in by user from the fully compiled dataframe for an experiment. So for example, I combine my data for both timepoints into a single cell dataframe that contains all the data and info compiled. This leaves the dataframes for individual timepoints alone.

import os
import pandas as pd


############## Data structure parameters that you need to input

# The path to the directory containing the compiled single cell dataframe
single_cell_data_dir = ''

# Set threshold for minimum area of cells kept
area_threshold = 6000

# Set threshold for maximum roundness for cells kept
roundness_threshold = 0.6

# Read in df and filter out cells based on parameters above
regionprops_dfs = [d for d in os.listdir(single_cell_data_dir) if 'all_single_cell_data' in d and not d.startswith('.')]

for regionprops_df_name in regionprops_dfs:
    regionprops_df = pd.read_csv(os.path.join(single_cell_data_dir, regionprops_df_name), index_col=0, header=0)

    # Isolate the small cells into a dataframe
    small_cells_df = regionprops_df.loc[(regionprops_df['Full Cell Roundness'] >= roundness_threshold) 
                                             & (regionprops_df['Full Cell Area'] <= area_threshold)]

    # Filter out the small cells from the regionprops df
    regionprops_filtered = regionprops_df.loc[~regionprops_df.index.isin(small_cells_df.index)]

    # Count the number of cells being exlcuded
    total_cells = len(regionprops_df)
    excluded_cells = len(small_cells_df)
    kept_cells = len(regionprops_filtered)
    sanity_check_total = excluded_cells + kept_cells

    # Sanity check to make sure no cells are lost
    if sanity_check_total != total_cells:
        print(f'\n{regionprops_df_name}')
        print(f'  Total Cells: {total_cells}')
        print(f'  Cell # Excluded: {excluded_cells}')
        print(f'  Cell # Kept: {kept_cells}')
        print(f'  Cells Kept + Cells Excluded: {sanity_check_total}')
        raise ValueError('There is something wrong with the filtering, call numbers are not adding up.')

    print(f'\n{regionprops_df_name}')
    print(f'  Total Cells: {total_cells}')
    print(f'  Cell # Excluded: {excluded_cells}')
    print(f'  Cell # Kept: {kept_cells}')
    print(f'  Cells Kept + Cells Excluded: {sanity_check_total}')

    # Save the new dataframes
    base_name = regionprops_df_name.split('_all_')[0]

    print('  Saving excluded small cells dataframe.')
    small_cells_path = os.path.join(single_cell_data_dir, f'{base_name}_exlcuded_cells_data.csv')
    small_cells_df.to_csv(small_cells_path)

    print('  Saving retained cells dataframe.')
    filtered_path = os.path.join(single_cell_data_dir, f'{base_name}_retained_cells_data.csv')
    regionprops_filtered.to_csv(filtered_path)

                                                           




