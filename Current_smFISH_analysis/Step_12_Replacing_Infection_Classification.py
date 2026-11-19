#!/usr/bin/env python
# coding: utf-8


# # Replacing Infection Classification Data

# I realized I missed a zero in one of the parameters (the low intensity threshold)
# Rerun infection code and replace the data using this code.

import os
import pandas as pd
from datetime import datetime

# Setting today's date for the save file name
todays_date = datetime.now().strftime("%Y%m%d")
print(f'Today is {todays_date}')

sc_df = '/Volumes/Badlands/Gloria_salmonella/20251118_smFISH_STmKOs/smFISH_Analysis/Single_Cell_Data/20251118_STm-KOs_IL4Ra_single_cell_data.csv'
infection_df = '/Volumes/Badlands/Gloria_salmonella/20251118_smFISH_STmKOs/smFISH_Data/24hr/Dataframes/20251118_24hr_infected_cell_classification.csv'

save_dir = '/Volumes/Badlands/Gloria_salmonella/20251118_smFISH_STmKOs/smFISH_Analysis/Single_Cell_Data'
new_df_name = f'20251118_STm-KOs_IL4Ra_single_cell_data_saved{todays_date}.csv'

single_cell_df = pd.read_csv(sc_df, header=0, index_col=0)
infection_class_df = pd.read_csv(infection_df, header=0, index_col=0)

updated_single_cell_df = pd.DataFrame()

image_names = single_cell_df['Position'].unique().tolist()

for name in image_names:
    print(name)
    cell_labels = single_cell_df[single_cell_df['Position'] == name]['Label'].unique().tolist()
    
    for cell_label in cell_labels:
        
        cell_data = single_cell_df.loc[(single_cell_df['Position'] == name) & 
                                       (single_cell_df['Label'] == cell_label)]
    
        cell_infection_data = infection_class_df.loc[(infection_class_df['Position'] == name) & 
                                                     (infection_class_df['Label'] == cell_label)]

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
        
        updated_single_cell_df = pd.concat([updated_single_cell_df, cell_data], ignore_index=True)
        
        
new_path = os.path.join(save_dir, new_df_name)   
updated_single_cell_df.to_csv(new_path)
updated_single_cell_df


