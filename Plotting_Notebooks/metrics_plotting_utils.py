#!/usr/bin/env python
# coding: utf-8

# This script holds various functions that allow the plotting of data or addition of plot elements

import os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import pandas as pd
import seaborn as sns
from scipy import stats
from datetime import datetime



# Calling all the replicate dataframes for a specific probe in an experiment
def calling_dfs(dir, probe, replace_nan=None, replace_value=None, col_name=None, rename_infected=False, infection_ids=['MOI-10'], 
                infected_name='Infection Class', condition_name='Condition'):
    """
    This is for loading the data from replicates both as a list and as a single compiled dataframe.

    dir: str, the directory containing replicate data
    probe: str, the probe you want to get dataframes, assumes files names have the probe in the name
    replace_nan: bool, set to True if you want a specified column to have nans replaced with a specified value
    replace_value: int, value you want to replace nans with if replace_nan is set to True
    col_name: str, column name you want to replace nans in if replace_nan is set to True
    rename_infected: bool, set to True if you want the dataframes returned to have the MOI condition labeled by infection status
        Ex: MOI-10 --> MOI-10 Infected or MOI-10 Uninfected
        Assumed the infection classifing column is called 'Infection Class' and the infection condition name includes MOI

    returns: list of dataframes, compiled_dataframe

    """
    # Check if all parameters are included if replacing Nans in a column
    replace_args = [replace_nan, replace_value, col_name]
    if not all(arg is None for arg in replace_args) and not all(arg is not None for arg in replace_args):
        raise ValueError('The arguemnts replace_nan, replace_value, and col_name must either all be None or all be provided.')

    # Define list for storing dataframes of replicates
    datas = []

    # Load the dataframe names in the given directory 
    df_names = [d for d in os.listdir(dir) if probe in d and not d.startswith('.')]

    # Loop through each replicate
    for replicate in df_names:

        # Load the dataframe for the 
        replicate_path = os.path.join(dir, replicate)
        replicate_df = pd.read_csv(replicate_path, index_col=0, header=0)

        # Rename bacteria exposed cells based on infection status
        if rename_infected is True:
            _, replicate_df = renaming_infection_condition([replicate_df], infection_ids=infection_ids, 
                                                            infected_name=infected_name, condition_name=condition_name)

        # Replace any nans with the input value
        if replace_nan is True:
            replicate_df[col_name] = replicate_df[col_name].fillna(replace_value)
        
        # Add the dataframe to the list
        datas.append(replicate_df)

    # Compile all replicate dataframes into a single dataframe
    df = pd.concat(datas, ignore_index=True)
    
    return datas, df

# Adding 1 to the spot number to avoid having zeros
def plus_one(df, col_name='Spot Number'):
    """
    This was build with smFISH in mind. 

    Its hard to plot spot counts for all cells since there is a large range in numbers 
    and many cells have zero spots so plotting on a log scale is needed but cells without spots are excluded.

    df: dataframe, the dataframe with single cell data
    col_name: str, the name of the column you want to add 1 to

    returns: dataframe
    """
    # Make a copy of the input dataframe
    df_plus_one = df.copy() 

    # Fill any nan values with a 0
    df_plus_one[col_name] = df_plus_one[col_name].fillna(0)

    # Define a new column for storing the spot number plus one
    new_col = f'{col_name} + 1'

    # For each row, add one to the spot number and save that in the new column
    df_plus_one[new_col] = df_plus_one[col_name].apply(lambda x: x + 1)

    return df_plus_one

# Renaming conditions to include infected or uninfected       
def renaming_infection_condition(datas, infection_ids=['MOI-10'], infected_name='Infection Class', condition_name='Condition'):
    """
    This function renames infection condition to identify infected and uninfected cells.
    Renaming them like this makes it easier to plot data later on.
    This function assumes you have an infection classfication column in your single cell dataframes.
    This function assumes infected cells are a 1 and uninfected cells are a 0 in the classificaiton column.
    
    datas: list of dataframes to relabel
    infection_id: str, the identifier in the condition name indicating an infected well
    infected_name: str, column name for identifuing infected cells, assumes 0 is uninfected, and 1 is infected
    condition_name: str, column name for conditions
    
    returns: list of dataframes, compiled compiled dataframe

    """
    # Define list to store the not relabeled seperate dataframes 
    datas_infected = []

    # Loop through each dataframe input
    for df in datas:

        # Get all the condition names within the dataframe
        conditions = df[condition_name].unique().tolist()

        # Isolate the conditions that contain the infection id
        infected_conditions = [c for c in conditions if c in infection_ids]
        
        # Make a copy of the dataframe to relabel the conditions in
        labeled_df = df.copy()

        # Loop through the infected conditions in the dataframe
        for condition in infected_conditions:

            # Isolate the infected cells and relabeled them as infected
            labeled_df.loc[(labeled_df[condition_name] == condition) & (labeled_df[infected_name] == 1), condition_name] = f'{condition} Infected'
            # Isoalte the uninfected cell and relabel them as uninfected
            labeled_df.loc[(labeled_df[condition_name] == condition) & (labeled_df[infected_name] == 0), condition_name] = f'{condition} Uninfected'

        # Add the relabeled dataframe to the list
        datas_infected.append(labeled_df)
    
    # Compile the list of relabeled dataframes into a single dataframe
    infected_df = pd.concat(datas_infected, ignore_index=True)

    return datas_infected, infected_df

# Adding the probe name to the condition name
def renaming_condition_adding_probe(datas, condition_name='Condition', probe_name='Probe'):
    """
    This function renames infection condition to identify infected and uninfected cells.
    Renaming them like this makes it easier to plot data from multiple probes in single-file instead of next to each other using hue
    Assumed you are still only inputing data from a single probe, the merging should occure outside of this function.

    datas: list of dataframes to relabel from a single probe
    condition_name: str, column name for conditions
    probe_name: str, column name for probes
    
    returns: list of dataframes, compiled dataframe

    """
    # Define a list to store the relabeled dataframes
    datas_relabeled = []

    # Loop through each dataframe input
    for df in datas:
        
        # Get all the condition names within the dataframe
        conditions = df[condition_name].unique().tolist()

        # Get probe name within the dataframe
        probe = df[probe_name].unique()[0]

        # Make a copy of the dataframe to relabel the conditions in
        labeled_df = df.copy()

        # Loop through the infected conditions in the dataframe
        for condition in conditions:

            # Isolate the cells of the condition and relabeled them with their 
            labeled_df.loc[(labeled_df[condition_name] == condition), condition_name] = f'{condition} {probe}'

        # Add the relabeled dataframe to the list
        datas_relabeled.append(labeled_df)

    # Compile the list of relabeled dataframes into a single dataframe
    relabeled_df = pd.concat(datas_relabeled, ignore_index=True)

    return datas_relabeled, relabeled_df

# Provided by Keara to calculate a gini score with a slight modification by GA  
def gini_coefficient(x):
    """
    Calculates the gini function for a list of values.

    x: list of ints

    returns: int

    """
    x = np.asarray(x, dtype=np.float64)
    
    # Shift to non-negative if needed
    if np.amin(x) < 0:
        x -= np.amin(x) 
    
    # Avoid division by zero so add a very small number
    x += 1e-10
    
    # Sort the values so they are in increasing order
    x_sorted = np.sort(x)

    # Get the total number of values
    n = len(x)
    
    # Set index numbers based on the total number of values
    index = np.arange(1, n + 1)

    # Calculate the gini coefficient
    gini_coefficient = (2.0 * np.sum(index * x_sorted)) / (n * np.sum(x)) - (n + 1) / n
    
    return gini_coefficient

# Get the gini coefficients for a datset both my replicate and for pooled replicates
def gini_coefficient_df(df, conditions=None, condition_name='Condition', probe_name='Probe',  metric='Spot Number',
                        timepoint_name='Fixation Timepoint', replicate_name='Experiment Number'):
    """
    This function builds on Keara's gini coefficient function. 
    This function calculates a gini coefficient for each condition for each timepoint for each probe 
        both for individual and pooled replicates.
    
    df: dataframe, dataframe with single cell data; can provide a single dataframe containing all replicates
    condition_name: str, column name for conditions
    probe_name: str, column name for probes
    metric: str, column to calculate gini coefficient on
    timepoint_name: str, column name for timepoints
    replicate_name: str, column name for replicates
    
    returns: dataframe of the replicates, dataframe of the pooled data
    
    """
    # Define all the replicates, timepoints, and probes in the dataframe
    replicates = df[replicate_name].unique().tolist()
    timepoints = df[timepoint_name].unique().tolist()
    probes = df[probe_name].unique().tolist()

    if conditions is None:
        conditions = df[condition_name].unique().tolist()
        conditions=conditions
    else:
        conditions=conditions

    gini_replicates_data_list = []
    gini_pooled_data_list = []

    # Loop through the replicates individually
    for probe in probes:
        for replicate in replicates:
            for condition in conditions:
                for timepoint in timepoints:
                    condition_df = df[(df[probe_name].str.strip() == probe) &
                                      (df[replicate_name] == replicate) &
                                      (df[condition_name].str.strip() == condition) & 
                                      (df[timepoint_name].str.strip() == timepoint)]

                    total_cells = len(condition_df)

                    spots = condition_df[metric].tolist()

                    gini_coeff = gini_coefficient(spots)

                    data = {'Subset': 'Individual Replicate', 
                            'Replicate': f'{replicate}', 
                            'Condition': condition, 
                            'Timepoint': timepoint, 
                            'Total Cell #': total_cells, 
                            'Gini Coefficient': gini_coeff}

                    gini_replicates_data_list.append(data)

    # Pool replicates
    for probe in probes:
        for condition in conditions:
            for timepoint in timepoints:
                condition_df = df[(df[probe_name].str.strip() == probe) &
                                  (df[condition_name].str.strip() == condition) & 
                                  (df[timepoint_name].str.strip() == timepoint)]

                total_cells = len(condition_df)

                spots = condition_df[metric].tolist()

                gini_coeff = gini_coefficient(spots)

                data = {'Subset': 'Pooled Replicates', 
                        'Replicate': 'Pooled', 
                        'Condition': condition, 
                        'Timepoint': timepoint, 
                        'Total Cell #': total_cells,  
                        'Gini Coefficient': gini_coeff}

                gini_pooled_data_list.append(data)

    gini_replicates_df = pd.DataFrame(gini_replicates_data_list)
    gini_pooled_df = pd.DataFrame(gini_pooled_data_list)

    return gini_replicates_df, gini_pooled_df

# Calculating the ON or basal thresholds for IF or smFISH, respectively
def basal_on_threshold(df_input, timepoints=None, exp_type=None, metric=None, thr_method=None, 
                       number_stdev=None, condition_name='Condition', thresholding_name='Untreated', 
                       timepoint_name='Fixation Timepoint'):
    """
    This can be used for both smFISH and IF.
    
    df: dataframe, single cell data
    timepoints: list of str, in case you want timepoint specific thresholds, otherwise full dataframe used
    exp_type: str, define the exp to use the correct metric, options are 'IF' and 'smFISH'
    metric: str, only needed for IF experiments
    thr_method: str, how you want the threshold calculated, options are 'mean', 'median', 'mean+stdev', 'min', 'max'
    number_stdev: int, only needed if using 'mean+stdev', the number of standard deviations you want added to the mean 
    condition_name: str, column name for conditions
    thresholding_name: str, the name of the condition being used to threshold
    timepoint_name: str, column name, assumes there are multiple timepoints
    
    if timepoints=None, returns: int
    if timepoints!=None and len(timepoints)==1, returns: int
    if timepoints!=None and len(timepoints)>1, returns: dict
    
    """
    
    if exp_type is None:
        raise ValueError('You need to provide an experiment silly, either "IF" or "smFISH".')
        
    if exp_type == 'smFISH':
        metric = 'Spot Number'
        digits = 0
        df = df_input.copy()
        df[metric] = df_input[metric].fillna(0)
    
    if exp_type == 'IF' and metric is None:
        raise ValueError('If you are thresholding IF, you need to provide a metric.')
    
    if exp_type == 'IF' and metric != None:
        metric = metric
        df = df_input
        if metric == 'Median Nucleus/Cytoplasm Ring':
            digits = 3
        else:
            digits = 0
    
    
    if timepoints is None:
        
        df_untreated = df.loc[(df[condition_name].str.strip() == thresholding_name)]

        if thr_method == 'mean+stdev' and number_stdev is None:
            raise ValueError('If you are thresholding by mean + # stdev, you need you need to provide a #,\n even its just 1.')
            
        if thr_method == 'mean+stdev' and number_stdev != None:
            untreated_mean = df_untreated[metric].mean()
            untreated_stdev = df_untreated[metric].std()
            basal_thr = untreated_mean + (untreated_stdev * number_stdev)
            basal_thr = round(basal_thr, digits)
            
        if thr_method == 'mean':
            basal_thr = df_untreated[metric].mean()
            basal_thr = round(basal_thr, digits)
            
        if thr_method == 'median': 
            basal_thr = df_untreated[metric].median()
            basal_thr = round(basal_thr, digits)
            
        if thr_method == 'min':
            basal_thr = df_untreated[metric].min()
            basal_thr = round(basal_thr, digits)
            
        if thr_method == 'max':
            basal_thr = df_untreated[metric].max()
            basal_thr = round(basal_thr, digits)
        
        return basal_thr
        
    
    if timepoints != None:
         
        basal_thrs = []
        
        for timepoint in timepoints:
            df_untreated = df.loc[(df[condition_name].str.strip() == thresholding_name) & 
                                  (df[timepoint_name].str.strip() == timepoint)]

            if thr_method == 'mean+stdev' and number_stdev is None:
                    raise ValueError('If you are thresholding by mean + # stdev, you need you need to provide a #')
            
            if thr_method == 'mean+stdev' and number_stdev != None:
                untreated_mean = df_untreated[metric].mean()
                untreated_stdev = df_untreated[metric].std()
                basal_thr = untreated_mean + (untreated_stdev * number_stdev)
                basal_thr = round(basal_thr, digits)

            if thr_method == 'mean':
                basal_thr = df_untreated[metric].mean()
                basal_thr = round(basal_thr, digits)

            if thr_method == 'median': 
                basal_thr = df_untreated[metric].median()
                basal_thr = round(basal_thr, digits)

            if thr_method == 'min':
                basal_thr = df_untreated[metric].min()
                basal_thr = round(basal_thr, digits)

            if thr_method == 'max':
                basal_thr = df_untreated[metric].max()
                basal_thr = round(basal_thr, digits)
            
            if len(timepoints) == 1:
                return basal_thr
            else:
                data = {'Timepoint': timepoint, 'Method': thr_method, 'Threshold': basal_thr}
                basal_thrs.append(data)
        return basal_thrs

# Calculates fraction of cells as OFF/ON or OFF/LOW/HIGH. Used in various other functions.
def fraction_on_low_off(df_input, exp_type=None, off_thr=None, metric=None, low_basal_thr=None, probe_name='Probe', 
                        timepoint_name='Fixation Timepoint', replicate_name='Experiment Date', 
                        condition_name='Condition'):
    """
    This can be used for both smFISH and IF.
    By default, provide fractions of cells ON/OFF or Expressing/Non-expressing using a provided threshold.
    If a low/basal threshold is provided, then fractions of cell ON/LOW or Basal/OFF are also provided.
    
    df: dataframe, single cell data
    exp_type: str, define the exp to use the correct metric, options are 'IF' and 'smFISH'
    off_thr: int, value of OFF/Non-expressing threshold, values above this value will be ON
    metric: str, column name of whatever you are thresholding
    low_basal_thr: int, value of LOW/Basal threhold, values above will be ON/Expressing, 
                   values between this and the OFF/Non-expressing will be LOW Basal
    probe_name: str, column name for what is being measured, ex: p65, iNOS, etc.
    timepoint_name: str, column name, assumes there are multiple timepoints
    replicate_name: str, column name, usually the date
    condition_name: str, column name

    returns: dict
    
    """
    
    if exp_type is None:
        raise ValueError('You need to provide an experiment silly, Either "IF" or "smFISH".')
    
    if exp_type == 'smFISH':
        metric = 'Spot Number'
        off_thr = 0
        df = df_input.copy()
        df[metric] = df_input[metric].fillna(0)
    
    if exp_type == 'IF' and metric is None:
        raise ValueError('If you are thresholding IF, you need to provide a metric.')
    
    if exp_type == 'IF' and metric != None:
        metric = metric
        off_thr = off_thr
        df = df_input


    probe = df[probe_name].unique().tolist()[0]
    timepoint = df[timepoint_name].unique().tolist()[0]
    condition = df[condition_name].unique().tolist()[0]
        
    replicate = df[replicate_name].unique()
    if len(replicate) == 1:
        replicate = replicate[0]
    else:
        replicate = 'Pooled'

    total_cells = len(df)
    
    total_off = len(df[df[metric] <= off_thr])
    fraction_off = total_off / total_cells
    
    if low_basal_thr != None:
    
        total_low = len(df[(df[metric] > off_thr) & (df[metric] <= low_basal_thr)])
        fraction_low = total_low / total_cells

        total_on = len(df[df[metric] > low_basal_thr])
        fraction_on = total_on / total_cells
        
        data = {'Probe': probe, 
                'Replicate': replicate, 
                timepoint_name: timepoint, 
                condition_name: condition, 
                'Total Cell #': total_cells, 
                'Off': fraction_off, 
                'Total Off': total_off,
                'Low': fraction_low, 
                'Total Low': total_low,
                'On': fraction_on, 
                'Total On': total_on, 
                'Off Threshold': off_thr, 
                'Low Threshold': low_basal_thr}

    else:
        total_on = len(df[df[metric] > off_thr])
        fraction_on = total_on / total_cells

        data = {'Probe': probe, 
                'Replicate': replicate, 
                timepoint_name: timepoint, 
                condition_name: condition, 
                'Total Cell #': total_cells,
                'Off': fraction_off, 
                'Total Off': total_off,
                'On': fraction_on, 
                'Total On': total_on,
                'Off Threshold': off_thr}

    return data

# Calculating the fraction of cells expressing from the three replicates independently and pooled data
def total_fraction_on_low_off_fish(probe_datas, probe_df, timepoints, conditions, low_basal_thr=None, probe_name='Probe', 
                                   replicate_name='Experiment Number', condition_name='Condition', 
                                   timepoint_name='Fixation Timepoint'):
    """
    This is for getting the data from the three replicates, not just a single one as used in the fraction_on_low function. 

    probe_datas: list of dataframes, the dataframes of individual replicates
    probe_df: dataframe, the dataframe of various replicated pooled into one
    timepoint: str, the timepoint you want to isolate
    conditions: list of str, the conditions you want cell number for, MOI-10 can stay as singple pop.
    low_basal_thr: int, value of LOW/Basal threhold, values above will be ON/Expressing, 
                   values between this and the OFF/Non-expressing will be LOW Basal
    condition_name: str, column name
    timepoint_name: str, column name

    returns: dataframe of data from individual replicates, dataframe from pooled replicate data
    """

    replicates_fractions_datas = []
    pooled_fractions_datas = []

    for df in probe_datas:
        for timepoint in timepoints:
            for condition in conditions:
                rep_cond_df = df.loc[(df[condition_name] == condition) & (df[timepoint_name] == timepoint)]
                if len(rep_cond_df) == 0:
                    continue
                replicate_fraction_on_data = fraction_on_low_off(rep_cond_df, exp_type='smFISH', replicate_name=replicate_name, 
                                                                    low_basal_thr=low_basal_thr, probe_name=probe_name, 
                                                                    timepoint_name=timepoint_name, 
                                                                    condition_name=condition_name)
                replicates_fractions_datas.append(replicate_fraction_on_data)

    for timepoint in timepoints:
        for condition in conditions:
            pooled_cond_df = probe_df.loc[(probe_df[condition_name] == condition) & (probe_df[timepoint_name] == timepoint)]
            if len(pooled_cond_df) == 0:
                    continue
            probe_fraction_on_data = fraction_on_low_off(pooled_cond_df, exp_type='smFISH', replicate_name=replicate_name, 
                                                         low_basal_thr=low_basal_thr, probe_name=probe_name, 
                                                         timepoint_name=timepoint_name, 
                                                         condition_name=condition_name)
            pooled_fractions_datas.append (probe_fraction_on_data)

    replicates_fractions_df = pd.DataFrame(replicates_fractions_datas)
    pooled_fractions_df = pd.DataFrame(pooled_fractions_datas)

    return replicates_fractions_df, pooled_fractions_df

# Calculating the fraction of cells on from the three replicates independently and pooled data
def total_fraction_on_low_off_if(probe_datas, probe_df, timepoints, conditions, low_basal_thr=None, metric=None, 
                                 thresholding_name='Untreated', thr_method=None, number_stdev=None, 
                                 condition_name='Condition', timepoint_name='Fixation Timepoint', 
                                 probe_name='Probe', replicate_name='Experiment Date'):
    """
    This is for getting the data from the three replicates, not just a single one as used in the fraction_on_low function. 

    probe_datas: list of dataframes, the dataframes of individual replicates
    probe_df: dataframe, the dataframe of various replicated pooled into one
    timepoints: list of str
    conditions: list of str
    low_basal_thr: int, value of LOW/Basal threhold, values above will be ON/Expressing, 
                   values between this and the OFF/Non-expressing will be LOW Basal
    metric: str, column name of whatever you are thresholding
    thresholding_name: str
    thr_method: str, 
    number_stdev: str 
    condition_name: str, column name
    rename_infected: bool, set to True if you want the dataframes returned to have the MOI condition labeled by infection status
    timepoint_name: str, column name
    replace_nan: bool, set to True if you want a specified column to hqve nans replaced with a specified value
    replace_value: int, value you want to replace nans with
    col_name: str, column name you want to replace nans in


    returns: dataframe of data from individual replicates, dataframe from pooled replicate data
    """

    replicates_fractions_datas = []
    pooled_fractions_datas = []

    for df in probe_datas:
        for timepoint in timepoints:
            
            df_tp_basal_threshold = basal_on_threshold(df, timepoints=[timepoint], exp_type='IF', metric=metric, thr_method=thr_method, number_stdev=number_stdev, 
                                                        condition_name=condition_name, thresholding_name=thresholding_name, timepoint_name=timepoint_name)
            
            for condition in conditions:
                rep_cond_df = df.loc[(df[condition_name] == condition) & (df[timepoint_name] == timepoint)]
                if len(rep_cond_df) == 0:
                    continue
                replicate_fraction_on_data = fraction_on_low_off(rep_cond_df, exp_type='IF', metric=metric,
                                                                 off_thr=df_tp_basal_threshold, low_basal_thr=low_basal_thr, 
                                                                 condition_name=condition_name, timepoint_name=timepoint_name, 
                                                                 probe_name=probe_name, replicate_name=replicate_name)
                replicates_fractions_datas.append(replicate_fraction_on_data)

    for timepoint in timepoints:
        tp_basal_threshold = basal_on_threshold(df, timepoints=[timepoint], exp_type='IF', metric=metric, thr_method=thr_method, number_stdev=number_stdev, 
                                                condition_name=condition_name, thresholding_name=thresholding_name, timepoint_name=timepoint_name)

        for condition in conditions:
            pooled_cond_df = probe_df.loc[(probe_df[condition_name] == condition) & (probe_df[timepoint_name] == timepoint)]
            if len(pooled_cond_df) == 0:
                    continue
            probe_fraction_on_data = fraction_on_low_off(pooled_cond_df, exp_type='IF', off_thr=tp_basal_threshold, metric=metric, 
                                                         low_basal_thr=low_basal_thr, condition_name=condition_name, 
                                                         timepoint_name=timepoint_name, probe_name=probe_name, 
                                                         replicate_name=replicate_name)
            pooled_fractions_datas.append (probe_fraction_on_data)

    replicates_fractions_df = pd.DataFrame(replicates_fractions_datas)
    pooled_fractions_df = pd.DataFrame(pooled_fractions_datas)

    return replicates_fractions_df, pooled_fractions_df

# Making and saving a dataframe of various metrics
def all_metrics_if(datas, probe, metric=None, save_dir=None, thr_method=None, number_stdev=None, 
                   thresholding_name='Untreated', timepoint_name='Fixation Timepoint', infection_name='Infection Class',
                   infection_ids=['MOI-10'], replicate_name='Experiment Date', condition_name='Condition'):

    """
    This function will calculate potential useful metrics and save the dataframe as a csv. Threshold values
    for counting something on will be used both on a timepoint basis and as the data pooled. So both comparisons
    will be availale in a single dataframe.
    
    datas: list of dataframes, the dataframes of individual replicates
    probe: str, name of the probe you want to call
    metric: str, name of the metric used for calculations
    save_dir: str, path to the folder you want the dataframed saved to
    thr_method: str, how you want the threshold calculated, options are 'mean', 'median', 'mean+stdev', 'min', 'max'
    number_stdev: int, only needed if using 'mean+stdev', the number of standard deviations you want added to the mean 
    thresholding_name: str, name of the condition you want to use for setting a threshold
    timepoint_name: str, column name
    infection_name: str. column name
    replicate_name: str, column name
    condition_name: str, column name
    
    returns: dataframe

    """
    
    if metric is None:
        raise ValueError('You need to provide a metric to do calculations.')
    
    if thr_method is None:
        raise ValueError('You need to provide an on/off thresholding method.\n   Options are "mean", "median", "mean+stdev", "min", "max"')
    
    if thr_method == 'mean+stdev' and number_stdev is None:
        raise ValueError('You need to prove the number of standard deviations you want to use in thresholding.')
    
    if metric == 'Median Nucleus/Cytoplasm Ring':
        metric_name = 'Median_NucCyto'
    else:
        metric_name = metric.replace(' ', '')

    # Define empty list to data
    metrics_data = []

    for df in datas: 

        replicate = df[replicate_name].unique().tolist()[0]
        timepoints = df[timepoint_name].unique().tolist()
        conditions = df[condition_name].unique().tolist()


        pooled_threshold = basal_on_threshold(df, exp_type='IF', metric=metric, thr_method=thr_method, 
                                              number_stdev=number_stdev, condition_name=condition_name, 
                                              thresholding_name=thresholding_name, timepoint_name=timepoint_name)

        for timepoint in timepoints:

            tp_threshold = basal_on_threshold(df, timepoints=[timepoint], exp_type='IF', metric=metric, 
                                              thr_method=thr_method,  number_stdev=number_stdev, 
                                              condition_name=condition_name, thresholding_name=thresholding_name, 
                                              timepoint_name=timepoint_name)

            thresholds = [[pooled_threshold, 'Timepoints Pooled'], [tp_threshold, f'{timepoint}']]

            for threshold in thresholds:

                # Loop through the conditions you want to analyze within the replicate
                for condition in conditions:

                    # Isolate the data of the condition and timepoint
                    full_condition_df = df[(df[condition_name].str.strip() == condition) &    
                                      (df[timepoint_name].str.strip() == timepoint)]

                    condition_total_cells = len(full_condition_df)
                    condition_infected_total = len(full_condition_df[(full_condition_df[infection_name] == 1)])
                    condition_uninfected_total = len(full_condition_df[(full_condition_df[infection_name] == 0)])

                    above_thr_df = df[(df[condition_name].str.strip() == condition) &   
                                      (df[timepoint_name].str.strip() == timepoint) &
                                      (df[metric] > threshold[0])]

                    below_thr_df = df[(df[condition_name].str.strip() == condition) &   
                                      (df[timepoint_name].str.strip() == timepoint) &
                                      (df[metric] <= threshold[0])]

                    condition_dfs = [[full_condition_df, 'All Data'], 
                                     [above_thr_df, 'Above Thr'], 
                                     [below_thr_df, 'Below Thr']]


                    for condition_df in condition_dfs:

                        total_cells = len(condition_df[0])

                        if total_cells > 0:

                            total_infected = len(condition_df[0][condition_df[0][infection_name] == 1])
                            fraction_infected = total_infected / total_cells

                            mean = condition_df[0][metric].mean()
                            median = condition_df[0][metric].median()
                            max_median = condition_df[0][metric].max()
                            min_median = condition_df[0][metric].min()
                            stdev = condition_df[0][metric].std()
                            variance = condition_df[0][metric].var()
                            cv = (stdev / mean) * 100
                            fano = variance / mean

                            stat, pvalue = stats.kstest(np.array(condition_df[0][metric].tolist()), 'norm', N=total_cells)
                            skew = stats.skew(np.array(condition_df[0][metric].tolist()))


                            fraction_of_total = total_cells / condition_total_cells


                            data = {'Replicate': replicate, 
                                    'Threshold': threshold[1], 'Threshold Value': threshold[0],
                                    'Probe': probe, 'Timepoint': timepoint, 
                                    'Condition': condition, 'Subset': condition_df[1],
                                    'Total Cell #': condition_total_cells, 'Subset Cell #': total_cells, 
                                    'Fraction of Total': fraction_of_total, 'Fraction Infected': fraction_infected,
                                    'Mean': mean, 
                                    'Median': median, 
                                    'Max': max_median, 
                                    'Min': min_median, 
                                    'Stand. Dev.': stdev, 
                                    'Variance': variance, 
                                    'CoV': cv, 
                                    'Fano Factor': fano,
                                    'KS Statistic': stat, 
                                    'KS pvalue': pvalue, 
                                    'Skew': skew}
                            metrics_data.append(data)


                            # Grab data from infection conditions and split between infected and uninfected cells
                                # In the future, I'll subdivide this into two bins, low and high infected cells
                            if condition in infection_ids:

                                # Infected Cells
                                infected_condition_name =  f'{condition} Infected'

                                infected_df = condition_df[0][(condition_df[0][infection_name] == 1)].copy() 
                                infected_total = len(infected_df)

                                infected_total_infected = len(condition_df[0][condition_df[0][infection_name] == 1])
                                infected_fraction_infected = infected_total_infected / infected_total

                                infected_mean = infected_df[metric].mean()
                                infected_median = infected_df[metric].median()
                                infected_max_median = infected_df[metric].max()
                                infected_min_median = infected_df[metric].min()
                                infected_stdev = infected_df[metric].std()
                                infected_variance = infected_df[metric].var()
                                infected_cv = (infected_stdev / infected_mean) * 100
                                infected_fano = infected_variance / infected_mean 

                                infected_stat, infected_pvalue = stats.kstest(np.array(infected_df[metric].tolist()), 'norm', N=infected_total)
                                infected_skew = stats.skew(np.array(infected_df[metric].tolist()))


                                infected_fraction_of_total = infected_total / condition_infected_total

                                data = {'Replicate': replicate, 
                                        'Threshold': threshold[1], 'Threshold Value': threshold[0],
                                        'Probe': probe, 'Timepoint': timepoint, 
                                        'Condition': infected_condition_name, 'Subset': condition_df[1],
                                        'Total Cell #': condition_infected_total, 'Subset Cell #': infected_total, 
                                        'Fraction of Total': infected_fraction_of_total, 'Fraction Infected': infected_fraction_infected,
                                        'Mean': infected_mean, 
                                        'Median': infected_median, 
                                        'Max': infected_max_median, 
                                        'Min': infected_min_median, 
                                        'Stand. Dev.': infected_stdev, 
                                        'Variance': infected_variance, 
                                        'CoV': infected_cv, 
                                        'Fano Factor': infected_fano,
                                        'KS Statistic': infected_stat, 
                                        'KS pvalue': infected_pvalue, 
                                        'Skew': infected_skew}
                                metrics_data.append(data)


                                # Uninfected cells
                                uninfected_condition_name = f'{condition} Uninfected'

                                uninfected_df = condition_df[0][(condition_df[0][infection_name] == 0)].copy()
                                uninfected_total = len(uninfected_df)

                                uninfected_total_infected = len(condition_df[0][condition_df[0][infection_name] == 1])
                                uninfected_fraction_infected = uninfected_total_infected / uninfected_total

                                uninfected_mean = uninfected_df[metric].mean()
                                uninfected_median = uninfected_df[metric].median()
                                uninfected_max_median = uninfected_df[metric].max()
                                uninfected_min_median = uninfected_df[metric].min()
                                uninfected_stdev = uninfected_df[metric].std()
                                uninfected_variance = uninfected_df[metric].var()
                                uninfected_cv = (uninfected_stdev / uninfected_mean) * 100
                                uninfected_fano = uninfected_variance / uninfected_mean 


                                uninfected_stat, uninfected_pvalue = stats.kstest(np.array(uninfected_df[metric].tolist()), 'norm', N=infected_total)
                                uninfected_skew = stats.skew(np.array(uninfected_df[metric].tolist()))


                                uninfected_fraction_of_total = uninfected_total / condition_uninfected_total

                                data = {'Replicate': replicate, 
                                        'Threshold': threshold[1], 'Threshold Value': threshold[0],
                                        'Probe': probe, 'Timepoint': timepoint, 
                                        'Condition': uninfected_condition_name, 'Subset': condition_df[1],
                                        'Total Cell #': condition_uninfected_total, 'Subset Cell #': uninfected_total, 
                                        'Fraction of Total': uninfected_fraction_of_total, 'Fraction Infected': uninfected_fraction_infected,
                                        'Mean': infected_mean, 
                                        'Median': uninfected_median, 
                                        'Max': uninfected_max_median, 
                                        'Min': uninfected_min_median, 
                                        'Stand. Dev.': uninfected_stdev, 
                                        'Variance': uninfected_variance, 
                                        'CoV': uninfected_cv, 
                                        'Fano Factor': uninfected_fano,
                                        'KS Statistic': uninfected_stat, 
                                        'KS pvalue': uninfected_pvalue, 
                                        'Skew': uninfected_skew}
                                metrics_data.append(data)

    metrics_df = pd.DataFrame(metrics_data)
                                
    if save_dir is not None:
        todays_date = datetime.now().strftime("%Y%m%d")

        path = os.path.join(save_dir, f'All_metrics_{probe}_{metric_name}_saved{todays_date}.csv')            
        metrics_df = pd.DataFrame(metrics_data)
        metrics_df.to_csv(path)
        
    return metrics_df

# Making and saving a dataframe of various metrics
def all_metrics_fish(datas, probe, save_dir=None, thr_method=None, number_stdev=None, thresholding_name='Untreated', 
                     infection_ids=['MOI-10'], infection_name='Infection Class', timepoint_name='Fixation Timepoint',
                     replicate_name='Experiment Number', condition_name='Condition'):

    """
    This function will calculate potential useful metrics and save the dataframe as a csv. If a thresholding method is provided, 
    threshold values for counting something on will be used both on a timepoint basis and as the data pooled. So both comparisons
    will be availale in a single dataframe.
    
    datas: list of dataframes, the dataframes of individual replicates
    probe: str, name of the probe you want to call
    save_dir: str, path to the folder you want the dataframed saved to
    thr_method: str, set if you want a threshold above 1, options are 'mean', 'median', 'mean+stdev', 'min', 'max'
    number_stdev: int, only needed if using 'mean+stdev', the number of standard deviations you want added to the mean 
    thresholding_name: str, name of the condition you want to use for setting a threshold 
    infection_name: str. column name
    timepoint_name: str, column name 
    replicate_name: str, column name 
    condition_name: str, column name 
    
    returns: dataframe

    """

    # Check that there is a number of standard deviations to add to the mean for thresholding
    if thr_method == 'mean+stdev' and number_stdev is None:
        raise ValueError('You need to prove the number of standard deviations you want to use in thresholding.')
    
    # Define empty list to data
    metrics_data = []

    # Loop through each dataframe
    for replicate_df in datas: 
        
        df = replicate_df.copy()
        df['Spot Number'] = replicate_df['Spot Number'].fillna(0)

        replicate = df[replicate_name].unique().tolist()[0]
        timepoints = df[timepoint_name].unique().tolist()
        conditions = df[condition_name].unique().tolist()

        if thr_method is None:

            for timepoint in timepoints:

                # Loop through the conditions you want to analyze within the replicate
                for condition in conditions:

                    # Isolate the data of the condition and timepoint
                    full_condition_df = df[(df[condition_name].str.strip() == condition) &
                                           (df[timepoint_name].str.strip() == timepoint)]

                    condition_total_cells = len(full_condition_df)
                    condition_infected_total = len(full_condition_df[(full_condition_df[infection_name] == 1)])
                    condition_uninfected_total = len(full_condition_df[(full_condition_df[infection_name] == 0)])
                    
                    expressing_df = df[(df[condition_name].str.strip() == condition) & 
                                       (df[timepoint_name].str.strip() == timepoint) &
                                       (df['Spot Number'] > 0)]

                    nonexpressing_df = df[(df[condition_name].str.strip() == condition) & 
                                          (df[timepoint_name].str.strip() == timepoint) &
                                          (df['Spot Number'] == 0)]


                    condition_dfs = [[full_condition_df, 'All Data'], 
                                     [expressing_df, 'Expressing'], 
                                     [nonexpressing_df, 'Nonexpressing']]


                    for condition_df in condition_dfs:

                        total_cells = len(condition_df[0])

                        if total_cells > 0:

                            total_infected = len(condition_df[0][condition_df[0][infection_name] == 1])
                            fraction_infected = total_infected / total_cells

                            spot_count = condition_df[0]['Spot Number'].sum()
                            mean = condition_df[0]['Spot Number'].mean()
                            median = condition_df[0]['Spot Number'].median()
                            max_spots = condition_df[0]['Spot Number'].max()
                            min_spots = condition_df[0]['Spot Number'].min()
                            stdev = condition_df[0]['Spot Number'].std()
                            variance = condition_df[0]['Spot Number'].var()
                            cv = (stdev / mean) * 100
                            fano = variance / mean
                            gini = gini_coefficient(condition_df[0]['Spot Number'].tolist())

                            stat, pvalue = stats.kstest(np.array(condition_df[0]['Spot Number'].tolist()), 'norm', N=total_cells)
                            skew = stats.skew(np.array(condition_df[0]['Spot Number'].tolist()))

                            fraction_of_total = total_cells / condition_total_cells

                            data = {'Replicate': replicate, 
                                    'Probe': probe, 'Timepoint': timepoint, 
                                    'Condition': condition, 'Subset': condition_df[1],
                                    'Total Cell #': condition_total_cells, 'Subset Cell #': total_cells, 
                                    'Fraction of Total': fraction_of_total, 'Fraction Infected': fraction_infected,
                                    'Count': spot_count,
                                    'Mean': mean, 
                                    'Median': median, 
                                    'Max': max_spots, 
                                    'Min': min_spots, 
                                    'Stand. Dev.': stdev, 
                                    'Variance': variance, 
                                    'CoV': cv, 
                                    'Fano Factor': fano,
                                    'Gini': gini, 
                                    'KS Statistic': stat, 
                                    'KS pvalue': pvalue, 
                                    'Skew': skew}
                            metrics_data.append(data)


                            # Grab data from infection conditions and split between infected and uninfected cells
                                # In the future, I'll subdivide this into two bins, low and high infected cells
                            if condition in infection_ids:

                                # Infected Cells
                                infected_condition_name =  f'{condition} Infected'

                                infected_df = condition_df[0][(condition_df[0][infection_name] == 1)].copy() 
                                infected_total = len(infected_df)

                                infected_total_infected = len(condition_df[0][condition_df[0][infection_name] == 1])
                                infected_fraction_infected = infected_total_infected / infected_total

                                infected_spot_count = infected_df[0]['Spot Number'].sum()
                                infected_mean = infected_df['Spot Number'].mean()
                                infected_median = infected_df['Spot Number'].median()
                                infected_max = infected_df['Spot Number'].max()
                                infected_min = infected_df['Spot Number'].min()
                                infected_stdev = infected_df['Spot Number'].std()
                                infected_variance = infected_df['Spot Number'].var()
                                infected_cv = (infected_stdev / infected_mean) * 100
                                infected_fano = infected_variance / infected_mean 
                                infected_gini = gini_coefficient(infected_df['Spot Number'].tolist())

                                infected_stat, infected_pvalue = stats.kstest(np.array(infected_df['Spot Number'].tolist()), 'norm', N=infected_total)
                                infected_skew = stats.skew(np.array(infected_df['Spot Number'].tolist()))


                                infected_fraction_of_total = infected_total / condition_infected_total

                                data = {'Replicate': replicate, 
                                        'Probe': probe, 'Timepoint': timepoint, 
                                        'Condition': infected_condition_name, 'Subset': condition_df[1],
                                        'Total Cell #': condition_infected_total, 'Subset Cell #': infected_total, 
                                        'Fraction of Total': infected_fraction_of_total, 'Fraction Infected': infected_fraction_infected,
                                        'Count': infected_spot_count,
                                        'Mean': infected_mean, 
                                        'Median': infected_median, 
                                        'Max': infected_max, 
                                        'Min': infected_min, 
                                        'Stand. Dev.': infected_stdev, 
                                        'Variance': infected_variance, 
                                        'CoV': infected_cv, 
                                        'Fano Factor': infected_fano,
                                        'Gini': infected_gini,
                                        'KS Statistic': infected_stat, 
                                        'KS pvalue': infected_pvalue, 
                                        'Skew': infected_skew}
                                metrics_data.append(data)


                                # Uninfected cells
                                uninfected_condition_name = f'{condition} Uninfected'

                                uninfected_df = condition_df[0][(condition_df[0][infection_name] == 0)].copy()
                                uninfected_total = len(uninfected_df)

                                uninfected_total_infected = len(condition_df[0][condition_df[0][infection_name] == 1])
                                uninfected_fraction_infected = uninfected_total_infected / uninfected_total
                               
                                uninfected_spot_count = uninfected_df['Spot Number'].sum()
                                uninfected_mean = uninfected_df['Spot Number'].mean()
                                uninfected_median = uninfected_df['Spot Number'].median()
                                uninfected_max = uninfected_df['Spot Number'].max()
                                uninfected_min = uninfected_df['Spot Number'].min()
                                uninfected_stdev = uninfected_df['Spot Number'].std()
                                uninfected_variance = uninfected_df['Spot Number'].var()
                                uninfected_cv = (uninfected_stdev / uninfected_mean) * 100
                                uninfected_fano = uninfected_variance / uninfected_mean 
                                uninfected_gini = gini_coefficient(uninfected_df['Spot Number'].tolist())


                                uninfected_stat, uninfected_pvalue = stats.kstest(np.array(uninfected_df['Spot Number'].tolist()), 'norm', N=infected_total)
                                uninfected_skew = stats.skew(np.array(uninfected_df['Spot Number'].tolist()))


                                uninfected_fraction_of_total = uninfected_total / condition_uninfected_total

                                data = {'Replicate': replicate,
                                        'Probe': probe, 'Timepoint': timepoint, 
                                        'Condition': uninfected_condition_name, 'Subset': condition_df[1],
                                        'Total Cell #': condition_uninfected_total, 'Subset Cell #': uninfected_total, 
                                        'Fraction of Total': uninfected_fraction_of_total, 'Fraction Infected': uninfected_fraction_infected,
                                        'Count': uninfected_spot_count,
                                        'Mean': uninfected_mean, 
                                        'Median': uninfected_median, 
                                        'Max': uninfected_max, 
                                        'Min': uninfected_min, 
                                        'Stand. Dev.': uninfected_stdev, 
                                        'Variance': uninfected_variance, 
                                        'CoV': uninfected_cv, 
                                        'Fano Factor': uninfected_fano,
                                        'Gini': uninfected_gini,
                                        'KS Statistic': uninfected_stat, 
                                        'KS pvalue': uninfected_pvalue, 
                                        'Skew': uninfected_skew}
                                metrics_data.append(data)


        else:
            pooled_threshold = basal_on_threshold(df, exp_type='smFISH', thr_method=thr_method, 
                                                  number_stdev=number_stdev, condition_name=condition_name, 
                                                  thresholding_name=thresholding_name, timepoint_name=timepoint_name)

            for timepoint in timepoints:

                tp_threshold = basal_on_threshold(df, timepoints=[timepoint], exp_type='smFISH', 
                                                  thr_method=thr_method,  number_stdev=number_stdev, 
                                                  condition_name=condition_name, thresholding_name=thresholding_name, 
                                                  timepoint_name=timepoint_name)

                thresholds = [[pooled_threshold, 'Timepoints Pooled'], [tp_threshold, f'{timepoint}']]

                for threshold in thresholds:

                    # Loop through the conditions you want to analyze within the replicate
                    for condition in conditions:

                        # Isolate the data of the condition and timepoint
                        full_condition_df = df[(df[condition_name].str.strip() == condition) &    
                                          (df[timepoint_name].str.strip() == timepoint)]

                        condition_total_cells = len(full_condition_df)
                        condition_infected_total = len(full_condition_df[(full_condition_df[infection_name] == 1)])
                        condition_uninfected_total = len(full_condition_df[(full_condition_df[infection_name] == 0)])

                        above_thr_df = df[(df[condition_name].str.strip() == condition) &   
                                          (df[timepoint_name].str.strip() == timepoint) &
                                          (df['Spot Number'] > threshold[0])]

                        below_thr_df = df[(df[condition_name].str.strip() == condition) &   
                                          (df[timepoint_name].str.strip() == timepoint) &
                                          (df['Spot Number'] <= threshold[0])]

                        condition_dfs = [[full_condition_df, 'All Data'], 
                                         [above_thr_df, 'Above Thr'], 
                                         [below_thr_df, 'Below Thr']]


                        for condition_df in condition_dfs:

                            total_cells = len(condition_df[0])

                            if total_cells > 0:

                                total_infected = len(condition_df[0][condition_df[0][infection_name] == 1])
                                fraction_infected = total_infected / total_cells

                                spot_count = condition_df[0]['Spot Number'].sum()
                                mean = condition_df[0]['Spot Number'].mean()
                                median = condition_df[0]['Spot Number'].median()
                                max_spots = condition_df[0]['Spot Number'].max()
                                min_spots = condition_df[0]['Spot Number'].min()
                                stdev = condition_df[0]['Spot Number'].std()
                                variance = condition_df[0]['Spot Number'].var()
                                cv = (stdev / mean) * 100
                                fano = variance / mean
                                gini = gini_coefficient(condition_df[0]['Spot Number'].tolist())

                                stat, pvalue = stats.kstest(np.array(condition_df[0]['Spot Number'].tolist()), 'norm', N=total_cells)
                                skew = stats.skew(np.array(condition_df[0]['Spot Number'].tolist()))


                                fraction_of_total = total_cells / condition_total_cells


                                data = {'Replicate': replicate, 
                                        'Threshold': threshold[1], 'Threshold Value': threshold[0],
                                        'Probe': probe, 'Timepoint': timepoint, 
                                        'Condition': condition, 'Subset': condition_df[1],
                                        'Total Cell #': condition_total_cells, 'Subset Cell #': total_cells, 
                                        'Fraction of Total': fraction_of_total, 'Fraction Infected': fraction_infected,
                                        'Count': spot_count,
                                        'Mean': mean, 
                                        'Median': median, 
                                        'Max': max_spots, 
                                        'Min': min_spots, 
                                        'Stand. Dev.': stdev, 
                                        'Variance': variance, 
                                        'CoV': cv, 
                                        'Fano Factor': fano,
                                        'Gini': gini, 
                                        'KS Statistic': stat, 
                                        'KS pvalue': pvalue, 
                                        'Skew': skew}
                                metrics_data.append(data)


                                # Grab data from infection conditions and split between infected and uninfected cells
                                    # In the future, I'll subdivide this into two bins, low and high infected cells
                                if condition in infection_ids:

                                    # Infected Cells
                                    infected_condition_name =  f'{condition} Infected'

                                    infected_df = condition_df[0][(condition_df[0][infection_name] == 1)].copy() 
                                    infected_total = len(infected_df)

                                    infected_total_infected = len(condition_df[0][condition_df[0][infection_name] == 1])
                                    infected_fraction_infected = infected_total_infected / infected_total

                                    infected_spot_count = infected_df['Spot Number'].sum()
                                    infected_mean = infected_df['Spot Number'].mean()
                                    infected_median = infected_df['Spot Number'].median()
                                    infected_max = infected_df['Spot Number'].max()
                                    infected_min = infected_df['Spot Number'].min()
                                    infected_stdev = infected_df['Spot Number'].std()
                                    infected_variance = infected_df['Spot Number'].var()
                                    infected_cv = (infected_stdev / infected_mean) * 100
                                    infected_fano = infected_variance / infected_mean 
                                    infected_gini = gini_coefficient(infected_df['Spot Number'].tolist())

                                    infected_stat, infected_pvalue = stats.kstest(np.array(infected_df['Spot Number'].tolist()), 'norm', N=infected_total)
                                    infected_skew = stats.skew(np.array(infected_df['Spot Number'].tolist()))


                                    infected_fraction_of_total = infected_total / condition_infected_total

                                    data = {'Replicate': replicate, 
                                            'Threshold': threshold[1], 'Threshold Value': threshold[0],
                                            'Probe': probe, 'Timepoint': timepoint, 
                                            'Condition': infected_condition_name, 'Subset': condition_df[1],
                                            'Total Cell #': condition_infected_total, 'Subset Cell #': infected_total, 
                                            'Fraction of Total': infected_fraction_of_total, 'Fraction Infected': infected_fraction_infected,
                                            'Count': infected_spot_count,
                                            'Mean': infected_mean, 
                                            'Median': infected_median, 
                                            'Max': infected_max, 
                                            'Min': infected_min, 
                                            'Stand. Dev.': infected_stdev, 
                                            'Variance': infected_variance, 
                                            'CoV': infected_cv, 
                                            'Fano Factor': infected_fano,
                                            'Gini': infected_gini, 
                                            'KS Statistic': infected_stat, 
                                            'KS pvalue': infected_pvalue, 
                                            'Skew': infected_skew}
                                    metrics_data.append(data)


                                    # Uninfected cells
                                    uninfected_condition_name = f'{condition} Uninfected'

                                    uninfected_df = condition_df[0][(condition_df[0][infection_name] == 0)].copy()
                                    uninfected_total = len(uninfected_df)

                                    uninfected_total_infected = len(condition_df[0][condition_df[0][infection_name] == 1])
                                    uninfected_fraction_infected = uninfected_total_infected / uninfected_total

                                    uninfected_spot_count = uninfected_df['Spot Number'].sum()
                                    uninfected_mean = uninfected_df['Spot Number'].mean()
                                    uninfected_median = uninfected_df['Spot Number'].median()
                                    uninfected_max = uninfected_df['Spot Number'].max()
                                    uninfected_min = uninfected_df['Spot Number'].min()
                                    uninfected_stdev = uninfected_df['Spot Number'].std()
                                    uninfected_variance = uninfected_df['Spot Number'].var()
                                    uninfected_cv = (uninfected_stdev / uninfected_mean) * 100
                                    uninfected_fano = uninfected_variance / uninfected_mean 
                                    uninfected_gini = gini_coefficient(uninfected_df['Spot Number'].tolist())


                                    uninfected_stat, uninfected_pvalue = stats.kstest(np.array(uninfected_df['Spot Number'].tolist()), 'norm', N=infected_total)
                                    uninfected_skew = stats.skew(np.array(uninfected_df['Spot Number'].tolist()))


                                    uninfected_fraction_of_total = uninfected_total / condition_uninfected_total

                                    data = {'Replicate': replicate, 
                                            'Threshold': threshold[1], 'Threshold Value': threshold[0],
                                            'Probe': probe, 'Timepoint': timepoint, 
                                            'Condition': uninfected_condition_name, 'Subset': condition_df[1],
                                            'Total Cell #': condition_uninfected_total, 'Subset Cell #': uninfected_total, 
                                            'Fraction of Total': uninfected_fraction_of_total, 'Fraction Infected': uninfected_fraction_infected,
                                            'Count': uninfected_spot_count,
                                            'Mean': infected_mean, 
                                            'Median': uninfected_median, 
                                            'Max': uninfected_max, 
                                            'Min': uninfected_min, 
                                            'Stand. Dev.': uninfected_stdev, 
                                            'Variance': uninfected_variance, 
                                            'CoV': uninfected_cv, 
                                            'Fano Factor': uninfected_fano,
                                            'Gini': uninfected_gini,
                                            'KS Statistic': uninfected_stat, 
                                            'KS pvalue': uninfected_pvalue, 
                                            'Skew': uninfected_skew}
                                    metrics_data.append(data)



    metrics_df = pd.DataFrame(metrics_data)

    if save_dir is not None:
            todays_date = datetime.now().strftime("%Y%m%d")

            if thr_method is None:
                path = os.path.join(save_dir, f'All_metrics_{probe}_SpotNumber_AllExpressing_saved{todays_date}.csv')  
            else:    
                path = os.path.join(save_dir, f'All_metrics_{probe}_SpotNumber_Thresholded_saved{todays_date}.csv')
            
            metrics_df = pd.DataFrame(metrics_data)
            metrics_df.to_csv(path)

    return metrics_df

# Calculating the total number of cells that are included in a population of a plot 
def cell_numbers_calculation(df, replicates, timepoints, conditions, probes=None,
                             probe_name='Probe', infection_ids=['MOI-10'],
                             timepoint_name='Fixation Timepoint',
                             replicate_name='Experiment Date', 
                             condition_name='Condition'):
    """
    This will return a dataframe with the total cells in a condition per timepoint per replicate.
    
    df: dataframe, single cell data; can be single probe or multiple probes compiled into single dataframe
    replicates: list of int, the replicate numbers usually a numerical date, ex: 20241010
    timepoints: list of str, the timepoints in the dataset you want to sum
    conditions: list of str, the conditions in the dataset you want to sum
    probes: list of str, the probes in the dataset you want to sum
    probe_name: str, column name for what is being measured, ex: p65, iNOS, etc.
    timepoint_name: str, column name, assumes there are multiple timepoints
    replicate_name: str, column name, usually the date
    condition_name: str, column name
    
    returns: dataframe
    
    """
    if probes is None:
        raise ValueError('Need to provide a list of probes, even if its just one.')
    
    cell_numbers = []

    for probe in probes:
        for replicate in replicates:
            for timepoint in timepoints:
                for condition in conditions:
                    condition_df = df[(df[probe_name].str.strip() == probe) & 
                                      (df[condition_name].str.strip() == condition) & 
                                      (df[timepoint_name].str.strip() == timepoint) & 
                                      (df[replicate_name] == replicate)]

                    total_cells = len(condition_df)

                    cell_num = {'Probe': probe,
                                'Replicate': replicate, 
                                'Condition': condition, 
                                'Timepoint': timepoint, 
                                'Total Cell #': total_cells}
                    cell_numbers.append(cell_num)

                    if condition in infection_ids:
                        infected_df = condition_df[(condition_df['Infection Class'] == 1)].copy()
                        infected_total = len(infected_df)
                        infected_condition_name = f'{condition} Infected'
                        infected_df[condition_name] = infected_condition_name

                        cell_num = {'Probe': probe,
                                    'Replicate': replicate, 
                                    'Condition': f'{condition} Infected', 
                                    'Timepoint': timepoint, 
                                    'Total Cell #': infected_total}
                        cell_numbers.append(cell_num)

                        uninfected_df = condition_df[(condition_df['Infection Class'] == 0)].copy()
                        uninfected_total = len(uninfected_df)
                        uninfected_condition_name = f'{condition} Uninfected'
                        uninfected_df[condition_name] = uninfected_condition_name

                        cell_num = {'Probe': probe,
                                    'Replicate': replicate, 
                                    'Condition': f'{condition} Uninfected', 
                                    'Timepoint': timepoint, 
                                    'Total Cell #': uninfected_total}
                        cell_numbers.append(cell_num)

    cell_numbers_df = pd.DataFrame(cell_numbers)

    return cell_numbers_df

# Plotting the number of total cells/values for each population on a plot
def cell_numbers_plotted(ax, df, x_order, x_name, hue_order, hue_name, groupby_cols=['Probe', 'Timepoint', 'Condition'], total_col='Total Cell #',
                         spacing=0.22, fontsize=10, color='k', text_plt='N = ', pad=None):
    """
    This function will plot the total cell numbers on the plot for population at the bottom of the patch
    
    ax: plot, the plot you want the numbers plotted onto
    df: dataframe, summary df usually from cell_numbers_calculation()
    x_order: list of str, order you want the x-axis plotted
    x_name: str, the name of what is being plotted on the x-axis
    hue_order: list of str, order you want the hues plotted
    hue_name: str, the name of what is being used as a hue
    groupby_cols: list of str, column names used to group by 
    total_col: str, column name of the total number of cells in the population
    spacing: int, the number of space between the labels
    fontsize: int, size of plotted text
    color: str, color for the text plotted 
    text_plt: string, the text in front of the cell numbers

    returns: plot text element
    """
    
    total_numbers_df = df.groupby(groupby_cols)[[total_col]].sum().reset_index()

    number_hues = len(hue_order)

    for x_tick in x_order:

        if hue_order is None:
            total_cell_number = total_numbers_df[(total_numbers_df[x_name] == x_tick)][total_col].values[0]
            x_position = ax.get_xticks()[x_order.index(x_tick)]
            ymin, _ = ax.get_ylim()
            ax.text(x_position, ymin, f'{text_plt}{total_cell_number}', ha='center', va='bottom', 
                        fontsize=fontsize, color=color)
        else:
            for hue in hue_order:
                total_cell_number = total_numbers_df[(total_numbers_df[hue_name] == hue) & 
                                                    (total_numbers_df[x_name] == x_tick)][total_col].values[0]
                # Base x position
                x_base = ax.get_xticks()[x_order.index(x_tick)]

                # Compute offset
                hue_index = hue_order.index(hue)
                center_offset = (number_hues - 1) / 2
                offset = (hue_index - center_offset) * spacing
                x_position = x_base + offset

                # Annotate
                ymin, _ = ax.get_ylim()
                if pad != None:
                    ymin = ymin + pad
                    ax.text(x_position, ymin, f'{text_plt}{total_cell_number}', ha='center', va='bottom', 
                            fontsize=fontsize, color=color)
                else:
                    ax.text(x_position, ymin, f'{text_plt}{total_cell_number}', ha='center', va='bottom', 
                            fontsize=fontsize, color=color)
            
# Plotting the fraction of cells/values for each population on a plot
def cell_percent_expressing_plotted(ax, df, x_order, x_name, hue_order, hue_name, groupby_cols=['Probe', 'Timepoint', 'Condition'], 
                                      total_col='Total Cell #', total_on_col='Total On', pad=0, spacing=0.22, fontsize=10, color='k'):
    """
    This function will plot the % cell expressing on the plot for populations at the top of the patch
    
    ax: plot, the plot you want the numbers plotted onto
    df: dataframe, summary df usually from cell_numbers_calculation()
    x_order: list of str, order you want the x-axis plotted
    x_name: str, the name of what is being plotted on the x-axis, ex: 'Condition'
    hue_order: list of str, order you want the hues plotted
    hue_name: str, the name of what is being used as a hue
    groupby_cols: list of str, column names used to group by 
    total_col: str, column name of the total number of cells in the population 
    total_on_col: str, column name of the total nuumber of cells ON
    spacing: int, the number of space between the labels
    fontsize: int, size of plotted text
    color: str, color for the text plotted

    returns: plot text element
    """
    
    total_numbers_df = df.groupby(groupby_cols)[[total_col]].sum().reset_index()
    total_on_numbers_df = df.groupby(groupby_cols)[[total_on_col]].sum().reset_index()

    percent_on_df = pd.merge(total_numbers_df, total_on_numbers_df, on=groupby_cols)

    percent_on_df['% Expressing'] = round(((percent_on_df[total_on_col] / percent_on_df[total_col]) * 100), 1)


    number_hues = len(hue_order)

    for x_tick in x_order:
        
        for hue in hue_order:

            percent_on = percent_on_df[(percent_on_df[hue_name] == hue) & 
                                        (percent_on_df[x_name] == x_tick)]['% Expressing'].values[0]

            # Base x position
            x_base = ax.get_xticks()[x_order.index(x_tick)]

            # Compute dynamic offset
            if number_hues == 1:
                x_position = x_base
            
            else:
                hue_index = hue_order.index(hue)
                center_offset = (number_hues - 1) / 2
                offset = (hue_index - center_offset) * spacing
                x_position = x_base + offset

            # Annotate
            _, ymax = ax.get_ylim()
            ax.text(x_position, ymax + pad, f'{percent_on}%', ha='center', va='top', 
                    fontsize=fontsize, color=color)
                
# Getting mean and median spot counts per replicate
def spot_average(spots_dfs, timepoints, conditions, col_name='Spot Number', replicate_name='Experiment Number',
                      timepoint_name='Fixation Timepoint', condition_name='Condition'):
    """

    """
    
    spots_data = []

    for spots_df in spots_dfs:
        for timepoint in timepoints:
            for condition in conditions:

                df = spots_df[(spots_df[timepoint_name] == timepoint) & 
                                    (spots_df[condition_name] == condition)]

                total_cells = len(df)

                mean = df[col_name].mean()
                median = df[col_name].median()
                replicate = df[replicate_name].unique()

                data = {'Replicate': replicate[0], 'Timepoint': timepoint, 'Condition': condition, 
                        'Total Cells': total_cells, 
                        'Mean': mean, 'Median': median}
                spots_data.append(data)
            
    spot_means_df = pd.DataFrame(spots_data)

    return spot_means_df

# Mean normalizing values per timepoint by condition
def mean_normalize(datas, metric='Spot Number', timepoint_name='Fixation Timepoint', 
                             condition_name='Condition'):
    """
    This was build with smFISH in mind. 

    datas: list of dataframes, the dataframes with single cell data
    metric: str, the name of the column you want to mean normalize
    timepoint_name: str, column name
    condition_name: str, column name

    returns: list of datas, compiled dataframe
    """

    datas_mean_normalized = []
    
    for df in datas:
        
        replicate_df = pd.DataFrame()
        timepoints = df[timepoint_name].unique().tolist()
        conditions = df[condition_name].unique().tolist()

        for timepoint in timepoints:
            for condition in conditions:

                condition_df = df[(df[condition_name].str.strip() == condition) & 
                                  (df[timepoint_name].str.strip() == timepoint)]

                condition_df_mean_normalized = condition_df.copy()
                condition_df_mean_normalized[metric] = condition_df_mean_normalized[metric].fillna(0)
                
                mean = condition_df[metric].mean() 
                new_mean_col = f'{metric} Mean'
                condition_df_mean_normalized[new_mean_col] = mean

                divide_col = f'{metric} Divide by Mean'
                condition_df_mean_normalized[divide_col] = condition_df_mean_normalized[metric].apply(lambda x: x / mean)

                subtract_col = f'{metric} Subtract the Mean'
                condition_df_mean_normalized[subtract_col] = condition_df_mean_normalized[metric].apply(lambda x: x - mean)

                replicate_df = pd.concat([replicate_df, condition_df_mean_normalized], ignore_index=True)
                    
        datas_mean_normalized.append(replicate_df)
        
    df_mean_normalized = pd.concat(datas_mean_normalized, ignore_index=True)

    return datas_mean_normalized, df_mean_normalized

# Classify expression of single cells into low, medium, high 
def binning_expression(df, med_thresh=None, high_thresh=25):
    """
    Classifying single cell expression based on provided thresholds. Threshold values will be attributed to the lower bin.
    ex: a high threshold of 25 means that cells 25 and under are low and cells 26 and over are high.  

    """
    not_classified = []

    for i, row in df.iterrows():
        mrna_number = row['Spot Number']
        date = row['Experiment Number']
        timepoint = row['Fixation Timepoint']
        position = row['Position']
        cell_label = row['Label']

        if med_thresh != None:
            med_thresh_plus1 = med_thresh + 1
            high_thresh_plus1 = high_thresh + 1

            if mrna_number == 0:
                df.loc[i, 'Spot Level'] = 'Non-expressing'

            elif 1 <= mrna_number <= med_thresh:
                df.loc[i, 'Spot Level'] = 'Low'

            elif med_thresh_plus1 <= mrna_number <= high_thresh:
                df.loc[i, 'Spot Level'] = 'Med'

            elif high_thresh_plus1 <= mrna_number:
                df.loc[i, 'Spot Level'] = 'High'

            else:
                df.loc[i, 'Spot Level'] = 'Not Classified'        

                not_classified.append(row)
                print(f'\n {date} {timepoint} {position}: cell-{cell_label}')     
                print('   DOES NOT FALL IN A CATEGORY')   

        else:

            high_thresh_plus1 = high_thresh + 1

            if mrna_number == 0:
                df.loc[i, 'Spot Level'] = 'Non-expressing'

            elif 1 <= mrna_number <= high_thresh:
                df.loc[i, 'Spot Level'] = 'Low'

            elif high_thresh_plus1 <= mrna_number:
                df.loc[i, 'Spot Level'] = 'High'

            else:
                df.loc[i, 'Spot Level'] = 'Not Classified'        

                not_classified.append(row)
                print(f'\n {date} {timepoint} {position}: cell-{cell_label}')     
                print('   DOES NOT FALL IN A CATEGORY')  

    not_classified_df = pd.DataFrame(not_classified)

    if len(not_classified_df) > 0:
        print('Returning list containing df and non_classified_df')
        return [df, not_classified_df]
    else:
        return df

# Calculating the fraction of cells 
def binned_fractions(df_input, conditions, med_thresh, high_thresh, replicate_name='Experiment Number'):
    
    """
    This returns fractions of cells in each bin per condition.  
    
    """

    fraction_data = []
    
    for condition in conditions: 
        
        df = df_input.loc[df_input['Condition'] == condition]

        probe = df['Probe'].unique().tolist()[0]
        timepoint = df['Fixation Timepoint'].unique().tolist()[0]
        condition = df['Condition'].unique().tolist()[0]


        replicate = df[replicate_name].unique()
        if len(replicate) == 1:
            replicate = replicate[0]
        else:
            replicate = 'Pooled'

        total_cells = len(df)

        total_off = len(df[df['Spot Number'] == 0])
        fraction_off = total_off / total_cells

        total_basal = len(df[(df['Spot Number'] > 0) & (df['Spot Number'] <= med_thresh)])
        fraction_basal = total_basal / total_cells

        total_95 = len(df[(df['Spot Number'] > med_thresh) & (df['Spot Number'] <= high_thresh)])
        fraction_95 = total_95 / total_cells

        total_95p = len(df[df['Spot Number'] > high_thresh])
        fraction_95p = total_95p / total_cells

        data = {'Probe': probe, 
                'Replicate': replicate, 
                'Timepoint': timepoint, 
                'Condition': condition, 
                'Total Cell #': total_cells, 

                'Off': fraction_off, 
                'Total # Off': total_off,

                'Basal': fraction_basal, 
                'Total Basal #': total_basal,

                '95th': fraction_95, 
                'Total 95th #': total_95, 

                '95th +': fraction_95p, 
                'Total 95th + #': total_95p,

                'Off Threshold': 0, 
                'Basal Threshold': med_thresh, 
                '95th Threshold': high_thresh}

        fraction_data.append(data)
            
        
    fraction_df = pd.DataFrame(fraction_data)
    
    return fraction_df
    
def synergy_scores (df, singles, duals, bin_frac_name='95th +', replicate_name='Replicate'):  
    
    """
    Code is essentially from KL, just modified a bit to loop through replicates of my data.
    """
    
    replicate = df[replicate_name].unique()
    if len(replicate) == 1:
        replicate = replicate[0]
    else:
        replicate = 'Pooled'
    
    treatments = []
    synergy_scores = []
    
    m2_data = df[df['Condition'] == 'IL-4+IL-10'].iloc[0]
    m2_frac = m2_data[bin_frac_name]
    
    m0_data = df[df['Condition'] == 'Untreated'].iloc[0]
    m0_frac = m0_data[bin_frac_name]
    
    
    for single, dual in zip(singles, duals):

        single_data = df[df['Condition'] == single].iloc[0]
        dual_data = df[df['Condition'] == dual].iloc[0]

        # First need to get fractions in each gp so that we can calculate expected fraction
        single_frac = single_data[bin_frac_name]
        dual_frac = dual_data[bin_frac_name]

        # Now find expected fraction based on single treatments
        p_expected = m2_frac + single_frac - m0_frac
        synergy_score = dual_frac - p_expected

        treatments.append(dual)
        synergy_scores.append(synergy_score)

    results_df = pd.DataFrame({'Replicate': replicate, 
                               'Treatment': treatments, 
                               'Synergy Score': synergy_scores})
    return results_df


# Rarely needed functions

# Calculating the total cell numbers to plot where there are multiple probes as hues within the same experiment/folder
def multi_fish_probe_cell_numbers(spots_dir, probes, timepoint, conditions, 
                                  timepoint_name='Fixation Timepoint', 
                                  replicate_name='Experiment Date'):
    """
    This was build specifically for smFISH data.
    This will calcualate the cell numbers of multiple probes from multiple replicates.

    spots_dir: str, the directory containing replicate single cell data
    probes: list of str, the probes you want to calculate cell numbers for
    timepoint: str, the timepoint you want to isolate
    conditions: list of str, the conditions you want cell number for, MOI-10 can stay as singple pop.
    timepoint_name: str, column name
    replicate_name: str, column name

    returns: dataframe

    """
    cell_numbers_df = pd.DataFrame()

    for probe in probes:
        
        probe_df = pd.DataFrame()
        probe_df_names = [d for d in os.listdir(spots_dir) if probe in d and not d.startswith('.')]
        
        for replicate in probe_df_names:
            
            df_path = os.path.join(spots_dir, replicate)
            df = pd.read_csv(df_path, index_col=0, header=0)
            
            tp_df = df.loc[df[timepoint_name].str.strip() == timepoint]
            
            probe_df = pd.concat([probe_df, tp_df])
        
        replicates = probe_df[replicate_name].unique()
        
        probe_cell_numbers_df = cell_numbers_calculation(probe_df, replicates=replicates, probes=[probe], conditions=conditions, 
                                                         replicate_name=replicate_name, timepoints=[timepoint], timepoint_name=timepoint_name)
        
        cell_numbers_df = pd.concat([cell_numbers_df, probe_cell_numbers_df], ignore_index=True)

    return cell_numbers_df

# Add text with the number of data points, i.e. cells, that are in the subplots of a facet grid
def facetgrid_cell_number_individual_tps(data, 
                                         x_pos=0.7, 
                                         y_pos=0.9, 
                                         number_of='cells', 
                                         fontsize=10, **kws):
    """
    Called within the facetgrid setup, ex:
        grid = sns.FacetGrid(df)
        grid.map(sns.histplot, 'Median Nucleus/Cytoplasm Ring')
        grid.map_dataframe(facetgrid_cell_number_individual_tps, fontsize=16)
    
    data: you don't need to specifically input this, automatically input by the sns.FacetGrid() function
    x: int, the x coordinate where you want the text to be on the subplot
    y: int, the y coordinate where you want the text to be on the subplot
    number_of: string, the name of what you are counting, default
    fontsize: int, the fontsize of the text
    
    The default coordiantes are for a facet grip with an aspect=1.5 and the text appears in the upper right
    """
    
    n = len(data)
    ax = plt.gca()
    ax.text(x_pos, y_pos, f"N = {n} {number_of}", transform=ax.transAxes, fontsize=fontsize)
      
# Specifically for when there are multiple hues, i.e. timepoints, on a subplot in a facet grid
# Add text with the number the data points, aka cells, that are in the subplots of a facet grid
def facetgrid_cell_number_combined_tps(data, 
                                       col_name='Fixation_Timepoint', 
                                       fontsize=10, 
                                       number_of='cells',
                                       tps_x={'2hr': 0.7, '22hr': 0.675}, 
                                       tps_y = {'2hr': 0.9, '22hr': 0.8}, **kws):
    """
    Called within the facetgrid setup, ex:
        grid = sns.FacetGrid(df)
        grid.map(sns.histplot, 'Median Nucleus/Cytoplasm Ring')
        grid.map_dataframe(facetgrid_cell_number_combined_tps, number_of='spots')
        
    This only works if the hue name has no spaces. 
    When I call the function, I make sure to temporarly replace any spaces with an underscore in a temp df.
        ex: 'Fixation Timepoint' --> 'Fixation_Timepoint'
        
    data: you don't need to specifically input this, automatically input by the sns.FacetGrid() function
    fontsize: int, the fontsize of the text
    number_of: str, the name of what you are counting, default = cells
    tps_x: dict, hue names as they apear in the df being plotted and their corresponding x coordinate
    tps_y: dict, hue names as they apear in the df being plotted and their corresponding y coordinate
    
    The default coordiantes are for a facet grip with an aspect=1.5 and the text appears in the upper right   
    """
    
    tp = str(data[col_name].unique()[0])
        
    x = tps_x.get(tp, 0.5)
    y = tps_y.get(tp, 0.5)

    n = len(data)
    ax = plt.gca()
    ax.text(x, y, f"{tp}: N = {n} {number_of}", transform=ax.transAxes, fontsize=fontsize)

# Shift intensity values based on means of the background 
def background_shift(bg_path, sc_dir, probe, bg_metric='Median', sc_col='Nuclear Median Intensity', 
                     rep_col='Experiment Date', replace_nan=None, replace_value=None, col_name=None, 
                     rename_infected=False):
    """
    This is for getting background shifted dataframes. You input a dataframe with background data.
    I then use the calling_dfs function to open the single cell data, so all those parameters are included. 
    Using the means of the distributions of background data, I take the difference between each replicate 
        and the highest and add it to the values in that replicate.
    
    bg_path: string, path to the dataframe of the background data, combined for all replicates. cols: Experiment Date, Position, Metric, Value
    sc_dir: string, path to the directory with the single cell data
    probe: str, the probe you want to get dataframes, assumes files names have the probe in the name
    bg_metric: str, metric from the baground dataframe to get the mean of
    sc_col: str, column name of the IF metric to shift
    rep_col: str, name of the column that IDs the various replicates, should between background and single cell dfs
    replace_nan: bool, set to True if you want a specified column to have nans replaced with a specified value
    replace_value: int, value you want to replace nans with if replace_nan is set to True
    col_name: str, column name you want to replace nans in if replace_nan is set to True
    rename_infected: bool, set to True if you want the dataframes returned to have the MOI condition labeled by infection status
        Ex: MOI-10 --> MOI-10 Infected or MOI-10 Uninfected
        Assumed the infection classifing column is called 'Infection Class' and the infection condition name includes MOI
    """

    bg_df = pd.read_csv(bg_path, header=0)
    
    sc_datas, _ = calling_dfs(sc_dir, probe, replace_nan=replace_nan, replace_value=replace_value, 
                                 col_name=col_name, rename_infected=rename_infected)
    
    reps = bg_df[rep_col].unique().tolist()
    
    mean_data = []
    for rep in reps:
        mean = bg_df[(bg_df[rep_col] == rep) & (bg_df['Metric'] == bg_metric)]['Value'].mean()
        data = {'Rep': rep, 'Mean': mean}
        mean_data.append(data)

    max_mean = max(item['Mean'] for item in mean_data)

    bg_diff_values = [{'Rep': item['Rep'], 'Difference': max_mean - item['Mean']} 
                      for item in mean_data if item['Mean'] != max_mean]

    reps_to_shift = [item['Rep'] for item in bg_diff_values]

    new_col = f'{sc_col} Shifted'

    datas = []

    for df in sc_datas:
        rep = df['Experiment Date'].unique()[0]

        if rep in reps_to_shift:
            shift_value = [item['Difference'] for item in bg_diff_values if item['Rep'] == rep][0]
            df['Shift Difference'] = shift_value
            df[new_col] = df[sc_col].apply(lambda x: x + shift_value)
        else:
            df['Shift Difference'] = 0
            df[new_col] = df[sc_col].apply(lambda x: x)

        datas.append(df)

    full_df = pd.concat(datas, ignore_index=True)
    
    return datas, full_df


