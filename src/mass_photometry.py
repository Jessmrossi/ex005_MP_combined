import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import glob as glob
import numpy as np
import os as os


def file_reader(input_folder, data='mp', keep_unbinding=False): 
    """will import data

    Args:
        input_folder (directory): where data is stored
        data_type (str): what data will be used to plot, needs to be either 'hist', 'TDP', 'transition_frequency'
        or 'other'. 

    Returns:
        dataframe: dataframe with data to be used in subseqeunt codes
    """
    filenames = glob.glob(input_folder + "/*.csv")
    dfs = []
    for filename in filenames:
        molecule_number = filename.split('\\')[1].split('_')[0]
        hist_data = pd.read_csv(filename)
        hist_data.dropna(subset=['x_coords'], inplace=True)
        hist_data['sample#'] = molecule_number
        dfs.append(hist_data) ### will error if forward slash (e.g. "/s+")
    test = pd.concat(dfs)
    test_dfs = pd.DataFrame(test)
    if data=='mp':
        # filter data to collect only binding events
        test_dfs['treatment'] = test_dfs['sample#'].map(sample_map)
        if keep_unbinding==False:
            test_dfs['contrasts'] = test_dfs['contrasts']*-1
            test_dfs = test_dfs[test_dfs['contrasts']>=0].copy()
        else:
            test_dfs = test_dfs
    return test_dfs

def plot_hist_subplots(filtered_df, tokeep, color_pal=None, palette=None, save_loc=None, plot_binding=True, log=False, xaxis=(0.001, 0.1), num_bins=50, sharey=True, bin_width=None):
    mol_count = dict(filtered_df.groupby('treatment')['contrasts'].count())
    fig, axes = plt.subplots(len(tokeep), 1, sharex=True, sharey=sharey, figsize=(6, len(tokeep) * 1))
    ratio = {treatment: (filtered_df[(filtered_df['treatment'] == treatment) & (filtered_df['contrasts'] < 0)].shape[0] /
                         filtered_df[filtered_df['treatment'] == treatment].shape[0])
             for treatment in tokeep}
    # Ensure axes is always iterable
    axes = np.atleast_1d(axes)
    
    # Define bins dynamically based on scale
    if bin_width:
        bins = np.arange(xaxis[0], xaxis[1] + bin_width, bin_width)
    elif log:
        bins = np.logspace(np.log10(xaxis[0]), np.log10(xaxis[1]), num=num_bins)
    else:
        bins = np.linspace(xaxis[0], xaxis[1], num=num_bins)

    # Avoid modifying the original dataframe
    plot_df = filtered_df.copy()
    if plot_binding:
        if (plot_df['contrasts'] < 0).any():  # Check if contrasts have already been multiplied
            plot_df['contrasts'] = plot_df['contrasts'] * -1
        plot_df = plot_df[plot_df['contrasts'] >= 0].copy()
    
    for i, treatment in enumerate(tokeep):
        filt_df = plot_df[plot_df['treatment'] == treatment]
        
        # Determine color based on color_pal or palette
        if color_pal and treatment in color_pal:
            color = color_pal[treatment]
        elif palette:
            color = sns.color_palette(palette, len(tokeep))[i]
        else:
            color = None  # Default color
        
        sns.histplot(
            data=filt_df,
            x='contrasts',
            bins=bins,
            stat='probability',
            edgecolor='black',
            common_norm=False,
            common_bins=True,
            hue_order=tokeep,
            linewidth=2,
            ax=axes[i],  # This will now work even if there's only one subplot
            color=color,
            log_scale=False
        )
        axes[i].legend([f'{treatment}, n={mol_count[treatment]}, ratio={round(ratio[treatment], 2)}'], loc='best', fontsize=8, frameon=False)
        axes[i].set_ylabel('')
    
    fig.text(0.08, 0.5, 'Probability', va='center', ha='center', rotation='vertical', fontsize=12)
    if log:
        plt.xscale('log')
    plt.xlabel('Contrast')
    plt.xlim(xaxis)
    plt.tight_layout(rect=[0.1, 0, 1, 1])
    if save_loc:
        fig.savefig(f'{save_loc}/histogram_log{log}.svg', dpi=600)
        fig.savefig(f'{save_loc}/histogram_log{log}.png', dpi=600)
    plt.show()
    return bins, plot_df, ratio

def fit_binding_gaussians_subplot(filtered_df, treatments, plot_export, num_bins=50, xaxis=(-0.6, 0.6), max_components=5, log=False, outlier_x_threshold=None, sharey=True, covariance_type='full', regularization=1e-6):
    """
    Fits data to Gaussian distributions using GMM and plots histograms with Gaussian fits for multiple treatments.
    Args:
        covariance_type (str): Type of covariance to use in GMM ('full', 'tied', 'diag', 'spherical').
        regularization (float): Regularization parameter to prevent singular covariance matrices.
    """
    num_rows, num_cols = -(-len(treatments) // 2), 2  # Calculate rows for 2 columns
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(12, 4 * num_rows), sharex=True, sharey=sharey)
    axes = axes.flatten()

    for i, treatment in enumerate(treatments):
        ax = axes[i]
        # Filter and preprocess data
        data = filtered_df.query("treatment == @treatment and contrasts < 0 and @xaxis[0] <= contrasts <= @xaxis[1]")['contrasts'].values
        if outlier_x_threshold:
            data = data[np.abs(data) <= outlier_x_threshold]
        if data.size == 0:
            ax.set_title(f"No valid data for {treatment}")
            continue

        # Fit GMM and select the best model
        gmm = min((GaussianMixture(n, covariance_type=covariance_type, reg_covar=regularization, random_state=42).fit(data.reshape(-1, 1)) for n in range(1, max_components + 1)),
                  key=lambda m: m.bic(data.reshape(-1, 1)))
        print(f"Optimal Gaussians for {treatment}: {gmm.n_components}")

        # Plot histogram
        bins = np.logspace(np.log10(xaxis[0]), np.log10(xaxis[1]), num_bins) if log else np.linspace(xaxis[0], xaxis[1], num_bins)
        hist, bin_edges = np.histogram(data, bins=bins, density=True)
        ax.bar(bin_edges[:-1], hist, width=np.diff(bin_edges), alpha=0.6, color='gray', edgecolor='black', label='Histogram')

        # Plot Gaussian components and their sum
        x = np.linspace(xaxis[0], xaxis[1], 1000)
        total_gaussian = sum(weight * norm.pdf(x, mean, np.sqrt(cov)) for mean, cov, weight in zip(gmm.means_.flatten(), gmm.covariances_.flatten(), gmm.weights_))
        for mean, cov, weight in zip(gmm.means_.flatten(), gmm.covariances_.flatten(), gmm.weights_):
            ax.plot(x, weight * norm.pdf(x, mean, np.sqrt(cov)), label=f"Mean: {mean:.4f}, Weight: {weight:.2f}")
        ax.plot(x, total_gaussian, 'k--', label="Sum of Gaussians")

        ax.set_title(f"Gaussian Fit for {treatment}")
        ax.set_xlabel("Contrast")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8, loc='upper left')

    # Hide unused subplots
    for ax in axes[len(treatments):]:
        ax.axis('off')

    plt.tight_layout()
    plt.savefig(f'{plot_export}/gaussian_fit_subplots.png', dpi=600)
    plt.savefig(f'{plot_export}/gaussian_fit_subplots.svg', dpi=600)
    plt.show()



font = {'weight' : 'normal'}
plt.rcParams['font.sans-serif'] = "Arial"
plt.rcParams['font.family'] = "sans-serif"
plt.rc('font', **font)
plt.rcParams['svg.fonttype'] = 'none'
# --------------------------------- Input required info --------------------------------------

input_folder = 'Z:/Chaperone_subgroup/NickM/Chaperones/Mass_photometer/250603_trial/csv/csvs'
# condition will be saved in a seperate folder, so make sure it is unique
condition = 'chaperones_alone' # 'KJ_titration', '1in10_dilution', 'crosslinking', 'controls'
sample_map = {
    # chaperones_alone
    '001':'DnaJ_150nM', 
    '005':'DnaJ_300nM', 
    '006':'DnaK_150nM', 
    '007':'DnaK_75nM',
    '008':'DnaK_50nM'


    # complexes
    # '010':'1in20_KJ', 
    # '011':'1in10_KJ',
    # '017':'1in20_KJ_5min', 
    # '018':'1in10_KJ_10min',

    # crosslinking and controls
    # '004':'1in10_KJ',
    # '019':'1in10_KJ_Xlink',
    # '026':'1in20_KJ_Xlink',
    # '021':'1in10_KJ_noFluc',
    # '025':'1in10_KJ_noFluc_Xlink',



}

test = file_reader(input_folder, keep_unbinding=True)
filtered_df = test[test['treatment'].isin(sample_map.values())]


toexclude = ['']

unique_elements = list(set(list(sample_map.values())) ^ set(toexclude))  # OR set1.symmetric_difference(set2)
filtered_df = test[(test['treatment'].isin(unique_elements))]

# color_pal is used for providing colors for each treatment in the histogram plots.
color_pal = {
    'DnaJ_300nM':'skyblue', 
    'DnaK_150nM':'royalblue', 
    'DnaK_75nM':'darkorange', 
    '30nMJ_150nMK_25nMF_events':'grey', 
    '60nMJ_300nMK_50nMF_events':'green', 
    # 'KJ_noPi_1in20_GrpE':'black',
    # 'KJ_noPi_1in20_40min':'blue',
    # 'KJ_noPi_1in40':'red',
    # 'DnaK_1in30':'red',
    # 'apo_DnaK':'orange',
    # 'DnaK_ATP':'orange',
}

plot_export = f'{input_folder}/{condition}/'
if not os.path.exists(plot_export):
    os.makedirs(plot_export)
# Example call
bins, plot_df, ratio = plot_hist_subplots(filtered_df, 
                   list(sample_map.values()), 
                   plot_binding=False,
                   color_pal=None, 
                   palette='BuPu',
                   save_loc=plot_export, 
                   xaxis=(-0.005, 0.005), 
                   log=False, 
                   sharey=False, 
                   num_bins=75, 
                   bin_width=None) # for log,  xaxis=(0.001, 0.04)

# Example call
bins, plot_df, ratio = plot_hist_subplots(filtered_df, 
                   list(sample_map.values()), 
                   plot_binding=True,
                   color_pal=None, 
                   palette='BuPu',
                   save_loc=plot_export, 
                   xaxis=(0.001, 0.05), 
                   log=True, 
                   sharey=False, 
                   num_bins=75, 
                   bin_width=None) # for log,  xaxis=(0.001, 0.04)



from sklearn.mixture import GaussianMixture
from scipy.stats import norm
# Example call
fit_binding_gaussians_subplot(filtered_df, list(sample_map.values()), plot_export, num_bins=150, xaxis=(-0.03, 0.0), max_components=4, log=False, sharey=False, regularization=1e-7)




