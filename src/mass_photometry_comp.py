import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import glob as glob
import numpy as np
import os as os
from sklearn.mixture import GaussianMixture
from scipy.stats import norm

def file_reader_compiled(input_folder): 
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
    for i, filename in enumerate(filenames):
        hist_data = pd.read_csv(filename)
        hist_data['repeat'] = i
        hist_data['date'] = filename.split('\\')[-1].split('_')[0]  # Extract date from filename
        dfs.append(hist_data) ### will error if forward slash (e.g. "/s+")
    test = pd.concat(dfs)
    test_dfs = pd.DataFrame(test)
    return test_dfs

def combine_technical_repeats(data):
    data['Directory'] = data['Directory'].str.replace('\\', '/')
    data.dropna(inplace=True)
    compiled_df = []
    for (sample, concentration, buffer, directory), df in data.groupby(['Sample', 'Concentration', 'Buffer', 'Directory']):
        imported_data = file_reader_compiled(directory)
        imported_data["treatment"] = sample
        imported_data["concentration"] = concentration
        imported_data["buffer"] = buffer
        compiled_df.append(imported_data)
    compiled_df = pd.concat(compiled_df)
    return compiled_df

def generate_repeat_metrics(compiled_df, binding_ratio_thresh=0.65):
    metrics_map = {}
    for (treatment, repeat), df in compiled_df.groupby(['treatment', 'repeat']):
        metrics_map[(treatment, repeat)] = {
        'binding_ratio': df[df['contrasts'] < 0].shape[0] / df.shape[0],
        'event_count': df[df['contrasts'] < 0].shape[0]
    }

    compiled_df['binding_ratio'] = compiled_df.apply(
    lambda row: metrics_map.get((row['treatment'], row['repeat']), {}).get('binding_ratio', np.nan), axis=1)
    compiled_df['event_count'] = compiled_df.apply(
    lambda row: metrics_map.get((row['treatment'], row['repeat']), {}).get('event_count', np.nan), axis=1)

    binding_ratio_thresh = 0.65
# Drop rows where binding_ratio is less than 0.7
    filtered_treatments = compiled_df[compiled_df['binding_ratio'] < binding_ratio_thresh]['treatment'].unique()
    if len(filtered_treatments) > 0:
        print(f"Rows with binding_ratio < {binding_ratio_thresh} were dropped for treatments: {', '.join(filtered_treatments)}")

    compiled_df = compiled_df[compiled_df['binding_ratio'] >= binding_ratio_thresh].copy()
    compiled_df.dropna(subset=['x_coords'], inplace=True)
    return compiled_df

def fit_binding_gaussians_subplot(df, treatments, plot_export, palette='BuPu', num_bins=50, xaxis=(-0.6, 0.6), max_components=5, outlier_x_threshold=None, sharey=True, covariance_type='full', regularization=1e-6, fit_column='contrasts', min_weight_threshold=0.01):
    """
    Fits data to Gaussian distributions using GMM and plots histograms with Gaussian fits for multiple treatments.
    Args:
        covariance_type (str): Type of covariance to use in GMM ('full', 'tied', 'diag', 'spherical').
        regularization (float): Regularization parameter to prevent singular covariance matrices.
        fit_column (str): Column to perform Gaussian fitting on ('contrasts' or 'masses_kDa').
        min_weight_threshold (float): Minimum weight threshold to include a Gaussian component in the plot.
    """
    num_rows, num_cols = -(-len(treatments) // 2), 2  # Calculate rows for 2 columns
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(12, 4 * num_rows), sharex=True, sharey=sharey)
    axes = axes.flatten()

    for i, treatment in enumerate(treatments):
        ax = axes[i]
        # Filter and preprocess data
        data = df.query(f"treatment == @treatment and @xaxis[0] <= {fit_column} <= @xaxis[1]")[fit_column].values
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
        sns.histplot(data=data, 
                     bins=num_bins, 
                     stat='density', 
                     fill=True, 
                     element='poly', 
                     edgecolor='black', 
                     alpha=0.6, 
                     ax=ax, 
                     color=palette[treatment])

        # Plot Gaussian components and their sum
        x = np.linspace(xaxis[0], xaxis[1], 1000)
        total_gaussian = sum(weight * norm.pdf(x, mean, np.sqrt(cov)) for mean, cov, weight in zip(gmm.means_.flatten(), gmm.covariances_.flatten(), gmm.weights_))
        valid_components = [(mean, cov, weight) for mean, cov, weight in zip(gmm.means_.flatten(), gmm.covariances_.flatten(), gmm.weights_) if weight >= min_weight_threshold]
        normalized_weights = [weight / sum(weight for _, _, weight in valid_components) for _, _, weight in valid_components]  # Normalize weights after filtering

        for (mean, cov, weight), normalized_weight in zip(valid_components, normalized_weights):
            ax.plot(x, normalized_weight * norm.pdf(x, mean, np.sqrt(cov)), label=f"Mean: {mean:.4f}, Normalized Weight: {normalized_weight:.2f}")
        ax.plot(x, sum(normalized_weight * norm.pdf(x, mean, np.sqrt(cov)) for (mean, cov, weight), normalized_weight in zip(valid_components, normalized_weights)), 'k--', label="Sum of Gaussians")

        ax.set_title(f"Gaussian Fit for {treatment}", fontsize=12)
        ax.set_xlabel(fit_column.capitalize(), fontsize=10)
        ax.set_ylabel("Density", fontsize=10)
        ax.legend(fontsize=10, loc='upper right', frameon=True)

    # Hide unused subplots
    for ax in axes[len(treatments):]:
        ax.axis('off')

    plt.tight_layout()
    plt.savefig(f'{plot_export}/gaussian_fit_subplots_{fit_column}.png', dpi=600)
    plt.savefig(f'{plot_export}/gaussian_fit_subplots_{fit_column}.svg', dpi=600)
    plt.show()

def plot_repeats(compiled_df, x='contrasts', hue='repeat', binwidth=0.0002, xlims=(-0.005, 0.005), palette='BuPu'):
    unique_treatments = compiled_df['treatment'].unique()
    fig, axes = plt.subplots(len(unique_treatments), 1, figsize=(8, len(unique_treatments) * 3), sharex=True)
    for i, treatment in enumerate(unique_treatments):
        treatment_df = compiled_df[compiled_df['treatment'] == treatment]
        sns.histplot(data=treatment_df, 
                     x=x, 
                     hue=hue, 
                     stat='probability', 
                     common_norm=False, 
                     binwidth=binwidth, 
                     fill=True, 
                     element='poly',
                     edgecolor='black', 
                     alpha=0.6, 
                     ax=axes[i],
                     palette=palette if hue else None, 
                     color=palette[treatment] if not hue else None)

        if hue is not None:  # Show legend for repeats when hue is not None
            updated_labels = [
                f'Repeat {repeat}, Ratio={round(treatment_df[treatment_df["repeat"] == repeat]["binding_ratio"].iloc[0], 2)}, n={treatment_df[treatment_df["repeat"] == repeat]["event_count"].iloc[0]}'
                for repeat in treatment_df['repeat'].unique()]
            axes[i].legend(title=f"{treatment}", labels=updated_labels, loc='best', fontsize=10, frameon=True)
        else:  # Show legend for treatment when hue is None
            total_ratio = round(treatment_df["binding_ratio"].mean(), 2)
            total_events = treatment_df["event_count"].unique().sum()
            axes[i].legend(title=f"{treatment}", labels=[f'Ratio={total_ratio}, n={total_events}'], loc='best', fontsize=10, frameon=True)
            print('Total events for treatment', treatment, 'is', total_events)
        axes[i].set_xlabel(x)
        axes[i].set_ylabel('Probability')
        # Reverse x-axis if x is 'contrasts'
        if x == 'contrasts':
            axes[i].set_xlim(xlims[1], xlims[0])
        else:
            axes[i].set_xlim(xlims[0], xlims[1])

    plt.tight_layout()
    plt.savefig(f'{plot_export}/repeat_histograms_{hue}.png', dpi=600)
    plt.savefig(f'{plot_export}/repeat_histograms_{hue}.svg', dpi=600)
    plt.show()


collection = 'collated_data'
output_folder = f'Z:/Chaperone_subgroup/JessRossi/{collection}'
data = pd.read_csv('Z:/Chaperone_subgroup/JessRossi/scientific_paper/scientfic_paper_compiled_mp_data.csv')


plot_export = f'{output_folder}/'
if not os.path.exists(plot_export):
    os.makedirs(plot_export)

compiled_df = combine_technical_repeats(data)
compiled_df = generate_repeat_metrics(compiled_df)

compiled_df.dropna(subset=['masses_kDa'], inplace=True)


colorscheme = {
    'DnaJ': "#3180b8",  # blue
    'DnaK': "#d69722",
    'Fluc': "#893b9c",
    'KJ': "#2c812a",
    'KJ_022Xlink': "#75c074",
    'KJFluc': "#ce8e30",  # red
    'KJF_022Xlink': "#c5a753",  # red
}

compiled_df['treatment'].unique() 
plot_repeats(compiled_df=compiled_df, 
             x='contrasts', #use 'masses_kDa' for masses
             hue='repeat', # make none to plot all repeats in one color
             binwidth=0.0002, # binwidth=0.0002 for contrasts
             xlims=(-0.03, .01), 
             palette='BuPu')

fit_binding_gaussians_subplot(df=compiled_df, 
                              treatments=list(compiled_df['treatment'].unique()), 
                              fit_column='masses_kDa',
                              plot_export=plot_export, 
                              palette=colorscheme,
                              num_bins=150, 
                              xaxis=(0, 1000), 
                              max_components=3, 
                              sharey=False, 
                              min_weight_threshold=0.05,
                              regularization=1e-8)


