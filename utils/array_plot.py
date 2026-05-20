import numpy as np
from matplotlib import pyplot as plt
import pandas as pd
import os
import seaborn as sns
from matplotlib.colors import ListedColormap

# Define a custom colormap with red, green, and blue
custom_cmap = ListedColormap(["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"])

from scipy.cluster.hierarchy import dendrogram, fcluster


def saving_array_plot(data, labels, clusters, args, supervised=False, file_name=None):

    # get minimum value

    normalized_clusters = (clusters - clusters.min()) / (clusters.max() - clusters.min())

    # PLOTS
    datasets_tag = "-".join(args.datasets)
    results_folder_name = f"results_{datasets_tag}_{args.reduction}_{args.set_seed}"
    

    plot_folder = f"{results_folder_name}/plots/"

    if not os.path.exists(plot_folder):
        os.makedirs(plot_folder)

    if supervised:
        # check how many dimensions are there in data
        if data.shape[1] == 2:

            # 2D case
            plt.figure(figsize=(20, 10))

            # Plot with assigned clusters
            plt.subplot(1, 2, 1)
            plt.scatter(data[:, 0], data[:, 1], c=normalized_clusters, cmap="Paired", s=10)
            plt.title(f"{args.cluster} with {args.n_clusters} on {args.dataset} with {args.reduction} reducing to {args.n_dimensions} dimensions")
            plt.xlabel("Component 1")
            plt.ylabel("Component 2")

            # Save the combined figure
            plt.savefig(f"{plot_folder}{file_name}.png")
            plt.close()

        elif data.shape[1] == 3:
            # Handle 3D data
            plt.figure(figsize=(30, 20))

            # Plot for each combination of dimensions for clustering results
            for i in range(3):
                plt.subplot(2, 3, i + 1)
                x_axis = (i + 1) % 3
                y_axis = (i + 2) % 3
                plt.scatter(data[:, x_axis], data[:, y_axis], c=normalized_clusters, cmap="Paired", s=10)
                plt.title(f"{args.cluster} with {args.n_clusters} - Components {x_axis + 1} vs {y_axis + 1}")
                plt.xlabel(f"Component {x_axis + 1}")
                plt.ylabel(f"Component {y_axis + 1}")

            # Plot for each combination of dimensions for ground truth labels
            for i in range(3):
                plt.subplot(2, 3, i + 4)  # 4, 5, 6 for the second row
                x_axis = (i + 1) % 3
                y_axis = (i + 2) % 3
                scatter = plt.scatter(data[:, x_axis], data[:, y_axis], c=labels, cmap="Paired", s=10)
                plt.title(f"Ground Truth - Components {x_axis + 1} vs {y_axis + 1}")
                plt.xlabel(f"Component {x_axis + 1}")
                plt.ylabel(f"Component {y_axis + 1}")
                plt.legend(*scatter.legend_elements(), title="Labels")

            # Save the combined figure
            plt.savefig(f"{plot_folder}{file_name}_3D.png")
            plt.close()

        else:
            print("Data dimensionality not supported for plotting...")

    else:
        # UNSUPERVISED
        if data.shape[1] == 2:

            # 2D case
            plt.figure(figsize=(10, 10))

            # Plot with assigned normalized_clusters
            plt.subplot(1, 1, 1)
            scatter = plt.scatter(data[:, 0], data[:, 1], c=normalized_clusters, cmap=custom_cmap, s=10)
            plt.title(f"{args.cluster} with {args.n_clusters} on {args.datasets} with {args.reduction} reducing to {args.n_dimensions} dimensions")
            plt.xlabel("Component 1")
            plt.ylabel("Component 2")
            plt.legend(*scatter.legend_elements(), title="Clusters")

            plt.savefig(f"{plot_folder}{file_name}.png")
            plt.close()

        elif data.shape[1] == 3:
            # Handle 3D data
            plt.figure(figsize=(30, 10))

            # Plot for each combination of dimensions for clustering results
            for i in range(3):
                plt.subplot(1, 3, i + 1)
                x_axis = (i + 1) % 3
                y_axis = (i + 2) % 3
                plt.scatter(data[:, x_axis], data[:, y_axis], c=normalized_clusters, cmap=custom_cmap, s=10)
                plt.title(f"{args.cluster} with {args.n_clusters} - Components {x_axis + 1} vs {y_axis + 1}")
                plt.xlabel(f"Component {x_axis + 1}")
                plt.ylabel(f"Component {y_axis + 1}")

            plt.savefig(f"{plot_folder}{file_name}_3D.png")
            plt.close()


def plot_dendrogram(linkage_matrix, args, cut_point=None, truncate_mode="lastp", p=12, **kwargs):

    file_name = f"{args.datasets}_{args.PD_type}_{args.cluster}_{args.n_clusters}_{args.reduction}_{args.preprocess}_{args.n_dimensions}"

    # Create the plot with truncation
    dendrogram(linkage_matrix, truncate_mode=truncate_mode, p=p, **kwargs)

    datasets_tag = "-".join(args.datasets)
    results_folder_name = f"results_{datasets_tag}_{args.reduction}_{args.set_seed}"

    if cut_point is not None:
        plt.axhline(y=cut_point, color="r", linestyle="--")


    plot_folder = f"{results_folder_name}/plots/dendrogram/"

    if not os.path.exists(plot_folder):
        os.makedirs(plot_folder)

    plt.title(f"Hierarchical Clustering Dendrogram {args.datasets}")  # with {args.dataset}')
    plt.xlabel("Number of points in node (or index of point if no parenthesis).")

    # save the dendrogram
    plt.savefig(f"{plot_folder}{file_name}.png")
    plt.close()


def create_clusters(linkage_matrix, cut_point, criterion="maxclust"):
    if criterion == "maxclust":
        clusters = fcluster(linkage_matrix, cut_point, criterion="maxclust")
    else:
        clusters = fcluster(linkage_matrix, cut_point, criterion="distance")

    return clusters


def find_cut_point(linkage_matrix, n_clusters):
    distances = linkage_matrix[:, 2]
    distances = np.sort(distances)[::-1]  # Sort distances in descending order
    return distances[n_clusters - 1]


def gmm_probabilities(probabilities, args, file_name):

    prob_df = pd.DataFrame(probabilities, columns=[f"Cluster {i+1}" for i in range(probabilities.shape[1])])

    datasets_tag = "-".join(args.datasets)
    results_folder_name = f"results_{datasets_tag}_{args.reduction}_{args.set_seed}"

    plot_folder = f"{results_folder_name}/plots/probabilities/"
    if not os.path.exists(plot_folder):
        os.makedirs(plot_folder)

    plt.figure(figsize=(12, 8))
    sns.heatmap(prob_df, cmap="viridis", annot=False)
    plt.title("Probability of each patient belonging to each cluster")
    plt.ylabel("Patient Index")
    plt.xlabel("Cluster")
    plt.savefig(f"{plot_folder}{file_name}.png")
    plt.close()
