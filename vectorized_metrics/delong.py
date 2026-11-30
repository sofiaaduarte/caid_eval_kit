import os
from typing import Dict, List

import numpy as np
from scipy import stats
from tqdm import tqdm
import pickle
import pandas as pd


class PredictorResults:
    def __init__(self, name: str, auc: float, auc_cov: float, ci: List[float], predictions: Dict[str, List[float]]):
        self.name = name
        self.auc = auc
        self.auc_cov = auc_cov
        self.ci = ci
        self.predictions = predictions


# AUC comparison adapted from
# https://github.com/Netflix/vmaf/
def compute_midrank(x):
    """Computes midranks.
    Args:
       x - a 1D numpy array
    Returns:
       array of midranks
    """
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=np.float32)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1)
        i = j
    T2 = np.empty(N, dtype=np.float32)
    # Note(kazeevn) +1 is due to Python using 0-based indexing
    # instead of 1-based in the AUC formula in the paper
    T2[J] = T + 1
    return T2


def fastDeLong(predictions_sorted_transposed, label_1_count):
    """
    The fast version of DeLong's method for computing the covariance of
    unadjusted AUC.
    Args:
       predictions_sorted_transposed: a 2D numpy.array[n_classifiers, n_examples]
          sorted such as the examples with label "1" are first
    Returns:
       (AUC value, DeLong covariance)
    Reference:
     @article{sun2014fast,
       title={Fast Implementation of DeLong's Algorithm for
              Comparing the Areas Under Correlated Receiver Operating Characteristic Curves},
       author={Xu Sun and Weichao Xu},
       journal={IEEE Signal Processing Letters},
       volume={21},
       number={11},
       pages={1389--1393},
       year={2014},
       publisher={IEEE}
     }
    """
    # Short variables are named as they are in the paper
    m = label_1_count
    n = predictions_sorted_transposed.shape[1] - m
    positive_examples = predictions_sorted_transposed[:, :m]
    negative_examples = predictions_sorted_transposed[:, m:]
    k = predictions_sorted_transposed.shape[0]

    tx = np.empty([k, m], dtype=np.float32)
    ty = np.empty([k, n], dtype=np.float32)
    tz = np.empty([k, m + n], dtype=np.float32)
    for r in range(k):
        tx[r, :] = compute_midrank(positive_examples[r, :])
        ty[r, :] = compute_midrank(negative_examples[r, :])
        tz[r, :] = compute_midrank(predictions_sorted_transposed[r, :])
    aucs = tz[:, :m].sum(axis=1) / m / n - float(m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    delongcov = sx / m + sy / n
    return aucs, delongcov


def calc_pvalue(aucs, sigma):
    """Computes log(10) of p-values.
    Args:
       aucs: 1D array of AUCs
       sigma: AUC DeLong covariances
    Returns:
       log10(pvalue)
    """
    l = np.array([[1, -1]])
    z = np.abs(np.diff(aucs)) / np.sqrt(np.dot(np.dot(l, sigma), l.T))
    return np.log10(2) + stats.norm.logsf(z, loc=0, scale=1) / np.log(10)


def compute_ground_truth_statistics(ground_truth):
    assert np.array_equal(np.unique(ground_truth), [0, 1])
    order = (-ground_truth).argsort()
    label_1_count = int(ground_truth.sum())
    return order, label_1_count


def delong_roc_variance(ground_truth, predictions):
    """
    Computes ROC AUC variance for a single set of predictions
    Args:
       ground_truth: np.array of 0 and 1
       predictions: np.array of floats of the probability of being class 1
    """
    order, label_1_count = compute_ground_truth_statistics(ground_truth)
    predictions_sorted_transposed = predictions[np.newaxis, order]
    aucs, delongcov = fastDeLong(predictions_sorted_transposed, label_1_count)
    assert len(aucs) == 1, "There is a bug in the code, please forward this to the developers"
    return aucs[0], delongcov


def delong_roc_test(ground_truth, predictions_one, predictions_two):
    """
    Computes log(p-value) for hypothesis that two ROC AUCs are different
    Args:
       ground_truth: np.array of 0 and 1
       predictions_one: predictions of the first model,
          np.array of floats of the probability of being class 1
       predictions_two: predictions of the second model,
          np.array of floats of the probability of being class 1
    """
    order, label_1_count = compute_ground_truth_statistics(ground_truth)
    predictions_sorted_transposed = np.vstack((predictions_one, predictions_two))[:, order]
    aucs, delongcov = fastDeLong(predictions_sorted_transposed, label_1_count)
    return calc_pvalue(aucs, delongcov)


def delong_confidence(ground_truth, predictions, confidence=0.95):
    """
    Computes the AUC, its covariance and the confidence interval at a certain confidence level
    :param ground_truth: a list of 0 and 1
    :param predictions: a list of floats of the probability of being class 1
    :param confidence: the confidence level [0, 1]
    :return:
    """

    auc, auc_cov = delong_roc_variance(ground_truth, predictions)

    auc_std = np.sqrt(auc_cov)
    lower_upper_q = np.abs(np.array([0, 1]) - (1 - confidence) / 2)

    ci = stats.norm.ppf(
        lower_upper_q,
        loc=auc,
        scale=auc_std)

    ci[ci > 1] = 1

    return auc, auc_cov, ci


def read_reference(file: str) -> Dict[str, List[str]]:
    print(f'Reading reference from {file}')
    reference: Dict[str, List[str]] = dict()

    with open(file, 'r') as f:
        identifier = None
        for line in f:
            if line.startswith('>'):
                identifier = line[1:].strip()
            elif line.startswith('0') or line.startswith('1') or line.startswith('-'):
                reference[identifier] = [v for v in line.strip()]
    return reference


def read_predictions_of_methods() -> Dict[str, Dict[str, List[float]]]:
    predictions_of_methods: Dict[str, Dict[str, List[float]]] = dict()

    for file in os.listdir(f'{args.output_dir}/predictions/'):
        predictor_name = file.split('.')[0]

        if predictor_name not in predictor_class.index:
            continue

        if not predictor_class.loc[predictor_name, reference_class[reference]]:
            continue

        identifier = None
        prediction = []
        with open(f'{args.output_dir}/predictions/' + file, 'r') as f:
            for line in f:
                if line.startswith('>'):
                    if identifier is not None:
                        if len(prediction) > 0:
                            predictions_of_methods[predictor_name].setdefault(identifier, prediction)
                        prediction = []

                    identifier = line[1:].strip()
                    predictions_of_methods.setdefault(predictor_name, dict())
                else:
                    idx, name, score, *_ = line.split('\t')
                    score = score.strip()
                    # Some of the predictors do not output a score
                    if len(score) > 0:
                        # if the reference sequence contains a '-' character, remove the corresponding prediction at the same position
                        if identifier in references.keys() and references[identifier][int(idx) - 1] != '-':
                          prediction.append(float(score))
                    else:
                        # Check if we have a binary prediction
                        if identifier in references.keys() and references[identifier][int(idx) - 1] != '-':
                            if len(_) > 0:
                                prediction.append(float(_[0]))

    return predictions_of_methods


def boxplot_delong_confidence_intervals(ordered_predictor_results: List[PredictorResults], top_n: int = None):
    import matplotlib.pyplot as plt
    import seaborn as sns
    import pandas as pd

    # Plot a boxplot of the AUCs and their confidence intervals

    # fig, ax = plt.subplots(figsize=(13, 20), dpi=300)
    cis = [pr.ci for pr in ordered_predictor_results]
    names = [pr.name for pr in ordered_predictor_results]

    # Compare the confidence intervals creating a 2d matrix with the following values:
    # 0 if the lower bound of the confidence interval is greater than the upper bound of the other confidence interval
    # 1 if the bound intersects
    # 2 if the upper bound of the confidence interval is less than the lower bound of the other confidence interval

    comparisons = np.zeros((len(cis), len(cis)))

    for i, ci1 in enumerate(cis):
        for j, ci2 in enumerate(cis):
            if i == j:
                comparisons[i, j] = 1
            else:
                if ci1[1] < ci2[0]:
                    comparisons[i, j] = 0
                elif ci1[0] > ci2[1]:
                    comparisons[i, j] = 2
                else:
                    comparisons[i, j] = 1

    comparisons_df = pd.DataFrame(comparisons, index=names, columns=names)

    # Create a colormap for the comparisons
    plt.figure(figsize=(25, 25))
    # Set the colormap as a 3 step colormap
    palette = ['#fa2f2f', '#d9d9d9', '#3eba3a']
    cmap = sns.color_palette(palette, as_cmap=True)
    if top_n is not None:
        # Keep only the top N predictors
        comparisons_df = comparisons_df.iloc[:top_n, :top_n]

    # Do not show the colorbar
    sns.heatmap(comparisons_df, annot=False, linewidths=1, linecolor='gray', square=True, cmap=cmap, cbar=False)
    # Plot a line in the diagonal
    plt.plot([0, len(comparisons_df)], [0, len(comparisons_df)], color='gray', linewidth=2)
    # Set the labels size and rotation
    plt.xticks(fontsize=35 if top_n is not None else 18, rotation=90)
    plt.yticks(fontsize=35 if top_n is not None else 18, rotation=0)

    plt.tight_layout()
    os.makedirs(f'{args.output_dir}/figures', exist_ok=True)
    suffix = f'_top{top_n}' if top_n is not None else ''
    plt.savefig(f'{args.output_dir}/figures/{reference}_auc_ci_comparison{suffix}.png', dpi=300)


def pairwise_p_values() -> Dict[str, Dict[str, float]]:
    p_values: Dict[str, Dict[str, float]] = dict()

    total_pairs = len(ordered_predictor_results) * (len(ordered_predictor_results) - 1) // 2
    A = tqdm(total=total_pairs, desc='Computing p-values')

    for i, predictor_results in enumerate(ordered_predictor_results):
        for j in range(i + 1, len(ordered_predictor_results)):
            A.update(1)

            predictor_results_2 = ordered_predictor_results[j]

            common_identifiers = set(predictor_results.predictions.keys()).intersection(
                predictor_results_2.predictions.keys()).intersection(references.keys())

            # Check that the sequences have the same length, otherwise discard the identifier
            to_remove = set()
            for identifier in common_identifiers:
                if len(references[identifier]) != len(predictor_results.predictions[identifier]) or len(
                        references[identifier]) != len(predictor_results_2.predictions[identifier]):
                    to_remove.add(identifier)
            common_identifiers = common_identifiers.difference(to_remove)

            y_true = np.hstack([references[identifier] for identifier in common_identifiers])
            y_pred1 = np.hstack([predictor_results.predictions[identifier] for identifier in common_identifiers])
            y_pred2 = np.hstack([predictor_results_2.predictions[identifier] for identifier in common_identifiers])

            p_val = delong_roc_test(y_true, y_pred1, y_pred2)[0][0]
            p_values.setdefault(predictor_results.name, dict())[predictor_results_2.name] = p_val
            p_values.setdefault(predictor_results_2.name, dict())[predictor_results.name] = p_val

    return p_values


reference_class = {
    'disorder_nox': 'disorder',
    'disorder_pdb': 'disorder',
    'linker': 'disorder',
    'binding': 'binding',
    'binding_idr': 'binding'
}

def parser():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_dir', type=str, default='figures', help='Directory to save the outputs')
    parser.add_argument('--reference', type=str, default='disorder_pdb', help='Reference to use for the comparison')
    parser.add_argument('--top20', action='store_true', help='Only use the top 20 predictors')
    parser.add_argument('--top10', action='store_true', help='Only use the top 10 predictors')
    parser.add_argument('--rerun', action='store_true', help='Rerun the computations')
    return parser.parse_args()

# python3 delong.py --output_dir demo-data --reference disorder_pdb --top10

if __name__ == '__main__':
    args = parser()

    rerun = args.rerun

    predictor_results: List[PredictorResults] = []
    reference = args.reference
    top_n = 10 if args.top10 else 20 if args.top20 else None

    save_file_pth = f'{args.output_dir}/predictor_results_{reference}.pkl'

    predictor_class = pd.read_csv(f'{args.output_dir}/predictor_class.csv', index_col=1)

    references: Dict[str, List[str]] = read_reference(f'{args.output_dir}/references/{reference}.fasta')
    print(len(references))

    if os.path.exists(save_file_pth) and not rerun:
        print('Loading predictor results from file')
        predictor_results = pickle.load(open(save_file_pth, 'rb'))
    else:
        print('Computing predictor results')
        predictions_of_methods = read_predictions_of_methods()

        # Convert the references to float removing the '-' characters
        for identifier, ref_data in references.items():
            references[identifier] = [float(v) for v in ref_data if v != '-']

        for predictor_name, predictions in tqdm(predictions_of_methods.items()):
            y_true_list = []
            y_pred_list = []
            for identifier, prediction in predictions.items():
                if identifier in references:
                    if len(references[identifier]) == len(prediction):
                        y_true_list += references[identifier]
                        y_pred_list += prediction
                    else:
                        print(
                            f'Length mismatch for {identifier} for predictor {predictor_name}, ({len(references[identifier])} - {len(prediction)})')

            y_true = np.array(y_true_list)
            y_pred = np.array(y_pred_list)

            auc, auc_cov, ci = delong_confidence(y_true, y_pred, confidence=0.95)
            predictor_results.append(PredictorResults(predictor_name, auc, auc_cov, ci, predictions))

        pickle.dump(predictor_results, open(save_file_pth, 'wb'))

    ordered_predictor_results = sorted(predictor_results, key=lambda x: x.auc, reverse=True)

    # print(ordered_predictor_results)

    boxplot_delong_confidence_intervals(ordered_predictor_results, top_n)

    # Calculate the p-value between the two best predictors
    # if os.path.exists(f'res/p_values_{reference}.pkl') and not rerun:
    #     p_values = pickle.load(open(f'res/p_values_{reference}.pkl', 'rb'))
    # else:
    #     p_values = pairwise_p_values()
    #     # Save the p-values to a file
    #     pickle.dump(p_values, open(f'res/p_values_{reference}.pkl', 'wb'))
    #
    # p_values = pickle.load(open(f'res/p_values_{reference}.pkl', 'rb'))
    #
    # # Plot the p-values as a heatmap
    # import seaborn as sns
    # import pandas as pd
    # import matplotlib.pyplot as plt
    #
    # p_values_df = pd.DataFrame(p_values)
    #
    # # Sort the columns and rows by name
    # p_values_df = p_values_df.sort_index(axis=0).sort_index(axis=1)
    #
    # # p_values_df = p_values_df.drop('ProBiPred-protein', axis=1).drop('ProBiPred-protein', axis=0)
    #
    # # Apply a pow 10 transformation to the p-values
    # p_values_df = p_values_df.applymap(lambda x: pow(10, x))
    #
    # # Take the top 10 predictors
    # # p_values_df = p_values_df.drop(p_values_df.columns[10:], axis=1).drop(p_values_df.columns[10:], axis=0)
    #
    # # Drop the first 10 predictors both in rows and columns
    # # p_values_df = p_values_df.drop(p_values_df.columns[:12], axis=1).drop(p_values_df.columns[:12], axis=0)
    #
    # plt.figure(figsize=(25, 25), dpi=120)
    # sns.heatmap(p_values_df, annot=False, square=True, cmap='coolwarm', vmax=0.07, cbar_kws={'label': 'log10(p-value)'})
    # plt.tight_layout()
    # plt.show()

    # y_pred1 = np.array([0.21, 0.32, 0.63, 0.35, 0.92, 0.79, 0.82, 0.99, 0.04])
    # y_pred2 = np.array([0.2, 0.19, 0.13, 0.11, .8, 1., 0.11, 1., 0.1])
    # y_true = np.array([0, 1, 0, 0, 1, 1, 0, 1, 0])
    #
    # p_val = pow(10, delong_roc_test(y_true, y_pred1, y_pred2)[0][0])
    #
    # print(f"p-value: {p_val}")
    #
    # auc1, auc_cov1, ci1 = delong_confidence(y_true, y_pred1, confidence=0.95)
    #
    # print('AUC 1:', auc1)
    # print('AUC COV 1:', auc_cov1)
    # print('95% AUC CI 1:', ci1)
    #
    # auc2, auc_cov2, ci2 = delong_confidence(y_true, y_pred2, confidence=0.99)
    #
    # print('AUC 2:', auc2)
    # print('AUC COV 2:', auc_cov2)
    # print('95% AUC CI 2:', ci2)