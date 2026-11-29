# An interpretable alternative to the F1 measure

This repository contains the code and article for *An interpretable alternative to the F1 measure* by David J. T. Sumpter. An earlier version was posted on arXiv as *Precision at the indistinguishability threshold: a method for evaluating classification algorithms* ([arXiv:2311.11422](https://arxiv.org/abs/2311.11422)).

Performance metrics are more useful if they can be explained in words. The area under the ROC curve (AUC) is interpretable, as the probability that a randomly chosen image containing a tumour scores higher than a randomly chosen image without one, but it is pushed towards one by adding tumour-free images that are easy to classify. The F1-score avoids this problem, but cannot be interpreted in words in the same way. We propose an interpretable metric that answers the following question: when an algorithm is tuned to a threshold so that it can no longer distinguish the images it labels as tumours from the images that really contain tumours, how often does an image labelled as a tumour actually contain one? We call this precision at the indistinguishability threshold (PIT), and show that, unlike AUC, it is unaffected by adding easy cases. We then compare PIT with the F1-score. The quantity that defines the indistinguishability threshold splits into two parts. The first is half the product of precision and recall, and maximising F1 approximately maximises it. This gives the F1-optimal threshold an approximate interpretation in words and helps explain why F1 works well in practice. The second, which depends on how the algorithm ranks the images it wrongly labels as tumours, has no counterpart in F1. Because of it, the indistinguishability threshold always labels more images as tumours than there are tumours, and departs furthest from the F1-optimal threshold when precision is low. In this sense F1 is a surrogate for PIT, but one without a question in words behind it. On a benchmark data set of mammograms, two classifiers with the same AUC differ by 13 percentage points in PIT. We suggest reporting PIT wherever F1 is currently reported.

![Illustration of the method](Article/Figures/FindCats.png)

## Code

`simple_example.py` is the example from figure 1.

`ABC.py` creates the rest of the figures in the article and saves them to `Article/Figures/`. It also prints the values of $C(r_b)$ quoted in the text. Set `include_other_curves=True` to produce `Bplot2.pdf` (figure 5) instead of `Bplot.pdf`. The ROC curves it saves as `AUC.pdf` are no longer used in the article. It requires `numpy`, `scikit-learn` and `matplotlib`.

`benchmarks.py` produces the results in the section *Two benchmark data sets* (table 1): logistic regression and gradient boosting on the Adult and Mammography data sets, downloaded from OpenML on first run. It also requires `pandas`.

## Article

The LaTeX source, bibliography and figures are in `Article/`, along with the compiled article, [`Article/ABC.pdf`](Article/ABC.pdf). `Article.zip` contains the source files.

### Changes since the arXiv version (v1, November 2023)

The section *The F1-score as a surrogate for PIT* (previously *Similarity to F1 score*) replaces the earlier informal comparison with exact results. $B(r)$ decomposes into a part $B_+ = vC/2$ that depends only on precision and recall and a part $B_-$ that depends on how false positives are ranked. The F1-score is maximised where $\eta = F_1/2$ and $B_+$ where $\eta = C/2$, so maximising F1 approximately maximises $B_+$; and $2B_+ = vC$ is the probability that a random positive is labelled positive and a random labelled member is positive. $B_-$ has no counterpart in F1. At the indistinguishability threshold, recall equals $1/(C + 2\alpha(1-C))$, so recall always exceeds precision and $r_b$ lies below the precision–recall break-even point, furthest below it when precision is low.

A new section, *Two benchmark data sets*, applies the measure to two benchmark data sets. On the Mammography data, the two classifiers have the same AUC, but precision at the indistinguishability threshold is 0.13 higher for gradient boosting (95% CI 0.06 to 0.21).

The derivation of $B(r)$ in terms of the true and false positive rates has moved to an appendix. The figure of ROC curves for the artificial data (figure 3 in the arXiv version) has been removed; the text now gives the values of $A$ directly.

The version here also corrects the following errors in the arXiv version.

- **Figures.** `ABC.py` used the wrong data set when computing $B(r)$ for six of the nine panels (it indexed the data with `cj*3+cj` instead of `cj*3+ci`). This moved $r_b$ in figures 2, 4, 5 and 6 of the arXiv version, most visibly in panels (g) and (h). The figures have been regenerated, and the values quoted in the text updated accordingly ($C(r_b) \approx 0.87$, $0.70$ and $0.53$ for the three columns of data sets).
- **Figure 1.** The worked example gave $B(65) \approx 0.49$ and $B(75) \approx 0.49$. With the scores shown, $B(67) = 18/37 \approx 0.49$ and $B(75) = 6/20 = 0.30$. Also, "real score score" is now "real score".
- **Equations** (numbered as in the arXiv version). The denominators in equations (10), (15), (18) and (19) should be $P v(r) + N u(r)$; the integrand in equations (14), (15) and (19) should be $f_N(t) v(t)$; and the integrals in equations (11) and (12) had incorrect limits or variables. The code always used the correct expressions.
- **Text.** The number of 'easy' data points per panel was listed in the wrong order; the description of what happens at large and small thresholds had "former" and "latter" swapped; and the logistic function should be $1/(1+\exp(-r))$. A number of smaller typos have also been fixed.
