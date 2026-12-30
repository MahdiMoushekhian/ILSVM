# ILSVM: Iterated and Linear SVMs for Legal Text Classification

An independent Python implementation of the ILSVM model on English court decisions of the European Court of Human Rights (ECHR). The task is to predict from the facts of a case whether the court found a violation (Accepted) or not (Rejected).

**Paper:** Aydemir et al. (2026), *Iterated and Linear SVMs in Text Classification: An Ensemble Feature Engineering Model*, Arabian Journal for Science and Engineering, 51, 6275–6284. DOI: [10.1007/s13369-025-10666-0](https://doi.org/10.1007/s13369-025-10666-0)

I am not an author of the paper.

## Method

1. Preprocessing and TF-IDF features
2. Iterative feature selection (k = 100 … 600) with four selectors: INCA, IC2, IRF and ImRMR
3. Linear SVM with C = 1 … 10 on each selected feature vector, which gives 40 results
4. Selection of the result with the highest accuracy
5. Ablation study and comparison with XGBoost, CNN and LSTM

All models are evaluated with the same 10-fold cross-validation.

## Results

| Model | This repository (%) | Paper (%) |
|:---|---:|---:|
| **ILSVM (ImRMR, C = 10)** | **81.00** | **99.15** |
| XGBoost | 78.70 | 96.17 |
| LSTM | 77.30 | 88.51 |
| CNN | 72.70 | 88.94 |
| Linear SVM without feature selection | 69.60 | 66.81 |

![Classifier comparison](results/sample_baselines/figures/fig4_classifier_comparison.png)

- The data is different: 1,000 English documents here, 235 Turkish documents in the paper. The accuracies are therefore not directly comparable.
- As in the paper, features are ranked with the labels of all documents before cross-validation, so the ILSVM accuracy is optimistic. XGBoost, CNN and LSTM do not use this selection.
- The paper gives no settings for the baselines. The notebook explains where they come from.

## Structure

```
├── notebooks/ILSVM.ipynb        # the full implementation, with outputs
├── data/sample.csv              # balanced sample: 500 Accepted + 500 Rejected
├── data/processed/              # the sample after preprocessing
├── results/sample_baselines/    # figures, metrics and predictions
└── requirements.txt
```

## Usage

```bash
git clone https://github.com/MahdiMoushekhian/ILSVM.git
cd ILSVM
pip install -r requirements.txt
jupyter lab notebooks/ILSVM.ipynb
```

- **Full run:** download the dataset from [Hugging Face](https://huggingface.co/datasets/glnmario/ECHR) and save it as `data/raw/ECHR_Dataset.csv`. It is too large for this repository.
- **Without the raw dataset:** run Section 0 and then continue from the *Resume Point* before Section 11. It uses the files in this repository.

The CNN and LSTM folds are loaded from `results/sample_baselines/models`. Delete `cnn_folds` and `lstm_folds` to train them again.

## License

The code is released under the MIT License.
