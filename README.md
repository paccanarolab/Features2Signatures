# Features to Signatures (F2S)

We designed F2S to predict the frequencies of drug side effects while explicitly accounting for chirality. Drug representations are learned directly from the chemical structure using a directed-bond message-passing graph neural network that captures stereochemical configurations. Side effect representations are derived from curated textual descriptions encoded with a frozen PubMedBERT model. This repository contains the code necessary to run F2S, as well as an example of F2S training and inference.

## Files

- requirements.txt contains the packages required to run F2S.
- data/bert/side_effect_descriptions_cls_embeddings.csv contains the embeddings of the side effects obtained from their textual descriptions using PubMedBERT.
- data/R_train.csv contains a frequency matrix with 749 drugs and 994 side effects. This matrix contains 80% of the known frequency values.
- data/R_val.csv contains a frequency matrix with 749 drugs and 994 side effects. This matrix contains 10% of the known frequency values.
- data/R_test.csv contains a frequency matrix with 749 drugs and 994 side effects. This matrix contains 10% of the known frequency values.
- data/ValFolds.csv contains the names of the 749 drugs alongside a number between [1, 35]. All drugs associated with number i belong to the corresponding test set of fold i.
- data/drugSMILES.csv contains all available information for the 749 drugs: (i) name; (ii) ATC category; (iii) isomeric SMILES; and (iv) the corresponding frequency profile across 994 side effects.

## Code
- src/losses.py implements the loss function proposed to optimize the F2S model.
- src/modules.py implements the F2S model, which contains a molecular encoder, a side effect encoder, and the F2S module that uses both encoders to predict a frequency score.
- src/utils.py implements a number of functions that are required for our example.
- warm_start.py trains F2S for all available drugs but only using 80% of the observed frequencies, saves the model and its predicted scores.
