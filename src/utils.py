import os
import torch
import numpy as np
import pandas as pd

from typing import Literal

import seaborn as sns
import matplotlib.pyplot as plt

from scipy.stats import gaussian_kde

from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.transforms import LineGraph

from chemprop.data import MoleculeDataset, MoleculeDatapoint
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer

from sklearn.metrics import roc_auc_score, average_precision_score

### Random number generator seed
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

### Device configuration
device = (
    "cuda:0"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)
torch.set_default_device(device)

### Folder paths
DATA_FOLDER = './data'
MODEL_FOLDER = './saved_models'


def read_data(file_path: str) -> tuple[list[str], np.ndarray]:
    data = pd.read_csv(file_path)
    
    smiles_list = data['isomeric_smiles'].tolist()
    R_matrix = data.iloc[:, 3:].values
    
    return smiles_list, R_matrix

def train_val_test_split(len_dataset: int, val_ratio: float, test_ratio: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    indices = np.arange(len_dataset)
    np.random.shuffle(indices)
    
    val_size = int(len_dataset * val_ratio)
    test_size = int(len_dataset * test_ratio)
    
    val_indices = indices[:val_size]
    test_indices = indices[val_size:val_size + test_size]
    train_indices = indices[val_size + test_size:]
    
    return train_indices, val_indices, test_indices

def extract_features(smiles_list: list[str]) -> tuple['chemprop.data.molgraph.MolGraph']:
    molecules = [MoleculeDatapoint.from_smi(smi) for smi in smiles_list]
    featurizer = SimpleMoleculeMolGraphFeaturizer()
    
    dataset = MoleculeDataset(molecules, featurizer)
    
    mol_graphs, *_ = zip(*dataset)
    
    return mol_graphs

def build_dataloader(mol_graphs: tuple['chemprop.data.molgraph.MolGraph'],
                        batch_size: int) -> DataLoader:
    datapoints = []
    for i, mol_graph in enumerate(mol_graphs):
        atom_datapoint = Data(
                x=torch.tensor(mol_graph.V, dtype=torch.float),
                edge_index=torch.tensor(mol_graph.edge_index, dtype=torch.long),
                edge_attr=torch.tensor(mol_graph.E, dtype=torch.float),
                idx = torch.tensor(i, dtype=torch.long)
            )
        
        atom_datapoint.x = torch.cat([atom_datapoint.x[atom_datapoint.edge_index[0, :]], atom_datapoint.edge_attr], dim=1)
        
        datapoints.append(atom_datapoint)

    dataloader = DataLoader(datapoints, batch_size=batch_size, shuffle=True, generator=torch.Generator(device=device))

    return dataloader

def save_model(name: str, suffix: str, model: torch.nn.Module):
    folder_path = os.path.join(MODEL_FOLDER, name)
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
    
    # Save model weights
    model_path = os.path.join(folder_path, 'model' + suffix)
    torch.save(model.state_dict(), model_path + '_weights.pt')
    
    # Save model architecture
    torch.save(model, model_path + '_obj.pt')
    
    print(f"Model saved to {folder_path}")

def save_losses(name: str, train_losses: list[float], val_losses: list[float]):
    folder_path = os.path.join(MODEL_FOLDER, name)
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
    
    # Plot losses and save fig
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)

    # Save the plot
    plot_path = os.path.join(folder_path, 'loss_plot.png')
    plt.savefig(plot_path)
    plt.close()

def save_grads(name: str, grad_norms: list[float]):
    folder_path = os.path.join(MODEL_FOLDER, name)
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)

    # Plot gradients and save fig
    plt.figure(figsize=(10, 6))
    plt.plot(grad_norms, label='Gradient Norms')
    plt.xlabel('Iterations')
    plt.ylabel('Gradient Norm')
    plt.title('Gradient Norms Over Iterations')
    plt.legend()
    plt.grid(True)

    # Save the plot
    plot_path = os.path.join(folder_path, 'grad_plot.png')
    plt.savefig(plot_path)
    plt.close()

def predict(model, loader, R, send_embs: bool = False) -> torch.Tensor:
    preds = torch.zeros((R.shape[0], R.shape[1]), dtype=torch.float, device=device)
    
    mol_embs = torch.zeros((R.shape[0], model.molecule_embedding.out_channels), dtype=torch.float, device=device)
    side_embs = torch.zeros((R.shape[1], model.molecule_embedding.out_channels), dtype=torch.float, device=device)
    
    model.eval()
    with torch.no_grad():
        for batch_data in loader:
            # Forward pass
            if send_embs:
                y_preds, idx, mol_embed, side_embed = model(batch_data, send_embs=True)
                
                mol_embs[idx, :] = mol_embed
                side_embs[:, :] = side_embed
            else:
                y_preds, idx = model(batch_data)
            
            # Store predictions
            preds[idx, :] = y_preds    
    
    if send_embs:
        return preds, mol_embs, side_embs
    return preds

def save_confusion_matrix(model_name, train_preds_dists, val_preds_dists, suffix='_final'):
     # Create folder to save plots
    folder_path = os.path.join(MODEL_FOLDER, model_name)
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
    thresholds = [0]
    for j in range(5):
        # Sample data
        data1 = np.array(train_preds_dists[j])
        data2 = np.array(train_preds_dists[j+1])

        # Fit KDEs
        kde1 = gaussian_kde(data1)
        kde2 = gaussian_kde(data2)

        # Evaluate on a common grid
        x = np.linspace(min(data1.min(), data2.min()), max(data1.max(), data2.max()), 1000)
        y1 = kde1(x)
        y2 = kde2(x)

        # Find crossing points (where sign of difference changes)
        diff = y1 - y2
        sign_change_indices = np.where(np.diff(np.sign(diff)))[0]

        # Estimate crossing points using linear interpolation
        crossings = []
        for i in sign_change_indices:
            x0, x1 = x[i], x[i+1]
            y0, y1_ = diff[i], diff[i+1]
            x_cross = x0 - y0 * (x1 - x0) / (y1_ - y0)  # linear interpolation
            crossings.append(x_cross)

        if len(crossings) == 1:
            thresholds.append(crossings[0])
        # If multiple crossings, find the smallest one thats greater than the last threshold
        else:
            for cros_candidate in crossings:
                if cros_candidate <= thresholds[-1]:
                    continue
                else:
                    thresholds.append(cros_candidate)
                    break

    thresholds.pop(0)

    conf = np.zeros((6, 6))

    def classify(x, t):
        if x < t[0]:
            return 0
        elif x < t[1]:
            return 1
        elif x < t[2]:
            return 2
        elif x < t[3]:
            return 3
        elif x < t[4]:
            return 4
        else:
            return 5

    for i in range(6):
        y = np.array([classify(x, thresholds) for x in val_preds_dists[i]])

        for j in range(6):
            conf[i, j] = y[y == j].shape[0]

        conf[i, :] /= conf[i, :].sum()

    # Plot confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(conf*100, annot=True, fmt='.2f')
    plt.xlabel('Predicted')
    plt.ylabel('Real')
    plt.title('Confusion Matrix using KDE-based Thresholds')

    # Save confusion matrix
    heatmap_path = os.path.join(folder_path, 'confusion_matrix' + suffix + '.png')
    plt.savefig(heatmap_path)
    plt.close()

    return thresholds, conf

def save_preds(name: str, model: torch.nn.Module,
                train_loader: DataLoader, val_loader: DataLoader,
                R_train: np.ndarray, R_val: np.ndarray, suffix: str = '_final') -> tuple[torch.Tensor, torch.Tensor]:
    train_preds_dists = {0: [], 1: [], 2: [], 3: [], 4: [], 5: []}
    val_preds_dists = {0: [], 1: [], 2: [], 3: [], 4: [], 5: []}

    train_preds = predict(model, train_loader, R_train)
    val_preds = predict(model, val_loader, R_val)

    for i in range(6):
        train_preds_dists[i] = train_preds[R_train == i].cpu().numpy()
        val_preds_dists[i] = val_preds[R_val == i].cpu().numpy()

    folder_path = os.path.join(MODEL_FOLDER, name)
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)


    plt.figure(figsize=(10, 6))
    for i in range(6):
        sns.kdeplot(
            train_preds_dists[i],
            label=f"Side Effect Value: {i}",
            fill=True,
            alpha=0.5
        )
    plt.xlabel('Predicted Values')
    plt.ylabel('Density')
    plt.title('Training Predictions Distribution')
    plt.legend()
    
    plt.savefig(os.path.join(folder_path, 'train_preds_dist' + suffix + '.png'))
    plt.close()
    
    plt.figure(figsize=(10, 6))
    for i in range(6):
        sns.kdeplot(
            val_preds_dists[i],
            label=f"Side Effect Value: {i}",
            fill=True,
            alpha=0.5
        )
    plt.xlabel('Predicted Values')
    plt.ylabel('Density')
    plt.title('Validation Predictions Distribution')
    plt.legend()
    plt.savefig(os.path.join(folder_path, 'val_preds_dist' + suffix + '.png'))
    plt.close()
    
    return train_preds, val_preds, train_preds_dists, val_preds_dists

def save_specs(name: str, specs: dict):
    folder_path = os.path.join(MODEL_FOLDER, name)
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
    
    df = pd.DataFrame.from_dict(specs, orient='index', columns=['value'])
    df.index.name = 'specification'
    df.to_csv(os.path.join(folder_path, 'specs.csv'))

def eval_rmse(preds, R_val):
    squared_error = (preds - R_val) ** 2
    masked_error = squared_error[R_val > 0]
    rmse = torch.sqrt(masked_error.mean())
    return rmse.item()

def eval_auroc(preds, R_train, R_val, is_cold_start=False):
    auroc_per_drug = []
    n_drugs = R_val.shape[0]

    if is_cold_start:
        for i in range(n_drugs):
            target = R_val[i, :] > 0
            
            if torch.sum(target > 0) == 0: # Nothing to predict
                continue
            
            output = preds[i, :]
            auroc_per_drug.append(roc_auc_score(target.cpu().numpy(), output.cpu().numpy()))
    else:
        for i in range(n_drugs):
            inx = (R_train[i, :] == 0)
            target = R_val[i, inx] > 0
            
            if torch.sum(target > 0) == 0: # Nothing to predict
                continue
            
            output = preds[i, inx]
            auroc_per_drug.append(roc_auc_score(target.cpu().numpy(), output.cpu().numpy()))
    
    return np.mean(auroc_per_drug)

def eval_auprc(preds, R_train, R_val, is_cold_start=False):
    auprc_per_drug = []
    n_drugs = R_val.shape[0]

    if is_cold_start:
        for i in range(n_drugs):
            target = R_val[i, :] > 0
            
            if torch.sum(target > 0) == 0: # Nothing to predict
                continue
            
            output = preds[i, :]
            auprc_per_drug.append(average_precision_score(target.cpu().numpy(), output.cpu().numpy()))
    else:
        for i in range(n_drugs):
            inx = (R_train[i, :] == 0)
            target = R_val[i, inx] > 0
            
            if torch.sum(target > 0) == 0: # Nothing to predict
                continue
            
            output = preds[i, inx]
            auprc_per_drug.append(average_precision_score(target.cpu().numpy(), output.cpu().numpy()))
    
    return np.mean(auprc_per_drug)
