from src import *

import torch
import torch.optim as optim
from sklearn.decomposition import PCA

import pandas as pd

import time

### HYPERPARAMETERS ###
FILE_PATH = './data/drugSMILES.csv'
DATA_FOLDER = './data'
BATCH_SIZE = 32
EPOCHS = 5_000
LOSS_ALPHA = 0.03
LOSS_DELTA = 0.0001
WEIGHT_DECAY = 1e-5
LEARNING_RATE = 1e-4

### SETUP ###
device = (
    "cuda:0"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)
torch.set_default_device(device)

# Read
smiles_list, R_matrix = read_data(FILE_PATH)

# Split
len_dataset = len(smiles_list)

smiles_train = smiles_list
smiles_val = smiles_list
smiles_test = smiles_list

R_train = pd.read_csv(DATA_FOLDER + '/R_train.csv', header=None).values
R_val = pd.read_csv(DATA_FOLDER + '/R_val.csv', header=None).values
R_test = pd.read_csv(DATA_FOLDER + '/R_test.csv', header=None).values

R_train = torch.Tensor(R_train).to(device)
R_val = torch.Tensor(R_val).to(device)
R_test = torch.Tensor(R_test).to(device)


# Build loaders
mol_graphs = extract_features(smiles_train)

train_loader = build_dataloader(mol_graphs, BATCH_SIZE)

mol_graphs = extract_features(smiles_val)
val_loader = build_dataloader(mol_graphs, BATCH_SIZE)

mol_graphs = extract_features(smiles_test)
test_loader = build_dataloader(mol_graphs, BATCH_SIZE)

bert_data = torch.tensor(pd.read_csv(DATA_FOLDER + '/bert/side_effect_descriptions_cls_embeddings.csv').values[:, :-1].astype(float)).float()

pca_dim = 256
pca = PCA(n_components=pca_dim)
X_pca = pca.fit_transform(bert_data.cpu().numpy())
bert_data = torch.tensor(X_pca).float()

explained_var_ratios = pca.explained_variance_ratio_

# Total variance retained
total_retained_variance = explained_var_ratios.sum()

models = []

for i in range(3):
    models.append(
    {
            'name': f'F2S_STANDARD_L1_{i}',
            'learning_rate': LEARNING_RATE,
            'weight_decay': WEIGHT_DECAY,
            'model': F2S(
                MessagePassingEncoderBias(86, out_channels=10, hidden_channels=64),
                SideEffectBertEmbeddingBias(bert_data, embedding_size=10),
                global_bias=R_train.mean()
            )
        } 
    )

for model_specs in models:
    model_name = model_specs['name']
    model = model_specs['model']
    
    model = model.to(device)
    
    # Get number of trainable parameters
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # Define loss/optimizer
    criterion = DataDrivenLossWithL1(alpha=LOSS_ALPHA, delta=LOSS_DELTA)
    optimizer = optim.Adam(model.parameters(),
                        lr = LEARNING_RATE,
                        weight_decay = WEIGHT_DECAY)
    
    print(f"\n\n\n===== Training model {model_name}... =====\n\n\n")
    
    train_losses = []
    val_losses = []
    rmses = []
    start_time = time.time()
    for epoch in range(EPOCHS):
        epoch_train_loss = 0
        epoch_val_loss = 0
        
        # Train loop
        model.train()
        for batch_data in train_loader:
            # Zero the gradients
            optimizer.zero_grad()

            # Forward pass
            y_pred, idx, mol_embed, side_embed = model(batch_data, send_embs=True)  # [num_drugs, num_side_effects]
            
            # Calculate loss
            y_true = R_train[idx, :]

            loss = criterion(y_pred, y_true, mol_embed, side_embed)
            epoch_train_loss += loss.item()
        
            # Backward pass
            loss.backward()
            
            # Update weights
            optimizer.step()

        train_losses.append(epoch_train_loss)
        
        if epoch % 100 == 0:
            print(f"Epoch {epoch+1}/{EPOCHS} -",
                    f"Train Loss: {epoch_train_loss} -")
    
    end_time = time.time()

    time_per_epoch = (end_time - start_time) / EPOCHS

    # Save final model
    save_model(model_name, '_final', model)
    
    # Save predictions distributions
    train_preds, val_preds, train_preds_dists, val_preds_dists = save_preds(model_name, model, train_loader, val_loader, R_train, R_val)
    
    thresholds = [0]
    try:
        thresholds, conf_matrix = save_confusion_matrix(model_name, train_preds_dists, val_preds_dists)
        print(thresholds)
    except:
        pass

    model.eval()
    mol_bias = []
    indices = []
    with torch.no_grad():
        for batch_data in train_loader:
                # Forward pass
                y_pred, idx = model(batch_data)  # [num_drugs, num_side_effects]
                mol_bias.extend(model.mol_bias.squeeze(-1).cpu().detach().numpy().tolist())
                indices.extend(idx.cpu().detach().numpy().tolist())
    
    mol_bias = pd.DataFrame({'idx': indices, 'bias': mol_bias}).set_index('idx')
    mol_bias.to_csv(f"saved_models/{model_name}/mol_bias.csv")

    # Save model specs
    specs = {
        'model_name': model_name,
        'loss_alpha': LOSS_ALPHA,
        "loss_delta": LOSS_DELTA,
        'num_params': num_params,
        'time_per_epoch': time_per_epoch,
        'thresholds': thresholds,
        'confusion_matrix': conf_matrix,
        'rmse_final': eval_rmse(val_preds, R_val),
        'auroc_final_R': eval_auroc(val_preds, R_train, R_val),
        'auprc_final_R': eval_auprc(val_preds, R_train, R_val),
        'PCA_dim': pca_dim,
        'retained_var': total_retained_variance,
        'global_bias': model.global_bias.cpu().detach().numpy(),
        "side_bias": model.side_bias.cpu().detach().numpy(),
    }
    
    save_specs(model_name, specs)
    
    print('\n'*3 + '='*5 + f" Model {model_name} training complete! " + '='*5 + '\n'*3)
