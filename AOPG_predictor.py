import os
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
import importlib
from rdkit import Chem
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from scipy.stats import pearsonr, spearmanr
from torch_geometric.data import Data, Dataset
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_mean_pool

PRETRAIN_WEIGHTS = "05_2d_pretrained_model/best_2d_gnn_model.pth"
CSV_PATH = "00_cleaned_data_aop_3pep.csv"

OUTPUT_CSV_NAME = "05_2d_pretrained_model/2d_cv_results_20fold.csv"
OUTPUT_PRED_CSV_NAME = "05_2d_pretrained_model/2d_cv_predictions_20fold.csv"

INFERENCE_CSV_PATH = "independent_test_aops_from_paper/02_2025_AOPs_ORAC.csv"
INFERENCE_OUTPUT_DIR = "010_csv_inference_results"
INFERENCE_ENSEMBLE_CSV = os.path.join(INFERENCE_OUTPUT_DIR, "02_2025_AOPs_ABTS_predictions_20fold.csv")

K_FOLDS = 20              
MAX_EPOCHS = 500          
EARLY_STOP_PATIENCE = 100 

os.makedirs(INFERENCE_OUTPUT_DIR, exist_ok=True)

try:
    mod_model = importlib.import_module("002_2d_model_architecture")
    GraphPretrainModel = mod_model.GraphPretrainModel
except ImportError:
    print("Error: can not find 002_2d_model_architecture.py")
    exit()

def sequence_to_graph(seq, activity, header=None):
    mol = Chem.MolFromSequence(seq)
    if mol is None:
        return None
    
    node_features = []
    for atom in mol.GetAtoms():
        feature = [
            atom.GetAtomicNum(),          
            atom.GetDegree(),             
            int(atom.GetIsAromatic()),    
            int(atom.IsInRing()),         
            float(atom.GetFormalCharge()) 
        ]
        node_features.append(feature)
    x = torch.tensor(node_features, dtype=torch.float)
    
    edges = []
    edge_attrs = []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        
        bond_type = bond.GetBondType()
        edge_feature = [
            float(bond_type == Chem.rdchem.BondType.SINGLE),   
            float(bond_type == Chem.rdchem.BondType.DOUBLE),   
            float(bond_type == Chem.rdchem.BondType.AROMATIC)  
        ]
        edges.append([i, j])
        edges.append([j, i])
        edge_attrs.append(edge_feature)
        edge_attrs.append(edge_feature)
        
    if len(edges) > 0:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attrs, dtype=torch.float)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 3), dtype=torch.float)
        
    y = torch.tensor([activity], dtype=torch.float)
    
    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y, seq=seq)
    if header is not None:
        data.header = header
    return data

class DownstreamPeptideDataset(Dataset):
    def __init__(self, csv_path):
        super().__init__()
        df = pd.read_csv(csv_path)
        self.data_list = []
        for _, row in df.iterrows():
            seq = row['Sample'].strip()
            activity = float(row['Activity'])
            graph_data = sequence_to_graph(seq, activity)
            if graph_data is not None:
                self.data_list.append(graph_data)

    def len(self): return len(self.data_list)
    def get(self, idx): return self.data_list[idx]

class InferenceDataset(Dataset):
    def __init__(self, csv_path):
        super().__init__()
        df = pd.read_csv(csv_path)
        self.data_list = []
        self.records = [] 
        
        has_activity = 'Activity' in df.columns
        
        for idx, row in df.iterrows():
            seq = row['Sample'].strip().upper()
            activity = float(row['Activity']) if has_activity else 0.0
            
            header = f"Seq_{idx}_{seq}"
            
            graph_data = sequence_to_graph(seq, activity=activity, header=header)
            if graph_data is not None:
                self.data_list.append(graph_data)
                self.records.append((header, seq, activity))
            else:
                print(f"⚠️ Failed to convert sequence to graph structure, will be skipped - Sample: {seq}")

    def len(self): return len(self.data_list)
    def get(self, idx): return self.data_list[idx]

class GraphFinetuneModel(nn.Module):
    def __init__(self, pretrained_model_path, hidden_dim=256, device='cpu'):
        super().__init__()
        self.backbone = GraphPretrainModel(hidden_dim=hidden_dim, num_layers=5).to(device)
        
        if os.path.exists(pretrained_model_path):
            checkpoint = torch.load(pretrained_model_path, map_location=device, weights_only=True)
            self.backbone.load_state_dict(checkpoint, strict=False)

        self.regressor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, 1)
        ).to(device)

    def forward(self, x, edge_index, edge_attr, batch):
        node_emb = self.backbone.gnn(x, edge_index, edge_attr)
        graph_emb = global_mean_pool(node_emb, batch)
        pred = self.regressor(graph_emb)
        return pred.squeeze(-1)

def train_one_fold(fold_idx, model, train_loader, val_loader, device):
    optimizer = torch.optim.AdamW([
        {'params': model.backbone.parameters(), 'lr': 5e-5}, 
        {'params': model.regressor.parameters(), 'lr': 1e-3, 'weight_decay': 0.01}
    ])
    
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=30)
    
    best_val_mse = float('inf')
    best_metrics = {}
    best_predictions_df = None 
    best_model_state = None 
    patience_counter = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            preds = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            loss = F.mse_loss(preds, batch.y)
            loss.backward()
            optimizer.step()

        model.eval()
        val_preds, val_targets, val_seqs = [], [], []
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                preds = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
                val_preds.extend(preds.cpu().numpy())
                val_targets.extend(batch.y.cpu().numpy())
                val_seqs.extend(batch.seq) 
                
        val_preds = np.array(val_preds)
        val_targets = np.array(val_targets)
        
        val_mse = mean_squared_error(val_targets, val_preds)
        val_rmse = np.sqrt(val_mse)
        val_r2 = r2_score(val_targets, val_preds)
        val_mae = mean_absolute_error(val_targets, val_preds)
        
        if np.std(val_preds) == 0 or np.std(val_targets) == 0:
            val_pearson, val_spearman = 0.0, 0.0
        else:
            val_pearson, _ = pearsonr(val_targets, val_preds)
            val_spearman, _ = spearmanr(val_targets, val_preds)
        
        scheduler.step(val_mse)

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_metrics = {
                'MSE': val_mse, 'RMSE': val_rmse, 'MAE': val_mae, 
                'R2': val_r2, 'Pearson': val_pearson, 'Spearman': val_spearman
            }
            best_predictions_df = pd.DataFrame({
                'Sequence': val_seqs,
                'True_Activity': val_targets,
                'Predicted_Activity': val_preds
            })
            best_model_state = {k: v.cpu() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            
        if patience_counter >= EARLY_STOP_PATIENCE:
            break
            
    return best_metrics, best_predictions_df, best_model_state

def main():
    print("="*70)
    print(f"🎯 Starting 2D GNN {K_FOLDS}-Fold training and CSV ensemble prediction")
    print("="*70)

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    dataset = DownstreamPeptideDataset(CSV_PATH)
    data_list = [dataset[i] for i in range(len(dataset))]
    kf = KFold(n_splits=K_FOLDS, shuffle=True, random_state=24)
    
    inference_loader = None
    inference_predictions_dict = {} 
    
    if os.path.exists(INFERENCE_CSV_PATH):
        inference_dataset = InferenceDataset(INFERENCE_CSV_PATH)
        inference_loader = DataLoader(inference_dataset, batch_size=32, shuffle=False)
        for header, seq, true_act in inference_dataset.records:
            inference_predictions_dict[header] = {
                'Sequence': seq, 
                'True_Activity': true_act
            }
        print(f"✅ Successfully loaded inference CSV file: containing {len(inference_dataset)} sequences.")
    else:
        print(f"⚠️ {INFERENCE_CSV_PATH} not found, please make sure it exists, otherwise only training will be executed this time.")

    all_fold_metrics = []
    all_predictions_list = [] 
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(data_list)):
        current_fold = fold + 1
        print(f"\n[{'-'*15} Training Fold {current_fold}/{K_FOLDS} {'-'*15}]")
        
        train_data = [data_list[i] for i in train_idx]
        val_data = [data_list[i] for i in val_idx]
        
        train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_data, batch_size=32, shuffle=False)
        
        model = GraphFinetuneModel(pretrained_model_path=PRETRAIN_WEIGHTS, device=DEVICE)
        
        metrics, best_preds_df, best_model_state = train_one_fold(current_fold, model, train_loader, val_loader, DEVICE)
        
        metrics['Fold'] = current_fold
        all_fold_metrics.append(metrics)
        best_preds_df['Fold'] = current_fold
        all_predictions_list.append(best_preds_df)
        
        print(f"✨ Fold {current_fold} best results -> MSE: {metrics['MSE']:.4f} | R2: {metrics['R2']:.4f}")
        
        if inference_loader is not None and best_model_state is not None:
            model.load_state_dict(best_model_state) 
            model.to(DEVICE)
            model.eval()
            with torch.no_grad():
                for batch in inference_loader:
                    batch = batch.to(DEVICE)
                    preds = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch).cpu().numpy()
                    
                    # Write predictions into the dictionary
                    for header, pred in zip(batch.header, preds):
                        inference_predictions_dict[header][f'Fold_{current_fold}'] = float(pred)

    print("\n" + "="*70)
    print(f"🏆 Training finished! Generating summary report...")
    
    df_results = pd.DataFrame(all_fold_metrics)
    df_results = df_results[['Fold', 'MSE', 'RMSE', 'MAE', 'R2', 'Pearson', 'Spearman']]
    mean_metrics = df_results.mean().to_dict()
    sd_metrics = df_results.std().to_dict()
    mean_metrics['Fold'], sd_metrics['Fold'] = 'Mean', 'SD'
    df_results = pd.concat([df_results, pd.DataFrame([mean_metrics, sd_metrics])], ignore_index=True)
    df_results.to_csv(OUTPUT_CSV_NAME, index=False, encoding='utf-8-sig')
    final_predictions_df = pd.concat(all_predictions_list, ignore_index=True)
    final_predictions_df['True_Activity'] = final_predictions_df['True_Activity'].round(2)
    final_predictions_df['Predicted_Activity'] = final_predictions_df['Predicted_Activity'].round(2)
    final_predictions_df.to_csv(OUTPUT_PRED_CSV_NAME, index=False, encoding='utf-8-sig')

    if inference_loader is not None:
        inf_df = pd.DataFrame.from_dict(inference_predictions_dict, orient='index').reset_index(drop=True)
        
        fold_columns = [f'Fold_{i}' for i in range(1, K_FOLDS + 1)]
        
        inf_df['Mean_Activity'] = inf_df[fold_columns].mean(axis=1)
        inf_df['SD_Activity'] = inf_df[fold_columns].std(axis=1)
        
        for col in ['True_Activity', 'Mean_Activity', 'SD_Activity'] + fold_columns:
            inf_df[col] = inf_df[col].round(3)
            
        ordered_cols = ['Sequence', 'True_Activity', 'Mean_Activity', 'SD_Activity'] + fold_columns
        inf_df = inf_df[ordered_cols]
        
        inf_df.to_csv(INFERENCE_ENSEMBLE_CSV, index=False, encoding='utf-8-sig')
        
        print(f"  📄 Inference set ensemble prediction results saved to: {INFERENCE_ENSEMBLE_CSV}")

    print("="*70)
    print(f"\n🎉 Perfectly wrapped up! {K_FOLDS}-Fold final metrics:")
    print(f"  - R2        :  {mean_metrics['R2']:.4f} ± {sd_metrics['R2']:.4f}")
    print(f"  - Pearson   :  {mean_metrics['Pearson']:.4f} ± {sd_metrics['Pearson']:.4f}")

if __name__ == "__main__":
    main()
