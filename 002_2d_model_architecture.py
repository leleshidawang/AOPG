import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINEConv, global_mean_pool

class MoleculeGNN(nn.Module):
    def __init__(self, node_in_dim=5, edge_in_dim=3, hidden_dim=256, num_layers=5):
        super(MoleculeGNN, self).__init__()
        self.num_layers = num_layers
        
        self.node_encoder = nn.Linear(node_in_dim, hidden_dim)
        self.edge_encoder = nn.Linear(edge_in_dim, hidden_dim)
        
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        
        for _ in range(num_layers):
            mlp = nn.Sequential(
                nn.Linear(hidden_dim, 2 * hidden_dim),
                nn.BatchNorm1d(2 * hidden_dim),
                nn.ReLU(),
                nn.Linear(2 * hidden_dim, hidden_dim)
            )
            self.convs.append(GINEConv(nn=mlp, train_eps=True))
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))

    def forward(self, x, edge_index, edge_attr):
        h = self.node_encoder(x)
        edge_emb = self.edge_encoder(edge_attr)
        
        for i in range(self.num_layers):
            h = self.convs[i](h,edge_index,edge_emb)
            h = self.batch_norms[i](h)
            h = F.relu(h)
            
        return h

class GraphPretrainModel(nn.Module):
    def __init__(self, hidden_dim=256, num_layers=5):
        super(GraphPretrainModel, self).__init__()
        self.gnn = MoleculeGNN(node_in_dim=5, edge_in_dim=3, hidden_dim=hidden_dim, num_layers=num_layers)
        
        self.mask_token = nn.Parameter(torch.full((1, 5), -1.0))
        
        self.pretrain_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 5)
        )

    def forward(self, x, edge_index, edge_attr, masked_indices=None, batch=None):
        x_masked = x.clone() 
        if masked_indices is not None and len(masked_indices) > 0:
            x_masked[masked_indices] = self.mask_token
            
        node_rep = self.gnn(x_masked, edge_index, edge_attr)
        
        pred_x = self.pretrain_head(node_rep)
        
        graph_rep = None
        if batch is not None:
            graph_rep = global_mean_pool(node_rep, batch)
            
        return pred_x, node_rep, graph_rep, x_masked

if __name__ == "__main__":
    torch.set_printoptions(sci_mode=False, precision=2, linewidth=120)
    
    print("\n" + "="*70)
    print("🚀 Testing 2D Graph Pretrain Model (including visual Mask mechanism)")
    print("="*70)
    
    dummy_x = torch.tensor([
        [6.0, 4.0, 0.0, 0.0,  0.0], 
        [7.0, 3.0, 1.0, 1.0,  1.0], 
        [8.0, 2.0, 0.0, 0.0, -1.0], 
        [6.0, 4.0, 1.0, 1.0,  0.0], 
        [6.0, 3.0, 0.0, 0.0,  0.0], 
        [7.0, 3.0, 0.0, 0.0,  0.0], 
        [6.0, 4.0, 1.0, 1.0,  0.0], 
        [16.0, 2.0, 0.0, 0.0, 0.0], 
        [6.0, 4.0, 0.0, 0.0,  0.0], 
        [8.0, 1.0, 0.0, 0.0,  0.0], 
    ])
    
    num_nodes = 10
    num_edges = 24
    dummy_edge_index = torch.randint(0, num_nodes, (2, num_edges))
    dummy_edge_attr = torch.rand((num_edges, 3))
    
    masked_indices = torch.tensor([2, 7], dtype=torch.long)
    
    model = GraphPretrainModel(hidden_dim=256, num_layers=5)
    
    print("\n🧐 [Step 1: Original feature matrix x] (Notice Node 2 and Node 7)")
    print(dummy_x)
    
    pred_x, node_rep, _, x_masked = model(dummy_x, dummy_edge_index, dummy_edge_attr, masked_indices)
    
    print(f"\n🎭 [Step 2: Masked matrix x_masked]")
    print("-> Selected atoms have been assigned a special Mask Token (initially -1.0, will evolve during training)")
    print(x_masked)
    
    print(f"\n🧠 [Step 3: Model prediction pred_x] (Showing predictions for Node 2 and Node 7)")
    print("-> AI is trying to guess the original 5D features based on neighbors (currently random weights):")
    print(f"Node 2 Predicted: {pred_x[2].detach()}")
    print(f"Node 2 True: {dummy_x[2]}")
    print("-" * 40)
    print(f"Node 7 Predicted: {pred_x[7].detach()}")
    print(f"Node 7 True: {dummy_x[7]}")
    
    print("\n💡 In actual pre-training, MSE Loss between [Predicted] and [True] forces the AI to learn chemical topology!")
    print("="*70 + "\n")
