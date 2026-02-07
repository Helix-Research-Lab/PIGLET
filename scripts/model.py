import torch
from torch.nn import Linear, ModuleDict, LayerNorm, LeakyReLU, Dropout, Parameter
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, HeteroConv, GATConv, GATv2Conv, TransformerConv


class GNNModel(torch.nn.Module):
    def __init__(self, encoder, prediction_head):
        super().__init__()
        self.encoder = encoder
        self.prediction_head = prediction_head

    # def forward(self, x, edge_index, edge_label_index, edge_type):
    def forward(self, data, edge_type):
        # z = self.encoder(x, edge_index)
        z = self.encoder(data)
        y_pred = self.prediction_head(z, data[edge_type].edge_label_index, edge_type)
        return y_pred


class HeteroGNNEncoder(torch.nn.Module):
    def __init__(self, metadata, config_dict):
        gnn_dict = {"sage": SAGEConv,
                    "gat": GATConv,
                    "gat2": GATv2Conv,
                    "trans": TransformerConv}
        kwargs_dict = {"sage": {},
                       "gat": {"add_self_loops": False},
                       "gat2": {"add_self_loops": False},
                       "trans": {}}
        gnn_layer = gnn_dict[config_dict["gnn_type"]]
        kwargs = kwargs_dict[config_dict["gnn_type"]]

        self.n_gnn_layers = config_dict["n_gnn_layers"]
        
        super().__init__()
        if self.n_gnn_layers > 1:
            self.conv1 = HeteroConv({edge_type: gnn_layer((-1, -1), config_dict["gnn_hidden_channels"], **kwargs) for edge_type in metadata[1]}, aggr="mean")
        if self.n_gnn_layers == 3:
            self.conv2 = HeteroConv({edge_type: gnn_layer((-1, -1), config_dict["gnn_hidden_channels"] // 2, **kwargs) for edge_type in metadata[1]}, aggr="mean")
        self.last_conv = HeteroConv({edge_type: gnn_layer((-1,-1), config_dict["gnn_out_channels"], **kwargs) for edge_type in metadata[1]}, aggr="mean")

    def forward(self, x, edge_index):
        if self.n_gnn_layers > 1:
            x = self.conv1(x, edge_index)
            x = {k: F.relu(v) for k, v in x.items()}
        if self.n_gnn_layers == 3:
            x = self.conv2(x, edge_index)
            x = {k: F.relu(v) for k, v in x.items()}
        x = self.last_conv(x, edge_index)
        return x

class HeteroGNNEncoderWithVirtualNode(torch.nn.Module):
    def __init__(self, metadata, config_dict):
        gnn_dict = {"sage": SAGEConv,
                    "gat": GATConv,
                    "gat2": GATv2Conv,
                    "trans": TransformerConv}
        kwargs_dict = {"sage": {},
                       "gat": {"add_self_loops": False},
                       "gat2": {"add_self_loops": False},
                       "trans": {}}
        gnn_layer = gnn_dict[config_dict["gnn_type"]]
        kwargs = kwargs_dict[config_dict["gnn_type"]]

        self.n_gnn_layers = config_dict["n_gnn_layers"]
        
        super().__init__()
        self.virtual_emb = Parameter(torch.zeros(1, config_dict["gnn_hidden_channels"]))
        edge_types = metadata[1] + [("drug", "to_virtual", "virtual"), ("virtual", "to_drug", "drug")]

        if self.n_gnn_layers > 1:
            self.conv1 = HeteroConv({edge_type: gnn_layer((-1, -1), config_dict["gnn_hidden_channels"], **kwargs) for edge_type in edge_types}, aggr="mean")
        if self.n_gnn_layers == 3:
            self.conv2 = HeteroConv({edge_type: gnn_layer((-1, -1), config_dict["gnn_hidden_channels"] // 2, **kwargs) for edge_type in edge_types}, aggr="mean")
        self.last_conv = HeteroConv({edge_type: gnn_layer((-1,-1), config_dict["gnn_out_channels"], **kwargs) for edge_type in edge_types}, aggr="mean")

    # def forward(self, x, edge_index):
    def forward(self, data):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        data = data.clone()

        data["virtual"].x = self.virtual_emb
        num_drugs = data["drug"].num_nodes
        ei = torch.stack([
            torch.arange(num_drugs),
            torch.zeros(num_drugs, dtype=torch.long)
        ], dim=0)

        data[("drug","to_virtual","virtual")].edge_index = ei
        data[("virtual","to_drug","drug")].edge_index = ei.flip(0)

        data = data.to(device)

        x = data.x_dict
        edge_index = data.edge_index_dict

        if self.n_gnn_layers > 1:
            x = self.conv1(x, edge_index)
            x = {k: F.relu(v) for k, v in x.items()}
        if self.n_gnn_layers == 3:
            x = self.conv2(x, edge_index)
            x = {k: F.relu(v) for k, v in x.items()}
        x = self.last_conv(x, edge_index)
        return x


class LinkPredictionHead(torch.nn.Module):
    def __init__(self, config_dict):
        super().__init__()
        
        self.n_layers = config_dict["n_mlp_layers"]

        if self.n_layers == 1:
            self.last_lin = Linear(config_dict["gnn_out_channels"]*2, 1)
        elif self.n_layers == 2:
            self.lin1 = Linear(config_dict["gnn_out_channels"]*2, config_dict["mlp_hidden_channels"])
            self.last_lin = Linear(config_dict["mlp_hidden_channels"], 1)
        elif self.n_layers == 3:
            self.lin1 = Linear(config_dict["gnn_out_channels"]*2, config_dict["mlp_hidden_channels"])
            self.lin2 = Linear(config_dict["mlp_hidden_channels"], config_dict["mlp_hidden_channels"]//2)
            self.last_lin = Linear(config_dict["mlp_hidden_channels"]//2, 1)

    def forward(self, z, edge_label_index, edge_type):
        src_type, rel_type, dst_type = edge_type
        src, dst = edge_label_index
        z_src = z[src_type][src]
        z_dst = z[dst_type][dst]
        h = torch.cat([z_src, z_dst], dim=-1)
        if self.n_layers > 1:
            h = self.lin1(h)
            h = F.leaky_relu(h, negative_slope=0.1)
        if self.n_layers == 3:
            h = self.lin2(h)
            h = F.leaky_relu(h, negative_slope=0.1)
        logits = self.last_lin(h).squeeze(-1)
        return logits
