from data import *
from model import *
from torch_geometric.loader import LinkNeighborLoader
import numpy as np
from torchmetrics import AUROC, AveragePrecision
import argparse
import wandb
import random
from torch.nn.parameter import UninitializedParameter

def count_params(model):
    uninit = [name for name, p in model.named_parameters() if isinstance(p, UninitializedParameter)]
    print("Uninitialized:", uninit)

    return sum(p.numel() for p in model.parameters())

def train(model, data, edge_type, device, optimizer):
    model.train()
    optimizer.zero_grad()
    data = data.to(device)

    # y_pred = model(data.x_dict, data.edge_index_dict, data[edge_type].edge_label_index, edge_type)
    y_pred = model(data, edge_type)
    labels = data[edge_type].edge_label
    
    criterion = torch.nn.BCEWithLogitsLoss()
    loss = criterion(y_pred, labels.float())

    loss.backward()
    optimizer.step()

    return loss.item(), y_pred, labels

def compute_auc(metric, y_pred_logits, labels):
    y_pred = torch.sigmoid(y_pred_logits).detach().cpu().numpy()
    y_true = labels.detach().cpu().numpy()
    return metric(y_true, y_pred)


def get_cv_fold(mask, fold):
    fold_string = "cv%d" % fold
    fold_mask = []
    for elem in mask:
        if elem == "test":
            fold_mask.append("test")
        elif elem == fold_string:
            fold_mask.append("val")
        else:
            fold_mask.append("train")
    return fold_mask

def main(config_dict=None, project=None):
    COUNT_PARAMS_ONLY = False
    TUNING = False
    if not config_dict:
        run = wandb.init()
        config = run.config
        config_dict = {
            "epochs": int(config.epochs),
            "human": bool(config.human),
            "split": config.split,
            "seed": int(config.seed),
            "batchsize": int(config.batchsize),
            "gnn_type": config.gnn_type,
            "gnn_lr": float(config.gnn_lr),
            "mlp_lr": float(config.mlp_lr),
            "mlp_hidden_channels": int(config.gnn_out_channels) // 2,
            "gnn_hidden_channels": int(config.gnn_out_channels) * 2 * (int(config.n_gnn_layers) - 1),
            "gnn_out_channels": int(config.gnn_out_channels),
            "n_gnn_layers": int(config.n_gnn_layers),
            "n_mlp_layers": int(config.n_mlp_layers),
            "cv_fold": int(config.cv_fold),
            "drugbank_mp": bool(config.drugbank_mp),
        }
    else:
        if not COUNT_PARAMS_ONLY:
            wandb.init(project=project)

    random.seed(config_dict["seed"])
    torch.manual_seed(config_dict["seed"])
    
    if config_dict["human"]:
        if config_dict["drugbank_mp"]:
            graph_name = "../graph_pickles/human_drugbank_mp_largest_component_H"
        else:
            graph_name = "../graph_pickles/human_largest_component_H"
        # mask = np.load("../human_drug_split_labels.npy",allow_pickle=True)
        mask = np.load("../drug_fp_cv_mask.npy")
        mask = get_cv_fold(mask, config_dict["cv_fold"])
        mp_mask = np.load("../drugbank_mp_mask.npy")
        mp_mask = get_cv_fold(mp_mask, config_dict["cv_fold"])
        hetero = load_graph(pkl_path="%s.pkl" % graph_name, save_path="%s.pt" % graph_name, human=config_dict["human"])
        if config_dict["split"] == "random":
            train_data, val_data, test_data = split_data_random_human_no_bind_mp(hetero)
        elif config_dict["split"] == "drug":
            train_data, val_data, test_data = split_data_with_drug_mask(hetero, mask, mp_mask, bind_mp=False)
        elif config_dict["split"] == "deployment":
            train_data = get_deployment_data(hetero, mask, len(mp_mask))
    else:
        assert config_dict["split"] == "random"
        graph_name = "../graph_pickles/full_proteome_largest_component_H"
        hetero = load_graph(pkl_path="%s.pkl" % graph_name, save_path="%s.pt" % graph_name, human=config_dict["human"])
        train_data, val_data, test_data = split_data(hetero)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # encoder = HeteroGNNEncoder(train_data.metadata(), config_dict).to(device)
    encoder = HeteroGNNEncoderWithVirtualNode(train_data.metadata(), config_dict).to(device)
    prediction_head = LinkPredictionHead(config_dict).to(device)
    model = GNNModel(encoder, prediction_head)
    optimizer = torch.optim.Adam([{"params": encoder.parameters(), "lr":config_dict["gnn_lr"]},
                                  {"params":prediction_head.parameters(), "lr":config_dict["mlp_lr"]}])
    metric = AUROC(task="binary")
    auprc = AveragePrecision(task="binary")
    
    num_neighbors= [20,10]
    batch_size = config_dict["batchsize"]
    edge_type = ("target", "binding", "drug")
    
    if config_dict["human"]:
        train_loader = LinkNeighborLoader(
            data=train_data,
            num_neighbors=num_neighbors,
            edge_label_index=(edge_type, train_data[edge_type].edge_label_index),
            edge_label=train_data[edge_type].edge_label,
            batch_size=batch_size)
    else:
        train_loader = LinkNeighborLoader(
            data=train_data,
            num_neighbors=num_neighbors,
            edge_label_index=(edge_type, train_data[edge_type].edge_label_index),
            edge_label=train_data[edge_type].edge_label,
            batch_size=batch_size,
            neg_sampling_ratio=2.0,
            shuffle=True)

    if not config_dict["split"] == "deployment":
        val_loader = LinkNeighborLoader(
            data=val_data,
            num_neighbors=num_neighbors,
            edge_label_index=(edge_type, val_data[edge_type].edge_label_index),
            edge_label=val_data[edge_type].edge_label,
            batch_size=batch_size)
        test_loader = LinkNeighborLoader(
            data=test_data,
            num_neighbors=num_neighbors,
            edge_label_index=(edge_type, test_data[edge_type].edge_label_index),
            edge_label=test_data[edge_type].edge_label,
            batch_size=batch_size)    
    
    print("Entering training loop...")
    best_val_auc = 0
    best_epoch = -1
    train_auc_at_best_val = 0
    test_auroc = 0
    test_auprc = 0
    # patience = 30
    # wait = 0
    for epoch in range(config_dict["epochs"]):
        if not COUNT_PARAMS_ONLY:
            train_y_pred = None
            train_y_true = None
            for batch in train_loader:
                loss, y_pred, y_true = train(model, batch, edge_type, device, optimizer)
                # print(f'Epoch {epoch:02d}, Training loss: {loss:.4f}')
                wandb.log({"loss": loss})
                if type(train_y_pred) == type(None):
                    train_y_pred = y_pred.cpu()
                    train_y_true = y_true.cpu()
                else:
                    train_y_pred = torch.cat((train_y_pred, y_pred.cpu()))
                    train_y_true = torch.cat((train_y_true, y_true.cpu()))
        model.eval()
        if not COUNT_PARAMS_ONLY:
            train_auc = metric(train_y_pred, train_y_true)
            # print(f'Epoch {epoch:02d}, Training AUC over batches: {train_auc:.4f}')
            wandb.log({"train_auc": train_auc})
        if config_dict["split"] == "deployment":
            wandb.log({"epoch": epoch})
            continue
        with torch.no_grad():
            val_y_pred = None
            val_y_true = None
            for batch in val_loader:
                batch = batch.to(device)
                # batch_val_pred = model(batch.x_dict, batch.edge_index_dict, batch[edge_type].edge_label_index, edge_type)
                batch_val_pred = model(batch, edge_type)
                if COUNT_PARAMS_ONLY:
                    print(count_params(model))
                    return
                labels = batch[edge_type].edge_label
                batch_val_loss = F.binary_cross_entropy_with_logits(batch_val_pred, labels.float())
                # print(f'Epoch {epoch:02d}, Validation loss: {batch_val_loss:.4f}')
                wandb.log({"val_loss": batch_val_loss})
                if type(val_y_pred) == type(None):
                    val_y_pred = batch_val_pred.cpu()
                    val_y_true = labels.cpu()
                else:
                    val_y_pred = torch.cat((val_y_pred, batch_val_pred.cpu()))
                    val_y_true = torch.cat((val_y_true, labels.cpu()))
            val_auc = metric(val_y_pred, val_y_true)
            val_auprc = auprc(val_y_pred, val_y_true)
            # print(f'Epoch {epoch:02d}, Validation AUC over batches: {val_auc:.4f}')
            wandb.log({"val_auc": val_auc,
                       "val_auprc": val_auprc})
    
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                print("updated val auc at epoch %d" % epoch)
                best_epoch = epoch
                train_auc_at_best_val = train_auc
                # wait = 0
                
                if not TUNING:
                    test_y_pred = None
                    test_y_true = None
                    for batch in test_loader:
                        batch = batch.to(device)
                        # batch_test_pred = model(batch.x_dict, batch.edge_index_dict, batch[edge_type].edge_label_index, edge_type)
                        batch_test_pred = model(batch, edge_type)
                        labels = batch[edge_type].edge_label
                        if type(test_y_pred) == type(None):
                            test_y_pred = batch_test_pred.cpu()
                            test_y_true = labels.cpu()
                        else:
                            test_y_pred = torch.cat((test_y_pred, batch_test_pred.cpu()))
                            test_y_true = torch.cat((test_y_true, labels.cpu()))
                    test_auroc = metric(test_y_pred, test_y_true)
                    print("updated test auc at epoch %d" % epoch)
                    test_auprc = auprc(test_y_pred, test_y_true)
            # else:
                # wait += 1

            wandb.log({"epoch": epoch,
                       "best_epoch": best_epoch,
                       "best_val_auc": best_val_auc})
            # if wait >= patience:
            #     print("Early stopping")
            #     break
    if config_dict["split"] == "deployment":
        torch.save(model.state_dict(), "../graph_pickles/piglet_deployment.pt")
    else:
        print(f'Best Validation AUC: {best_val_auc:.4f}, achieved in Epoch {best_epoch:02d}, with Train AUC: {train_auc_at_best_val:.4f}')
        if not TUNING:
            wandb.log({"test_auc": test_auroc,
                       "test_auprc": test_auprc})

if __name__ == "__main__":
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--human", action="store_true", help="flag for using human dataset")
    parser.add_argument("--epochs", type=int, default=400, help="number of epochs to train for")
    parser.add_argument("--split", choices=["random", "drug", "deployment"], default="random", help="how to split the data")
    parser.add_argument("--wandb_project", help="project name for wandb logging", default="gnn")
    parser.add_argument("--seed", default=256, type=int, help="random seed")
    parser.add_argument("--mlp_hidden_channels", type=int, default=64)
    parser.add_argument("--gnn_hidden_channels", type=int, default=256)
    parser.add_argument("--gnn_out_channels", type=int, default=128)
    parser.add_argument("--batchsize", type=int, default=256)
    parser.add_argument("--gnn_lr", type=float, default=0.001)
    parser.add_argument("--mlp_lr", type=float, default=0.0001)
    parser.add_argument("--gnn_type", choices=["sage","gat","gat2","trans"], default="trans")
    parser.add_argument("--n_gnn_layers", type=int, choices=[1, 2, 3], default=2)
    parser.add_argument("--n_mlp_layers", type=int, choices=[1, 2, 3], default=2)
    parser.add_argument("--cv_fold", type=int, choices=[0,1,2,3,4], default=-1)
    parser.add_argument("--drugbank_mp", action="store_true", help="flag for including drugbank edges for message passing")
    args = parser.parse_args()

    config_dict = {
        "epochs": args.epochs,
        "human": args.human,
        "split": args.split,
        "seed": args.seed,
        "mlp_hidden_channels": args.mlp_hidden_channels,
        "gnn_hidden_channels": args.gnn_hidden_channels,
        "gnn_out_channels": args.gnn_out_channels,
        "batchsize": args.batchsize,
        "gnn_lr": args.gnn_lr,
        "mlp_lr": args.mlp_lr,
        "gnn_type": args.gnn_type,
        "n_gnn_layers": args.n_gnn_layers,
        "n_mlp_layers": args.n_mlp_layers,
        "cv_fold": args.cv_fold,
        "drugbank_mp": args.drugbank_mp,
    }
    main(config_dict, args.wandb_project)
    
    # main()
