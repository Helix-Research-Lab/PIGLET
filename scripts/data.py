import os
import networkx as nx
import torch
import pickle
from torch_geometric.data import HeteroData
from torch_geometric.transforms import RandomLinkSplit
import numpy as np

def get_emb_dict(G, human):
    emb_dict = {}
    emb_dict["drug"] = {}
    emb_dict["target"] = {}

    '''
    sm_dbids = np.load("../G_drugs_smol.npy", allow_pickle=True)
    biotech_dbids = np.load("../G_drugs_biotech.npy",allow_pickle=True)
    target_uids = np.load("../proteome_uniprot_ids.npy",allow_pickle=True)
    '''

    nodelist = G.nodes(data=True)
    G_dbids = [d for d,data in nodelist if data["node_type"] == "drug"]
    G_uids = [t for t,data in nodelist if data["node_type"] == "target"]
    
    # fingerprint_dict = pickle.load(open("../fingerprints.pkl","rb"))
    if human:
        drug_embs = torch.load("../../human_chemberta_cls.pt")
        for idx in range(drug_embs.shape[0]):
            emb_dict["drug"]["drug%d" % idx] = drug_embs[idx]
        if drug_embs.shape[0] < len(G_dbids):
            drug_embs = torch.load("../../cls_emb_chemberta.pt")
            new_drug_embs = pickle.load(open("../../2025_new_drugs_chemberta_cls.pkl","rb"))
            chemberta_dbids_map = np.load("../../dbids_for_chemberta.npy")
            for dbid in G_dbids:
                if dbid[:2] != "DB":
                    continue
                if dbid in chemberta_dbids_map:
                    idx = np.where(chemberta_dbids_map == dbid)[0][0]
                    emb_dict["drug"][dbid] = drug_embs[idx]
                else:
                    emb_dict["drug"][dbid] = new_drug_embs[dbid]
    else:
        drug_embs = torch.load("../../cls_emb_chemberta.pt")
        chemberta_dbids_map = np.load("../dbids_for_chemberta.npy")
        skipped_dbids = [804, 2496]
        for idx,dbid in enumerate(chemberta_dbids_map):
            if idx in skipped_dbids:
                continue
            emb_dict["drug"][dbid] = drug_embs[idx]
    
    '''
    for sm_drug in sm_dbids:
        emb_dict["drug"][sm_drug] = fingerprint_dict[sm_drug] # doing it this way so there's an error if there's a missing fimger[romt

    for biotech_drug in biotech_dbids:
        t = torch.load("../biotech_drug_embs/%s.pt" % biotech_drug) # doing it this way so there's an error if there's a missing embedding
        emb_dict["drug"][biotech_drug] = t["mean_representations"][36]
    '''

    '''
    for dbid in G_dbids:
        if dbid in fingerprint_dict.keys():
            emb_dict["drug"][dbid] = fingerprint_dict[dbid]
        else:
            print("this shouldnt be happening")
            t = torch.load("../biotech_drug_embs/%s.pt" % dbid) # doing it this way so there's an error if there's a missing embedding
            emb_dict["drug"][dbid] = t["mean_representations"][36]
    '''

    for uniprot in G_uids:
        if not os.path.isfile("../../mean_canonical_embs/%s.pt" % uniprot):
            print(uniprot)
            continue
        t = torch.load("../../mean_canonical_embs/%s.pt" % uniprot) # doing it this way so there's an error if there's a missing embedding
        emb_dict["target"][uniprot] = t["mean_representations"][36]

    return emb_dict

    

def load_graph(pkl_path="../graph_pickles/full_proteome_5000sim_largest_component_H_nodefeatures.pkl", save_path="../graph_pickles/full_proteome_5000sim_largest_component_H_nodefeatures.pt",human=False, node_map_path=None):
    if os.path.isfile(save_path):
        hetero = torch.load(save_path, weights_only=False)
        print("Successfully loaded pre-saved HeteroData graph.")
        return hetero

    
    G = pickle.load(open(pkl_path, "rb"))
    hetero = HeteroData()
    
    node_type_to_nodes = {}
    for n, attrs in G.nodes(data=True):
        ntype = attrs.get("node_type", "default")
        node_type_to_nodes.setdefault(ntype, []).append(n)

    emb_dict = get_emb_dict(G, human)
    
    node_maps = {}
    for ntype, nodes in node_type_to_nodes.items():
        # hetero[ntype].x = torch.eye(len(nodes))
        node_maps[ntype] = {node: i for i, node in enumerate(nodes)}

        node_type_embs = emb_dict[ntype]
        node_embs = np.vstack([node_type_embs[node] for node in nodes])
        hetero[ntype].x = torch.tensor(node_embs, dtype=torch.float)
        # hetero[ntype].node_id = nodes
    
    for u, v, attrs in G.edges(data=True):
        etype = attrs.get("edge_type", "default")
    
        src_type = G.nodes[u].get("node_type", "default")
        dst_type = G.nodes[v].get("node_type", "default")
    
        src_id = node_maps[src_type][u]
        dst_id = node_maps[dst_type][v]
    
        edge_index = torch.tensor([[src_id], [dst_id]], dtype=torch.long)
        label = attrs.get("label", None)
    
        key = (src_type, etype, dst_type)
        if 'edge_index' in hetero[key]:
            hetero[key].edge_index = torch.cat([hetero[key].edge_index, edge_index], dim=1)
        else:
            hetero[key].edge_index = edge_index

        if human:
            if label is not None:
                label_tensor = torch.tensor([label], dtype=torch.long)
            else:
                label_tensor = torch.tensor([-1], dtype=torch.long)
        
            if 'edge_label' in hetero[key]:
                hetero[key].edge_label = torch.cat([hetero[key].edge_label, label_tensor], dim=0)
            else:
                hetero[key].edge_label = label_tensor

                

    torch.save(hetero, save_path)
    print("Successfully loaded HeteroData graph.")

    if node_map_path:
        pickle.dump(node_maps, open(node_map_path, "wb"))
        
    return hetero

def split_data(hetero):
    transform = RandomLinkSplit(is_undirected=True, disjoint_train_ratio=0.3, edge_types=[("target","binding","drug")], add_negative_train_samples=False)
    train_data, val_data, test_data = transform(hetero)
    print("Successfully split data.")
    return train_data, val_data, test_data

def split_data_random_human(hetero, edge_type=("target", "binding", "drug"), mp_pos_fraction=0.4, num_val=0.1, num_test=0.1):
    data_edge_index = hetero[edge_type].edge_index
    data_edge_label = hetero[edge_type].edge_label
    E = data_edge_index.size(1)

    pos_mask = data_edge_label == 1
    pos_idx = pos_mask.nonzero(as_tuple=False).view(-1)

    k_mp = int(mp_pos_fraction * pos_idx.numel())
    assert k_mp > 0
    perm = torch.randperm(pos_idx.numel())
    mp_pos_idx = pos_idx[perm[:k_mp]]

    mp_mask = torch.zeros(E, dtype=torch.bool)
    mp_mask[mp_pos_idx] = True
    mp_edge_index = data_edge_index[:, mp_mask]

    supervision_mask = ~mp_mask
    sup_edge_index = data_edge_index[:, supervision_mask]
    sup_edge_label = data_edge_label[supervision_mask]

    hetero_sup = hetero.clone()
    hetero_sup[edge_type].edge_index = sup_edge_index
    hetero_sup[edge_type].edge_label = sup_edge_label

    transform = RandomLinkSplit(is_undirected=True, edge_types=[edge_type], add_negative_train_samples=False,
                                neg_sampling_ratio=0.0, num_val=num_val, num_test=num_test)
    train, val, test = transform(hetero_sup)

    for split in (train, val, test):
        split[edge_type].edge_index = mp_edge_index

    return train, val, test

def split_data_random_human_no_bind_mp(hetero, edge_type=("target", "binding", "drug"), num_val=0.1, num_test=0.1):
    transform = RandomLinkSplit(is_undirected=True, edge_types=[edge_type], add_negative_train_samples=False,
                                neg_sampling_ratio=0.0, num_val=num_val, num_test=num_test)
    train, val, test = transform(hetero)

    for split in (train, val, test):
        split[edge_type].edge_index = torch.zeros((2,0), dtype=torch.long)

    return train, val, test

def split_data_with_drug_mask(hetero, mask, mp_mask, edge_type=("target","binding","drug"), bind_mp=False):
    train = get_split_from_mask("train", hetero, mask, mp_mask, edge_type, bind_mp=bind_mp)
    val = get_split_from_mask("val", hetero, mask, mp_mask, edge_type, bind_mp=bind_mp)
    test = get_split_from_mask("test", hetero, mask, mp_mask, edge_type, bind_mp=bind_mp)
    return train, val, test

def get_split_from_mask(split, hetero, drug_mask, mp_mask, edge_type=("target","binding","drug"), bind_mp=False):
    split_hetero = hetero.clone()
    # train_mp_edges = torch.load("../train_mp_edge.pt")
    n_mp_drugs = len(mp_mask)
    mp_edge_type = ("target","binding_mp","drug")

    n_edges = len(split_hetero[edge_type].edge_label)
    drug_idx_mask = [idx for idx in range(len(drug_mask)) if drug_mask[idx] == split]
    edge_mask = [idx for idx in range(n_edges) if split_hetero[edge_type].edge_index[1, idx] - n_mp_drugs in drug_idx_mask]

    # note that the following is modified to use all training edges for backprop, including those used in message passing
    # this is also modified to not add val edges for message passing on test
    # change these back if using the bind_mp option
    if bind_mp:
        if split == "train":
            train_edge_mask = edge_mask
        else:
            train_drug_idx_mask = [idx for idx in range(len(drug_mask)) if drug_mask[idx] == "train"]
            train_edge_mask = [idx for idx in range(n_edges) if split_hetero[edge_type].edge_index[1,idx] in train_drug_idx_mask]
        mp_idx = [idx for idx in train_edge_mask if split_hetero[edge_type].edge_label[idx] == 1]
        train_mp_edges = split_hetero[edge_type].edge_index.T[mp_idx].T
        if split == "train":
            # train_label_edges = torch.load("../train_label_edge.pt")
            # train_labels = torch.load("../train_labels.pt")
            split_hetero[edge_type].edge_label_index = split_hetero[edge_type].edge_index[:, edge_mask]
            split_hetero[edge_type].edge_label = split_hetero[edge_type].edge_label[edge_mask]
            split_hetero[edge_type].edge_index = train_mp_edges
            # split_hetero[edge_type].edge_label_index = train_label_edges
            # split_hetero[edge_type].edge_label = train_labels
        elif split == "val":
            split_hetero[edge_type].edge_label_index = split_hetero[edge_type].edge_index[:, edge_mask]
            split_hetero[edge_type].edge_label = split_hetero[edge_type].edge_label[edge_mask]
            split_hetero[edge_type].edge_index = train_mp_edges
        else:
            val_mp_edges = torch.load("../val_mp_edge.pt")
            split_hetero[edge_type].edge_label_index = split_hetero[edge_type].edge_index[:, edge_mask]
            split_hetero[edge_type].edge_label = split_hetero[edge_type].edge_label[edge_mask]
            # split_hetero[edge_type].edge_index = torch.concat([train_mp_edges,val_mp_edges],axis=1)
            split_hetero[edge_type].edge_index = train_mp_edges        
    else: # no message passing over binding edges
        split_hetero[edge_type].edge_label_index = split_hetero[edge_type].edge_index[:, edge_mask]
        split_hetero[edge_type].edge_label = split_hetero[edge_type].edge_label[edge_mask]
        split_hetero[edge_type].edge_index = torch.zeros((2,0), dtype=torch.long)

    # get rid of drug-drug similarity edges from "future" splits
    if split == "train" or split == "val":
        if split == "val":
            drug_idx_mask = [idx for idx in range(len(drug_mask)) if drug_mask[idx] in ["train", "val"]]
        node_dict = {"target": torch.arange(split_hetero["target"].num_nodes),
                     "drug": list(range(n_mp_drugs)) + [elem+n_mp_drugs for elem in drug_idx_mask]}
        split_hetero = split_hetero.subgraph(node_dict)
        
        old_to_new = {old+n_mp_drugs: i+n_mp_drugs for i, old in enumerate(drug_idx_mask)}
        eli = split_hetero[edge_type].edge_label_index.clone()
        eli[1] = torch.tensor([old_to_new[int(d)] for d in eli[1]])
        split_hetero[edge_type].edge_label_index=eli

    # only keep drugbank message passing edges that are close to the training set
    n_mp_edges = len(split_hetero[mp_edge_type].edge_label)
    mp_drug_idx_mask = [idx for idx in range(len(mp_mask)) if mp_mask[idx] == "train"]
    mp_edge_mask = [idx for idx in range(n_mp_edges) if split_hetero[mp_edge_type].edge_index[1, idx] in mp_drug_idx_mask]
    split_hetero[mp_edge_type].edge_label = split_hetero[mp_edge_type].edge_label[mp_edge_mask]
    split_hetero[mp_edge_type].edge_index = split_hetero[mp_edge_type].edge_index[:, mp_edge_mask]


    return split_hetero

from collections import defaultdict

def load_graph_fast(
    pkl_path="../graph_pickles/full_proteome_5000sim_largest_component_H_nodefeatures.pkl",
    save_path="../graph_pickles/full_proteome_5000sim_largest_component_H_nodefeatures.pt",
    human=False,
    node_map_path=None,
):
    if os.path.isfile(save_path):
        hetero = torch.load(save_path, weights_only=False)
        print("Successfully loaded pre-saved HeteroData graph.")
        return hetero

    G = pickle.load(open(pkl_path, "rb"))
    hetero = HeteroData()

    # -------- Nodes --------
    node_type_to_nodes = defaultdict(list)
    for n, attrs in G.nodes(data=True):
        node_type_to_nodes[attrs.get("node_type", "default")].append(n)

    emb_dict = get_emb_dict(G, human)
    node_maps = {}

    for ntype, nodes in node_type_to_nodes.items():
        node_maps[ntype] = {n: i for i, n in enumerate(nodes)}
        node_embs = np.vstack([emb_dict[ntype][n] for n in nodes])
        hetero[ntype].x = torch.from_numpy(node_embs).float()

    # -------- Edges (FAST PATH) --------
    edge_index_dict = defaultdict(list)
    edge_label_dict = defaultdict(list)

    for u, v, attrs in G.edges(data=True):
        src_type = G.nodes[u].get("node_type", "default")
        dst_type = G.nodes[v].get("node_type", "default")
        etype = attrs.get("edge_type", "default")

        key = (src_type, etype, dst_type)

        edge_index_dict[key].append((
            node_maps[src_type][u],
            node_maps[dst_type][v],
        ))

        if human:
            edge_label_dict[key].append(attrs.get("label", -1))

    # -------- Materialize tensors --------
    for key, edges in edge_index_dict.items():
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        hetero[key].edge_index = edge_index

        if human:
            hetero[key].edge_label = torch.tensor(
                edge_label_dict[key], dtype=torch.long
            )

    torch.save(hetero, save_path)
    print("Successfully loaded HeteroData graph.")

    if node_map_path:
        pickle.dump(node_maps, open(node_map_path, "wb"))

    return hetero


def get_deployment_data(hetero, drug_mask, n_mp_drugs, edge_type=("target","binding","drug")):
    split_hetero = hetero.clone()

    n_edges = len(split_hetero[edge_type].edge_label)
    drug_idx_mask = [idx for idx in range(len(drug_mask)) if drug_mask[idx] != "test"]
    edge_mask = [idx for idx in range(n_edges) if split_hetero[edge_type].edge_index[1, idx] - n_mp_drugs in drug_idx_mask]
 
    split_hetero[edge_type].edge_label_index = split_hetero[edge_type].edge_index[:, edge_mask]
    split_hetero[edge_type].edge_label = split_hetero[edge_type].edge_label[edge_mask]
    split_hetero[edge_type].edge_index = torch.zeros((2,0), dtype=torch.long)

    # get rid of drug-drug similarity edges from "future" splits
    node_dict = {"target": torch.arange(split_hetero["target"].num_nodes),
                 "drug": list(range(n_mp_drugs)) + [elem+n_mp_drugs for elem in drug_idx_mask]}
    split_hetero = split_hetero.subgraph(node_dict)
    
    old_to_new = {old+n_mp_drugs: i+n_mp_drugs for i, old in enumerate(drug_idx_mask)}
    eli = split_hetero[edge_type].edge_label_index.clone()
    eli[1] = torch.tensor([old_to_new[int(d)] for d in eli[1]])
    split_hetero[edge_type].edge_label_index=eli

    return split_hetero

