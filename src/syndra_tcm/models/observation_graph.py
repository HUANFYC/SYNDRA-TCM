"""Q/K edge scores, differentiable weighted degrees and one GraphConv."""
import torch
from torch import nn
from torch.nn import functional as F
import dgl
from dgl.nn import GraphConv
from ..config import resolve_graph_output_dim


class ObservationGraph(nn.Module):
    def __init__(self, input_dim, config):
        super().__init__()
        self.heads = config["heads"]
        self.output_dim = resolve_graph_output_dim(config, input_dim)
        self.head_dim = input_dim // self.heads
        self.scale = config["score_scale"]
        self.eps = config["qk_norm_eps"]
        self.self_weight = config["self_loop_weight"]
        self.negative_slope = config["negative_slope"]
        self.dropout = config["dropout"]
        self.query = nn.Linear(input_dim, input_dim, bias=False)
        self.key = nn.Linear(input_dim, input_dim, bias=False)
        self.receiver_weight = nn.Parameter(self.query.weight.new_zeros(1, input_dim))
        self.receiver_bias = nn.Parameter(self.query.weight.new_zeros(1))
        self.conv = GraphConv(input_dim, self.output_dim, norm="none",
                              weight=True, bias=True, activation=None,
                              allow_zero_in_degree=True)

    def edge_values(self, graph, nodes):
        q = F.normalize(self.query(nodes).view(-1, self.heads, self.head_dim),
                        p=2, dim=-1, eps=self.eps)
        k = F.normalize(self.key(nodes).view(-1, self.heads, self.head_dim),
                        p=2, dim=-1, eps=self.eps)
        src, dst = graph.edges(order="eid")
        scores, weights, offset = [], [], 0
        for n in graph.batch_num_nodes().tolist():
            if n:
                case_q, case_k = q[offset:offset+n], k[offset:offset+n]
                # Matrix indices are [head, source, receiver].
                score = self.scale * torch.einsum("shd,rhd->hsr", case_k, case_q)
                raw = F.softplus(score).mean(0)
                raw = torch.where(torch.eye(n, dtype=torch.bool, device=nodes.device),
                                  raw.new_full((), self.self_weight), raw)
                mask = (src >= offset) & (src < offset+n)
                weights.append(raw[src[mask]-offset, dst[mask]-offset])
                scores.append(score)
            offset += n
        if offset != nodes.shape[0]:
            raise ValueError("Node counts do not match encoded rows")
        raw = torch.cat(weights) if weights else nodes.new_empty(0)
        out_degree = raw.new_zeros(offset).index_add(0, src, raw)
        in_degree = raw.new_zeros(offset).index_add(0, dst, raw)
        if offset and (not bool(torch.isfinite(raw).all()) or
                       not bool(torch.isfinite(out_degree).all()) or
                       not bool(torch.isfinite(in_degree).all()) or
                       bool((out_degree <= 0).any()) or bool((in_degree <= 0).any())):
            raise ValueError("Invalid graph weights/degrees")
        beta = raw * out_degree[src].rsqrt() * in_degree[dst].rsqrt()
        gain = 1 + 0.5 * torch.tanh(
            F.linear(nodes, self.receiver_weight, self.receiver_bias).squeeze(-1))
        alpha = torch.where(src == dst, beta, beta * gain[dst])
        if not bool(torch.isfinite(alpha).all()):
            raise ValueError("Nonfinite graph propagation weights")
        return {"scores": scores, "raw": raw, "beta": beta, "alpha": alpha, "normalized": beta}

    def forward(self, graph, nodes, *, return_details=False):
        details = self.edge_values(graph, nodes)
        counts = graph.batch_num_nodes().to(nodes.device)
        if not nodes.shape[0]:
            pooled = nodes.new_zeros((len(counts), self.output_dim))
            updated = nodes.new_empty((0, self.output_dim))
        else:
            updated = self.conv(graph, nodes, edge_weight=details["alpha"])
            updated = F.dropout(F.leaky_relu(updated, self.negative_slope),
                                p=self.dropout, training=self.training)
            with graph.local_scope():
                graph.ndata["h"] = updated
                pooled = dgl.sum_nodes(graph, "h") / counts.clamp_min(1).unsqueeze(1)
            pooled = pooled.masked_fill((counts == 0).unsqueeze(1), 0.0)
        if return_details:
            return pooled, {**details, "nodes": updated}
        return pooled
