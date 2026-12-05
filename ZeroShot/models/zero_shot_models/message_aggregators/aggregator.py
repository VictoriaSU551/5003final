import torch

from models.zero_shot_models.utils.fc_out_model import FcOutModel
from models.dataset.plan_graph_batching.receiver_cache import get_receiver_indices


class MessageAggregator(FcOutModel):
    """
    Abstract message aggregator class. Combines child messages (either using MSCN or GAT) and afterwards combines the
    hidden state with the aggregated messages using an MLP.
    """

    def __init__(self, test=False, **fc_out_kwargs):
        super().__init__(**fc_out_kwargs)
        self.test = test

    def forward(self, graph=None, etypes=None, out_node_types=None, feat_dict=None):
        raise NotImplementedError

    def combine(self, feat, out_node_types, rst, graph, etypes):
        out_dict = dict()
        for out_type in out_node_types:
            if out_type in feat and out_type in rst:
                assert feat[out_type].shape[0] == rst[out_type].shape[0]
                indices = get_receiver_indices(graph, etypes, out_type,
                                               feat[out_type].shape[0], feat[out_type].device)
                if indices is not None:
                    own = feat[out_type].index_select(0, indices)
                    messages = rst[out_type].index_select(0, indices)
                    # Preserve the original MLP row count/order, even for an empty
                    # selection (zero parameter gradients must not become None).
                    update = (own + messages if self.test else
                              self.fcout(torch.cat([own, messages], dim=1)))
                    out_dict[out_type] = feat[out_type].clone().index_copy_(0, indices, update)
                    continue
                # DGL reduces over every node of a destination type, filling
                # zero-indegree rows with zeros. A node without incoming edges
                # in this pass must keep its encoded state. Otherwise an edge
                # belonging to another query can trigger an extra MLP on a leaf
                # merely because both nodes share the same depth/type.
                receives_message = torch.zeros(feat[out_type].shape[0], dtype=torch.bool,
                                               device=feat[out_type].device)
                for etype in etypes:
                    if etype[2] == out_type:
                        receives_message |= graph.in_degrees(etype=etype) > 0
                updated = feat[out_type].clone()
                # Use topology, not message values: actual messages may sum to zero.
                own = feat[out_type][receives_message]
                messages = rst[out_type][receives_message]
                if not self.test:
                    updated[receives_message] = self.fcout(torch.cat([own, messages], dim=1))
                # simply add in debug mode for testing
                else:
                    updated[receives_message] = own + messages
                out_dict[out_type] = updated
        return out_dict
