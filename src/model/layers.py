import torch
from torch.nn import Module, Linear, Sequential, LayerNorm, ReLU, Parameter
from torch_geometric.utils import scatter


# Values of the config key 'cost_in_messages': how the edge cost enters the messages
# that travel from constraints to values.
COST_IN_MESSAGES = ('none', 'mul', 'mul_gain', 'cat')


# general aggregation method with/without sparse_coo installation
def aggregate(msg, out_idx, in_idx, dim_size, aggr, edge_fn=None):
    edge_msg = msg[out_idx]  # one message per edge
    if edge_fn is not None:
        edge_msg = edge_fn(edge_msg)
    return scatter(edge_msg, in_idx, dim=0, dim_size=dim_size, reduce=aggr)

class Val2Cst_Layer(Module):

    def __init__(self, config):
        super(Val2Cst_Layer, self).__init__()
        self.hidden_dim = config['hidden_dim']
        self.aggr = config['aggr_val2cst']
        assert self.aggr in ['sum', 'mean', 'max']

        # E
        self.val_enc = Sequential(
            Linear(self.hidden_dim + 1, self.hidden_dim, bias=True),
            ReLU(),
            Linear(self.hidden_dim, self.hidden_dim, bias=False),
            LayerNorm(self.hidden_dim),
        )

        # M_V
        self.val_send = Sequential(
            Linear(self.hidden_dim, 2 * self.hidden_dim, bias=False),
            LayerNorm(2 * self.hidden_dim),
        )

    def forward(self, data, h_val, assign):
        # Encode value state
        x_val = torch.cat([h_val, assign.view(-1, 1).half()], dim=1)
        x_val = self.val_enc(x_val)

        # Values generate msg.
        m_val = self.val_send(x_val)
        m_val = m_val.view(2 * data.num_val, self.hidden_dim)

        # Edge index from edge labels
        out_idx = 2 * data.cst_edges[1] + data.LE
        in_idx = data.cst_edges[0]

        # Aggregate
        r_cst = aggregate(m_val, out_idx, in_idx, data.num_cst, self.aggr)
        return r_cst, x_val


class Cst2Val_Layer(Module):

    def __init__(self, config):
        super(Cst2Val_Layer, self).__init__()
        self.hidden_dim = config['hidden_dim']
        self.aggr = config['aggr_cst2val']
        assert self.aggr in ['sum', 'mean', 'max']

        # M_C
        self.cst_send = Sequential(
            Linear(self.hidden_dim, self.hidden_dim, bias=True),
            ReLU(),
            Linear(self.hidden_dim, 2 * self.hidden_dim, bias=False),
            LayerNorm(2 * self.hidden_dim),
        )

        # U_V
        self.val_rec = Sequential(
            Linear(self.hidden_dim, self.hidden_dim, bias=True),
            ReLU(),
            Linear(self.hidden_dim, self.hidden_dim, bias=False),
            LayerNorm(self.hidden_dim)
        )

        self.cost_in_messages = config.get('cost_in_messages', 'none')
        if self.cost_in_messages not in COST_IN_MESSAGES:
            raise ValueError(f'cost_in_messages must be one of {", ".join(COST_IN_MESSAGES)}.')
        if self.cost_in_messages == 'mul_gain':
            # gamma: starts at zero, so the layer starts out equal to 'none'
            self.cost_gain = Parameter(torch.zeros(self.hidden_dim))
        elif self.cost_in_messages == 'cat':
            # W
            self.cost_enc = Sequential(
                Linear(self.hidden_dim + 1, self.hidden_dim, bias=True),
                ReLU(),
                Linear(self.hidden_dim, self.hidden_dim, bias=False),
                LayerNorm(self.hidden_dim),
            )

    def cost_edge_fn(self, data):
        if self.cost_in_messages == 'none':
            return None
        # Cost of each edge relative to the most expensive one of its instance, zero on edges without cost.
        cost = data.edge_cost.view(-1, 1)
        if self.cost_in_messages == 'mul':
            return lambda msg: msg * (1.0 + cost.to(msg.dtype))
        if self.cost_in_messages == 'mul_gain':
            return lambda msg: msg * (1.0 + cost.to(msg.dtype) * self.cost_gain)
        return lambda msg: self.cost_enc(torch.cat([msg, cost.to(msg.dtype)], dim=1))

    def forward(self, data, x_val, r_cst):
        # Constraints generate msg
        m_cst = self.cst_send(r_cst)
        m_cst = m_cst.view(2 * data.num_cst, self.hidden_dim)

        # Edge index from edge labels
        out_idx = 2 * data.cst_edges[0] + data.LE
        in_idx = data.cst_edges[1]

        # Aggregate and update
        r_val = aggregate(m_cst, out_idx, in_idx, data.num_val, self.aggr, edge_fn=self.cost_edge_fn(data))
        x_val = self.val_rec(x_val + r_val) + x_val
        return x_val


class Val2Val_Layer(Module):

    def __init__(self, config):
        super(Val2Val_Layer, self).__init__()
        self.hidden_dim = config['hidden_dim']
        self.aggr = config['aggr_val2var']

        assert self.aggr in ['sum', 'mean', 'max']

        # U_X
        self.var_enc = Sequential(
            Linear(self.hidden_dim, self.hidden_dim, bias=True),
            ReLU(),
            Linear(self.hidden_dim, self.hidden_dim, bias=False),
            LayerNorm(self.hidden_dim),
        )

    def forward(self, data, y_val):
        # Pool value states of the same variable
        z_var = scatter(y_val, data.var_idx, dim=0, dim_size=data.num_var, reduce=self.aggr)
        
        # Apply U_X and send result back
        z_var = self.var_enc(z_var)
        return y_val + z_var[data.var_idx]


class Policy(Module):

    def __init__(self, config):
        super(Policy, self).__init__()
        self.hidden_dim = config['hidden_dim']

        # O
        self.mlp = Sequential(
            LayerNorm(self.hidden_dim),
            Linear(self.hidden_dim, self.hidden_dim, bias=True),
            ReLU(),
            Linear(self.hidden_dim, 1, bias=False),
        )

    def forward(self, h_val):
        logits = self.mlp(h_val)
        return logits
