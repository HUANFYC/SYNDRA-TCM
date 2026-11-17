"""One registered BERT used by the complaint and observation paths."""
import torch
from torch import nn


class SharedEncoder(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.output_dim = int(backbone.config.hidden_size)

    def complaint(self, tokens, presence):
        cls = self.backbone(**tokens).last_hidden_state[:, 0, :]
        return cls.masked_fill(~presence.bool().unsqueeze(1), 0.0)

    def observations(self, tokens, first_indices, inverse):
        if tokens["input_ids"].shape[0] == 0:
            return next(self.parameters()).new_empty((0, self.output_dim))
        # CC uses token_type_ids; observations use input_ids and attention_mask.
        inputs = {key: tokens[key].index_select(0, first_indices)
                  for key in ("input_ids", "attention_mask")}
        cls = self.backbone(**inputs).last_hidden_state[:, 0, :]
        return cls.index_select(0, inverse)
