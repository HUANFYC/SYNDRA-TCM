"""One registered BERT used by the complaint and observation paths."""
import torch
from torch import nn


def validate_bert_tokenizer(backbone, tokenizer, config):
    """Check the tokenizer contract required by the shared CLS encoder."""
    length = config["max_length"]
    if backbone.config.model_type != "bert" or length > backbone.config.max_position_embeddings:
        raise ValueError("Expected BERT with a compatible maximum input length")
    if length > tokenizer.model_max_length:
        raise ValueError("encoder.max_length exceeds the tokenizer's maximum input length")
    if tokenizer.padding_side != "right" or not {"input_ids", "attention_mask"}.issubset(
            tokenizer.model_input_names):
        raise ValueError("BERT tokenizer must right-pad and supply input IDs and attention masks")

    vocab = tokenizer.get_vocab()
    vocab_size = backbone.get_input_embeddings().num_embeddings
    if not vocab or any(not 0 <= index < vocab_size for index in vocab.values()):
        raise ValueError("BERT tokenizer vocabulary IDs must fit the model's input embeddings")
    for name in ("pad", "unk", "cls", "sep"):
        token = getattr(tokenizer, f"{name}_token")
        if token not in vocab or vocab[token] != getattr(tokenizer, f"{name}_token_id"):
            raise ValueError(f"BERT tokenizer requires a valid {name.upper()} token")

    pad_id = backbone.config.pad_token_id
    if pad_id is not None and tokenizer.pad_token_id != pad_id:
        raise ValueError("BERT model and tokenizer padding IDs differ")
    special_ids = tokenizer("", add_special_tokens=True)["input_ids"]
    if (len(special_ids) < 2 or len(special_ids) > length
            or special_ids[0] != tokenizer.cls_token_id or special_ids[-1] != tokenizer.sep_token_id):
        raise ValueError("BERT tokenizer must produce a CLS-first, SEP-terminated sequence within encoder.max_length")


class SharedEncoder(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.output_dim = backbone.config.hidden_size

    def complaint(self, tokens, presence):
        cls = self.backbone(**tokens, return_dict=True).last_hidden_state[:, 0, :]
        return cls.masked_fill(~presence.bool().unsqueeze(1), 0.0)

    def observations(self, tokens, first_indices, inverse):
        if tokens["input_ids"].shape[0] == 0:
            return next(self.parameters()).new_empty((0, self.output_dim))
        # CC uses token_type_ids; observations use input_ids and attention_mask.
        inputs = {key: tokens[key].index_select(0, first_indices)
                  for key in ("input_ids", "attention_mask")}
        cls = self.backbone(**inputs, return_dict=True).last_hidden_state[:, 0, :]
        return cls.index_select(0, inverse)
