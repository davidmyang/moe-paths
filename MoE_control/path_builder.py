import torch


def build_expert_mask(
    input_ids: torch.Tensor,
    tokenizer,
    num_layers: int,
    num_experts: int,
    token_rules: dict[str, list[list[int]]] | None = None,
) -> torch.Tensor:
    """
    Returns a boolean mask of shape (batch_size, seq_len, num_layers, num_experts).
    True = this expert is named in the rule. ablate and bias act on those
    names. keep and pathway block every other expert on a row that names someone.
    False on a row that names nobody leaves that row dynamic.


    token_rules: Maps decoded token strings (e.g., ":") to a list of expert IDs
    """

    # token rules stores values of specific allow us to target experts per token
    # list of experts per layer
    # [[1],[],[5,9]] specifies targeting expert 1 in layer 0 and expert 5,9 in layer 2, while leaving layer 1 unchanged

    batch_size, seq_len = input_ids.shape

    # Leave token/layer/expert dynamic
    mask = torch.zeros(
        (batch_size, seq_len, num_layers, num_experts),
        dtype=torch.bool,
        device=input_ids.device,
    )
    # Mask will cover which experts to change depending on layer, position, batch
    # expert_mask dims: [batch position, layer, expert]



    if token_rules:
        for b in range(batch_size):
            # track each prompt
            tokens = [tokenizer.decode([tid]) for tid in input_ids[b]]
            for pos, tok in enumerate(tokens):
                # track posistion of specific token in the sentence
                if tok in token_rules:
                    # we have token rules specific token
                    for layer_idx, expert_ids in enumerate(token_rules[tok]):
                        if expert_ids:  # Skip empty lists []
                            mask[b, pos, layer_idx, expert_ids] = True

    return mask
