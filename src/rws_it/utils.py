import torch as t

def first_true_indices(bools, dtype=t.long):
    """
    Takes an N-dimensional bool tensor and returns an (N-1)-dimensional tensor of integers giving
    the position of the first True in each "row".

    Returns the length of the rows (bools.size(-1)) if no element is True in a given row.
    """
    row_len = bools.size(-1)
    zero_or_index = row_len * (~bools).type(dtype) + t.arange(row_len, dtype=dtype, device=bools.device)
    return t.min(zero_or_index, dim=-1).values


def truncate_response(args, tokenizer, responses):
    """
    Truncates responses to the maximum length specified in args.task.response_length
    """
    trunc_idxs = first_true_indices(responses == tokenizer.eos_token_id).unsqueeze(-1)
    new_size = [1] * (len(responses.size()) - 1) + [args.task.response_length]
    idxs = t.arange(args.task.response_length, device=responses.device).view(*new_size)

    postprocessed_responses = t.masked_fill(responses, idxs > trunc_idxs, tokenizer.pad_token_id)
    return postprocessed_responses
