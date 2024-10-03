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
    response_length = min(args.task.response_length, responses.size(1))
    new_size = [1] * (len(responses.size()) - 1) + [response_length]
    idxs = t.arange(response_length, device=responses.device).view(*new_size)

    mask = idxs >= trunc_idxs
    postprocessed_responses = t.where(mask, tokenizer.pad_token_id, responses[:, :response_length])
    return postprocessed_responses

def get_gpu_memory_usage():
    """
    Returns the current GPU memory usage in Gb.
    """
    if t.cuda.is_available():
        return t.cuda.memory_allocated() / 1e9
    else:
        return 0
