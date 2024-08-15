import torch as t
import math
from utils import truncate_response, first_true_indices
import torch.nn.functional as F
from torch import nn

class AdaptiveKLController:
    def __init__(self, init_kl_coef: float):
        self.value = init_kl_coef

    def update(self, current, n_steps):
        target = 6.0
        proportional_error = np.clip(current / target - 1, -0.2, 0.2)
        mult = 1 + proportional_error * n_steps / 10000
        self.value *= mult
        
def rebel(args, policy, policy_tokenizer, reward_model, reward_tokenizer, reference_model, train_dataloader, optimizer, accelerator, num_epochs, device):
    # Initialize Rebel
    stats_shape = (args.rebel.noptepochs, args.gradient_accumulation_steps)
    approxkl_stats = t.zeros(stats_shape, device=device)
    loss_stats = t.zeros(stats_shape, device=device)
    entropy_stats = t.zeros(stats_shape, device=device)
    ratio_stats = t.zeros(stats_shape, device=device)
    kl_ctl = AdaptiveKLController(args.reward.kl_coef)

    # Start
    for epoch in range(num_epochs):
        reward_model.eval().requires_grad_(False)
        
        # First collect dataset
        query_responses = []
        responses = []
        postprocessed_responses = []
        logprobs = []
        ref_logprobs = []
        scores = []
        sequence_lengths = []
        
        for step, batch in enumerate(train_dataloader):
            query = batch['prompt_policy_input_ids']
            context_length = query.shape[1]
            rm_query = batch['prompt_reward_input_ids']

            batch_query_responses = []
            batch_responses = []
            batch_postprocessed_responses = []
            batch_logprobs = []
            batch_ref_logprobs = []
            batch_scores = []
            batch_sequence_lengths = []
            
            for _ in range(2):
                with t.no_grad():
                    query = query.to(device)
                    rm_query = rm_query.to(device)
                    query_response = policy.generate(
                        query,
                        max_length=args.max_length,
                        pad_token_id=policy_tokenizer.pad_token_id,
                        num_beams=1,
                        do_sample=True,
                        temperature=args.temperature,
                        top_k=args.top_k,
                        top_p=args.top_p,
                        eos_token_id=policy_tokenizer.eos_token_id,
                        early_stopping=True,
                        use_cache=True,
                        return_dict_in_generate=True
                    )
                    
                    response = query_response[:, context_length:]
                    
                    #policy log probs
                    output = policy(input_ids=query_response,
                                    attention_mask= query_response != policy_tokenizer.pad_token_id,
                                    return_dict=True)
                    
                    logits = output.logits[:, context_length - 1 : -1]
                    logits /= args.temperature + 1e-7
                    all_logprob = F.log_softmax(logits, dim=-1)
                    logprob = t.gather(all_logprob, 2, response.unsqueeze(-1)).squeeze(-1)
                    del output, logits, all_logprob
                    
                    #reference log probs
                    
                    #Decode query response as batch
                    #query_response = policy_tokenizer.batch_decode(query_response, skip_special_tokens=True)
                    
                    
                    
                    #Encode and pad reference response
                    #reference_response = reference_tokenizer(query_response, padding='max_length', max_length=args.max_length, return_tensors='pt', truncation=True)
                    
                    #Reference model is same shape and tokenizer as policy
                    
                    reference_output = reference_model(input_ids=query_response.input_ids.to(device),
                                                        attention_mask=query_response.attention_mask.to(device),
                                                        return_dict=True)
                    
                    #but this context length will not neccesarily be the same...
                    reference_logits = reference_output.logits[:, context_length - 1 : -1]
                    reference_logits /= args.temperature + 1e-7
                    reference_all_logprob = F.log_softmax(reference_logits, dim=-1)
                    reference_logprob = t.gather(reference_all_logprob, 2, response.unsqueeze(-1)).squeeze(-1)
                    del reference_output, reference_logits, reference_all_logprob
                    
                    #postprocess response
                    postprocessed_responses = truncate_response(args, policy_tokenizer, response)
                    
                    #get rewards of postprocessed responses
                    sequence_lengths = first_true_indices(postprocessed_responses == policy_tokenizer.eos_token_id) - 1
                    
                    prompt = reward_tokenizer.batch_decode(rm_query, skip_special_tokens=False)
                    responses = policy_tokenizer.batch_decode(postprocessed_responses, skip_special_tokens=False)
                    text = [" ".join([p, r.replace(policy_tokenizer.eos_token, " " + reward_tokenizer.eos_token)]) for p, r in zip(prompt, responses)] #make sure this fits template of model we are using
                    
                    rm_response_tokens = reward_tokenizer(
                        text,
                        padding='max_length',
                        max_length=2048,
                        truncation=True,
                        add_special_tokens=False, # For LLama2 they add start token. Do we need to add it?
                        return_tensors='pt'
                    )
                    
                    input_ids = rm_response_tokens['input_ids'].to(device)
                    attention_mask = input_ids != reward_tokenizer.pad_token_id
                    out = []
                    mbs = 2
                    for i in range(math.ceil(input_ids.shape[0] / mbs)):
                        rewards = reward_model(
                            input_ids=input_ids[i * mbs : (i + 1) * mbs],
                            attention_mask=attention_mask[i * mbs : (i + 1) * mbs]
                        )
                        out.extend(rewards)
                    scores = t.hstack(out)
                    
                    batch_query_responses.append(query_response)
                    batch_responses.append(response)
                    batch_postprocessed_responses.append(postprocessed_responses)
                    batch_logprobs.append(logprob)
                    batch_ref_logprobs.append(ref_logprobs)
                    batch_scores.append(scores)
                    batch_sequence_lengths.append(sequence_lengths)

                query_responses.append(t.stack(batch_query_responses, 1))
                responses.append(t.stack(batch_responses, 1))
                postprocessed_responses.append(t.stack(batch_postprocessed_responses, 1))
                logprobs.append(t.stack(batch_logprobs, 1))
                ref_logprobs.append(t.stack(batch_ref_logprobs, 1))
                scores.append(t.stack(batch_scores, 1))
                sequence_lengths.append(t.stack(batch_sequence_lengths, 1))

            query_responses = t.cat(query_responses, 0).flatten(end_dim=1)
            responses = t.cat(responses, 0).flatten(end_dim=1)
            postprocessed_responses = t.cat(postprocessed_responses, 0).flatten(end_dim=1)
            logprobs = t.cat(logprobs, 0).flatten(end_dim=1)
            ref_logprobs = t.cat(ref_logprobs, 0).flatten(end_dim=1)
            scores = t.cat(scores, 0).flatten(end_dim=1)
            sequence_lengths = t.cat(sequence_lengths, 0).flatten(end_dim=1)
            del (logprob, ref_logprobs, scores, batch_query_responses, batch_responses, batch_postprocessed_responses, \
                    batch_logprobs, batch_ref_logprobs, batch_scores, batch_sequence_lengths)
            t.cuda.empty_cache()
                    
                    
            # Response Processing 3. filter response. Ensure that the sample contains truncate_token_id
            # responses not passing that filter will receive a low (fixed) score
            # only query humans on responses that pass that filter
            contain_pad_token = t.any(postprocessed_responses == policy_tokenizer.pad_token_id, dim=-1)
            scores = t.where(contain_pad_token, scores, t.full_like(scores, args.task.penalty_reward_value))
            accelerator.print(f"{scores=}, {(contain_pad_token.sum() / len(contain_pad_token))=}")

            # 4. cumulative logprob
            seq_mask = t.arange(responses.size(1), device=policy.device).unsqueeze(0).expand_as(responses) <= sequence_lengths.unsqueeze(1)
            logprobs = (logprobs * seq_mask).sum(-1)
            ref_logprobs = (ref_logprobs * seq_mask).sum(-1)

            # 5. kl reward and normalization
            kl = logprobs - ref_logprobs
            non_score_reward = -kl_ctl.value * kl
            rewards = non_score_reward + scores   
            
            
            del (sequence_lengths, ref_logprobs, postprocessed_responses)
            t.cuda.empty_cache()
            
            
            #Now do several iterations of REBEL
            for rebel_epoch_idx in range(args.rebel.noptepochs):

                gradient_accumulation_idx = 0
                for mini_batch_start in range(0, args.batch_size, responses.size(0)):
                    mini_batch_end = mini_batch_start + args.per_device_train_batch_size
                    with accelerator.accumulate(policy):
                        mb_responses = responses[mini_batch_start: mini_batch_start + args.batch_size]
                        mb_query_responses = query_responses[mini_batch_start: mini_batch_start + args.batch_size]
                        mb_logprobs = logprobs[mini_batch_start: mini_batch_start + args.batch_size]
                        mb_rewards = rewards[mini_batch_start: mini_batch_start + args.batch_size]
                        mb_seq_mask = seq_mask[mini_batch_start: mini_batch_start + args.batch_size]

                        output = policy(
                                    input_ids=mb_query_responses, 
                                    attention_mask=mb_query_responses != policy_tokenizer.pad_token_id,
                                    return_dict=True,
                                    output_hidden_states=True,
                                )
                        logits = output.logits[:, context_length - 1 : -1]
                        logits /= args.task.temperature + 1e-7
                        new_all_logprobs = F.log_softmax(logits, dim=-1)
                        new_logprobs = t.gather(new_all_logprobs, 2, mb_responses.unsqueeze(-1)).squeeze(-1)
                        new_logprobs = (new_logprobs * mb_seq_mask).sum(-1)

                        ratio_logprob = new_logprobs - mb_logprobs
                        ratio_logprob = ratio_logprob[:args.batch_size] - ratio_logprob[args.batch_size:]
                        reg_diff = ratio_logprob - args.rebel.eta * (mb_rewards[:args.batch_size] - mb_rewards[args.batch_size:])
                        loss = (reg_diff ** 2).mean()

                        accelerator.backward(loss)
                        optimizer.step()
                        optimizer.zero_grad()
                        with t.no_grad():
                            y = args.rebel.eta * (mb_rewards[:args.batch_size] - mb_rewards[args.batch_size:])
                            logprobs_diff = new_logprobs - mb_logprobs
                            ratio = t.exp(logprobs_diff)
                            prob_dist = t.nn.functional.softmax(logits, dim=-1)
                            entropy = t.logsumexp(logits, dim=-1) - t.sum(prob_dist * logits, dim=-1)
                            approxkl = 0.5 * (logprobs_diff**2).mean()
                            approxkl_stats[rebel_epoch_idx, gradient_accumulation_idx] = approxkl
                            loss_stats[rebel_epoch_idx, gradient_accumulation_idx] = loss
                            entropy_stats[rebel_epoch_idx, gradient_accumulation_idx] = entropy.mean()
                            ratio_stats[rebel_epoch_idx, gradient_accumulation_idx] = ratio.mean()
                    gradient_accumulation_idx += 1
    
    return approxkl_stats, loss_stats, entropy_stats, ratio_stats