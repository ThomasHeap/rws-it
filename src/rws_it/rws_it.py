import torch as t
import math
from utils import truncate_response, first_true_indices
import torch.nn.functional as F
from torch import nn




def rws_it(Q_model, Q_tokenizer, P_model, reward_model, reward_tokenizer, train_loader, optimizer, accelerator, args, device):
    
    def loss_fn(batch, Q_model, P_model, reward_model, num_samples=8, beta=0.1, max_length=1024):
    
        wks = []
        log_Q_y_ks = []
        for _ in range(num_samples):
            query = batch['prompt_Q_input_ids']
            context_length = query.shape[1]
            rm_query = batch['prompt_reward_input_ids']
            query_response = Q_model.generate(query,
                                       max_length=args.max_length,
                                        pad_token_id=Q_tokenizer.pad_token_id,
                                        num_beams=1,
                                        do_sample=True,
                                        temperature=args.temperature,
                                        top_k=args.top_k,
                                        top_p=args.top_p,
                                        eos_token_id=Q_tokenizer.eos_token_id,
                                        early_stopping=True,
                                        use_cache=True,
                                        return_dict_in_generate=True
                                    )
            
            response = query_response[:, context_length:]
            
            # output_text = Q_tokenizer.batch_decode(outputs.sequences, skip_special_tokens=True)     
            # output_reward_tokenized = reward_tokenizer(output_text, padding=True, truncation=True, return_tensors="pt")['input_ids'].to(device)
            # question_output = t.cat((batch['prompt_reward_input_ids'], output_reward_tokenized), dim=1)
            
            #Q logprob
            output = Q_model(input_ids=query_response,
                                    attention_mask= query_response != Q_tokenizer.pad_token_id,
                                    return_dict=True)
                    
            Q_logits = output.logits[:, context_length - 1 : -1]
            Q_logits /= args.temperature + 1e-7
            all_Q_logprob = F.log_softmax(Q_logits, dim=-1)
            Q_logprob = t.gather(all_Q_logprob, 2, response.unsqueeze(-1)).squeeze(-1)
            del output, Q_logits, all_Q_logprob
            
            
            # #Q
            # inputs = outputs.sequences
            # #mask out padding tokens
            # mask = (inputs != Q_tokenizer.eos_token_id)
            # logits = Q_model(input_ids=inputs, attention_mask=mask).logits
            # all_logprob = F.log_softmax(logits, dim=-1)
            # log_Q_y_k = t.gather(all_logprob, 2, inputs.unsqueeze(-1)).squeeze(-1).sum(-1)

            with t.no_grad():
                #P
                output = P_model(input_ids=query_response,
                                        attention_mask= query_response != Q_tokenizer.pad_token_id,
                                        return_dict=True)
                        
                P_logits = output.logits[:, context_length - 1 : -1]
                P_logits /= args.temperature + 1e-7
                all_P_logprob = F.log_softmax(P_logits, dim=-1)
                P_logprob = t.gather(all_P_logprob, 2, response.unsqueeze(-1)).squeeze(-1)
                del output, P_logits, all_P_logprob
            
                #postprocess response
                postprocessed_responses = truncate_response(args, Q_tokenizer, response)
                
                #get rewards of postprocessed responses
                sequence_lengths = first_true_indices(postprocessed_responses == Q_tokenizer.eos_token_id) - 1
                
                prompt = reward_tokenizer.batch_decode(rm_query, skip_special_tokens=False)
                responses = Q_tokenizer.batch_decode(postprocessed_responses, skip_special_tokens=False)
                text = [" ".join([p, r.replace(Q_tokenizer.eos_token, " " + reward_tokenizer.eos_token)]) for p, r in zip(prompt, responses)] #make sure this fits template of model we are using
                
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
                
            w_k = ((P_logprob * t.exp(beta * scores))/(Q_logprob))
            
            wks.append(w_k)
            log_Q_y_ks.append(Q_logprob)
            del Q_logprob, P_logprob, scores, w_k, response, postprocessed_responses, rm_response_tokens, input_ids, attention_mask, out, rewards, text, sequence_lengths, prompt, responses
        
        wks = t.stack(wks)
        log_Q_y_ks = t.stack(log_Q_y_ks)
        
        loss = ((wks / wks.sum() - 1/wks.shape[0]) * log_Q_y_ks).sum()
        return loss

    
    loss_stats = t.zeros(args.num_epochs, args.gradient_accumulation_steps)
    for epoch in range(args.num_epochs):
        for p in reward_model.parameters(): p.requires_grad = False
        reward_model.eval().requires_grad_(False)
        gradient_accumulation_idx = 0
        for step, batch in enumerate(train_loader):
            with t.no_grad():
                gens = Q_model.generate(batch['prompt_Q_input_ids'], attention_mask=batch['prompt_Q_attention_mask'],
                                        return_dict_in_generate=True, output_scores=True, pad_token_id=Q_tokenizer.eos_token_id)
                    
            batch = {k: v.to(device) for k, v in batch.items()}
            
            with accelerator.accumulate(Q_model):
            
                loss = loss_fn(batch, Q_model, P_model, reward_model, num_samples=args.num_samples, beta=args.beta, max_length=args.max_length)
                loss = loss / args.gradient_accumulation_steps
                accelerator.backward(-loss)
                optimizer.step()
                optimizer.zero_grad()
                loss_stats[epoch, gradient_accumulation_idx] = loss.item()
                print(f'Epoch {epoch} Step {step} Loss: {loss.item()}')
                    
        gradient_accumulation_idx += 1   
    
    return loss_stats
