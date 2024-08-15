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
            prompt_length = batch['prompt_Q_input_ids'].shape[1]
            outputs = Q_model.generate(batch['prompt_Q_input_ids'], attention_mask=batch['prompt_Q_attention_mask'], 
                                    max_new_tokens=max_length - prompt_length, return_dict_in_generate=True, output_scores=True,
                                    pad_token_id=Q_tokenizer.eos_token_id)
            
            output_text = Q_tokenizer.batch_decode(outputs.sequences, skip_special_tokens=True)     
            output_reward_tokenized = reward_tokenizer(output_text, padding=True, truncation=True, return_tensors="pt")['input_ids'].to(device)
            question_output = t.cat((batch['prompt_reward_input_ids'], output_reward_tokenized), dim=1)
            
            #Q
            inputs = outputs.sequences
            #mask out padding tokens
            mask = (inputs != Q_tokenizer.eos_token_id)
            logits = Q_model(input_ids=inputs, attention_mask=mask).logits
            all_logprob = F.log_softmax(logits, dim=-1)
            log_Q_y_k = t.gather(all_logprob, 2, inputs.unsqueeze(-1)).squeeze(-1).sum(-1)

            with t.no_grad():
                #P
                logits = P_model(input_ids=inputs, attention_mask=mask).logits
                all_logprob = F.log_softmax(logits, dim=-1)
                log_P_y_k = t.gather(all_logprob, 2, inputs.unsqueeze(-1)).squeeze(-1).sum(-1)
            
                reward = reward_model(question_output).logits[0].squeeze(-1)
                
            w_k = ((log_P_y_k * t.exp(beta * reward))/(log_Q_y_k))
            
            wks.append(w_k)
            log_Q_y_ks.append(log_Q_y_k)
            del outputs, output_text, output_reward_tokenized, question_output, inputs, mask, logits, all_logprob, log_P_y_k
        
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
