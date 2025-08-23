import torch
from torch import nn
from typing import Optional
from transformers import MistralPreTrainedModel, MistralModel, MistralConfig
from transformers.modeling_outputs import CausalLMOutputWithPast, BaseModelOutputWithPast
from transformers.cache_utils import Cache


class AnyaLM(MistralPreTrainedModel):
    def __init__(self, config: MistralConfig, word_emb_size=8):
        super().__init__(config)
        self.model = MistralModel(config)
        self.p_dist = nn.PairwiseDistance(p=2)

        z_size = word_emb_size
        self.lm_in = nn.Linear(z_size, config.hidden_size, bias=False)
        self.lm_head = nn.Linear(config.hidden_size, z_size, bias=False)

    def forward(
        self,
        inputs_embeds: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> CausalLMOutputWithPast:

        inputs_embeds_lm = self.lm_in(inputs_embeds)

        # training model
        outputs: BaseModelOutputWithPast = self.model(
            input_ids=None,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds_lm,
            use_cache=use_cache,
            cache_position=cache_position,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            # get labels emb for Kana-Kanji conversion
            shift_labels = inputs_embeds[:, 1:].contiguous()
            emp_labels = torch.zeros((inputs_embeds.shape[0], 1, inputs_embeds.shape[2]),
                                     dtype=torch.float, device=inputs_embeds.device)
            shift_labels = torch.cat((shift_labels, emp_labels), dim=1)
            loss = self.loss_func(logits, shift_labels)

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=hidden_states,
            attentions=outputs.attentions,
        )

    def loss_func(self, a, b):
        return torch.norm(self.p_dist(a, b))
