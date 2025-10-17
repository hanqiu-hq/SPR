from typing import Any, Optional, Tuple, Union, List

import torch

from transformers.models.clip.modeling_clip import (
    CLIPModel,
    CLIPOutput,
    CLIPConfig,
    CLIPVisionTransformer,
    CLIPEncoder,
    clip_loss,
    add_start_docstrings_to_model_forward,
    replace_return_docstrings,
    CLIP_VISION_INPUTS_DOCSTRING,
    BaseModelOutputWithPooling,
    CLIPVisionConfig,
    BaseModelOutput
)


def _get_vector_norm(tensor: torch.Tensor) -> torch.Tensor:
    """
    This method is equivalent to tensor.norm(p=2, dim=-1, keepdim=True) and used to make
    model `executorch` exportable. See issue https://github.com/pytorch/executorch/issues/3566
    """
    square_tensor = torch.pow(tensor, 2)
    sum_tensor = torch.sum(square_tensor, dim=-1, keepdim=True)
    normed_tensor = torch.pow(sum_tensor, 0.5)
    return normed_tensor


class ModifiedCLIPEncoder(CLIPEncoder):
    def forward(
        self,
        inputs_embeds,
        attention_mask: Optional[Union[torch.Tensor, List]] = None,
        causal_attention_mask: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, BaseModelOutput]:
        r"""
        Args:
            inputs_embeds (`torch.FloatTensor` of shape `(batch_size, sequence_length, hidden_size)`):
                Optionally, instead of passing `input_ids` you can choose to directly pass an embedded representation.
                This is useful if you want more control over how to convert `input_ids` indices into associated vectors
                than the model's internal embedding lookup matrix.
            attention_mask (`torch.Tensor` of shape `(batch_size, sequence_length)`, *optional*):
                Mask to avoid performing attention on padding token indices. Mask values selected in `[0, 1]`:

                - 1 for tokens that are **not masked**,
                - 0 for tokens that are **masked**.

                [What are attention masks?](../glossary#attention-mask)
            causal_attention_mask (`torch.Tensor` of shape `(batch_size, sequence_length)`, *optional*):
                Causal mask for the text model. Mask values selected in `[0, 1]`:

                - 1 for tokens that are **not masked**,
                - 0 for tokens that are **masked**.

                [What are attention masks?](../glossary#attention-mask)
            output_attentions (`bool`, *optional*):
                Whether or not to return the attentions tensors of all attention layers. See `attentions` under
                returned tensors for more detail.
            output_hidden_states (`bool`, *optional*):
                Whether or not to return the hidden states of all layers. See `hidden_states` under returned tensors
                for more detail.
            return_dict (`bool`, *optional*):
                Whether or not to return a [`~utils.ModelOutput`] instead of a plain tuple.
        """
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        encoder_states = () if output_hidden_states else None
        all_attentions = () if output_attentions else None

        if isinstance(attention_mask, torch.Tensor) or attention_mask is None:
            attention_mask = [attention_mask for _ in range(len(self.layers))]
        elif isinstance(attention_mask, List):
            assert len(attention_mask) == len(self.layers), \
                "number of attention mask should be equal to number of layers"
        else:
            raise NotImplementedError ("unsupported type of attention mask")

        hidden_states = inputs_embeds
        for idx, encoder_layer in enumerate(self.layers):
            if output_hidden_states:
                encoder_states = encoder_states + (hidden_states,)
            if self.gradient_checkpointing and self.training:

                def create_custom_forward(module):
                    def custom_forward(*inputs):
                        return module(*inputs, output_attentions)

                    return custom_forward

                layer_outputs = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(encoder_layer),
                    hidden_states,
                    attention_mask[idx],
                    causal_attention_mask,
                )
            else:
                layer_outputs = encoder_layer(
                    hidden_states,
                    attention_mask[idx],
                    causal_attention_mask,
                    output_attentions=output_attentions,
                )

            hidden_states = layer_outputs[0]

            if output_attentions:
                all_attentions = all_attentions + (layer_outputs[1],)

        if output_hidden_states:
            encoder_states = encoder_states + (hidden_states,)

        if not return_dict:
            return tuple(v for v in [hidden_states, encoder_states, all_attentions] if v is not None)
        return BaseModelOutput(
            last_hidden_state=hidden_states, hidden_states=encoder_states, attentions=all_attentions
        )


class LocalCLIPTransformer(CLIPVisionTransformer):
    def __init__(self, config: CLIPVisionConfig):
        super().__init__(config)
        self.encoder = ModifiedCLIPEncoder(config)

    @add_start_docstrings_to_model_forward(CLIP_VISION_INPUTS_DOCSTRING)
    @replace_return_docstrings(output_type=BaseModelOutputWithPooling, config_class=CLIPVisionConfig)
    def forward(
            self,
            pixel_values: Optional[torch.FloatTensor] = None,
            attention_mask: Optional[Union[torch.Tensor, List]] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            return_dict: Optional[bool] = None,
    ) -> Union[Tuple, BaseModelOutputWithPooling]:
        r"""
        Returns:

        """
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if pixel_values is None:
            raise ValueError("You have to specify pixel_values")

        hidden_states = self.embeddings(pixel_values)
        hidden_states = self.pre_layrnorm(hidden_states)

        encoder_outputs = self.encoder(
            inputs_embeds=hidden_states,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        last_hidden_state = encoder_outputs[0]
        pooled_output = last_hidden_state[:, 0, :]
        pooled_output = self.post_layernorm(pooled_output)

        if not return_dict:
            return (last_hidden_state, pooled_output) + encoder_outputs[1:]

        return BaseModelOutputWithPooling(
            last_hidden_state=last_hidden_state,
            pooler_output=pooled_output,
            hidden_states=encoder_outputs.hidden_states,
            attentions=encoder_outputs.attentions,
        )


class RegionCLIP(CLIPModel):
    def __init__(self, config: CLIPConfig):
        super().__init__(config)
        vision_config = config.vision_config
        self.vision_model = LocalCLIPTransformer(vision_config)

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        pixel_values: Optional[torch.FloatTensor] = None,
        vision_attention_mask: Optional[Union[torch.Tensor, List]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        return_loss: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, CLIPOutput]:
        # Use CLIP model's config for some fields (if specified) instead of those of vision & text components.

        vision_outputs = self.vision_model(
            pixel_values=pixel_values,
            attention_mask=vision_attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        text_outputs = self.text_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        image_embeds = vision_outputs[1]
        image_embeds = self.visual_projection(image_embeds)

        text_embeds = text_outputs[1]
        text_embeds = self.text_projection(text_embeds)

        # normalized features
        image_embeds = image_embeds / _get_vector_norm(image_embeds)
        text_embeds = text_embeds / _get_vector_norm(text_embeds)

        # cosine similarity as logits
        logit_scale = self.logit_scale.exp()
        logits_per_text = torch.matmul(text_embeds, image_embeds.t().to(text_embeds.device)) * logit_scale.to(
            text_embeds.device
        )
        logits_per_image = logits_per_text.t()

        loss = None
        if return_loss:
            loss = clip_loss(logits_per_text)

        if not return_dict:
            output = (logits_per_image, logits_per_text, text_embeds, image_embeds, text_outputs, vision_outputs)
            return ((loss,) + output) if loss is not None else output

        return CLIPOutput(
            loss=loss,
            logits_per_image=logits_per_image,
            logits_per_text=logits_per_text,
            text_embeds=text_embeds,
            image_embeds=image_embeds,
            text_model_output=text_outputs,
            vision_model_output=vision_outputs,
        )

    def generate_attention_mask(self, input_size, region):
        """
        Generate an attention mask for CLIP to attend to the specified region and the class embedding.

        Args:
            input_size (int): The width (and height) of the original square image.
            region (list): The [x0, y0, x1, y1] coordinates of the region in the original image.

        Returns:
            torch.Tensor: The attention mask of shape (batch_size, sequence_length).
        """
        # Extract coordinates from the given region

        image_size = self.config.vision_config.image_size
        patch_size = self.config.vision_config.patch_size
        num_layers = self.config.vision_config.num_hidden_layers

        x0, y0, x1, y1 = region

        # Calculate scaling factor from original image to resized image
        scale = image_size / input_size

        # Resize the coordinates to the new scale
        x0_resized, y0_resized = int(x0 * scale), int(y0 * scale)
        x1_resized, y1_resized = int(x1 * scale), int(y1 * scale)

        # Calculate patch grid size
        grid_size = image_size // patch_size

        # Convert the resized region to patch indices
        patch_x0 = max(0, x0_resized // patch_size)
        patch_y0 = max(0, y0_resized // patch_size)
        patch_x1 = min(grid_size - 1, x1_resized // patch_size)
        patch_y1 = min(grid_size - 1, y1_resized // patch_size)

        # Total sequence length: number of patches + 1 (for class embedding)
        sequence_length = grid_size * grid_size + 1

        # Create the attention mask, initialized to zeros (all masked)
        attention_mask = torch.full((1, 1, 1, sequence_length), float('-inf'), dtype=torch.float).to(self.device)
        # attention_mask = torch.full((1, 1, 1, sequence_length), -100, dtype=torch.float).to(self.device)

        # Set attention for the class embedding (first token)
        attention_mask[:, :, :, 0] = 0

        # Set attention for patches within the given region
        for i in range(patch_y0, patch_y1 + 1):
            for j in range(patch_x0, patch_x1 + 1):
                patch_index = i * grid_size + j + 1  # +1 to account for the class embedding
                attention_mask[:, :, :, patch_index] = 0
        attention_mask = attention_mask.repeat(1, 1, sequence_length, 1)

        attn_mask_list = [None for _ in range(num_layers)]
        attn_mask_list[num_layers - 1] = attention_mask

        return attn_mask_list