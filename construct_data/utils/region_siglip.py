from typing import Any, Optional, Tuple, Union, List
from functools import partial
import torch
from types import MethodType
from transformers.models.siglip.modeling_siglip import (
    SiglipModel,
    SiglipConfig,
    BaseModelOutputWithPooling,
    BaseModelOutput,
    add_start_docstrings_to_model_forward,
    SIGLIP_VISION_INPUTS_DOCSTRING
)
from transformers.models.siglip2.modeling_siglip2 import _prepare_4d_attention_mask



def vision_model_head_forward(self, hidden_state, attention_mask):
    batch_size = hidden_state.shape[0]
    probe = self.probe.repeat(batch_size, 1, 1)

    if attention_mask is not None:
        target_len, source_len = probe.shape[1], hidden_state.shape[1]
        attention_mask = _prepare_4d_attention_mask(attention_mask, hidden_state.dtype, target_len)
        attention_mask = attention_mask.repeat(1, self.attention.num_heads, target_len, 1)
        attention_mask = attention_mask.reshape(-1, target_len, source_len)

    hidden_state = self.attention(probe, hidden_state, hidden_state, attn_mask=attention_mask)[0]

    residual = hidden_state
    hidden_state = self.layernorm(hidden_state)
    hidden_state = residual + self.mlp(hidden_state)

    return hidden_state[:, 0]


def vision_model_forward(
        self,
        pixel_values: torch.FloatTensor,
        last_layer_attention_mask: torch.Tensor = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        interpolate_pos_encoding: Optional[bool] = False,
) -> BaseModelOutputWithPooling:
    r"""
    Returns:

    """
    output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
    output_hidden_states = (
        output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
    )

    hidden_states = self.embeddings(pixel_values, interpolate_pos_encoding=interpolate_pos_encoding)

    encoder_outputs: BaseModelOutput = self.encoder(
        inputs_embeds=hidden_states,
        output_attentions=output_attentions,
        output_hidden_states=output_hidden_states,
    )

    last_hidden_state = encoder_outputs.last_hidden_state
    last_hidden_state = self.post_layernorm(last_hidden_state)

    if self.use_head:
        pooler_output = self.head(last_hidden_state, last_layer_attention_mask)
    else:
        pooler_output = None

    return BaseModelOutputWithPooling(
        last_hidden_state=last_hidden_state,
        pooler_output=pooler_output,
        hidden_states=encoder_outputs.hidden_states,
        attentions=encoder_outputs.attentions,
    )


class RegionSigLip(SiglipModel):
    def __init__(self, config: SiglipConfig):
        super().__init__(config)
        self.vision_model.ori_forward = self.vision_model.forward
        self.vision_model.forward = MethodType(vision_model_forward, self.vision_model)

        self.vision_model.head.ori_forward = self.vision_model.head.forward
        self.vision_model.head.forward = MethodType(vision_model_head_forward, self.vision_model.head)

    @add_start_docstrings_to_model_forward(SIGLIP_VISION_INPUTS_DOCSTRING)
    def get_image_features(
        self,
        pixel_values: Optional[torch.FloatTensor] = None,
        local_attention_mask: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        interpolate_pos_encoding: bool = False,
    ) -> torch.FloatTensor:
        r"""
        Returns:
            image_features (`torch.FloatTensor` of shape `(batch_size, output_dim`): The image embeddings obtained by
            applying the projection layer to the pooled output of [`Siglip2VisionModel`].

        Examples:

        ```python
        >>> from PIL import Image
        >>> import requests
        >>> from transformers import AutoProcessor, AutoModel
        >>> import torch

        >>> model = AutoModel.from_pretrained("google/siglip2-base-patch16-224")
        >>> processor = AutoProcessor.from_pretrained("google/siglip2-base-patch16-224")

        >>> url = "http://images.cocodataset.org/val2017/000000039769.jpg"
        >>> image = Image.open(requests.get(url, stream=True).raw)

        >>> inputs = processor(images=image, return_tensors="pt")

        >>> with torch.no_grad():
        ...     image_features = model.get_image_features(**inputs)
        ```"""
        # Use Siglip2Model's config for some fields (if specified) instead of those of vision & text components.
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )

        vision_outputs: BaseModelOutputWithPooling = self.vision_model(
            pixel_values=pixel_values,
            last_layer_attention_mask=local_attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            interpolate_pos_encoding=interpolate_pos_encoding,
        )

        pooled_output = vision_outputs.pooler_output

        return pooled_output

    def calculate_logits(self, image_embeds: torch.Tensor, text_embeds) -> torch.Tensor:
        # normalized features
        image_embeds = image_embeds / image_embeds.norm(p=2, dim=-1, keepdim=True)
        text_embeds = text_embeds / text_embeds.norm(p=2, dim=-1, keepdim=True)

        # cosine similarity as logits
        logits_per_text = torch.matmul(text_embeds, image_embeds.t().to(text_embeds.device))

        logit_scale, logit_bias = self.logit_scale.to(text_embeds.device), self.logit_bias.to(text_embeds.device)
        logits_per_text = logits_per_text * logit_scale.exp()

        logits_per_image = logits_per_text.t()
        return logits_per_image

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
        sequence_length = grid_size * grid_size

        # Create the attention mask, initialized to zeros (all masked)
        attention_mask = torch.full((1, 1, 1, sequence_length), 0, dtype=torch.float).to(self.device)
        # attention_mask = torch.full((1, 1, 1, sequence_length), -100, dtype=torch.float).to(self.device)

        # Set attention for patches within the given region
        for i in range(patch_y0, patch_y1 + 1):
            for j in range(patch_x0, patch_x1 + 1):
                patch_index = i * grid_size + j  # +1 to account for the class embedding
                attention_mask[:, :, :, patch_index] = 1
        attention_mask = attention_mask.reshape(1, -1)

        return attention_mask
