"""Jobs given to a model's parameters, checked against answers written by hand from configs, papers and code.

Each table row is  name  shape  job-given  [true job]  trimmed from a public model, where v is vision,
l language, w world prediction, a action and - unlabelled. A true job is noted only where it differs:
the row is then grey, never wrong. HELD_OUT models were answered after the rules were written.
"""

from __future__ import annotations

import json
import struct
import tempfile
import time
import unittest
from pathlib import Path

from policydiff import policy_info, policy_roles
from policydiff.policy_info import Tensor

MODELS = {
    "lerobot__pi0_base": """
action_in_proj.bias 1024 a
action_out_proj.bias 32 a
action_time_mlp_in.bias 1024 a
action_time_mlp_out.bias 1024 a
paligemma_with_expert.gemma_expert.lm_head.weight 257152,1024 a
paligemma_with_expert.gemma_expert.model.layers.0.input_layernorm.weight 1024 a
paligemma_with_expert.paligemma.lm_head.weight 257152,2048 l
paligemma_with_expert.paligemma.model.language_model.layers.0.input_layernorm.weight 2048 l
paligemma_with_expert.paligemma.model.multi_modal_projector.linear.bias 2048 - v|l|-
paligemma_with_expert.paligemma.model.vision_tower.vision_model.embeddings.patch_embedding.bias 1152 v
paligemma_with_expert.paligemma.model.vision_tower.vision_model.embeddings.patch_embedding.weight 1152,3,14,14 v
state_proj.bias 1024 - a""",
    "lerobot__pi05_base": """
action_in_proj.bias 1024 a
action_out_proj.bias 32 a
paligemma_with_expert.gemma_expert.lm_head.weight 257152,1024 a
paligemma_with_expert.gemma_expert.model.layers.0.input_layernorm.dense.bias 3072 a
paligemma_with_expert.paligemma.lm_head.weight 257152,2048 l
paligemma_with_expert.paligemma.model.language_model.layers.0.input_layernorm.weight 2048 l
paligemma_with_expert.paligemma.model.multi_modal_projector.linear.bias 2048 - v|l|-
paligemma_with_expert.paligemma.model.vision_tower.vision_model.embeddings.patch_embedding.bias 1152 v
paligemma_with_expert.paligemma.model.vision_tower.vision_model.embeddings.patch_embedding.weight 1152,3,14,14 v
time_mlp_in.bias 1024 - a
time_mlp_out.bias 1024 - a""",
    "lerobot__smolvla_base": """
model.action_in_proj.bias 720 a
model.action_out_proj.bias 32 a
model.action_time_mlp_in.bias 720 a
model.action_time_mlp_out.bias 720 a
model.state_proj.bias 960 - a
model.vlm_with_expert.lm_expert.layers.0.input_layernorm.weight 720 a
model.vlm_with_expert.lm_expert.norm.weight 720 a
model.vlm_with_expert.vlm.lm_head.weight 49280,960 l
model.vlm_with_expert.vlm.model.connector.modality_projection.proj.weight 960,12288 - v|l|-
model.vlm_with_expert.vlm.model.text_model.embed_tokens.weight 49280,960 l
model.vlm_with_expert.vlm.model.vision_model.embeddings.patch_embedding.bias 768 v
model.vlm_with_expert.vlm.model.vision_model.embeddings.patch_embedding.weight 768,3,16,16 v""",
    "lerobot__pi0fast-base": """
model.paligemma_with_expert.paligemma.lm_head.weight 257152,2048 l l|a|-
model.paligemma_with_expert.paligemma.model.language_model.layers.0.input_layernorm.weight 2048 l l|a|-
model.paligemma_with_expert.paligemma.model.multi_modal_projector.linear.bias 2048 - v|l|-
model.paligemma_with_expert.paligemma.model.vision_tower.vision_model.embeddings.patch_embedding.bias 1152 v
model.paligemma_with_expert.paligemma.model.vision_tower.vision_model.embeddings.patch_embedding.weight 1152,3,14,14 v""",
    "openvla__openvla-7b": """
language_model.lm_head.weight 32064,4096 l
language_model.model.embed_tokens.weight 32064,4096 l
language_model.model.layers.0.input_layernorm.weight 4096 l
language_model.model.norm.weight 4096 l
projector.fc1.bias 8704 - -|v|l
projector.fc2.bias 4096 - -|v|l
projector.fc3.bias 4096 - -|v|l
vision_backbone.featurizer.blocks.0.attn.proj.bias 1024 v
vision_backbone.featurizer.cls_token 1,1,1024 v
vision_backbone.featurizer.norm.bias 1024 v
vision_backbone.featurizer.patch_embed.proj.bias 1024 v
vision_backbone.featurizer.patch_embed.proj.weight 1024,3,14,14 v
vision_backbone.fused_featurizer.attn_pool.kv.bias 2304 v
vision_backbone.fused_featurizer.blocks.0.attn.proj.bias 1152 v
vision_backbone.fused_featurizer.norm.bias 1152 v
vision_backbone.fused_featurizer.patch_embed.proj.bias 1152 v
vision_backbone.fused_featurizer.patch_embed.proj.weight 1152,3,14,14 v
vision_backbone.fused_featurizer.pos_embed 1,256,1152 v""",
    "nvidia__GR00T-N1-2B": """
action_head.action_decoder.layer1.W 32,1024,1024 a
action_head.action_decoder.layer2.W 32,1024,32 a
action_head.action_encoder.W1.W 32,32,1536 a
action_head.action_encoder.W2.W 32,3072,1536 a
action_head.action_encoder.W3.W 32,1536,1536 a
action_head.decode_layer.bias 2 a
action_head.model.proj_out_1.bias 3072 a
action_head.model.proj_out_2.bias 1024 a
action_head.model.timestep_encoder.timestep_embedder.linear_1.bias 1536 a
action_head.model.transformer_blocks.0.attn1.to_k.bias 1536 a
action_head.position_embedding.weight 1024,1536 a
action_head.state_encoder.layer1.W 32,64,1024 a
action_head.state_encoder.layer2.W 32,1024,1536 a
backbone.linear.bias 1536 -
backbone.model.language_model.model.embed_tokens.weight 49164,2048 l
backbone.model.mlp1.0.bias 4608 -
backbone.model.vision_model.vision_model.embeddings.patch_embedding.bias 1152 v
backbone.model.vision_model.vision_model.embeddings.patch_embedding.weight 1152,3,14,14 v""",
    "nvidia__GR00T-N1.5-3B": """
action_head.action_decoder.layer1.W 32,1024,1024 a
action_head.action_decoder.layer2.W 32,1024,32 a
action_head.action_encoder.W1.W 32,32,1536 a
action_head.action_encoder.W2.W 32,3072,1536 a
action_head.action_encoder.W3.W 32,1536,1536 a
action_head.future_tokens.weight 32,1536 a
action_head.model.proj_out_1.bias 3072 a
action_head.model.proj_out_2.bias 1024 a
action_head.model.timestep_encoder.timestep_embedder.linear_1.bias 1536 a
action_head.model.transformer_blocks.0.attn1.to_k.bias 1536 a
action_head.position_embedding.weight 1024,1536 a
action_head.state_encoder.layer1.W 32,64,1024 a
action_head.state_encoder.layer2.W 32,1024,1536 a
action_head.vl_self_attention.transformer_blocks.0.attn1.to_k.bias 2048 a
action_head.vlln.bias 2048 a
backbone.eagle_model.language_model.lm_head.weight 151680,2048 l
backbone.eagle_model.mlp1.0.bias 2048 -
backbone.eagle_model.vision_model.vision_model.embeddings.patch_embedding.bias 1152 v
backbone.eagle_model.vision_model.vision_model.embeddings.patch_embedding.weight 1152,3,14,14 v""",
    "nvidia__GR00T-N1.7-3B": """
action_head.action_decoder.layer1.W 32,1024,1024 a
action_head.action_decoder.layer2.W 32,1024,132 a
action_head.action_encoder.W1.W 32,132,1536 a
action_head.action_encoder.W2.W 32,3072,1536 a
action_head.action_encoder.W3.W 32,1536,1536 a
action_head.model.proj_out_1.bias 3072 a
action_head.model.proj_out_2.bias 1024 a
action_head.model.timestep_encoder.timestep_embedder.linear_1.bias 1536 a
action_head.model.transformer_blocks.0.attn1.to_k.bias 1536 a
action_head.position_embedding.weight 1024,1536 a
action_head.state_encoder.layer1.W 32,132,1024 a
action_head.state_encoder.layer2.W 32,1024,1536 a
action_head.vl_self_attention.transformer_blocks.0.attn1.to_k.bias 2048 a
action_head.vlln.bias 2048 a
backbone.model.lm_head.weight 151936,2048 l
backbone.model.model.language_model.embed_tokens.weight 151936,2048 l
backbone.model.model.visual.blocks.0.attn.proj.bias 1024 v
backbone.model.model.visual.patch_embed.proj.weight 1024,3,2,16,16 v""",
    "dexmal__DM0-base": """
lm_head.weight 152701,2048 l
model.action_expert.lm_head.weight 151936,1024 a
model.action_expert.model.layers.0.input_layernorm.weight 1024 a
model.action_in_proj.bias 1024 a
model.action_out_proj.bias 32 a
model.action_time_mlp_in.bias 1024 a
model.action_time_mlp_out.bias 1024 a
model.llm.embed_tokens.weight 152701,2048 l
model.llm.layers.0.input_layernorm.weight 2048 l
model.llm.norm.weight 2048 l
model.mm_projector.weight 2048,4096 - v|l|-
model.mm_vision_tower.vision_tower.class_embedding 1024 v
model.mm_vision_tower.vision_tower.conv1.weight 1024,3,14,14 v
model.mm_vision_tower.vision_tower.vit_downsampler1.weight 2048,1024,3,3 v""",
    "x-square-robot__wall-oss-flow": """
action_preprocessor.action_proj_back.weight 20,2048 a
action_preprocessor.propri_proj.weight 2048,40 a
action_preprocessor.w1.weight 2048,40 a
action_preprocessor.w2.weight 2048,4096 a
action_preprocessor.w3.weight 2048,2048 a
model.embed_tokens.weight 153715,2048 - l
model.layers.0.input_layernorm.weight 2048 - l|a|-
model.norm.weight 2048 - l|a|-
visual.blocks.0.attn.proj.bias 1280 v
visual.merger.ln_q.weight 1280 v
visual.merger.mlp.0.bias 5120 v
visual.patch_embed.proj.weight 1280,3,2,14,14 v""",
    "lerobot__xvla-libero": """
model.transformer.action_decoder.bias.weight 30,20 a
model.transformer.action_encoder.bias.weight 30,1024 a
model.transformer.aux_visual_proj.bias 1024 - a
model.transformer.blocks.0.attn.proj.bias 1024 - a
model.transformer.norm.bias 1024 - a
model.transformer.pos_emb 1,512,1024 - a
model.transformer.soft_prompt_hub.weight 30,32768 - a
model.transformer.vlm_proj.bias 1024 - a
model.vlm.image_pos_embed.column_embeddings.weight 50,1024 - v
model.vlm.image_proj_norm.bias 1024 - v
model.vlm.image_projection 2048,1024 -
model.vlm.language_model.final_logits_bias 1,51289 l
model.vlm.vision_tower.blocks.0.0.channel_block.channel_attn.fn.proj.bias 256 v
model.vlm.vision_tower.blocks.0.0.channel_block.conv1.fn.dw.weight 256,1,3,3 v
model.vlm.vision_tower.convs.0.proj.weight 256,3,7,7 v
model.vlm.visual_temporal_embed.pos_idx_to_embed 100,2048 v""",
    "lilkm__octo-pt-small-1.5": """
action_head.alpha_hats 20 a a|-
action_head.diffusion_model.cond_encoder.0.bias 64 a a|-
action_head.diffusion_model.reverse_network.blocks.0.dense1.bias 1024 a a|-
action_head.diffusion_model.time_preprocess.kernel 16,1 a a|-
obs_primary_pos_embedding 1,10,256,384 - a|-
obs_primary_projection.bias 384 - v
obs_wrist_projection.bias 384 - v
observation_tokenizers.image_primary.encoder.conv_layers.0.0.bias 32 v
observation_tokenizers.image_primary.encoder.conv_layers.0.0.weight 32,6,3,3 v
observation_tokenizers.image_wrist.encoder.conv_layers.0.0.bias 32 v
observation_tokenizers.image_wrist.encoder.conv_layers.0.0.weight 32,6,3,3 v
task_language_pos_embedding 1,16,384 - l
task_language_projection.bias 384 - l
transformer.transformer.transformer.encoder_blocks.0.attention.in_proj_bias 1152 - a|-""",
    "robotics-diffusion-transformer__rdt-1b__pytorch_model": """
img_adaptor.0.bias 2048 - v|-
lang_adaptor.0.bias 2048 - l|-
model.blocks.0.attn.k_norm.weight 64 - a|-
model.final_layer.ffn_final.fc1.bias 2048 - a|-
model.final_layer.norm_final.weight 2048 - a|-
model.freq_embedder.mlp.0.bias 2048 - a|-
model.img_cond_pos_embed 1,4374,2048 - a|-
model.t_embedder.mlp.0.bias 2048 - a|-
state_adaptor.0.bias 2048 - a|-""",
    "lerobot__act_aloha_sim_transfer_cube_human": """
model.action_head.bias 14 a
model.backbone.bn1.bias 64 v
model.backbone.conv1.weight 64,3,7,7 v
model.backbone.layer1.0.bn1.bias 64 v
model.backbone.layer1.0.conv1.weight 64,64,3,3 v
model.backbone.layer2.0.bn1.bias 128 v
model.backbone.layer2.0.conv1.weight 128,64,3,3 v
model.backbone.layer3.0.bn1.bias 256 v
model.backbone.layer3.0.conv1.weight 256,128,3,3 v
model.backbone.layer4.0.bn1.bias 512 v
model.backbone.layer4.0.conv1.weight 512,256,3,3 v
model.decoder.layers.0.linear1.bias 3200 - a
model.decoder.norm.bias 512 - a
model.decoder_pos_embed.weight 100,512 - a
model.encoder.layers.0.linear1.bias 3200 - a
model.encoder_1d_feature_pos_embed.weight 2,512 - a
model.encoder_img_feat_input_proj.bias 512 - v
model.encoder_img_feat_input_proj.weight 512,512,1,1 - v
model.encoder_latent_input_proj.bias 512 - a
model.encoder_robot_state_input_proj.bias 512 - a
model.vae_encoder.layers.0.linear1.bias 3200 - a
model.vae_encoder_action_input_proj.bias 512 a
model.vae_encoder_cls_embed.weight 1,512 - a
model.vae_encoder_latent_output_proj.bias 64 - a
model.vae_encoder_pos_enc 1,102,512 - a
model.vae_encoder_robot_state_input_proj.bias 512 - a""",
    "lerobot__diffusion_pusht": """
diffusion.rgb_encoder.backbone.0.weight 64,3,7,7 v
diffusion.rgb_encoder.backbone.1.bias 64 v
diffusion.rgb_encoder.backbone.4.0.conv1.weight 64,64,3,3 v
diffusion.rgb_encoder.out.bias 64 v
diffusion.rgb_encoder.pool.nets.bias 32 v
diffusion.rgb_encoder.pool.nets.weight 32,512,1,1 v
diffusion.unet.diffusion_step_encoder.1.bias 512 - a
diffusion.unet.down_modules.0.0.cond_encoder.1.bias 1024 - a
diffusion.unet.final_conv.0.block.0.bias 512 - a
diffusion.unet.mid_modules.0.cond_encoder.1.bias 4096 - a
diffusion.unet.up_modules.0.0.cond_encoder.1.bias 2048 - a""",
    "lerobot__vqbet_pusht": """
vqbet.action_head.map_to_cbet_preds_bin.0.bias 32 a
vqbet.action_head.map_to_cbet_preds_offset.0.bias 320 a
vqbet.action_head.vqvae_model.decoder.0.bias 128 a
vqbet.action_token 1,1,512 - a
vqbet.policy.lm_head.weight 512,512 - a
vqbet.policy.transformer.h.0.attn.bias 1,1,500,500 - a
vqbet.policy.transformer.h.0.attn.c_attn.bias 1536 - a
vqbet.rgb_encoder.backbone.0.weight 64,3,7,7 v
vqbet.rgb_encoder.backbone.1.bias 64 v
vqbet.rgb_encoder.backbone.4.0.conv1.weight 64,64,3,3 v
vqbet.rgb_encoder.out.bias 64 v
vqbet.rgb_encoder.pool.nets.bias 32 v
vqbet.rgb_encoder.pool.nets.weight 32,512,1,1 v
vqbet.rgb_feature_projector.0.bias 512 - v|a|-
vqbet.state_projector.0.bias 512 - a|-""",
    "cagedBirdy__needle_insertion_xyzi_dp3_2048": """
diffusion.pointcloud_encoder.final_projection.0.bias 64 -
diffusion.pointcloud_encoder.mlp.0.bias 64 -
diffusion.unet.diffusion_step_encoder.1.bias 512 - a
diffusion.unet.down_modules.0.0.cond_encoder.1.bias 1024 - a
diffusion.unet.final_conv.0.block.0.bias 512 - a
diffusion.unet.mid_modules.0.cond_encoder.1.bias 4096 - a
diffusion.unet.up_modules.0.0.cond_encoder.1.bias 2048 - a""",
    "escapebirdy__act_dp3_4096": """
model.action_head.bias 4 a
model.decoder.layers.0.linear1.bias 3200 - a
model.decoder.norm.bias 512 - a
model.decoder_pos_embed.weight 16,512 - a
model.encoder.layers.0.linear1.bias 3200 - a
model.encoder_1d_feature_pos_embed.weight 3,512 - a
model.encoder_latent_input_proj.bias 512 - a
model.encoder_pointcloud_input_proj.bias 512 -
model.encoder_robot_state_input_proj.bias 512 - a
model.pointcloud_encoder.final_projection.0.bias 64 -
model.pointcloud_encoder.mlp.0.bias 64 -
model.vae_encoder.layers.0.linear1.bias 3200 - a
model.vae_encoder_action_input_proj.bias 512 a
model.vae_encoder_cls_embed.weight 1,512 - a
model.vae_encoder_latent_output_proj.bias 64 - a
model.vae_encoder_pos_enc 1,18,512 - a
model.vae_encoder_robot_state_input_proj.bias 512 - a""",
    "katefgroup__3d_diffuser_actor__diffuser_actor_calvin": """
weight.module.encoder.backbone.attnpool.c_proj.bias 1024 v
weight.module.encoder.backbone.conv1.weight 32,3,3,3 v
weight.module.encoder.backbone.conv2.weight 32,32,3,3 v
weight.module.encoder.curr_gripper_embed.weight 3,192 - a|-
weight.module.encoder.feature_pyramid.inner_blocks.0.0.bias 192 - v
weight.module.encoder.feature_pyramid.inner_blocks.0.0.weight 192,64,1,1 - v
weight.module.encoder.instruction_encoder.bias 192 - l|a|-
weight.module.prediction_head.cross_attn.attn_layers.0.adaln.modulation.1.bias 384 - a|-""",
    "kywch__bcrnn_mimicgen_stack_d0__pytorch_model": """
nets.decoder.nets.logits.bias 5 - a
nets.encoder.nets.obs.obs_nets.observation_images_agentview.backbone.nets.0.weight 64,3,7,7 v
nets.encoder.nets.obs.obs_nets.observation_images_agentview.backbone.nets.1.bias 64 v
nets.encoder.nets.obs.obs_nets.observation_images_agentview.backbone.nets.4.0.conv1.weight 64,64,3,3 v
nets.encoder.nets.obs.obs_nets.observation_images_agentview.nets.3.bias 64 - v
nets.encoder.nets.obs.obs_nets.observation_images_agentview.pool.nets.weight 32,512,1,1 - v
nets.rnn.nets.bias_hh_l0 4000 - a""",
    "facebook__vjepa2-vitl-fpc64-256": """
encoder.embeddings.patch_embeddings.proj.bias 1024 v
encoder.embeddings.patch_embeddings.proj.weight 1024,3,2,16,16 v
encoder.layer.0.attention.key.bias 1024 v
encoder.layernorm.bias 1024 v
predictor.embeddings.mask_tokens 10,1,1,384 w
predictor.embeddings.predictor_embeddings.bias 384 w
predictor.layer.0.attention.key.bias 384 w
predictor.layernorm.bias 384 w
predictor.proj.bias 1024 w""",
    "facebook__vjepa2-vitl-fpc16-256-ssv2": """
classifier.bias 174 - v|-
pooler.cross_attention_layer.cross_attn.k_proj.bias 1024 - v|-
pooler.cross_attention_layer.layer_norm1.bias 1024 - v|-
pooler.cross_attention_layer.layer_norm2.bias 1024 - v|-
pooler.cross_attention_layer.mlp.fc1.bias 4096 - v|-
pooler.query_tokens 1,1,1024 - v|-
pooler.self_attention_layers.0.layer_norm1.bias 1024 - v|-
vjepa2.encoder.embeddings.patch_embeddings.proj.bias 1024 v
vjepa2.encoder.embeddings.patch_embeddings.proj.weight 1024,3,2,16,16 v
vjepa2.encoder.layer.0.attention.key.bias 1024 v
vjepa2.encoder.layernorm.bias 1024 v
vjepa2.predictor.embeddings.mask_tokens 10,1,1,384 w
vjepa2.predictor.embeddings.predictor_embeddings.bias 384 w
vjepa2.predictor.layer.0.attention.key.bias 384 w
vjepa2.predictor.layernorm.bias 384 w
vjepa2.predictor.proj.bias 1024 w""",
    "denysstar17__vjepa2ac": """
encoder.embeddings.patch_embeddings.proj.bias 1408 v
encoder.embeddings.patch_embeddings.proj.weight 1408,3,2,16,16 v
encoder.layer.0.attention.key.bias 1408 v
encoder.layernorm.bias 1408 v
predictor.action_encoder.bias 1024 w
predictor.extrinsics_encoder.bias 1024 w
predictor.predictor_blocks.0.attn.proj.bias 1024 w
predictor.predictor_embed.bias 1024 w
predictor.predictor_norm.bias 1024 w
predictor.predictor_proj.bias 1408 w
predictor.state_encoder.bias 1024 w""",
    "quentinll__lewm-pusht__weights": """
action_encoder.embed.0.bias 768 - w|-
action_encoder.patch_embed.bias 10 - w|-
encoder.embeddings.cls_token 1,1,192 v
encoder.embeddings.patch_embeddings.projection.bias 192 v
encoder.embeddings.patch_embeddings.projection.weight 192,3,14,14 v
encoder.encoder.layer.0.attention.attention.key.bias 192 v
encoder.layernorm.bias 192 v
pred_proj.net.0.bias 2048 - w|-
predictor.pos_embedding 1,3,192 w w|-
predictor.transformer.layers.0.attn.to_qkv.weight 3072,192 w
predictor.transformer.layers.0.adaLN_modulation.1.bias 1152 w w|-
predictor.transformer.norm.bias 192 w w|-
projector.net.0.bias 2048 - w|-""",
    "latenthorizon__dinowm-pusht": """
action_encoder.bias 10 - w
pos_embed 1,768,404 - w
predictor.blocks.0.attn.proj.bias 404 w
predictor.norm.bias 404 w
proprio_encoder.bias 10 - w""",
    "nicklashansen__tdmpc2__acrobot-swingup-1": """
_Qs.params.0 5,512,513 -
_dynamics.0.bias 512 w
_dynamics.0.ln.bias 512 w
_encoder.state.0.bias 256 -
_pi.0.bias 512 a
_pi.0.ln.bias 512 a
_reward.0.bias 512 - w|-
_reward.0.ln.bias 512 - w|-""",
    "knightnemo__nanowm-b1-vjepa21-dino-wm-pusht-100k": """
action_embedder.mlp.0.bias 768 - w
blocks.0.adaLN_modulation.1.bias 4608 - w
blocks.0.attn.k_norm.weight 64 - w
blocks.0.mlp.w1.weight 3072,768 - w
final_layer.adaLN_modulation.1.bias 1536 - w
final_layer.linear.bias 1024 - w
pos_embed 1,256,768 - w
t_embedder.mlp.0.bias 768 - w
x_embedder.proj.bias 768 - w
x_embedder.proj.weight 768,1024,1,1 - w""",
    "facebook__ijepa_vith14_1k": """
embeddings.patch_embeddings.projection.bias 1280 v
embeddings.patch_embeddings.projection.weight 1280,3,14,14 v
embeddings.position_embeddings 1,256,1280 v
encoder.layer.0.attention.attention.key.bias 1280 v
layernorm.bias 1280 v""",
    "Qwen__Qwen3-8B": """
lm_head.weight 151936,4096 - l
model.embed_tokens.weight 151936,4096 - l
model.layers.0.input_layernorm.weight 4096 - l
model.norm.weight 4096 - l""",
    "Qwen__Qwen3-30B-A3B": """
lm_head.weight 151936,2048 - l
model.embed_tokens.weight 151936,2048 - l
model.layers.0.input_layernorm.weight 2048 - l
model.norm.weight 2048 - l""",
    "mistralai__Mixtral-8x7B-v0.1": """
lm_head.weight 32000,4096 - l
model.embed_tokens.weight 32000,4096 - l
model.layers.0.block_sparse_moe.experts.0.w1.weight 14336,4096 - l
model.norm.weight 4096 - l""",
    "ai21labs__Jamba-v0.1": """
lm_head.weight 65536,4096 - l
model.embed_tokens.weight 65536,4096 - l
model.final_layernorm.weight 4096 - l
model.layers.0.feed_forward.down_proj.weight 4096,14336 - l""",
    "openai__whisper-small": """
model.decoder.embed_positions.weight 448,768 - l
model.decoder.embed_tokens.weight 51865,768 - l
model.decoder.layer_norm.bias 768 - l
model.decoder.layers.0.encoder_attn.k_proj.weight 768,768 - l
model.encoder.conv1.bias 768 -
model.encoder.conv2.bias 768 -
model.encoder.embed_positions.weight 1500,768 -
model.encoder.layer_norm.bias 768 -
model.encoder.layers.0.fc1.bias 3072 -""",
    "facebook__wav2vec2-base-960h": """
lm_head.bias 32 -
wav2vec2.encoder.layer_norm.bias 768 -
wav2vec2.encoder.layers.0.attention.k_proj.bias 768 -
wav2vec2.encoder.pos_conv_embed.conv.bias 768 -
wav2vec2.feature_extractor.conv_layers.0.conv.weight 512,1,10 -
wav2vec2.feature_projection.layer_norm.bias 512 -
wav2vec2.feature_projection.projection.bias 768 -""",
    "google__siglip-so400m-patch14-384": """
logit_bias 1 -
text_model.embeddings.position_embedding.weight 64,1152 l
text_model.embeddings.token_embedding.weight 32000,1152 l
text_model.encoder.layers.0.layer_norm1.bias 1152 l
text_model.final_layer_norm.bias 1152 l
text_model.head.bias 1152 l
vision_model.embeddings.patch_embedding.bias 1152 v
vision_model.embeddings.patch_embedding.weight 1152,3,14,14 v
vision_model.embeddings.position_embedding.weight 729,1152 v
vision_model.encoder.layers.0.layer_norm1.bias 1152 v
vision_model.head.attention.in_proj_bias 3456 v
vision_model.head.layernorm.bias 1152 v
vision_model.head.mlp.fc1.bias 4304 v
vision_model.head.probe 1,1,1152 v
vision_model.post_layernorm.bias 1152 v""",
    "facebook__dinov2-base": """
embeddings.cls_token 1,1,768 v
embeddings.patch_embeddings.projection.bias 768 v
embeddings.patch_embeddings.projection.weight 768,3,14,14 v
encoder.layer.0.attention.attention.key.bias 768 v
layernorm.bias 768 v""",
    "facebook__convnext-base-224-22k-1k": """
classifier.bias 1000 - v
convnext.embeddings.layernorm.bias 128 v
convnext.embeddings.patch_embeddings.bias 128 v
convnext.embeddings.patch_embeddings.weight 128,3,4,4 v
convnext.encoder.stages.0.layers.0.dwconv.bias 128 v
convnext.encoder.stages.0.layers.0.dwconv.weight 128,1,7,7 v
convnext.layernorm.bias 1024 v""",
    "Wan-AI__Wan2.1-T2V-1.3B": """
blocks.0.cross_attn.k.bias 1536 -
blocks.0.ffn.0.bias 8960 -
blocks.0.modulation 1,6,1536 -
blocks.0.norm3.bias 1536 -
blocks.0.self_attn.k.bias 1536 -
head.head.bias 64 -
head.modulation 1,2,1536 -
patch_embedding.bias 1536 -
patch_embedding.weight 1536,16,1,2,2 -
text_embedding.0.bias 1536 - l|-
time_embedding.0.bias 1536 -
time_projection.1.bias 9216 -""",
    "facebook__DiT-XL-2-256__diffusion_pytorch_model": """
pos_embed.proj.bias 1152 -
pos_embed.proj.weight 1152,4,2,2 -
proj_out_1.bias 2304 -
proj_out_2.bias 32 -
transformer_blocks.0.attn1.to_k.bias 1152 -
transformer_blocks.0.ff.net.0.proj.bias 4608 -
transformer_blocks.0.norm1.emb.class_embedder.embedding_table.weight 1001,1152 -""",
    "stabilityai__sd-turbo__diffusion_pytorch_model": """
conv_in.bias 320 -
conv_in.weight 320,4,3,3 -
conv_norm_out.bias 320 -
conv_out.bias 4 -
conv_out.weight 4,320,3,3 -
down_blocks.0.attentions.0.norm.bias 320 -
down_blocks.0.downsamplers.0.conv.bias 320 -
down_blocks.0.downsamplers.0.conv.weight 320,320,3,3 -
down_blocks.0.resnets.0.conv1.bias 320 -
down_blocks.0.resnets.0.conv1.weight 320,320,3,3 -
mid_block.attentions.0.norm.bias 1280 -
mid_block.resnets.0.conv1.bias 1280 -
mid_block.resnets.0.conv1.weight 1280,1280,3,3 -
time_embedding.linear_1.bias 1280 -
time_embedding.linear_2.bias 1280 -
up_blocks.0.resnets.0.conv1.bias 1280 -
up_blocks.0.resnets.0.conv1.weight 1280,2560,3,3 -
up_blocks.0.upsamplers.0.conv.bias 1280 -
up_blocks.0.upsamplers.0.conv.weight 1280,1280,3,3 -
up_blocks.1.attentions.0.norm.bias 1280 -""",
    "microsoft__TRELLIS-image-large__ss_enc_conv3d_16l8_fp16": """
blocks.0.conv1.bias 32 -
blocks.0.conv1.weight 32,32,3,3,3 -
blocks.0.conv2.bias 32 -
blocks.0.conv2.weight 32,32,3,3,3 -
blocks.0.norm1.bias 32 -
blocks.0.norm2.bias 32 -
blocks.2.conv.bias 128 -
blocks.2.conv.weight 128,32,2,2,2 -
input_layer.bias 32 -
input_layer.weight 32,1,3,3,3 -
middle_block.0.conv1.bias 512 -
middle_block.0.conv1.weight 512,512,3,3,3 -
middle_block.0.conv2.bias 512 -
middle_block.0.conv2.weight 512,512,3,3,3 -
middle_block.0.norm1.bias 512 -
middle_block.0.norm2.bias 512 -
out_layer.0.bias 512 -
out_layer.2.weight 16,512,3,3,3 -""",
    "Pointcept__PointTransformerV3__model_best": """
module.backbone.dec.dec0.block0.attn.proj.bias 64 -
module.backbone.dec.dec0.block0.cpe.0.weight 64,3,3,3,64 -
module.backbone.embedding.stem.conv.weight 32,5,5,5,6 -
module.backbone.embedding.stem.norm.bias 32 -
module.backbone.enc.enc0.block0.attn.proj.bias 32 -
module.backbone.enc.enc0.block0.cpe.0.weight 32,3,3,3,32 -
module.seg_head.bias 20 -""",
    "m3__go2z1-walking-rsl-rl-v1__model_0": """
actor_state_dict.distribution.std_param 12 a
actor_state_dict.mlp.0.bias 128 a
critic_state_dict.mlp.0.bias 128 -""",
}

HELD_OUT = {
    "2toINF__X-VLA-Pt": """
transformer.action_decoder.bias.weight 30,20 a
transformer.action_decoder.fc.weight 30,20480 a
transformer.action_encoder.bias.weight 30,1024 a
transformer.action_encoder.fc.weight 30,73728 a
transformer.aux_visual_proj.bias 1024 - a
transformer.blocks.0.attn.proj.bias 1024 - a
transformer.norm.bias 1024 - a
transformer.pos_emb 1,512,1024 - a
transformer.soft_prompt_hub.weight 30,32768 - a
transformer.vlm_proj.bias 1024 - a
vlm.image_pos_embed.column_embeddings.weight 50,1024 - v
vlm.image_pos_embed.row_embeddings.weight 50,1024 - v
vlm.image_proj_norm.bias 1024 - v
vlm.image_projection 2048,1024 -
vlm.language_model.final_logits_bias 1,51289 l
vlm.language_model.model.encoder.embed_positions.weight 4098,1024 l
vlm.vision_tower.blocks.0.0.channel_block.channel_attn.fn.proj.bias 256 v
vlm.vision_tower.blocks.0.0.channel_block.conv1.fn.dw.weight 256,1,3,3 v
vlm.vision_tower.convs.0.norm.bias 256 v
vlm.vision_tower.convs.0.proj.weight 256,3,7,7 v
vlm.vision_tower.convs.1.proj.weight 512,256,3,3 v
vlm.visual_temporal_embed.pos_idx_to_embed 100,2048 v""",
    "MIT__ast-finetuned-audioset-10-10-0.4593": """
audio_spectrogram_transformer.embeddings.cls_token 1,1,768 -
audio_spectrogram_transformer.embeddings.patch_embeddings.projection.bias 768 -
audio_spectrogram_transformer.embeddings.patch_embeddings.projection.weight 768,1,16,16 -
audio_spectrogram_transformer.encoder.layer.0.attention.attention.key.bias 768 -
audio_spectrogram_transformer.layernorm.bias 768 -
classifier.dense.bias 527 -
classifier.layernorm.bias 768 -""",
    "PaddlePaddle__PP-OCRv5_server_det_safetensors": """
head.binarize_head.conv_down.convolution.weight 64,256,3,3 - v
head.binarize_head.conv_down.norm.bias 64 - v
head.binarize_head.conv_final.bias 1 - v
head.binarize_head.conv_final.weight 64,1,2,2 - v
head.binarize_head.conv_up.convolution.bias 64 - v
head.binarize_head.conv_up.convolution.weight 64,64,2,2 - v
head.local_refinement_module.convolution_backbone.convolution.weight 64,65,3,3 - v
head.local_refinement_module.convolution_backbone.norm.bias 64 - v
head.local_refinement_module.convolution_final.bias 1 - v
head.local_refinement_module.convolution_final.weight 1,64,1,1 - v
model.backbone.embedder.stem1.convolution.weight 32,3,3,3 v
model.backbone.embedder.stem1.normalization.bias 32 v
model.backbone.embedder.stem2a.convolution.weight 16,32,2,2 v
model.backbone.encoder.stages.0.blocks.0.aggregation.0.convolution.weight 64,336,1,1 v
model.backbone.encoder.stages.0.blocks.0.aggregation.0.normalization.bias 64 v
model.neck.input_channel_adjustment_convolution.0.weight 256,128,1,1 - v
model.neck.input_feature_projection_convolution.0.weight 64,256,9,9 - v
model.neck.intraclass_blocks.0.conv_final.convolution.bias 64 - v
model.neck.intraclass_blocks.0.conv_final.convolution.weight 64,32,1,1 - v
model.neck.path_aggregation_head_convolution.0.weight 64,64,3,3 - v
model.neck.path_aggregation_lateral_convolution.0.weight 64,64,9,9 - v""",
    "Qwen__Qwen2-Audio-7B-Instruct": """
audio_tower.conv1.bias 1280 -
audio_tower.conv2.bias 1280 -
audio_tower.embed_positions.weight 1500,1280 -
audio_tower.layer_norm.bias 1280 -
audio_tower.layers.0.fc1.bias 5120 -
language_model.lm_head.weight 156032,4096 l
language_model.model.embed_tokens.weight 156032,4096 l
language_model.model.layers.0.input_layernorm.weight 4096 l
language_model.model.norm.weight 4096 l
multi_modal_projector.linear.bias 4096 - l|-""",
    "Qwen__Qwen2-VL-2B-Instruct": """
model.embed_tokens.weight 151936,1536 - l
model.layers.0.input_layernorm.weight 1536 - l
model.norm.weight 1536 - l
visual.blocks.0.attn.proj.bias 1280 v
visual.merger.ln_q.bias 1280 v v|l|-
visual.merger.mlp.0.bias 5120 v v|l|-
visual.patch_embed.proj.weight 1280,3,2,14,14 v""",
    "Salesforce__blip2-opt-2.7b": """
language_model.model.decoder.embed_positions.weight 2050,2560 l
language_projection.bias 2560 l v|l|-
qformer.encoder.layer.0.attention.attention.key.bias 768 - v|l|-
qformer.layernorm.bias 768 - v|l|-
query_tokens 1,32,768 - v|l|-
vision_model.embeddings.class_embedding 1,1,1408 v
vision_model.embeddings.patch_embedding.bias 1408 v
vision_model.embeddings.patch_embedding.weight 1408,3,14,14 v
vision_model.encoder.layers.0.layer_norm1.bias 1408 v
vision_model.post_layernorm.bias 1408 v""",
    "allenai__MolmoAct-7B-D-0812": """
lm_head.weight 152064,3584 - l|a
model.transformer.blocks.0.attn_norm.weight 3584 - l|a
model.transformer.ln_f.weight 3584 - l|a
model.transformer.wte.embedding 152064,3584 - l|a
model.vision_backbone.image_pooling_2d.wk.bias 1152 v v|l|-
model.vision_backbone.image_projector.w1.weight 18944,1152 v v|l|-
model.vision_backbone.image_vit.patch_embedding.bias 1152 v""",
    "depth-anything__Depth-Anything-V2-Small-hf": """
backbone.embeddings.cls_token 1,1,384 v
backbone.embeddings.patch_embeddings.projection.bias 384 v
backbone.embeddings.patch_embeddings.projection.weight 384,3,14,14 v
backbone.encoder.layer.0.attention.attention.key.bias 384 v
backbone.layernorm.bias 384 v
head.conv1.bias 32 - v
head.conv1.weight 32,64,3,3 - v
head.conv2.bias 32 - v
head.conv2.weight 32,32,3,3 - v
head.conv3.bias 1 - v
head.conv3.weight 1,32,1,1 - v
neck.convs.0.weight 64,48,3,3 - v
neck.fusion_stage.layers.0.projection.bias 64 - v
neck.fusion_stage.layers.0.projection.weight 64,64,1,1 - v
neck.reassemble_stage.layers.0.projection.bias 48 - v
neck.reassemble_stage.layers.0.projection.weight 48,384,1,1 - v""",
    "facebook__detr-resnet-50": """
bbox_predictor.layers.0.bias 256 - v
class_labels_classifier.bias 92 - v
model.backbone.conv_encoder.model.bn1.bias 64 v
model.backbone.conv_encoder.model.conv1.weight 64,3,7,7 v
model.backbone.conv_encoder.model.layer1.0.conv1.weight 64,64,1,1 v
model.decoder.layernorm.bias 256 - v
model.decoder.layers.0.encoder_attn.k_proj.bias 256 - v
model.encoder.layers.0.fc1.bias 2048 - v
model.input_projection.bias 256 - v
model.input_projection.weight 256,2048,1,1 - v
model.query_position_embeddings.weight 100,256 - v""",
    "facebook__sam-vit-base": """
mask_decoder.iou_prediction_head.layers.0.bias 256 - v|-
mask_decoder.iou_prediction_head.proj_in.bias 256 - v|-
mask_decoder.iou_prediction_head.proj_out.bias 4 - v|-
mask_decoder.iou_token.weight 1,256 - v|-
mask_decoder.mask_tokens.weight 4,256 - v|-
mask_decoder.output_hypernetworks_mlps.0.layers.0.bias 256 - v|-
mask_decoder.transformer.final_attn_token_to_image.k_proj.bias 128 - v|-
mask_decoder.transformer.layer_norm_final_attn.bias 256 - v|-
mask_decoder.transformer.layers.0.cross_attn_image_to_token.k_proj.bias 128 - v|-
mask_decoder.upscale_conv1.bias 64 - v|-
mask_decoder.upscale_conv1.weight 256,64,2,2 - v|-
mask_decoder.upscale_conv2.bias 32 - v|-
mask_decoder.upscale_conv2.weight 64,32,2,2 - v|-
mask_decoder.upscale_layer_norm.bias 64 - v|-
prompt_encoder.mask_embed.conv1.bias 4 - v|-
prompt_encoder.mask_embed.conv1.weight 4,1,2,2 - v|-
prompt_encoder.mask_embed.conv2.bias 16 - v|-
prompt_encoder.mask_embed.conv2.weight 16,4,2,2 - v|-
prompt_encoder.mask_embed.conv3.bias 256 - v|-
prompt_encoder.mask_embed.conv3.weight 256,16,1,1 - v|-
prompt_encoder.mask_embed.layer_norm1.bias 4 - v|-
prompt_encoder.mask_embed.layer_norm2.bias 16 - v|-
prompt_encoder.no_mask_embed.weight 1,256 - v|-
prompt_encoder.not_a_point_embed.weight 1,256 - v|-
prompt_encoder.point_embed.0.weight 1,256 - v|-
shared_image_embedding.positional_embedding 2,128 - v|-
vision_encoder.layers.0.attn.proj.bias 768 v
vision_encoder.neck.conv1.weight 256,768,1,1 v
vision_encoder.neck.conv2.weight 256,256,3,3 v
vision_encoder.neck.layer_norm1.bias 256 v
vision_encoder.neck.layer_norm2.bias 256 v
vision_encoder.patch_embed.projection.bias 768 v
vision_encoder.patch_embed.projection.weight 768,3,16,16 v
vision_encoder.pos_embed 1,64,64,768 v""",
    "google__flan-t5-small": """
decoder.block.0.layer.0.SelfAttention.k.weight 384,512 - l
decoder.final_layer_norm.weight 512 - l
encoder.block.0.layer.0.SelfAttention.k.weight 384,512 - l
encoder.final_layer_norm.weight 512 - l
lm_head.weight 32128,512 - l
shared.weight 32128,512 - l""",
    "lerobot__act_aloha_sim_insertion_human": """
model.action_head.bias 14 a
model.backbone.bn1.bias 64 v
model.backbone.conv1.weight 64,3,7,7 v
model.backbone.layer1.0.bn1.bias 64 v
model.backbone.layer1.0.conv1.weight 64,64,3,3 v
model.backbone.layer2.0.bn1.bias 128 v
model.backbone.layer2.0.conv1.weight 128,64,3,3 v
model.backbone.layer3.0.bn1.bias 256 v
model.backbone.layer3.0.conv1.weight 256,128,3,3 v
model.backbone.layer4.0.bn1.bias 512 v
model.backbone.layer4.0.conv1.weight 512,256,3,3 v
model.decoder.layers.0.linear1.bias 3200 - a
model.decoder.norm.bias 512 - a
model.decoder_pos_embed.weight 100,512 - a
model.encoder.layers.0.linear1.bias 3200 - a
model.encoder_1d_feature_pos_embed.weight 2,512 - a
model.encoder_img_feat_input_proj.bias 512 - v
model.encoder_img_feat_input_proj.weight 512,512,1,1 - v
model.encoder_latent_input_proj.bias 512 - a
model.encoder_robot_state_input_proj.bias 512 - a
model.vae_encoder.layers.0.linear1.bias 3200 - a
model.vae_encoder_action_input_proj.bias 512 a
model.vae_encoder_cls_embed.weight 1,512 - a
model.vae_encoder_latent_output_proj.bias 64 - a
model.vae_encoder_pos_enc 1,102,512 - a
model.vae_encoder_robot_state_input_proj.bias 512 - a""",
    "lerobot__diffusion_pusht_keypoints": """
diffusion.unet.diffusion_step_encoder.1.bias 512 - a
diffusion.unet.down_modules.0.0.cond_encoder.1.bias 1024 - a
diffusion.unet.final_conv.0.block.0.bias 512 - a
diffusion.unet.mid_modules.0.cond_encoder.1.bias 4096 - a
diffusion.unet.up_modules.0.0.cond_encoder.1.bias 2048 - a""",
    "lerobot__pi0_libero_finetuned": """
model.action_in_proj.bias 1024 a
model.action_out_proj.bias 32 a
model.action_time_mlp_in.bias 1024 a
model.action_time_mlp_out.bias 1024 a
model.paligemma_with_expert.gemma_expert.lm_head.weight 257152,1024 a
model.paligemma_with_expert.gemma_expert.model.layers.0.input_layernorm.weight 1024 a
model.paligemma_with_expert.paligemma.lm_head.weight 257152,2048 l
model.paligemma_with_expert.paligemma.model.language_model.layers.0.input_layernorm.weight 2048 l
model.paligemma_with_expert.paligemma.model.multi_modal_projector.linear.bias 2048 - v|l|-
model.paligemma_with_expert.paligemma.model.vision_tower.vision_model.embeddings.patch_embedding.bias 1152 v
model.paligemma_with_expert.paligemma.model.vision_tower.vision_model.embeddings.patch_embedding.weight 1152,3,14,14 v
model.state_proj.bias 1024 - a""",
    "llava-hf__llava-1.5-7b-hf": """
language_model.lm_head.weight 32064,4096 l
language_model.model.embed_tokens.weight 32064,4096 l
language_model.model.layers.0.input_layernorm.weight 4096 l
language_model.model.norm.weight 4096 l
multi_modal_projector.linear_1.bias 4096 - v|l|-
multi_modal_projector.linear_2.bias 4096 - v|l|-
vision_tower.vision_model.embeddings.class_embedding 1024 v
vision_tower.vision_model.embeddings.patch_embedding.weight 1024,3,14,14 v
vision_tower.vision_model.encoder.layers.0.layer_norm1.bias 1024 v
vision_tower.vision_model.post_layernorm.bias 1024 v
vision_tower.vision_model.pre_layrnorm.bias 1024 v""",
    "microsoft__Florence-2-base": """
image_pos_embed.column_embeddings.weight 50,512 - v
image_pos_embed.row_embeddings.weight 50,512 - v
image_proj_norm.bias 768 - v
image_projection 1024,768 - v
language_model.final_logits_bias 1,51289 l
language_model.model.decoder.embed_positions.weight 1026,768 l
language_model.model.encoder.embed_positions.weight 1026,768 l
language_model.model.shared.weight 51289,768 l
vision_tower.blocks.0.0.channel_block.channel_attn.fn.proj.bias 128 v
vision_tower.blocks.0.0.channel_block.conv1.fn.dw.weight 128,1,3,3 v
vision_tower.convs.0.norm.bias 128 v
vision_tower.convs.0.proj.weight 128,3,7,7 v
vision_tower.convs.1.proj.weight 256,128,3,3 v
visual_temporal_embed.pos_idx_to_embed 100,1024 v""",
    "microsoft__resnet-50": """
classifier.1.bias 1000 - v
resnet.embedder.embedder.convolution.weight 64,3,7,7 v
resnet.embedder.embedder.normalization.bias 64 v
resnet.encoder.stages.0.layers.0.layer.0.convolution.weight 64,64,1,1 v
resnet.encoder.stages.0.layers.0.layer.0.normalization.bias 64 v""",
    "openai__clip-vit-large-patch14": """
logit_scale 1 -
text_model.embeddings.position_embedding.weight 77,768 l
text_model.embeddings.token_embedding.weight 49408,768 l
text_model.encoder.layers.0.layer_norm1.bias 768 l
text_model.final_layer_norm.bias 768 l
text_projection.weight 768,768 l
vision_model.embeddings.class_embedding 1024 v
vision_model.embeddings.patch_embedding.weight 1024,3,14,14 v
vision_model.embeddings.position_embedding.weight 257,1024 v
vision_model.encoder.layers.0.layer_norm1.bias 1024 v
vision_model.post_layernorm.bias 1024 v
vision_model.pre_layrnorm.bias 1024 v
visual_projection.weight 768,1024 v""",
    "stabilityai__sd-vae-ft-mse": """
decoder.conv_in.bias 512 -
decoder.conv_in.weight 512,4,3,3 -
decoder.conv_norm_out.bias 128 -
decoder.conv_out.bias 3 -
decoder.conv_out.weight 3,128,3,3 -
decoder.mid_block.attentions.0.group_norm.bias 512 -
decoder.mid_block.resnets.0.conv1.bias 512 -
decoder.mid_block.resnets.0.conv1.weight 512,512,3,3 -
decoder.up_blocks.0.resnets.0.conv1.bias 512 -
decoder.up_blocks.0.resnets.0.conv1.weight 512,512,3,3 -
encoder.conv_in.bias 128 v
encoder.conv_in.weight 128,3,3,3 v
encoder.conv_norm_out.bias 512 v
encoder.conv_out.bias 8 v
encoder.conv_out.weight 8,512,3,3 v
encoder.down_blocks.0.downsamplers.0.conv.bias 128 v
encoder.down_blocks.0.downsamplers.0.conv.weight 128,128,3,3 v
encoder.mid_block.attentions.0.group_norm.bias 512 v
encoder.mid_block.resnets.0.conv1.bias 512 v
encoder.mid_block.resnets.0.conv1.weight 512,512,3,3 v
post_quant_conv.bias 4 -
post_quant_conv.weight 4,4,1,1 -
quant_conv.bias 8 -
quant_conv.weight 8,8,1,1 -""",
    "timm__vit_base_patch16_224.augreg_in21k": """
blocks.0.attn.proj.bias 768 v
blocks.0.mlp.fc1.bias 3072 v
blocks.0.norm1.bias 768 v
blocks.0.norm2.bias 768 v
cls_token 1,1,768 v
head.bias 21843 v
norm.bias 768 v
patch_embed.proj.bias 768 v
patch_embed.proj.weight 768,3,16,16 v""",
}

JOBS = {"vision": "v", "language": "l", "world": "w", "action": "a", None: "-"}


def tensors(rows: list[tuple[str, tuple]]) -> list[Tensor]:
    return [Tensor(name, "float32", shape) for name, shape in rows]


def jobs(*names: str) -> str:
    return "".join(JOBS[j] for j in policy_roles._jobs(tensors([(n, (2, 2)) for n in names])))


def save(folder: Path, weights: dict[str, tuple]) -> Path:
    header, at = {}, 0
    for name, shape in weights.items():
        size = 4
        for n in shape:
            size *= n
        header[name] = {"dtype": "F32", "shape": list(shape), "data_offsets": [at, at + size]}
        at += size
    text = json.dumps(header).encode()
    path = folder / "model.safetensors"
    path.write_bytes(struct.pack("<Q", len(text)) + text + bytes(at))
    return path


class PublicModels(unittest.TestCase):
    def check(self, table):
        for model, text in table.items():
            rows = [line.split(" ") for line in text.strip().split("\n")]
            got = policy_roles._jobs(tensors([(r[0], tuple(int(n) for n in r[1].split(","))) for r in rows]))
            for row, job in zip(rows, got):
                with self.subTest(model=model, tensor=row[0]):
                    self.assertEqual(JOBS[job], row[2])
                    truth = (row[3] if len(row) > 3 else row[2]).split("|")
                    self.assertTrue(job is None or row[2] in truth)

    def test_models(self):
        self.check(MODELS)

    def test_held_out(self):
        self.check(HELD_OUT)


class Rules(unittest.TestCase):
    def test_the_most_specific_name_wins(self):
        self.assertEqual(jobs("language_model.model.vision_tower.a.weight", "language_model.layers.a.weight"), "vl")

    def test_names_that_say_nothing(self):
        for name in ("vlm.a.weight", "vlm_with_expert.a.weight", "backbone.a.weight", "encoder.a.weight",
                     "vision_language.a.weight", "world_action_model.a.weight", "multi_modal_connector.a.weight",
                     "traj_lang_attention.a.weight", "text_detection.a.weight", "action_classifier.a.weight",
                     "to_rgb.a.weight", "img_mlp.a.weight", "box_predictor.a.weight", "inverse_dynamics.a.weight",
                     "blocks.mlp.experts.a.weight", "shared_expert.a.weight", "audio_tower.a.weight", "critic.a.weight"):
            self.assertEqual(jobs(name), "-", name)

    def test_an_input_layer_keeps_the_job_around_it(self):
        self.assertEqual(jobs("action_expert.vision_proj.weight"), "a")
        self.assertEqual(jobs("predictor.predictor_embed.weight", "predictor.predictor_blocks.0.weight",
                              "predictor.action_encoder.weight"), "www")

    def test_action_inputs_need_something_that_acts(self):
        self.assertEqual(jobs("action_encoder.a.weight", "encoder.a.weight"), "--")
        self.assertEqual(jobs("action_encoder.a.weight", "action_head.a.weight"), "aa")

    def test_first_convolution_over_colour(self):
        def seen(name, shape):
            return policy_roles._jobs(tensors([(name, shape)]))[0]

        self.assertEqual(seen("encoder.conv1.weight", (8, 3, 7, 7)), "vision")
        self.assertEqual(seen("video.encoder.conv_in.weight", (8, 3, 2, 14, 14)), "vision")
        self.assertEqual(seen("encoder.conv1.kernel", (7, 7, 3, 8)), "vision")
        for name, shape in (("encoder.conv1.weight", (8, 1, 7, 7)), ("depth_encoder.conv1.weight", (8, 3, 7, 7)),
                            ("tactile.encoder.conv1.weight", (8, 3, 7, 7)), ("point_encoder.conv.weight", (8, 3, 3, 3, 32)),
                            ("encoder.conv_in.weight", (8, 3, 3, 3, 3)), ("decoder.conv_in.weight", (8, 3, 3, 3)),
                            ("encoder.mix.weight", (8, 3, 1, 1)), ("conv1.weight", (8, 3, 8, 8))):
            rows = [(name, shape)] + ([("fc.weight", (2, 2)), ("conv2.weight", (8, 8, 3, 3)), ("out.weight", (2, 2))] if name == "conv1.weight" else [])
            self.assertIsNone(policy_roles._jobs(tensors(rows))[0], name)

    def test_a_group_convolution_in_the_middle_proves_nothing(self):
        rows = [("encoder.a.weight", (8, 1, 7, 7)), ("encoder.b.weight", (8, 3, 3, 3))]
        self.assertEqual(policy_roles._jobs(tensors(rows)), [None, None])

    def test_onnx_and_torchscript_names(self):
        self.assertEqual(jobs("vision.onnx:onnx::MatMul_12", "policy.onnx:/actor/0.weight", "a.onnx:visionEncoder.w"), "-av")

    def found(self, *rows):
        return "".join(JOBS[j] for j in policy_roles._jobs(tensors(list(rows))))

    def test_an_action_name_does_not_cover_a_network_that_does_more(self):
        dit = ("action_head.model.blocks.0.weight", (8, 8))
        for extra in (("action_head.model.patch_embedding.weight", (8, 16, 1, 2, 2)),
                      ("action_head.vae.decoder.conv.weight", (8, 8, 3, 3)),
                      ("action_head.text_encoder.layers.0.weight", (8, 8)),
                      ("action_head.world_model.weight", (8, 8))):
            self.assertNotEqual(self.found(dit, extra, ("action_head.action_decoder.weight", (8, 8)))[0], "a", extra[0])
            self.assertEqual(self.found(dit, extra, ("action_head.action_decoder.weight", (8, 8)))[-1], "a", extra[0])
        for extra in (("action_head.vae.conv.weight", (8, 8, 3)),  # a VAE over actions
                      ("action_head.lang_proj.weight", (8, 8))):
            self.assertEqual(self.found(dit, extra)[0], "a", extra[0])

    def test_a_predictor_needs_the_look_of_a_jepa(self):
        eye = ("encoder.patch_embed.proj.weight", (8, 3, 16, 16))
        attention = ("predictor.blocks.0.attn.qkv.weight", (8, 8))
        self.assertEqual(self.found(eye, attention)[1], "w")
        self.assertEqual(self.found(("vit_predictor.blocks.0.attn.qkv.weight", (8, 8)), eye)[0], "w")
        self.assertEqual(self.found(("action_encoder.weight", (8, 8)), ("proprio_encoder.weight", (8, 8)), attention)[-1], "w")
        self.assertEqual(self.found(eye, ("predictor.0.weight", (8, 8)))[1], "-")  # an MLP
        self.assertEqual(self.found(("encoder.layers.0.self_attn.q.weight", (8, 8)), attention), "--")  # speech
        self.assertEqual(jobs("vit_predictor.a.weight", "policy.encoder.weight", "policy.predictor.weight"), "---")

    def test_vision_and_language_need_more_than_an_input_layer(self):
        self.assertEqual(jobs("lang_adaptor.0.weight", "img_adaptor.0.weight", "blocks.0.weight"), "---")
        self.assertEqual(jobs("condition_embedder.text_embedder.weight", "blocks.0.weight"), "--")
        self.assertEqual(jobs("text_model.layers.0.weight", "text_projection.weight"), "ll")

    def test_names_that_only_sound_like_a_job(self):
        self.assertEqual(jobs("motor_dynamics.net.weight", "latent_dynamics.weight", "dynamics.0.weight"), "-ww")
        self.assertEqual(jobs("visual_policy.mlp.weight", "dino_wm.layers.weight"), "--")
        self.assertEqual(self.found(("mic_encoder.conv1.weight", (8, 3, 7, 7))), "-")

    def test_a_list_of_classes_is_not_an_action(self):
        eye = ("backbone.conv1.weight", (8, 3, 7, 7))
        self.assertEqual(self.found(eye, ("action_head.fc.weight", (400, 8)))[1], "-")
        self.assertEqual(self.found(eye, ("action_head.fc.weight", (14, 8)))[1], "a")

        self.assertEqual(self.found(eye, ("fc_action.weight", (400, 8)))[1], "-")
        self.assertEqual(self.found(eye, ("classifiers.action.weight", (14, 8)))[1], "-")

    def test_pictures_an_action_head_predicts_are_not_vision_or_action(self):  # as in DUST
        rows = ("backbone.vision_model.a.weight", "action_head.model.image_dit_blocks.0.weight",
                "action_head.model.mmdit_blocks.0.ff_vision.weight", "action_head.model.mmdit_blocks.0.norm1_vision.weight",
                "action_head.model.mmdit_blocks.0.ff_action.weight", "action_head.model.action_dit_blocks.0.weight",
                "action_head.future_vision_encoder.weight", "action_head.future_vision_decoder.weight")
        self.assertEqual(jobs(*rows), "v---aa--")

    def test_word_embeddings_in_an_image_module_are_not_vision(self):  # as in Phi-3-V
        self.assertEqual(jobs("vision_embed_tokens.wte.weight", "vision_embed_tokens.img_processor.vision_model.a.weight"), "-v")

    def test_actions_that_steer_each_block_are_not_made_there(self):  # as in Matrix-Game
        self.assertEqual(jobs("text_encoder.a.weight", "blocks.0.action_model.mlp.weight", "action_embedder.weight"), "l--")
        self.assertEqual(jobs("heads.0.actor.weight"), "a")

    def test_what_a_network_is_given_is_not_its_job(self):
        self.assertEqual(jobs("action_conditioned_video_model.a.weight", "language_conditioned_policy.a.weight",
                              "text_conditional_unet.a.weight", "text_to_video.a.weight", "action_free_encoder.a.weight"), "-----")

    def test_an_act_expert_makes_actions(self):  # as in InternVLA-A1
        self.assertEqual(jobs("und_expert.a.weight", "act_expert.a.weight"), "-a")

    def test_action_outputs_show_that_something_acts(self):
        self.assertEqual(jobs("action_in_proj.weight", "action_out_proj.weight", "state_proj.weight"), "aa-")

    def test_many_and_hostile_names(self):
        many = [(f"model.layers.{i}.mlp.weight", (2, 2)) for i in range(100_000)]
        start = time.perf_counter()
        policy_roles._jobs(tensors(many))
        policy_roles._jobs(tensors([("a." * 1_000_000 + "w", (2, 2)), ("_" * 2_000_000 + ".w", (2, 2)),
                                    ("aA" * 1_000_000 + ".w", (2, 2)), (".".join(["x" * 10_000] * 60), (2, 2))]))
        self.assertLess(time.perf_counter() - start, 30)


class Description(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def describe(self, weights):
        return policy_info.describe(save(self.folder, weights))

    def roles(self, policy):
        return [(r["role"], r["parameters"], r["from"]) for r in policy.get("roles", [])]

    def label(self, policy, labels):
        return policy_roles.apply_labels(policy, {"labels": labels, "other": 1}, "info.yaml")

    def test_roles_add_up_and_pass_the_check(self):
        policy = self.describe({"vision_tower.a.weight": (4, 4), "language_model.a.weight": (2, 4), "head.weight": (3, 4)})
        self.assertEqual(self.roles(policy), [("vision", 16, "file"), ("language", 8, "file"), ("unlabelled", 12, "file")])
        self.assertEqual(policy["facts"]["parameters"]["value"], 36)
        self.assertIsNone(policy_info.policy_problem(json.loads(json.dumps(policy))))

    def test_no_roles_when_there_is_nothing_to_say(self):
        self.assertNotIn("roles", self.describe({"net.a.weight": (4, 4)}))
        self.assertNotIn("roles", self.describe({"actor.0.weight": (4, 4), "critic.0.weight": (4, 4)}))
        self.assertNotIn("roles", self.describe({"vision_tower.q.lora_A.weight": (2, 4), "vision_tower.q.lora_B.weight": (4, 2)}))

    def test_shared_weights_count_once(self):
        def counted(*names):
            return policy_roles._count([Tensor(n, "float32", (4, 4), shared=1) for n in names], {})

        self.assertEqual(counted("language_model.embed.weight", "lm_head.weight"), [{"role": "language", "parameters": 16, "from": "file"}])
        self.assertEqual(counted("language_model.a.weight", "vision_tower.a.weight")[0]["role"], "unlabelled")

    def test_a_person_labels_the_rest(self):
        policy = self.describe({"model.transformer.0.weight": (4, 4), "model.vision_tower.weight": (2, 4), "model.norm.weight": (8,)})
        labelled, rest = self.label(policy, {"model.transformer": "action"})
        self.assertEqual(rest, {"other": 1})
        self.assertEqual(self.roles(labelled), [("vision", 8, "file"), ("action", 16, "you"), ("unlabelled", 8, "file")])
        self.assertIsNone(policy_info.policy_problem(labelled))
        # Part names, as the page shows them, work too, and a person can correct the file.
        again, _ = self.label(labelled, {"vision_tower": "World prediction", "transformer": "action"})
        self.assertEqual(self.roles(again)[0], ("world", 8, "you"))
        self.assertEqual(sum(r["parameters"] for r in again["roles"]), 32)

    def test_a_person_can_label_a_model_without_roles(self):
        policy = self.describe({"actor.0.weight": (4, 4), "critic.0.weight": (4, 4)})
        labelled, _ = self.label(policy, {"critic": "unlabelled", "actor": "action"})
        self.assertEqual(self.roles(labelled), [("action", 16, "you"), ("unlabelled", 16, "you")])

    def test_labels_from_an_info_file(self):
        with tempfile.TemporaryDirectory() as folder:
            info = Path(folder) / "info.json"
            info.write_text(json.dumps({"labels": {"model.transformer": "action"}, "training_time": "6 hours"}))
            policy = self.describe({"model.transformer.0.weight": (4, 4), "model.vision_tower.weight": (2, 4)})
            got = policy_info.with_info(policy, info)
        self.assertEqual(self.roles(got), [("vision", 8, "file"), ("action", 16, "you")])
        self.assertEqual(got["facts"]["training_time"]["from"], "you")
        self.assertNotIn("labels", got["facts"])

    def test_bad_labels(self):
        policy = self.describe({"a.x.weight": (4, 4), "b.x.weight": (4, 4)})
        for labels, message in (({"c": "action"}, "no part or module named 'c'"), ({"a": "seeing"}, "isn't a job"),
                                (["a"], "name: job")):
            with self.assertRaisesRegex(ValueError, message):
                self.label(policy, labels)
        with self.assertRaisesRegex(ValueError, "can't be labelled"):
            self.label(dict(policy), {"a": "action"})

    def test_bad_roles_are_refused(self):
        policy = self.describe({"vision_tower.a.weight": (4, 4)})
        good = policy["roles"][0]
        for bad in ([], [good, good], [{**good, "parameters": 15}], [{**good, "role": "sight"}],
                    [{**good, "from": "config"}], [{**good, "parameters": True}], {"vision": 16}):
            self.assertEqual(policy_info.policy_problem({**policy, "roles": bad}), "its roles are not valid", bad)


if __name__ == "__main__":
    unittest.main()
