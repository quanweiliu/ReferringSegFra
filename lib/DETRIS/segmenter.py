import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from .clip import build_model
from .layers import Neck, Decoder, Projector
from .fusion import Fusion
from .dinov2.models.vision_transformer import vit_base,vit_large

class DETRIS(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        # Text Encoder

        clip_model = torch.jit.load(cfg.clip_pretrain,
                                    map_location="cpu").eval()
        clip_state = clip_model.state_dict()
        if "visual.proj" not in clip_state or tuple(clip_state["visual.conv1.weight"].shape) != (768, 3, 16, 16):
            raise ValueError("DETRIS requires CLIP ViT-B-16.pt weights for its text encoder")
        # Only CLIP's text encoder survives build_model (the visual encoder is
        # deleted). Its position grid need not follow DINOv2's input resolution.
        self.txt_backbone = build_model(clip_state, cfg.word_len, -1, cfg.txtual_adapter_layer,cfg.txt_adapter_dim).float()
        self.fusion = Fusion(d_model=cfg.ladder_dim, nhead=cfg.nhead,dino_layers=cfg.dino_layers, output_dinov2=cfg.output_dinov2)
    
       # Fix Backbone
        for param_name, param in self.txt_backbone.named_parameters():
            if 'adapter' not in param_name : 
                param.requires_grad = False       
   

        state_dict = torch.load(cfg.dino_pretrain, map_location="cpu", weights_only=True)
        if "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        elif "model" in state_dict:
            state_dict = state_dict["model"]
        state_dict = {key.removeprefix("module."): value for key, value in state_dict.items()}
        width = 768 if cfg.dino_name == "dino-base" else 1024
        if tuple(state_dict["patch_embed.proj.weight"].shape) != (width, 3, 14, 14):
            raise ValueError(f"DINOv2 checkpoint does not match {cfg.dino_name}")
        if tuple(state_dict["register_tokens"].shape) != (1, 4, width):
            raise ValueError("DETRIS requires DINOv2 weights with four register tokens")
        if cfg.dino_name=='dino-base':
            self.dinov2 = vit_base(
                patch_size=14,
                num_register_tokens=4,
                img_size=526,
                init_values=1.0,
                block_chunks=0,
                add_adapter_layer=cfg.visual_adapter_layer,
                visual_adapter_dim=cfg.visual_adapter_dim,                
            )
        else:
            self.dinov2=vit_large(
                patch_size=14,
                num_register_tokens=4,
                img_size=526,
                init_values=1.0,
                block_chunks=0,
                add_adapter_layer=cfg.visual_adapter_layer,
                visual_adapter_dim=cfg.visual_adapter_dim,                
            )
        loaded = self.dinov2.load_state_dict(state_dict, strict=False)
        missing = [key for key in loaded.missing_keys if ".adapter." not in key]
        if missing or loaded.unexpected_keys:
            raise ValueError(f"Incomplete DINOv2 weights: missing={missing}, unexpected={loaded.unexpected_keys}")

        for param_name, param in self.dinov2.named_parameters():
            if 'adapter' not in param_name:
                param.requires_grad = False
        
        # Multi-Modal Decoder
        self.neck = Neck(in_channels=cfg.fpn_in, out_channels=cfg.fpn_out, stride=cfg.stride)
        self.decoder = Decoder(num_layers=cfg.num_layers,
                                          d_model=cfg.vis_dim,
                                          nhead=cfg.num_head,
                                          dim_ffn=cfg.dim_ffn,
                                          dropout=cfg.dropout,
                                          return_intermediate=cfg.intermediate)

        # Projector
        self.proj = Projector(cfg.word_dim, cfg.vis_dim // 2, 3)


    def forward_logits(self, img, word):
        '''
            img: b, 3, h, w
            word: b, words
            word_mask: b, words
            mask: b, 1, h, w
        '''
        # padding mask used in decoder
        pad_mask = torch.zeros_like(word).masked_fill_(word == 0, 1).bool()

        # vis: C3 / C4 / C5
        # word: b, length, 1024
        # state: b, 1024

        vis, word, state= self.fusion(img, word, self.txt_backbone, self.dinov2)

        # b, 512, 26, 26 (C4)
        fq = self.neck(vis, state)
        b, c, h, w = fq.size()
        fq = self.decoder(fq, word, pad_mask)
        fq = fq.reshape(b, c, h, w)

        # b, 1, 104, 104
        pred = self.proj(fq, state)

        return pred

    def forward(self, img, word, mask=None):
        pred = self.forward_logits(img, word)
        if self.training:
            if mask is None:
                raise ValueError("The original DETRIS training interface requires a mask")
            if pred.shape[-2:] != mask.shape[-2:]:
                mask = F.interpolate(mask, pred.shape[-2:], mode="nearest").detach()
            loss = F.binary_cross_entropy_with_logits(pred, mask)
            return pred.detach(), mask, loss
        return pred.detach()
