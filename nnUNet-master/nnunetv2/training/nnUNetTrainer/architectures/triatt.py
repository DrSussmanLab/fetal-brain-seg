import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# ----------------------------
# Attention & SE / ECA modules
# ----------------------------

class ECA(nn.Module):
    def __init__(self, channels, k_size=3):
        super().__init__()
        self.avg = nn.AdaptiveAvgPool3d(1)
        self.conv = nn.Conv1d(1,1,kernel_size=k_size,padding=k_size//2,bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.avg(x)                  # B,C,1,1,1
        y = y.squeeze(-1).squeeze(-1).transpose(-1,-2)  # B,C,1 → B,1,C
        y = self.conv(y)
        y = y.transpose(-1,-2).unsqueeze(-1).unsqueeze(-1)
        y = self.sigmoid(y)
        return x * y

class SEBlock(nn.Module):
    def __init__(self, channels, ratio=8):
        super().__init__()
        self.fc1 = nn.Linear(channels, channels//ratio)
        self.fc2 = nn.Linear(channels//ratio, channels)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b,c,d,h,w = x.shape
        y = x.mean(dim=[2,3,4])           # Global Avg Pool
        y = F.relu(self.fc1(y))
        y = self.sigmoid(self.fc2(y))
        y = y.view(b,c,1,1,1)
        return x * y

class CBAM(nn.Module):
    def __init__(self, channels, ratio=8):
        super().__init__()
        self.shared_mlp = nn.Sequential(
            nn.Conv3d(channels, channels//ratio, 1),
            nn.ReLU(),
            nn.Conv3d(channels//ratio, channels, 1)
        )
        self.sigmoid = nn.Sigmoid()
        self.conv_spatial = nn.Conv3d(2,1,7,padding=3,bias=False)

    def forward(self, x):
        # Channel attention
        avg_pool = x.mean(dim=[2,3,4], keepdim=True)
        max_pool,_ = x.max(dim=[2,3,4], keepdim=True)
        avg_out = self.shared_mlp(avg_pool)
        max_out = self.shared_mlp(max_pool)
        scale = self.sigmoid(avg_out + max_out)
        x = x * scale
        # Spatial attention
        avg_c = x.mean(dim=1, keepdim=True)
        max_c,_ = x.max(dim=1, keepdim=True)
        spatial = torch.cat([avg_c, max_c], dim=1)
        spatial = self.sigmoid(self.conv_spatial(spatial))
        x = x * spatial
        return x

# ----------------------------
# Residual Encoder Block
# ----------------------------

class EncoderBlock(nn.Module):
    def __init__(self, in_ch, out_ch,  stride):
        super().__init__()
        self.conv = nn.Conv3d(in_ch,out_ch,3,padding=1)
        self.gn = nn.InstanceNorm3d(out_ch)
        self.relu = nn.ReLU()
        self.res = nn.Conv3d(in_ch,out_ch,1)
        # if attention=='eca':
        self.attn = ECA(out_ch)
        # elif attention=='se':
        #     self.attn = SEBlock(out_ch)
        # elif attention=='cbam':
        #     self.attn = CBAM(out_ch)
        # else:
        #     self.attn = nn.Identity()
        self.down = nn.Conv3d(out_ch, out_ch, 3, stride=tuple(stride), padding=1)

    def forward(self, x):
        y = self.relu(self.gn(self.conv(x)))
        y = y + self.res(x)  # residual
        y = self.attn(y)
        p = self.down(y)     # stride=2 downsample
        return y, p  # y=skip, p=pooled

# ----------------------------
# ASPP bottleneck
# ----------------------------

class ASPP(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch,out_ch,1)
        self.conv3_r6 = nn.Conv3d(in_ch,out_ch,3,padding=6,dilation=6)
        self.conv3_r12 = nn.Conv3d(in_ch,out_ch,3,padding=12,dilation=12)
        self.conv3_r18 = nn.Conv3d(in_ch,out_ch,3,padding=18,dilation=18)
        self.global_avg = nn.AdaptiveAvgPool3d(1)
        self.conv_global = nn.Conv3d(in_ch,out_ch,1)
        self.gn = nn.GroupNorm(16,out_ch)
        self.relu = nn.ReLU()
        self.out = nn.Conv3d(out_ch*5,out_ch,1)
        self.out_gn = nn.GroupNorm(16,out_ch)

    def forward(self, x):
        x1 = self.relu(self.gn(self.conv1(x)))
        x2 = self.relu(self.gn(self.conv3_r6(x)))
        x3 = self.relu(self.gn(self.conv3_r12(x)))
        x4 = self.relu(self.gn(self.conv3_r18(x)))
        xg = self.global_avg(x)
        xg = F.interpolate(self.relu(self.gn(self.conv_global(xg))), size=x.shape[2:], mode='trilinear', align_corners=False)
        x = torch.cat([x1,x2,x3,x4,xg], dim=1)
        x = self.relu(self.out_gn(self.out(x)))
        return x



# ----------------------------
# Attention Gate
# ----------------------------

class AttentionGate(nn.Module):
    def __init__(self, in_ch, gating_ch, inter_ch):
        super().__init__()
        self.theta = nn.Conv3d(in_ch, inter_ch, 1)
        self.phi = nn.Conv3d(gating_ch, inter_ch,1)
        self.psi = nn.Conv3d(inter_ch,1,1)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, g):
        # Resize gating signal to match x spatial dims BEFORE processing
        if g.shape[2:] != x.shape[2:]:
            g = F.interpolate(g, size=x.shape[2:], mode='trilinear')
        
        theta_x = self.theta(x)
        phi_g = self.phi(g)
        f = self.relu(theta_x + phi_g)
        psi = self.sigmoid(self.psi(f))
        return x * psi 

# ----------------------------
# Decoder Block
# ----------------------------

class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, stride):
        super().__init__()
        self.up = nn.ConvTranspose3d(in_ch, out_ch, kernel_size=tuple(stride), stride=tuple(stride))
        self.attn = AttentionGate(skip_ch,out_ch,out_ch)
        self.conv1 = nn.Conv3d(out_ch+skip_ch,out_ch,3,padding=1)
        self.gn1 = nn.InstanceNorm3d(out_ch)
        self.conv2 = nn.Conv3d(out_ch,out_ch,3,padding=1)
        self.gn2 = nn.InstanceNorm3d(out_ch)
        self.relu = nn.ReLU()

    def forward(self, x, skip):
        x = self.up(x)  # stride=2 upsample
        
        # Resize gating signal (g=x) to skip size for attention
        skip = self.attn(skip, x)  
        
        # FORCE exact spatial match to patch plan
        target_size = skip.shape[2:]  # skip should match plan exactly
        # x = F.interpolate(x, size=target_size, mode='trilinear', align_corners=False)
        
        x = torch.cat([x, skip], dim=1)
        x = self.relu(self.gn1(self.conv1(x)))
        x = self.relu(self.gn2(self.conv2(x)))
        return x

# ----------------------------
# Full Deep-Supervision Attention U-Net
# ----------------------------

class AttentionUNetDeepSupervision(nn.Module):
    def __init__(self, in_ch, num_classes, strides):
        super().__init__()
        print(f"Network created: in_ch={in_ch}, num_classes={num_classes}")
        self.strides = strides
        # Encoder
        self.e1 = EncoderBlock(in_ch, 32, stride=strides[1])
        self.e2 = EncoderBlock(32, 64, stride=strides[2])
        self.e3 = EncoderBlock(64, 128, stride=strides[3])
        self.e4 = EncoderBlock(128, 256, stride=strides[4])
        # Bottleneck
        self.bottleneck = ASPP(256,512)
        self.se = SEBlock(512)
        # Decoder
        self.d1 = DecoderBlock(512, 256, 256, stride=strides[4])
        self.d2 = DecoderBlock(256, 128, 128, stride=strides[3])
        self.d3 = DecoderBlock(128, 64, 64, stride=strides[2])
        self.d4 = DecoderBlock(64, 32, 32, stride=strides[1])

        self.decoder = nn.Module()
        self.decoder.deep_supervision = True
        # Outputs (deep supervision)
        self.out32 = nn.Conv3d(256,num_classes,1)
        self.out64 = nn.Conv3d(128,num_classes,1)
        self.out128 = nn.Conv3d(64,num_classes,1)
        self.outfull = nn.Conv3d(32,num_classes,1)

    def forward(self,x):
        s1,p1 = self.e1(x)
        s2,p2 = self.e2(p1)
        s3,p3 = self.e3(p2)
        s4,p4 = self.e4(p3)

        b = self.se(self.bottleneck(p4))

        d1 = self.d1(b,s4)
        d2 = self.d2(d1,s3)
        d3 = self.d3(d2,s2)
        d4 = self.d4(d3,s1)

        o32 = self.out32(d1)
        o64 = self.out64(d2)
        o128 = self.out128(d3)
        ofull = self.outfull(d4)
        return ofull, o128, o64, o32

        # if self.training:
        #     return ofull, o128, o64, o32
        # return ofull

