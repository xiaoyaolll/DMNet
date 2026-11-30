

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from thop import clever_format, profile
from torch.nn.parameter import Parameter

SRM_npy1 = np.load('model/kernels/SRM3_3.npy')
SRM_npy2 = np.load('model/kernels/SRM5_5.npy')



class pre_Layer_3_3(nn.Module):
    def __init__(self, stride=1, padding=1):
        super(pre_Layer_3_3, self).__init__()
        self.weight = Parameter(torch.Tensor(25, 1, 3, 3), requires_grad=False)
        self.bias = Parameter(torch.Tensor(25), requires_grad=False)
        self.stride = (stride, stride)
        self.padding = (padding, padding)
        self.reset_parameters()

    def reset_parameters(self):
        self.weight.data.numpy()[:] = SRM_npy1
        self.bias.data.zero_()

    def forward(self, input):
        return F.conv2d(input, self.weight, self.bias, self.stride, self.padding)


class pre_Layer_5_5(nn.Module):
    def __init__(self, stride=1, padding=2):
        super(pre_Layer_5_5, self).__init__()
        self.weight = Parameter(torch.Tensor(5, 1, 5, 5), requires_grad=False)
        self.bias = Parameter(torch.Tensor(5), requires_grad=False)
        self.stride = (stride, stride)
        self.padding = (padding, padding)
        self.reset_parameters()

    def reset_parameters(self):
        self.weight.data.numpy()[:] = SRM_npy2
        self.bias.data.zero_()

    def forward(self, input):
        return F.conv2d(input, self.weight, self.bias, self.stride, self.padding)


class SRM_conv2d(nn.Module):

    def __init__(self):
        super(SRM_conv2d, self).__init__()
        self.conv1 = pre_Layer_3_3()
        self.conv2 = pre_Layer_5_5()
        self.bn = nn.BatchNorm2d(30)
        self.tlu = nn.Hardtanh(-1, 1, inplace=True)

    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.conv2(x)
        x3 = torch.cat((x1, x2), 1)
        return self.tlu(self.bn(x3))


class SRM_TA_Block(nn.Module):

    def __init__(self, in_channels=1, srm_channels=30, kernel_size=7):
        super().__init__()
        self.srm = SRM_conv2d()  
        self.post = nn.Sequential(
            nn.Conv2d(srm_channels, srm_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(srm_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x = self.srm(x)
        x = self.post(x)
        return x


class BasicConv(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1, groups=1, relu=True,
                 bn=True, bias=False):
        super(BasicConv, self).__init__()
        self.out_channels = out_planes
        self.conv = nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride, padding=padding,
                              dilation=dilation, groups=groups, bias=bias)
        self.bn = nn.BatchNorm2d(out_planes, eps=1e-5, momentum=0.01, affine=True) if bn else None
        self.relu = nn.ReLU() if relu else None

    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu is not None:
            x = self.relu(x)
        return x



class ZPool(nn.Module):
    def forward(self, x):
        return torch.cat((torch.max(x, 1)[0].unsqueeze(1), torch.mean(x, 1).unsqueeze(1)), dim=1)



class AttentionGate(nn.Module):
    def __init__(self):
        super(AttentionGate, self).__init__()
        self.kernel_size = 7

        self.compress = ZPool()

        self.spatial = BasicConv(2, 1, self.kernel_size, stride=1, padding=(self.kernel_size - 1) // 2, relu=False)

    def forward(self, x):

        x_compress = self.compress(x)


        x_out = self.spatial(x_compress)


        scale = torch.sigmoid(x_out)
        return scale


class TripletAttention(nn.Module):
    def __init__(self, no_spatial=False):
        super(TripletAttention, self).__init__()
        self.cw = AttentionGate()
        self.hc = AttentionGate()
        self.no_spatial = no_spatial
        if not no_spatial:
            self.hw = AttentionGate()

    def forward(self, x):

        x_out = self.hw(x) if not self.no_spatial else 0


        x_perm1 = x.permute(0, 3, 2, 1).contiguous()
        x_out1 = self.cw(x_perm1)
        x_out1 = x_out1.permute(0, 3, 2, 1).contiguous()  


        x_perm2 = x.permute(0, 2, 1, 3).contiguous()
        x_out2 = self.hc(x_perm2)
        x_out2 = x_out2.permute(0, 2, 1, 3).contiguous() 


        if not self.no_spatial:
            x = x * (1 / 3) * (x_out + x_out1 + x_out2)
        else:
            x = x * (1 / 2) * (x_out1 + x_out2)

        return x



class DFEM_Simple(nn.Module):
    def __init__(self, input_channels, reduction_N=16):
        super().__init__()
        mid_ch = 2 * reduction_N

        self.proj = nn.Sequential(

            nn.Conv2d(input_channels, mid_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),

            nn.Conv2d(mid_ch, mid_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
        )

        self.attn = TripletAttention()  

    def forward(self, x):
        x = self.proj(x)
        x = self.attn(x)
        return x




class BaseDWBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.dw = nn.Conv2d(in_channels, in_channels, 3, stride, 1,
                            groups=in_channels, bias=False)
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.pw = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.dw(x)))
        out = self.bn2(self.pw(out))
        out += self.shortcut(x)
        return self.relu(out)



class DynamicModulationDepthwiseBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1,
                 padding=1, reduction_ratio=8):
        super().__init__()
        self.param_generator = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // reduction_ratio, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction_ratio, in_channels // reduction_ratio, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction_ratio, in_channels * 2, 1, bias=False),
            nn.Sigmoid()
        )

        self.dw = nn.Conv2d(in_channels, in_channels, kernel_size, stride,
                            padding, groups=in_channels, bias=False)
        self.pw = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.shortcut = nn.Identity()

        self.shortcut = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        b, c = x.size(0), x.size(1)
        params = self.param_generator(x)
        dw_out = self.dw(x)
        scale = params[:, :c, :, :]
        bias = params[:, c:, :, :]
        modulated = dw_out * scale + bias
        out = self.relu(self.bn(self.pw(modulated)))
        return out + self.shortcut(x)



class WNet(nn.Module):
    def __init__(self, num_classes=2, tbfe_reduction=16):
        super().__init__()


        self.residual_enhancement = SRM_TA_Block()


        self.dfem = DFEM_Simple(30, reduction_N=tbfe_reduction)


        self.skip_conv = nn.Sequential(
            nn.Conv2d(30, 2 * tbfe_reduction, 1, bias=False),
            nn.BatchNorm2d(2 * tbfe_reduction)
        )


        self.fusion = nn.Sequential(
            nn.Conv2d(4 * tbfe_reduction, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )


        self.features = nn.Sequential(
            BaseDWBlock(64, 64),
            BaseDWBlock(64, 64),
            nn.MaxPool2d(2, 2),

            DynamicModulationDepthwiseBlock(64, 96, reduction_ratio=8),


            nn.MaxPool2d(2, 2),

            DynamicModulationDepthwiseBlock(96, 128, reduction_ratio=8),

            TripletAttention(),
            nn.MaxPool2d(2, 2),

            BaseDWBlock(128, 256),
            nn.AdaptiveAvgPool2d(1)
        )


        self.classifier = nn.Sequential(
            nn.Linear(256, num_classes)
        )

    def forward(self, x):

        srm_out = self.residual_enhancement(x)            
        dfem_out = self.dfem(srm_out)                     
        skip_out = self.skip_conv(srm_out)                
        combined = torch.cat([dfem_out, skip_out], dim=1) 
        fused = self.fusion(combined)                    
        feats = self.features(fused)
        feats = feats.view(feats.size(0), -1)
        return self.classifier(feats)



if __name__ == "__main__":
    model = WNet()
    model.eval()

    inp = torch.randn(1, 1, 256, 256)

    try:
        flops, params = profile(model, inputs=(inp,), verbose=False)
        flops, params = clever_format([flops, params], "%.4f")
        print(f"FLOPs: {flops}, Params: {params}")
    except Exception as e:
        print("thop profile failed:", e)


    out = model(inp)
    print(f"Output shape: {out.shape}")
    print(f"Output range: [{out.min().item():.4f}, {out.max().item():.4f}]")
