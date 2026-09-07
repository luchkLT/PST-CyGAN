import torch.nn as nn
import torch.nn.functional as F
import torch
class SPADE(nn.Module):
    def __init__(self, norm_nc, mask_nc=1):
        super().__init__()
        self.norm = nn.InstanceNorm2d(norm_nc, affine=False)
        # 简化 MLP 层数，从两层 Conv2d 减少到一层
        self.mlp = nn.Sequential(
            nn.Conv2d(mask_nc, norm_nc * 2, 1)  # 直接输出 γ 和 β 参数
        )
        # 移除 channel_att，因为它增加了额外的计算复杂度

    def forward(self, x, mask):
        # x: 输入特征图 [B, C, H, W]
        # mask: 前列腺Mask [B, 1, H, W]
        normalized = self.norm(x)
        mask = F.interpolate(mask, size=x.shape[2:], mode='nearest')  # 调整mask尺寸
        gamma_beta = self.mlp(mask)
        gamma, beta = gamma_beta.chunk(2, dim=1)
        return gamma * normalized + beta
# class PyramidSPADEResBlock(nn.Module):
#     def __init__(self, in_features, mask_nc):
#         super().__init__()
#         self.spade1 = SPADE(in_features, mask_nc)
#         # 减少通道数
#         self.conv1 = nn.Conv2d(in_features, in_features//4, 3, stride=2, padding=1)
#         self.spade2 = SPADE(in_features//4, mask_nc)
#         # 添加 output_padding=1 以修复奇数尺寸问题
#         self.conv2 = nn.ConvTranspose2d(in_features//4, in_features, 3, stride=2, padding=1, output_padding=1)
#         self.shortcut = nn.Conv2d(in_features, in_features, 1)
#
#     def forward(self, x, mask):
#         out = F.relu(self.spade1(x, mask))
#         out = self.conv1(out)
#         out = F.relu(self.spade2(out, mask))
#         out = self.conv2(out)
#         return self.shortcut(x) + out
class PyramidSPADEResBlock(nn.Module):
    def __init__(self, in_features, mask_nc):
        super().__init__()
        self.in_features = in_features

        # 第一层SPADE + 下采样（1/2尺度）
        self.spade1 = SPADE(in_features, mask_nc)
        self.conv1 = nn.Conv2d(in_features, in_features // 2, 3, stride=2, padding=1)

        # 第二层SPADE + 下采样（1/4尺度）
        self.spade2 = SPADE(in_features // 2, mask_nc)
        self.conv2 = nn.Conv2d(in_features // 2, in_features // 4, 3, stride=2, padding=1)

        # 第三层SPADE（1/4尺度）
        self.spade3 = SPADE(in_features // 4, mask_nc)
        self.conv3 = nn.Conv2d(in_features // 4, in_features // 4, 3, padding=1)

        # 上采样路径（1/4 -> 1/2尺度）
        self.up_conv1 = nn.ConvTranspose2d(in_features // 4, in_features // 2, 3, stride=2, padding=1, output_padding=1)
        self.spade_up1 = SPADE(in_features // 2, mask_nc)

        # 上采样路径（1/2 -> 原始尺度）
        self.up_conv2 = nn.ConvTranspose2d(in_features // 2, in_features, 3, stride=2, padding=1, output_padding=1)
        self.spade_up2 = SPADE(in_features, mask_nc)

        # 横向连接（1/2尺度）
        self.lateral_conv1 = nn.Conv2d(in_features // 2, in_features // 2, 1)

        # 横向连接（原始尺度）
        self.lateral_conv2 = nn.Conv2d(in_features, in_features, 1)

        # 输出融合
        self.final_conv = nn.Conv2d(in_features, in_features, 1)

    def forward(self, x, mask):
        # 原始尺度输入
        x_orig = x

        # ------ 下采样路径 ------
        # 1/2尺度
        x_half = F.relu(self.spade1(x, mask))
        x_half = self.conv1(x_half)

        # 1/4尺度
        x_quarter = F.relu(self.spade2(x_half, mask))
        x_quarter = self.conv2(x_quarter)

        # ------ 最底层处理 ------
        x_quarter = F.relu(self.spade3(x_quarter, mask))
        x_quarter = self.conv3(x_quarter)

        # ------ 上采样路径 ------
        # 1/4 -> 1/2尺度
        x_up_half = self.up_conv1(x_quarter)
        x_up_half = self.spade_up1(x_up_half + self.lateral_conv1(x_half), mask)  # 横向连接

        # 1/2 -> 原始尺度
        x_up_orig = self.up_conv2(x_up_half)
        x_up_orig = self.spade_up2(x_up_orig + self.lateral_conv2(x_orig), mask)  # 横向连接

        # 残差连接
        out = self.final_conv(x_up_orig) + x_orig

        return out
# class TransformerBlock(nn.Module):
#     def __init__(self, dim, heads=4):
#         super().__init__()
#         self.pos_embed = nn.Parameter(torch.randn(1, dim, 64, 64))  # 假设最大特征图尺寸为64x64
#         self.attn = nn.MultiheadAttention(dim, heads)
#         self.norm = nn.LayerNorm(dim)
#
#     def forward(self, x, mask=None):  # 兼容无mask情况
#         if mask is not None:
#             mask = F.interpolate(mask, size=x.shape[2:], mode='nearest')
#             x = x + self.mask_mlp(mask)  # 可选：将mask信息注入
#         B, C, H, W = x.shape
#         x = x + F.interpolate(self.pos_embed, size=(H, W), mode='bilinear')  # 动态调整位置编码尺寸
#         x = x.flatten(2).permute(2, 0, 1)
#         x = self.norm(x)
#         x, _ = self.attn(x, x, x)
#         x = x.permute(1, 2, 0).view(B, C, H, W)
#         return x
class TransformerBlock(nn.Module):
    def __init__(self, dim, heads=2):  # 减少头的数量
        super().__init__()
        self.pos_embed = nn.Parameter(torch.randn(1, dim, 64, 64))  # 假设最大特征图尺寸为64x64
        self.attn = nn.MultiheadAttention(dim, heads)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, mask=None):  # 兼容无mask情况
        B, C, H, W = x.shape
        # 动态调整位置编码尺寸
        pos_embed = F.interpolate(self.pos_embed, size=(H, W), mode='bilinear')
        x = x + pos_embed
        x = x.flatten(2).permute(2, 0, 1)
        x = self.norm(x)
        x, _ = self.attn(x, x, x)
        x = x.permute(1, 2, 0).view(B, C, H, W)
        return x

class Generator(nn.Module):
    def __init__(self, input_nc, output_nc, mask_nc=1, n_residual_blocks=4):
        super().__init__()
        # 初始层
        self.init_conv = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_nc, 64, 7),
            nn.InstanceNorm2d(64),
            nn.ReLU(inplace=True)
        )

        # 下采样层
        self.down1 = nn.Sequential(
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.InstanceNorm2d(128),
            nn.ReLU(inplace=True)
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.InstanceNorm2d(256),
            nn.ReLU(inplace=True)
        )
        self.res_blocks = nn.ModuleList([PyramidSPADEResBlock(256, mask_nc) for _ in range(n_residual_blocks - 1)] +
                                        [TransformerBlock(256)])  # 最后一个块替换为Transformer

        # 上采样层
        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 3, stride=2, padding=1, output_padding=1),
            nn.InstanceNorm2d(128),
            nn.ReLU(inplace=True)
        )
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1),
            nn.InstanceNorm2d(64),
            nn.ReLU(inplace=True)
        )

        # 输出层
        self.out = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(64, output_nc, 7),
            nn.Tanh()
        )

    def forward(self, x, mask):
        # x = torch.cat([x, mask], dim=1)  # 拼接输入和mask
        x = self.init_conv(x)
        x = self.down1(x)
        x = self.down2(x)
        for block in self.res_blocks:
            if isinstance(block, TransformerBlock):
                x = block(x)  # Transformer不接收mask
            else:
                x = block(x, mask)
        x = self.up1(x)
        x = self.up2(x)
        return self.out(x)

class Discriminator(nn.Module):
    def __init__(self, input_nc):
        super(Discriminator, self).__init__()

        # A bunch of convolutions one after another
        model = [   nn.Conv2d(input_nc, 64, 4, stride=2, padding=1),
                    nn.LeakyReLU(0.2, inplace=True) ]

        model += [  nn.Conv2d(64, 128, 4, stride=2, padding=1),
                    nn.InstanceNorm2d(128),
                    nn.LeakyReLU(0.2, inplace=True) ]

        model += [  nn.Conv2d(128, 256, 4, stride=2, padding=1),
                    nn.InstanceNorm2d(256),
                    nn.LeakyReLU(0.2, inplace=True) ]

        model += [  nn.Conv2d(256, 512, 4, padding=1),
                    nn.InstanceNorm2d(512),
                    nn.LeakyReLU(0.2, inplace=True) ]

        # FCN classification layer
        model += [nn.Conv2d(512, 1, 4, padding=1)]

        self.model = nn.Sequential(*model)

    def forward(self, x):
        x =  self.model(x)
        # Average pooling and flatten
        return F.avg_pool2d(x, x.size()[2:]).view(x.size()[0], -1)