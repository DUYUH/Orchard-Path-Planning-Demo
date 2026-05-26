import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

# 设置中文字体
plt.rcParams["font.family"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题

# ========== 在 import 部分后添加 ==========

def build_mask(lengths, T_max, device):
    """构造有效段mask: lengths=[B,], 返回[B,T]"""
    return (torch.arange(T_max, device=device).unsqueeze(0) < lengths.unsqueeze(1))

def sample_local_density(map_feats, seg_xy_norm, win=21, thresh=0.5):
    """
    基于段坐标采样局部障碍密度（替代固定切块）
    Args:
        map_feats: [B,1,H,W] 障碍物概率图
        seg_xy_norm: [B,T,2] 段中心归一化坐标[-1,1]
    Returns:
        density: [B,T] 每段局部窗口障碍占比
    """
    B, _, H, W = map_feats.shape
    B2, T, _ = seg_xy_norm.shape
    assert B == B2

    # 构建局部窗口网格
    lin = torch.linspace(-1, 1, steps=win, device=map_feats.device)
    gy, gx = torch.meshgrid(lin, lin, indexing='ij')
    local_grid = torch.stack([gx, gy], dim=-1)  # [win,win,2]

    # 平移到各段中心
    grid = seg_xy_norm.unsqueeze(2).unsqueeze(2) + local_grid  # [B,T,win,win,2]
    grid = grid.view(B*T, win, win, 2)

    # 批量采样
    feats_bt = map_feats.repeat_interleave(T, 0)  # [B*T,1,H,W]
    patch = torch.nn.functional.grid_sample(
        feats_bt, grid, mode='bilinear', align_corners=True
    )  # [B*T,1,win,win]

    density = (patch > thresh).float().mean(dim=[1,2,3]).view(B, T)
    return density

def preprocess_map(map_data):
    """将二维地图转换为特征提取器输入格式（3通道）"""
    map_tensor = torch.from_numpy(map_data).float()
    map_tensor = map_tensor.unsqueeze(0).unsqueeze(0)  # 增加批次和通道维度 [1, 1, H, W]
    map_tensor = map_tensor.repeat(1, 3, 1, 1)  # 复制为3通道
    return map_tensor

def preprocess_points(points_list):
    """将路径点列表转换为张量（添加批次维度）"""
    points = np.array(points_list)
    points_tensor = torch.from_numpy(points).float()
    points_tensor = points_tensor.unsqueeze(0)  # 形状 [1, N, 2]
    return points_tensor

def preprocess_direction_vectors(direction_vectors):
    """将方向向量列表转换为张量（添加批次维度）"""
    vectors = np.array(direction_vectors)
    vectors_tensor = torch.from_numpy(vectors).float()
    vectors_tensor = vectors_tensor.unsqueeze(0)  # 形状 [1, N, 2]
    return vectors_tensor

def denormalize_points(normalized_points, map_info):
    """将归一化的路径点反归一化到原始坐标空间"""
    map_width, map_height = map_info["map_size"]
    denormalized = normalized_points * torch.tensor(
        [[map_width - 1, map_height - 1]],
        device=normalized_points.device
    )
    return denormalized

class EnhancedParameterPredictor(nn.Module):
    """增强的参数预测头，提升特征到参数的映射能力"""

    def __init__(self, d_model, num_params):
        super().__init__()
        self.d_model = d_model
        self.num_params = num_params

        # 参数语义理解层
        self.param_semantic = nn.Sequential(
            nn.Linear(d_model * 3, d_model * 4),
            nn.LayerNorm(d_model * 4),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model * 4, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model * 2, d_model)
        )

        # 参数间关系建模
        self.param_interaction = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=8,
            batch_first=True,
            dropout=0.1
        )

        # 参数空间映射层
        self.param_mapper = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, num_params)
        )

        # 参数范围自适应层
        self.range_adapters = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, 32),
                nn.Tanh(),
                nn.Linear(32, 2)  # center, scale for each parameter
            ) for _ in range(num_params)
        ])

        # 残差连接权重
        self.residual_weight = nn.Parameter(torch.tensor(0.1))

        # 初始化
        self._initialize_weights()

    def _initialize_weights(self):
        """初始化权重，确保合理的参数范围"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    if m.bias.size(0) == 2:
                        m.bias.data = torch.tensor([0.5, 0.2])
                    else:
                        nn.init.constant_(m.bias, 0.1)

    def forward(self, apf_features):
        batch_size, seq_len, feature_dim = apf_features.shape

        # 语义理解
        semantic_features = self.param_semantic(apf_features)

        # 参数间关系建模
        interacted_features, _ = self.param_interaction(
            semantic_features, semantic_features, semantic_features
        )

        # 残差连接
        enhanced_features = semantic_features + self.residual_weight * interacted_features

        # 基础参数预测
        base_params = self.param_mapper(enhanced_features)

        # 自适应范围调整
        adapted_params = []
        for i in range(self.num_params):
            # 基于特征学习每个参数的合理范围
            range_params = self.range_adapters[i](enhanced_features)
            center = torch.sigmoid(range_params[..., 0:1]) * 0.6 + 0.2  # [0.2, 0.8]
            scale = torch.sigmoid(range_params[..., 1:2]) * 0.25 + 0.1  # [0.1, 0.35]

            # 使用tanh映射保持梯度，然后调整到合理范围
            normalized = torch.tanh(base_params[..., i:i + 1])
            adapted = center + scale * normalized
            adapted_params.append(adapted)

        final_params = torch.cat(adapted_params, dim=-1)

        # 软约束到[0,1]，保持梯度
        final_params = torch.sigmoid(final_params * 1.5) * 0.96 + 0.02

        return final_params


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=200):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div_term)
        pe[:, 1::2] = torch.cos(pos * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return x


class TemporalPositionalEncoding(nn.Module):
    """时序位置编码类"""

    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: [seq_len, batch_size, d_model]
        x = x + self.pe[:x.size(0)]
        return self.dropout(x)


class PositionalEncoding2D(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model
        self.half_dim = d_model // 2
        self.scale = torch.log(torch.tensor(10000.0)) / (self.half_dim - 1)
        self.scale = torch.exp(torch.arange(self.half_dim) * -self.scale)

    def forward(self, x):
        # x: [B, C, H, W]
        B, C, H, W = x.shape
        device = x.device

        scale = self.scale.to(device)

        pos_x = torch.arange(W, device=device).unsqueeze(0).repeat(H, 1)  # [H,W]
        pos_y = torch.arange(H, device=device).unsqueeze(1).repeat(1, W)  # [H,W]

        pos_x_enc = pos_x.unsqueeze(-1) * scale.unsqueeze(0).unsqueeze(0)  # [H,W,half_dim]
        pos_y_enc = pos_y.unsqueeze(-1) * scale.unsqueeze(0).unsqueeze(0)  # [H,W,half_dim]
        pos_x_enc = torch.cat([pos_x_enc.sin(), pos_x_enc.cos()], dim=-1)  # [H,W,d_model]
        pos_y_enc = torch.cat([pos_y_enc.sin(), pos_y_enc.cos()], dim=-1)  # [H,W,d_model]

        pos_enc = (pos_x_enc + pos_y_enc).permute(2, 0, 1).unsqueeze(0)  # [1, d_model, H, W]
        return x + pos_enc  # [B, d_model, H, W]


class LightweightUNet(nn.Module):
    """增强障碍物特征提取的轻量化U-Net"""

    def __init__(self, out_dim=64):
        super().__init__()
        # 多尺度特征提取
        self.scale1 = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, 16),
            nn.LeakyReLU(0.2),
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, 32),
            nn.LeakyReLU(0.2)
        )

        self.scale2 = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=5, stride=1, padding=2),
            nn.GroupNorm(8, 16),
            nn.LeakyReLU(0.2),
            nn.Conv2d(16, 32, kernel_size=5, stride=1, padding=2),
            nn.GroupNorm(8, 32),
            nn.LeakyReLU(0.2)
        )

        self.scale3 = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=7, stride=1, padding=3),
            nn.GroupNorm(8, 16),
            nn.LeakyReLU(0.2),
            nn.Conv2d(16, 32, kernel_size=7, stride=1, padding=3),
            nn.GroupNorm(8, 32),
            nn.LeakyReLU(0.2)
        )

        # 融合层（解码器最后一层）
        self.fusion = nn.Sequential(
            nn.Conv2d(32 * 3, 64, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, 64),
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, out_dim, kernel_size=1)  # 这一层的bias会被调低
        )

        # 增强障碍物热图分支
        self.obstacle_heatmap = nn.Sequential(
            nn.Conv2d(out_dim, 32, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, 32),
            nn.LeakyReLU(0.2),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, 32),
            nn.LeakyReLU(0.2),
            nn.Conv2d(32, 1, kernel_size=1),  # 最后一层卷积（输出通道为1）
            # 可选：对1通道做IN，随后Sigmoid（若不想改变分布，可直接保留Sigmoid）
            # nn.InstanceNorm2d(1, affine=True),
            nn.Sigmoid()  # 激活函数
        )

        self.pos_encoding = PositionalEncoding2D(out_dim)
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')
                if m.bias is not None:
                    # 对fusion层的最后一层卷积bias设置小负值，抑制均值偏高
                    if 'fusion' in str(m) and isinstance(m, nn.Conv2d) and m.out_channels == self.fusion[
                        -1].out_channels:
                        nn.init.constant_(m.bias, -0.05)  # 解码器输出bias调低
                    # 关键修改：障碍物热图最后一层卷积（倒数第二层）设置较大负值bias
                    elif m is self.obstacle_heatmap[-2]:
                        nn.init.constant_(m.bias, -2)  # ✅ 从-2.0改为-1.0=>-1.5=>-2
                    # 障碍物热图的其他卷积层保持原设置
                    elif 'obstacle_heatmap' in str(m):
                        nn.init.constant_(m.bias, 0.2)
                    else:
                        nn.init.constant_(m.bias, 0.01)
            # 修正BN层的均值偏移问题
            if isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.bias, 0.0)  # BN偏置初始化为0
                nn.init.constant_(m.running_mean, 0.0)  # 运行均值初始化为0

    def forward(self, x):
        feat1 = self.scale1(x)
        feat2 = self.scale2(x)
        feat3 = self.scale3(x)

        # U-Net编码器多尺度输出打印
        # print(f"U-Net编码器小尺度输出 - 均值: {feat1.mean().item()}, 方差: {feat1.var().item()}")
        # print(f"U-Net编码器中尺度输出 - 均值: {feat2.mean().item()}, 方差: {feat2.var().item()}")
        # print(f"U-Net编码器大尺度输出 - 均值: {feat3.mean().item()}, 方差: {feat3.var().item()}")

        fused_feat = torch.cat([feat1, feat2, feat3], dim=1)
        x_dec2 = self.fusion(fused_feat)
        # print(f"U-Net解码器输出 - 均值: {x_dec2.mean().item()}, 方差: {x_dec2.var().item()}")

        x_dec2 = self.pos_encoding(x_dec2)

        heatmap = self.obstacle_heatmap(x_dec2)
        # 热图统计打印
        # print(f"障碍物热图 - 均值: {heatmap.mean().item():.4f}, 方差: {heatmap.var().item():.6f}, "
        #       f"障碍物区域占比: {(heatmap > 0.5).float().mean().item():.4f}")

        # 推理时提高热图阈值（训练时保持原逻辑）
        if not self.training:
            binary_heatmap = (heatmap > 0.6).float()  # 阈值从0.5提到0.6
            # print(f"障碍物热图（二值化后） - 障碍物区域占比: {binary_heatmap.mean().item():.4f}")

        # 打印热图统计信息
        if self.training:
            # print(f"[U-Net] 热图均值: {heatmap.mean().item():.4f}, 热图方差: {heatmap.var().item():.4f}")
            pass

        return x_dec2, heatmap, (feat1, feat2, feat3)


class CoordinateAttention(nn.Module):
    """优化版坐标注意力模块：降低集中度，提升特征多样性"""

    def __init__(self, in_channels, temp_range=(0.3, 0.8)):  # 温度范围调低
        super().__init__()
        self.temp_range = temp_range  # 从(0.5,2.0)改为(0.3,0.8)
        self.attention_adjust = nn.Sequential(
            nn.Linear(2, 64),
            nn.GELU(),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 2),
        )
        self.attn_reg_weight = 0.01
        self.conv1 = nn.Conv2d(in_channels, in_channels // 2, 1)
        self.conv2 = nn.Conv2d(in_channels // 2, in_channels, 1)
        self.norm = nn.LayerNorm(in_channels)

    def forward(self, x, coords):
        B, C, H, W = x.shape
        N = coords.shape[1]

        y = torch.linspace(0, 1, H, device=x.device).view(1, 1, H, 1)
        x_coord = torch.linspace(0, 1, W, device=x.device).view(1, 1, 1, W)
        coords = coords.view(B, N, 1, 1, 2)
        dist = (y - coords[..., 0]) ** 2 + (x_coord - coords[..., 1]) ** 2

        adjust_params = self.attention_adjust(coords.view(B * N, 2)).view(B, N, 2)
        temp = torch.sigmoid(adjust_params[..., 0])
        decay = torch.sigmoid(adjust_params[..., 1])

        temp = self.temp_range[0] + (self.temp_range[1] - self.temp_range[0]) * temp
        # 衰减系数动态范围加大，让远距离权重下降更快
        dynamic_coeff = 0.5 + 1.0 * decay  # 从0.3+0.7*decay改为更陡的衰减

        attn = torch.exp(-dynamic_coeff.unsqueeze(-1).unsqueeze(-1) * dist / temp.unsqueeze(-1).unsqueeze(-1))
        noise = torch.randn_like(attn) * 0.01 * (1.0 - dist)
        attn = attn + noise

        # 坐标注意力权重统计打印
        # print(f"坐标注意力权重 - 均值: {attn.mean().item()}, 方差: {attn.var().item()}, 最大值: {attn.max().item()}")

        attn_sum = attn.sum(dim=[2, 3], keepdim=True) + 1e-6
        attn_norm = attn / attn_sum
        attn_entropy = -torch.mean(attn_norm * torch.log(attn_norm + 1e-8), dim=[2, 3])
        attn_reg_loss = -self.attn_reg_weight * torch.mean(attn_entropy)

        # 打印坐标注意力指标
        if self.training:
            # print(f"[坐标注意力] 平均熵: {torch.mean(attn_entropy).item():.4f}, 正则损失: {attn_reg_loss.item():.6f}")
            pass

        x = x.unsqueeze(1) * attn.unsqueeze(2)
        x = x.sum(dim=1)
        x = self.conv2(torch.relu(self.conv1(x)))
        x = self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

        return x, attn_reg_loss


class MapPointInteraction(nn.Module):
    """轻量化地图-路径点交互模块（修复注意力全零问题）"""

    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model
        self.point_attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=4,
            batch_first=True,
            dropout=0.2
        )
        self.local_aggregator = nn.Conv2d(
            d_model, d_model,
            kernel_size=3, stride=1, padding=1,
            groups=d_model
        )
        self.point_linear = nn.Linear(4, d_model)

        # 注意力输入归一化层 - 仅用于query
        self.points_emb_norm = nn.LayerNorm(d_model)

        # 新增：可学习的温度参数，增强数值稳定性
        self.attention_temp = nn.Parameter(torch.tensor(1.0))

    def forward(self, map_feat, points_tensor):
        B, d_model, H, W = map_feat.shape
        N = points_tensor.shape[1]

        # 关键修改1：池化地图特征到8x8，大幅减少Key数量
        pooled_map = F.adaptive_avg_pool2d(map_feat, (8, 8))  # [B, d_model, 8, 8]
        map_flat = pooled_map.flatten(2).transpose(1, 2)  # [B, 64, d_model] (8*8=64)
        # print(f"缩减后Key数量: {map_flat.shape[1]}, Query数量: {N}")

        points_emb = self._embed_points(points_tensor)  # [B, N, d_model]

        # 打印归一化前统计
        # print(f"归一化前 - points_emb均值: {points_emb.mean().item():.4f}, 标准差: {points_emb.std().item():.4f}")
        # print(f"归一化前 - map_flat均值: {map_flat.mean().item():.4f}, 标准差: {map_flat.std().item():.4f}")

        # 关键修改2：只对query做LayerNorm，key不做归一化
        points_emb = self.points_emb_norm(points_emb)

        # 关键修改3：添加缩放因子增强数值稳定性
        scale = torch.sqrt(torch.tensor(d_model, dtype=torch.float32, device=points_emb.device))
        points_emb_scaled = points_emb / (scale * self.attention_temp)
        map_flat_scaled = map_flat / (scale * self.attention_temp)

        # 计算原生注意力权重（无任何后处理）
        attn_output, attn_weights = self.point_attention(
            query=points_emb_scaled,
            key=map_flat_scaled,
            value=map_flat_scaled
        )

        # 关键修改4：打印原生注意力权重分布
        # print(f"原生attn_weights - 最小值: {attn_weights.min().item():.6f}, "
        #       f"最大值: {attn_weights.max().item():.6f}, 均值: {attn_weights.mean().item():.6f}")

        # 移除硬阈值处理，改用软归一化
        attn_weights = attn_weights / (attn_weights.sum(dim=-1, keepdim=True) + 1e-8)

        # 打印处理后的注意力权重分布
        # print(f"处理后attn_weights - 形状: {attn_weights.shape}, 均值: {attn_weights.mean().item():.4f}, "
        #       f"最大值: {attn_weights.max().item():.4f}, 方差: {attn_weights.var().item():.6f}")

        if self.training:
            # print(
            #     f"[地图-点交互] 注意力权重均值: {attn_weights.mean().item():.4f}, 最大值: {attn_weights.max().item():.4f}")
            pass

        local_feat = self._extract_local_feat(map_feat, points_tensor)
        fused = attn_output + local_feat
        return fused

    def _embed_points(self, points):
        B, N, _ = points.shape
        rel_x = points[..., 0:1] - points[..., 0:1].mean(dim=1, keepdim=True)
        rel_y = points[..., 1:2] - points[..., 1:2].mean(dim=1, keepdim=True)
        emb = torch.cat([points, rel_x, rel_y], dim=-1)

        device = self.point_linear.weight.device
        emb = emb.to(device)
        return self.point_linear(emb)

    def _extract_local_feat(self, map_feat, points):
        B, C, H, W = map_feat.shape
        N = points.shape[1]
        local_feats = []

        for b in range(B):
            point_feats = []
            for n in range(N):
                x = int(points[b, n, 0] * (W - 1))
                y = int(points[b, n, 1] * (H - 1))
                x = torch.clamp(torch.tensor(x), 0, W - 1).item()
                y = torch.clamp(torch.tensor(y), 0, H - 1).item()

                patch = map_feat[b:, :,
                        max(0, y - 1):min(H, y + 2),
                        max(0, x - 1):min(W, x + 2)]
                patch = self.local_aggregator(patch)
                local_feats.append(patch.mean(dim=[2, 3]))

        return torch.stack(local_feats).reshape(B, N, self.d_model)


class GatedFusion(nn.Module):
    """增强版门控融合模块：提升权重区分度"""

    # 门控温度从0.3降低20%至0.24
    def __init__(self, d_model, num_features=4, temp=0.24):
        super().__init__()
        self.num_features = num_features
        self.temp = temp

        self.gate = nn.Sequential(
            nn.Linear(d_model * num_features, d_model * 4),
            nn.LayerNorm(d_model * 4),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(d_model * 4, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, num_features)
        )

        for m in self.gate:
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, mean=0.0, std=0.03, a=-0.06, b=0.06)
                nn.init.constant_(m.bias, 0.1)

    def forward(self, *features):
        combined = torch.cat(features, dim=-1)
        B, N, _ = combined.shape

        gate_logits = self.gate(combined.view(B * N, -1)).view(B, N, self.num_features)
        gate_weights = torch.softmax(gate_logits / self.temp, dim=-1)

        # 门控权重统计打印
        # print(f"门控权重 - 均值: {gate_weights.mean().item():.4f}, 方差: {gate_weights.var().item():.6f}, "
        #       f"最大权重: {gate_weights.max().item():.4f}, 最小权重: {gate_weights.min().item():.4f}")
        # if gate_weights.var().item() < 0.02:
        #     print(f"警告：门控权重方差仍低，建议降低温度至{self.temp * 0.8:.2f}")

        # 打印门控权重分布
        if self.training:
            # weights_mean = gate_weights.mean(dim=[0, 1])
            # print(f"[门控融合] 权重分布: {[f'{w:.4f}' for w in weights_mean.tolist()]}")
            pass

        fused = sum(f * w.unsqueeze(-1) for f, w in zip(features, gate_weights.unbind(dim=-1)))
        return fused


class MapSpatialAttention(nn.Module):
    """增强版地图空间注意力：引入空间先验与强正则"""

    # 空间注意力温度从1.0降低20%至0.8
    def __init__(self, d_model, entropy_weight=0.3, temp=0.8, l1_lambda=1e-5):
        super().__init__()
        self.d_model = d_model
        self.entropy_weight = entropy_weight
        self.temp = temp  # 降低温度，减少注意力均匀性
        self.l1_lambda = l1_lambda

        self.attention = nn.Sequential(
            nn.Linear(d_model * 2, d_model * 3),
            nn.LayerNorm(d_model * 3),
            nn.LeakyReLU(0.2),
            nn.Linear(d_model * 3, d_model),
            nn.LayerNorm(d_model),
            nn.LeakyReLU(0.2),
            nn.Linear(d_model, 1)
        )

        self.obstacle_prior_weight = nn.Parameter(torch.tensor(1.0))

    def forward(self, map_with_point, obstacle_heatmap, points_tensor, multi_scale_features=None):
        B, N, _ = map_with_point.shape
        B_heat, _, H_heat, W_heat = obstacle_heatmap.shape

        if multi_scale_features is not None:
            feat1, feat2, feat3 = multi_scale_features
            B_feat, C_feat, H_feat, W_feat = feat1.shape

            feat1_flat = F.adaptive_avg_pool2d(feat1, (H_heat, W_heat)).flatten(1).unsqueeze(1).repeat(1, N, 1)
            feat2_flat = F.adaptive_avg_pool2d(feat2, (H_heat, W_heat)).flatten(1).unsqueeze(1).repeat(1, N, 1)
            feat3_flat = F.adaptive_avg_pool2d(feat3, (H_heat, W_heat)).flatten(1).unsqueeze(1).repeat(1, N, 1)

            proj_dim = map_with_point.shape[-1] // 3
            proj = nn.Linear(feat1_flat.shape[-1], proj_dim, device=map_with_point.device).to(map_with_point.device)
            feat1_proj = proj(feat1_flat)
            feat2_proj = proj(feat2_flat)
            feat3_proj = proj(feat3_flat)

            map_with_point = torch.cat([map_with_point, feat1_proj, feat2_proj, feat3_proj], dim=-1)
            map_with_point = nn.Linear(map_with_point.shape[-1], 2 * self.d_model, device=map_with_point.device)(
                map_with_point)

        base_attn = self.attention(map_with_point)

        obstacle_prior = []
        for b in range(B):
            point_prior = []
            for n in range(N):
                x = int(points_tensor[b, n, 0] * (W_heat - 1))
                y = int(points_tensor[b, n, 1] * (H_heat - 1))
                x = torch.clamp(torch.tensor(x), 0, W_heat - 1).item()
                y = torch.clamp(torch.tensor(y), 0, H_heat - 1).item()

                density = obstacle_heatmap[b, 0,
                          max(0, y - 1):min(H_heat, y + 2),
                          max(0, x - 1):min(W_heat, x + 2)
                          ].mean()
                point_prior.append(density)
            obstacle_prior.append(torch.stack(point_prior).unsqueeze(-1))
        obstacle_prior = torch.stack(obstacle_prior)

        attn_logits = base_attn + self.obstacle_prior_weight * obstacle_prior

        if self.training:
            # 噪声强度减半，减少注意力均匀化
            noise_strength = 0.3 * torch.sigmoid(obstacle_prior * 3)  # 从0.6改为0.3
            attn_logits = attn_logits + torch.randn_like(attn_logits) * noise_strength

        attn_weights = torch.softmax(attn_logits / self.temp, dim=1)
        attn_entropy = -torch.mean(attn_weights * torch.log(attn_weights + 1e-8))
        l1_reg = self.l1_lambda * torch.norm(attn_weights, p=1)
        attn_reg_loss = -self.entropy_weight * attn_entropy + l1_reg

        # 地图空间注意力统计打印
        # print(f"地图空间注意力 - 均值: {attn_weights.mean().item():.4f}, 方差: {attn_weights.var().item():.6f}, "
        #       f"熵: {attn_entropy.item():.4f}, 先验权重: {self.obstacle_prior_weight.item():.2f}")

        # 打印空间注意力指标
        if self.training:
            # print(
            #     f"[空间注意力] 熵: {attn_entropy.item():.4f}, L1正则: {l1_reg.item():.6f}, 总损失: {attn_reg_loss.item():.6f}")
            pass

        return attn_weights, attn_reg_loss


class MultiScaleFeatureProcessor(nn.Module):
    """多尺度特征处理器：专门处理U-Net输出的多尺度特征"""

    def __init__(self, d_model):
        super().__init__()
        self.scale_proj = nn.ModuleList([
            nn.Conv2d(32, d_model, kernel_size=1) for _ in range(3)
        ])

        self.scale_attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=4,
            batch_first=True,
            dropout=0.2
        )

        self.apf_fusion = nn.Sequential(
            nn.Linear(d_model * 3, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model)
        )

        self.dir_fusion = nn.Sequential(
            nn.Linear(d_model * 3, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model)
        )

        self.attn_fusion = nn.Sequential(
            nn.Conv2d(d_model * 3, d_model, kernel_size=1),
            nn.GroupNorm(8, d_model),
            nn.LeakyReLU(0.2)
        )
        # 局部特征归一化层
        self.local_norm = nn.LayerNorm(d_model)

    def extract_local_map_feat(self, map_feat, points_tensor):
        B, C, H, W = map_feat.shape
        N = points_tensor.shape[1]
        local_feats = []

        for b in range(B):
            point_feats = []
            for n in range(N):
                x = int(points_tensor[b, n, 0] * (W - 1))
                y = int(points_tensor[b, n, 1] * (H - 1))
                x = torch.clamp(torch.tensor(x), 0, W - 1).item()
                y = torch.clamp(torch.tensor(y), 0, H - 1).item()

                local_region = map_feat[b:b + 1, :,
                               max(0, y - 2):min(H, y + 3),
                               max(0, x - 2):min(W, x + 3)
                               ]

                pooled = F.adaptive_avg_pool2d(local_region, (1, 1)).squeeze()
                # 池化后添加LayerNorm增强特征区分度
                pooled = self.local_norm(pooled)
                point_feats.append(pooled)

            local_feats.append(torch.stack(point_feats))

        return torch.stack(local_feats)

    def forward(self, multi_scale_feats, points_tensor):
        feat1, feat2, feat3 = multi_scale_feats

        proj1 = self.scale_proj[0](feat1)
        proj2 = self.scale_proj[1](feat2)
        proj3 = self.scale_proj[2](feat3)

        # 尺度投影后特征统计打印
        # print(f"尺度1投影后 - 均值: {proj1.mean().item():.4f}, 方差: {proj1.var().item():.6f}")
        # print(f"尺度2投影后 - 均值: {proj2.mean().item():.4f}, 方差: {proj2.var().item():.6f}")
        # print(f"尺度3投影后 - 均值: {proj3.mean().item():.4f}, 方差: {proj3.var().item():.6f}")

        local1 = self.extract_local_map_feat(proj1, points_tensor)
        local2 = self.extract_local_map_feat(proj2, points_tensor)
        local3 = self.extract_local_map_feat(proj3, points_tensor)

        # 局部特征统计打印
        # print(f"尺度1局部特征 - 均值: {local1.mean().item():.4f}, 方差: {local1.var().item():.6f}")
        # print(f"尺度2局部特征 - 均值: {local2.mean().item():.4f}, 方差: {local2.var().item():.6f}")
        # print(f"尺度3局部特征 - 均值: {local3.mean().item():.4f}, 方差: {local3.var().item():.6f}")

        combined_local = torch.stack([local1, local2, local3], dim=1)
        B, S, N, C = combined_local.shape

        attn_input = combined_local.permute(0, 2, 1, 3).reshape(B * N, S, C)
        attn_output, attn_weights = self.scale_attention(attn_input, attn_input, attn_input, need_weights=True)

        # 尺度注意力权重统计打印
        # print(f"尺度注意力权重 - 均值: {attn_weights.mean().item():.4f}, 方差: {attn_weights.var().item():.6f}, "
        #       f"最大权重: {attn_weights.max().item():.4f}")

        # 打印尺度注意力权重
        if self.training:
            # print(f"[尺度注意力] 权重均值: {attn_weights.mean().item():.4f}")
            pass

        attn_output = attn_output.reshape(B, N, S, C)
        attn1, attn2, attn3 = attn_output[..., 0, :], attn_output[..., 1, :], attn_output[..., 2, :]

        scale_attn_feat = self.attn_fusion(torch.cat([proj1, proj2, proj3], dim=1))
        apf_scale_feat = self.apf_fusion(torch.cat([attn1, attn2, attn3], dim=-1))
        dir_scale_feat = self.dir_fusion(torch.cat([attn1, attn2, attn3], dim=-1))

        # 融合特征统计打印
        # print(
        #     f"尺度注意力融合特征 - 均值: {scale_attn_feat.mean().item():.4f}, 方差: {scale_attn_feat.var().item():.6f}")
        # print(f"APF尺度特征 - 均值: {apf_scale_feat.mean().item():.4f}, 方差: {apf_scale_feat.var().item():.6f}")
        # print(f"方向尺度特征 - 均值: {dir_scale_feat.mean().item():.4f}, 方差: {dir_scale_feat.var().item():.6f}")

        return scale_attn_feat, apf_scale_feat, dir_scale_feat

# ========== 在 SegmentLevelAdapter 类之后插入 ==========
class EnvironmentAdaptiveAPFPredictor(nn.Module):
    """时间分布式APF预测器：输出[B,T,8]，支持任意T，根据环境自适应调整"""

    def __init__(self, hidden_dim=64):
        """
        Args:
            hidden_dim: 特征维度(应与Transformer的d_model一致)
        """
        super().__init__()
        self.hidden_dim = hidden_dim

        # ========== 🔥 新增：位置编码器 ==========
        self.position_encoder = nn.Sequential(
            nn.Linear(1, 32),  # 输入：归一化的段索引 [0-1]
            nn.ReLU(),
            nn.Linear(32, 32)  # 输出：32维位置特征
        )
        # ==========================================

        # ========== 1. 局部环境编码器 ==========
        self.local_env_encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),  # 自适应池化到固定大小
            nn.Flatten(),
            nn.Linear(64 * 16, hidden_dim)  # 输出 hidden_dim 维
        )

        # ========== 2. 环境调制器 ==========
        self.env_modulation = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim * 2)  # 输出 2*hidden_dim (scale + shift)
        )

        # ========== 3. 环境偏移预测器 ==========
        self.env_shift = nn.Sequential(
            nn.Linear(1, hidden_dim // 2),  # 输入：标量密度
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim)  # 输出 hidden_dim
        )

        # ========== 4. 密度尺度预测器 ==========
        self.density_scale = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),  # 输入：拼接后的特征 (2*hidden_dim)
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),  # 输出 hidden_dim
            nn.Sigmoid()  # 限制在[0,1]
        )

        # ========== 5. 特征融合层 ==========
        self.feature_fusion = nn.Sequential(
            nn.Linear(hidden_dim * 3 + 32, hidden_dim * 2),  # ✅ 从 3*hidden → 3*hidden+32
            nn.LayerNorm(hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.1)
        )

        # ========== 6. APF参数预测头 ==========
        self.apf_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 8),  # 输出8个APF参数
            nn.Sigmoid()  # 归一化到[0,1]
        )

    def forward(self, segment_features, map_features, obstacle_density, mask=None):
        """
        Args:
            segment_features: [B, T, hidden_dim] Transformer输出的段特征
            map_features: [B, 1, H, W] 原始地图(1通道)
            obstacle_density: [B, T] 每个段的局部障碍密度
            mask: [B, T] 有效段标记(可选)

        Returns:
            apf_params: [B, T, 8] 每个段的APF参数
        """
        B, T, C = segment_features.shape
        assert C == self.hidden_dim, f"特征维度不匹配: C={C}, hidden_dim={self.hidden_dim}"

        # ========== 步骤1: 编码全局环境特征 ==========
        local_env = self.local_env_encoder(map_features)  # [B, hidden_dim]
        scale, shift = self.env_modulation(local_env).chunk(2, -1)  # 各 [B, hidden_dim]

        # broadcast到时间维度
        scale_bt = scale.unsqueeze(1).expand(B, T, -1)  # [B, T, hidden_dim]
        shift_bt = shift.unsqueeze(1).expand(B, T, -1)  # [B, T, hidden_dim]
        local_env_bt = local_env.unsqueeze(1).expand(B, T, -1)  # [B, T, hidden_dim]

        # ========== 🔥 新增步骤1.5: 生成位置编码 ==========
        position_indices = torch.arange(T, device=segment_features.device, dtype=torch.float32)
        position_indices = position_indices / (T - 1 + 1e-6)  # 防止除零
        position_indices = position_indices.unsqueeze(0).unsqueeze(-1)  # [1, T, 1]
        position_indices = position_indices.expand(B, T, 1)  # [B, T, 1]

        # 通过 MLP 编码为32维位置特征
        position_emb = self.position_encoder(position_indices)  # [B, T, 32]

        # ========== 步骤2: 处理密度特征 ==========
        if obstacle_density.dim() == 2:
            density = obstacle_density.unsqueeze(-1)  # [B, T] → [B, T, 1]
        elif obstacle_density.dim() == 3 and obstacle_density.shape[-1] == 1:
            density = obstacle_density  # [B, T, 1]
        else:
            raise ValueError(f"obstacle_density维度错误: {obstacle_density.shape}")

        density_expanded = density.expand(-1, -1, C)  # [B, T, hidden_dim]

        # ========== 步骤3: 计算密度尺度因子 ==========
        seg_flat = segment_features.reshape(B * T, C)  # [B*T, hidden_dim]
        den_flat = density_expanded.reshape(B * T, C)  # [B*T, hidden_dim]
        scale_input = torch.cat([seg_flat, den_flat], dim=-1)  # [B*T, 2*hidden_dim]

        scale_output = self.density_scale(scale_input)  # [B*T, hidden_dim]
        scale_bt_density = scale_output.reshape(B, T, C)  # [B, T, hidden_dim]

        # ========== 步骤4: 计算环境偏移 ==========
        density_flat = density.reshape(B * T, 1)  # [B*T, 1]
        shift_output = self.env_shift(density_flat)  # [B*T, hidden_dim]
        shift_bt_density = shift_output.reshape(B, T, C)  # [B, T, hidden_dim]

        # ========== 步骤5: 计算密度加权特征 ==========
        density_feat = density_expanded * segment_features  # [B, T, hidden_dim]

        # ========== 步骤6: 融合四种特征 ==========
        scaled_features = segment_features * (1 + scale_bt_density)  # [B, T, hidden_dim]
        env_features = local_env_bt + shift_bt_density  # [B, T, hidden_dim]

        # 拼接四种特征
        fused = torch.cat([
            scaled_features,  # [B, T, hidden_dim]
            env_features,  # [B, T, hidden_dim]
            density_feat,  # [B, T, hidden_dim]
            position_emb  # [B, T, 32]
        ], dim=-1)  # [B, T, 3*hidden_dim + 32]

        # ========== 步骤7: 特征融合 ==========
        fused = self.feature_fusion(fused)  # [B, T, 2*hidden_dim]

        # ========== 步骤8: 预测APF参数 ==========
        apf_params = self.apf_head(fused)  # [B, T, 8]

        # ========== 步骤9: 应用mask(可选) ==========
        if mask is not None:
            apf_params = apf_params.masked_fill(~mask.unsqueeze(-1), 0.0)

        return apf_params


class PathPlanningNet(nn.Module):
    """适配4GB显存的路径规划网络（支持预训练/微调阶段分支交互）"""

    def __init__(self, num_params, d_model=64, num_transformer_layers=1):
        super().__init__()
        self.d_model = d_model
        self.num_params = num_params

        # 1. 地图特征提取
        self.map_encoder = LightweightUNet(out_dim=d_model)
        # 优化：池化降维至8x8（显存优化）
        self.map_feature_fc = nn.Sequential(
            nn.LayerNorm(d_model * 8 * 8),  # 64*8*8=4096
            nn.Linear(d_model * 8 * 8, 1024),
            nn.LeakyReLU(0.2),
            nn.Linear(1024, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, d_model),
            nn.LayerNorm(d_model)
        )

        # 2. 基础嵌入层
        self.point_embedding = nn.Linear(6, d_model)
        self.pos_enc = PositionalEncoding(d_model)
        self.vector_embedding = nn.Linear(2, d_model)
        self.obstacle_dist_embedding = nn.Sequential(
            nn.Linear(1, d_model),
            nn.LayerNorm(d_model)
        )

        # 3. 交叉注意力层
        self.map_to_point_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=4,
            batch_first=True,
            dropout=0.2
        )
        self.vector_to_point_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=4,
            batch_first=True,
            dropout=0.2
        )

        # 4. 投影层
        self.map_attn_proj = nn.Linear(2 * d_model, d_model)

        # 5. 任务特定特征层
        self.apf_specific = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.LeakyReLU(0.1)
        )
        self.dir_specific = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.LeakyReLU(0.1)
        )

        # 6. Transformer层数
        self.num_transformer_layers = max(1, num_transformer_layers)

        # 7. 时序位置编码
        self.temp_pos_enc = TemporalPositionalEncoding(d_model, dropout=0.1)

        # 8. 轻量化Transformer分支
        self.apf_transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=4,
                batch_first=True,
                dropout=0.1,
                norm_first=True,
                dim_feedforward=d_model * 2
            ),
            num_layers=self.num_transformer_layers
        )
        self.dir_transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=4,
                batch_first=True,
                dropout=0.1,
                norm_first=True,
                dim_feedforward=d_model * 2
            ),
            num_layers=self.num_transformer_layers
        )

        # 9. 地图空间注意力
        self.map_spatial_attn = MapSpatialAttention(d_model, entropy_weight=0.3, temp=0.8, l1_lambda=1e-5)

        # 10. 特征融合MLP（分别适配预训练和微调阶段）
        self.apf_feature_fusion_pretrain = nn.Sequential(
            nn.Linear(d_model * 3, d_model * 3),
            nn.LayerNorm(d_model * 3),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(d_model * 3, d_model * 3),
            nn.LayerNorm(d_model * 3),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.3),
            nn.Linear(d_model * 3, d_model * 3)
        )
        self.apf_feature_fusion_finetune = nn.Sequential(
            nn.Linear(d_model * 3, d_model * 3),  # 输入维度不再包含dir_feat
            nn.LayerNorm(d_model * 3),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(d_model * 3, d_model * 3),
            nn.LayerNorm(d_model * 3),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.3),
            nn.Linear(d_model * 3, d_model * 3)
        )

        self.dir_feature_fusion = nn.Sequential(  # 输入：d_model*3 + 2
            nn.Linear(d_model * 3 + 2, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.2),
            nn.Linear(d_model * 2, d_model * 2)
        )

        # 11. APF参数预测头
        # 原代码：self.param_mu = nn.Linear(d_model * 3, num_params)
        # 新代码：增强的参数预测器
        self.enhanced_param_predictor = EnhancedParameterPredictor(d_model, num_params)
        self.param_mu = nn.Linear(d_model * 3, num_params)  # 保留用于微调阶段
        self.param_logstd = nn.Parameter(torch.zeros(1, num_params))  # 标准差参数

        # 12. 方向向量预测头
        self.dir_vector_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.LeakyReLU(0.1),
            nn.Linear(d_model, 2),
            nn.Tanh()
        )

        # 子模块
        self.coord_attn = CoordinateAttention(in_channels=d_model)
        self.map_point_interaction = MapPointInteraction(d_model)
        self.gated_fusion = GatedFusion(d_model, num_features=4, temp=0.24)
        self.multi_scale_processor = MultiScaleFeatureProcessor(d_model)

        # 方向特征提取器
        self.dir_feat_extractor = nn.Sequential(
            nn.Linear(2, 32),
            nn.LayerNorm(32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.LayerNorm(16),
            nn.ReLU()
        )

        # 提前注册所有动态层
        self.map_scale_conv = nn.Conv2d(2 * d_model, d_model, kernel_size=1)  # 输入通道：d_model + d_model
        self.dir_apf_adapter = nn.Linear(16, d_model * 3)  # 16维方向特征→d_model*3维APF特征
        self.point_layernorm = nn.LayerNorm(6)  # 点特征固定为6维

        # ========== 修改位置2：初始化APF预测器为新类 ==========
        self.apf_predictor = EnvironmentAdaptiveAPFPredictor(hidden_dim=d_model)

    def forward(self, map_features, points, dir_vectors, obstacle_distances, seq_length,
                seg_xy_norm, lengths, mix_ratio=0.0, is_pretrain=True, is_ppo=False, return_features=False):
        # 1. 地图特征提取与增强
        map_feat, obstacle_heatmap, multi_scale_feats = self.map_encoder(map_features)

        # U-Net输出特征统计打印
        # print(f"U-Net输出地图特征 - 均值: {map_feat.mean().item()}, 方差: {map_feat.var().item()}")
        # if map_feat.var().item() < 1e-6:
        #     print("严重警告：U-Net输出特征方差接近0，特征完全退化")

        # 处理多尺度特征
        scale_attn_feat, apf_scale_feat, dir_scale_feat = self.multi_scale_processor(
            multi_scale_feats, points
        )

        # 融合多尺度注意力特征和原始地图特征
        map_feat_with_scale = torch.cat([map_feat, scale_attn_feat], dim=1)  # 通道数：d_model + d_model = 2*d_model
        map_feat = self.map_scale_conv(map_feat_with_scale)

        map_feat, attn_reg_loss = self.coord_attn(map_feat, points)

        # 坐标注意力后特征统计打印
        # print(f"坐标注意力后地图特征 - 均值: {map_feat.mean().item()}, 方差: {map_feat.var().item()}")

        # 地图-路径点交互
        map_point_feat = self.map_point_interaction(map_feat, points)

        # 地图-路径点交互特征统计打印
        # print(f"地图-路径点交互特征 - 均值: {map_point_feat.mean().item()}, 方差: {map_point_feat.var().item()}")

        # 展平地图特征（池化优化为8x8）
        B, C, H, W = map_feat.shape
        pooled_map = F.adaptive_avg_pool2d(map_feat, (8, 8))  # 输出形状：[B, d_model, 8, 8]
        x_map_flat = pooled_map.reshape(B, -1)  # 展平为[B, d_model*8*8]
        # print(f"展平后的地图特征维度: {x_map_flat.shape[1]}")

        x_map_feature = self.map_feature_fc(x_map_flat)
        x_map_feature = torch.relu(x_map_feature)
        map_feature_expanded = x_map_feature.unsqueeze(1).expand(-1, points.size(1), -1)

        # 地图特征FC输出统计打印
        # print(f"地图特征FC输出 - 均值: {x_map_feature.mean().item()}, 方差: {x_map_feature.var().item()}")

        # 打印地图特征统计
        if self.training:
            # print(
            #     f"[地图特征] 全局特征均值: {x_map_feature.mean().item():.4f}, 标准差: {x_map_feature.std().item():.4f}")
            pass

        # 2. 路径点嵌入增强
        end_point = points[:, -1, :].unsqueeze(1)
        to_end_dir = (end_point - points) / (torch.norm(end_point - points, dim=-1, keepdim=True) + 1e-6)

        # 指向终点方向向量统计打印
        # print(f"指向终点方向向量 - 均值: {to_end_dir.mean().item()}, 方差: {to_end_dir.var().item()}")

        # 障碍物密度计算（矢量化版本）
        B_heat, C_heat, H_heat, W_heat = obstacle_heatmap.shape
        N = points.shape[1]

        # 将点坐标从[0,1]映射到grid_sample要求的[-1,1]范围
        points_grid = points.clone()  # [B, N, 2]
        points_grid = points_grid * 2 - 1  # 缩放+偏移：[0,1]→[-1,1]
        points_grid = points_grid.unsqueeze(2)  # 形状变为[B, N, 1, 2]

        # 批量采样障碍物热图（使用3x3邻域均值）
        padded_heatmap = F.pad(obstacle_heatmap, (1, 1, 1, 1), mode='replicate')  # 上下左右各补1行/列
        density = F.grid_sample(
            padded_heatmap,
            points_grid,
            align_corners=True,
            padding_mode='zeros'
        )  # 输出形状：[B, 1, N, 1]
        obstacle_density = density.squeeze(-1).permute(0, 2, 1)  # [B, N, 1]

        # 障碍物密度特征统计打印
        # print(f"障碍物密度特征 - 均值: {obstacle_density.mean().item()}, 方差: {obstacle_density.var().item()}")
        # if obstacle_density.var().item() < 1e-8:
        #     print("严重警告：障碍物密度特征方差接近0，可能是热图生成或索引错误")
        #     print(f"障碍物热图全局均值: {obstacle_heatmap.mean().item()}, 全局方差: {obstacle_heatmap.var().item()}")

        # 打印障碍物密度统计
        if self.training:
            # print(
            #     f"[障碍物密度] 均值: {obstacle_density.mean().item():.4f}, 最大值: {obstacle_density.max().item():.4f}")
            pass

        # 3. 拼接路径点特征 + 归一化
        point_features = torch.cat([
            points,
            to_end_dir,
            obstacle_distances.unsqueeze(-1),
            obstacle_density
        ], dim=-1)
        point_features = self.point_layernorm(point_features)

        # 路径点特征统计打印
        # print(f"拼接后路径点特征（归一化后） - 均值: {point_features.mean().item()}, 方差: {point_features.var().item()}")

        # 4. 路径点嵌入与方向向量嵌入
        points_emb = self.point_embedding(point_features)
        points_emb = self.pos_enc(points_emb)

        # 路径点嵌入统计打印
        # print(f"路径点嵌入均值: {points_emb.mean().item()}, 方差: {points_emb.var().item()}")

        vectors_emb = self.vector_embedding(dir_vectors)

        # 方向向量嵌入统计打印
        # print(f"方向向量嵌入 - 均值: {vectors_emb.mean().item()}, 方差: {vectors_emb.var().item()}")

        # 打印嵌入特征统计
        if self.training:
            # print(f"[点嵌入] 均值: {points_emb.mean().item():.4f}, [方向嵌入] 均值: {vectors_emb.mean().item():.4f}")
            pass

        # 5. 地图空间注意力
        map_with_point = torch.cat([map_feature_expanded, points_emb], dim=-1)
        map_with_point = map_with_point * 0.1

        map_spatial_attention, map_spatial_entropy_loss = self.map_spatial_attn(
            map_with_point, obstacle_heatmap, points, multi_scale_features=multi_scale_feats
        )

        # 地图空间注意力权重统计打印
        # print(
        #     f"地图空间注意力权重 - 均值: {map_spatial_attention.mean().item()}, 方差: {map_spatial_attention.var().item()}")
        # if map_spatial_attention.var().item() < 1e-6:
        #     print("警告：地图空间注意力权重分布仍过于集中")
        # print(f"地图空间注意力熵: {map_spatial_entropy_loss.item() / (-self.map_spatial_attn.entropy_weight)}")

        weighted_map_feature = map_feature_expanded * map_spatial_attention

        # 6. 二次交叉注意力与特征融合
        point_attn_by_map, attn_weights_map1 = self.map_to_point_attn(
            query=points_emb,
            key=weighted_map_feature,
            value=weighted_map_feature,
            need_weights=True
        )

        # 第一次地图注意力权重统计打印
        # print(f"第一次地图注意力权重 - 均值: {attn_weights_map1.mean().item()}, 方差: {attn_weights_map1.var().item()}")

        combined_query = torch.cat([point_attn_by_map, points_emb], dim=-1)
        point_attn_by_map_proj = self.map_attn_proj(combined_query)
        point_attn_by_map2, attn_weights_map2 = self.map_to_point_attn(
            query=point_attn_by_map_proj,
            key=weighted_map_feature,
            value=weighted_map_feature,
            need_weights=True
        )

        # 第二次地图注意力权重统计打印
        # print(f"第二次地图注意力权重 - 均值: {attn_weights_map2.mean().item()}, 方差: {attn_weights_map2.var().item()}")

        point_attn_by_map = 0.7 * point_attn_by_map + 0.3 * point_attn_by_map2

        # 7. 方向向量注意力
        point_attn_by_vector, attn_weights_vec = self.vector_to_point_attn(
            query=points_emb,
            key=vectors_emb,
            value=vectors_emb,
            need_weights=True
        )

        # 方向向量注意力权重统计打印
        # print(f"方向向量注意力权重 - 均值: {attn_weights_vec.mean().item()}, 方差: {attn_weights_vec.var().item()}")

        # 打印交叉注意力权重
        if self.training:
            # print(
            #     f"[地图-点注意力] 权重1均值: {attn_weights_map1.mean().item():.4f}, 权重2均值: {attn_weights_map2.mean().item():.4f}")
            # print(f"[方向-点注意力] 权重均值: {attn_weights_vec.mean().item():.4f}")
            pass

        # 8. 障碍物距离嵌入与门控融合
        obstacle_dist_emb = self.obstacle_dist_embedding(obstacle_distances.unsqueeze(-1))

        # 障碍物距离嵌入统计打印
        # print(
        #     f"障碍物距离嵌入（归一化后） - 均值: {obstacle_dist_emb.mean().item()}, 方差: {obstacle_dist_emb.var().item()}")

        combined = self.gated_fusion(
            point_attn_by_map,
            point_attn_by_vector,
            vectors_emb,
            obstacle_dist_emb
        )

        # 融合后特征统计打印
        # print(f"融合后特征均值: {combined.mean().item()}, 方差: {combined.var().item()}")

        # 9. Transformer处理
        temp_enc = self.temp_pos_enc(combined.transpose(0, 1)).transpose(0, 1)

        # 时序位置编码后特征统计打印
        # print(f"时序位置编码后 - 均值: {temp_enc.mean().item()}, 方差: {temp_enc.var().item()}")

        apf_feats = self.apf_transformer(temp_enc)
        dir_feats = self.dir_transformer(temp_enc)

        # Transformer输出特征统计打印
        # print(f"APF Transformer输出 - 均值: {apf_feats.mean().item()}, 方差: {apf_feats.var().item()}")
        # print(f"方向 Transformer输出 - 均值: {dir_feats.mean().item()}, 方差: {dir_feats.var().item()}")

        # 打印Transformer输出特征
        if self.training:
            # print(
            #     f"[Transformer] APF分支均值: {apf_feats.mean().item():.4f}, 方向分支均值: {dir_feats.mean().item():.4f}")
            pass

        # 10. 障碍物梯度计算
        heatmap_var = obstacle_heatmap.var().item()
        noise_scale = max(5e-4, heatmap_var * 0.2)
        noisy_heatmap = obstacle_heatmap + torch.randn_like(obstacle_heatmap) * noise_scale

        if self.training:
            noisy_heatmap.requires_grad_(True)
            sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                                   device=noisy_heatmap.device).float().unsqueeze(0).unsqueeze(0) / 8.0
            sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                                   device=noisy_heatmap.device).float().unsqueeze(0).unsqueeze(0) / 8.0

            grad_x = torch.nn.functional.conv2d(noisy_heatmap, sobel_x, padding=1)
            grad_y = torch.nn.functional.conv2d(noisy_heatmap, sobel_y, padding=1)
            grad_x = torch.clamp(grad_x, -1.0, 1.0)
            grad_y = torch.clamp(grad_y, -1.0, 1.0)

            # 障碍物热图梯度统计打印
            # print(f"障碍物热图x梯度 - 均值: {grad_x.mean().item()}, 方差: {grad_x.var().item()}")
            # print(f"障碍物热图y梯度 - 均值: {grad_y.mean().item()}, 方差: {grad_y.var().item()}")
            # if grad_x.var().item() < 1e-6 or grad_y.var().item() < 1e-6:
            #     print("警告：障碍物梯度方差接近0，方向特征无效")

            # 打印梯度统计
            # print(f"[障碍物梯度] X均值: {grad_x.mean().item():.4f}, Y均值: {grad_y.mean().item():.4f}")
        else:
            grad_x = torch.randn_like(obstacle_heatmap) * 0.3
            grad_y = torch.randn_like(obstacle_heatmap) * 0.3

        # 障碍物梯度统计打印
        # print(f"障碍物梯度 - x方差: {grad_x.var().item():.6f}, y方差: {grad_y.var().item():.6f}, "
        #       f"噪声强度: {noise_scale:.6f}")

        # 11. 障碍物方向特征提取（矢量化版本）
        grad_combined = torch.cat([grad_x, grad_y], dim=1)  # [B, 2, H_heat, W_heat]

        # 用grid_sample批量采样梯度
        obstacle_dir = F.grid_sample(
            grad_combined,
            points_grid,
            align_corners=True,
            padding_mode='zeros'
        )  # 输出形状：[B, 2, N, 1]

        # 调整形状并归一化
        obstacle_dir = obstacle_dir.squeeze(-1).permute(0, 2, 1)  # [B, N, 2]
        obstacle_dir = obstacle_dir / (torch.norm(obstacle_dir, dim=-1, keepdim=True) + 1e-6)  # 归一化方向向量

        # 障碍物方向特征统计打印
        # print(f"障碍物方向特征 - 均值: {obstacle_dir.mean().item()}, 方差: {obstacle_dir.var().item()}")
        # if obstacle_dir.var().item() < 1e-6:
        #     print("严重警告：障碍物方向特征完全退化，添加随机扰动")
        #     obstacle_dir += torch.randn_like(obstacle_dir) * 1e-3

        # 12. 方向向量预测
        map_feature_repeated_dir = x_map_feature.unsqueeze(1).repeat(1, dir_feats.shape[1], 1)
        dir_features_with_map = torch.cat([dir_feats, map_feature_repeated_dir, dir_scale_feat, obstacle_dir],
                                          dim=-1)
        dir_features_with_map = self.dir_feature_fusion(dir_features_with_map)

        # 方向融合后特征统计打印
        # print(
        #     f"方向 MLP融合后 - 均值: {dir_features_with_map.mean().item()}, 方差: {dir_features_with_map.var().item()}")

        pred_dir_vectors = self.dir_vector_head(dir_features_with_map)

        # 打印方向预测结果
        if self.training:
            # dir_error = torch.mean(torch.norm(pred_dir_vectors - dir_vectors, dim=-1))
            # print(
            #     f"[方向预测] 与真实方向误差: {dir_error.item():.4f}, 向量模长均值: {torch.norm(pred_dir_vectors, dim=-1).mean().item():.4f}")
            pass

        # 方向特征提取与监控
        dir_feat = self.dir_feat_extractor(pred_dir_vectors.detach() if is_pretrain else pred_dir_vectors)

        # ==================== 修改位置3：使用段级特征 ====================
        # ==================== 修改位置3：使用段级特征 ====================
        map_feature_repeated_apf = x_map_feature.unsqueeze(1).repeat(1, apf_feats.shape[1], 1)

        # ✅ 新增：构造mask
        B, T, _ = apf_feats.shape
        device = apf_feats.device
        mask = build_mask(lengths, T, device)  # [B,T]

        # 🔥🔥🔥 在这里添加以下代码 🔥🔥🔥
        # ========== 新增开始 ==========
        # 调整地图特征以适配预测器的输入要求
        if map_features.shape[1] == 3:
            map_features_1ch = map_features.mean(dim=1, keepdim=True)  # 取均值为1通道
        elif map_features.shape[1] == 1:
            map_features_1ch = map_features
        else:
            raise ValueError(f"期望地图通道数为1或3，实际为 {map_features.shape[1]}")

        obstacle_densities = sample_local_density(map_features_1ch, seg_xy_norm)

        apf_params = self.apf_predictor(
            apf_feats,
            map_features_1ch,  # ✅ 使用1通道版本
            obstacle_densities,
            mask=mask
        )
        # 3. 截断到实际序列长度
        apf_params_out = apf_params[:, :seq_length]

        # 4. 添加调试打印（可选）
        # if self.training:
        #     print(f"[APF预测] apf_params形状: {apf_params.shape}, "
        #           f"均值: {apf_params.mean().item():.4f}, "
        #           f"标准差: {apf_params.std().item():.4f}")
        # ========== 新增结束 ==========

        # 方向向量与APF输出统计打印
        # print(f"APF输出均值: {apf_params_out.mean().item()}, 方差: {apf_params_out.var().item()}")
        # print(f"方向向量输出均值: {pred_dir_vectors.mean().item()}, 方差: {pred_dir_vectors.var().item()}")
        # if apf_params_out.var().item() < 1e-6:
        #     print("严重警告：APF输出仍退化为定值，请检查特征传播链")
        # if pred_dir_vectors.var().item() < 1e-6:
        #     print("严重警告：方向向量输出仍退化为定值，请检查障碍物特征")

        # 方向向量模长约束
        dir_norms = torch.norm(pred_dir_vectors, dim=-1, keepdim=True) + 1e-6
        pred_dir_vectors = pred_dir_vectors / dir_norms  # 强制归一化
        dir_norm_loss = 4.0 * torch.mean(torch.abs(dir_norms - 1.0))

        # 方向向量模长统计打印
        # print(f"方向向量模长 - 均值: {dir_norms.mean().item()}, 方差: {dir_norms.var().item()}")
        # print(f"方向向量模长损失: {dir_norm_loss.item()}")

        # 打印方向损失
        if self.training:
            # print(f"[方向损失] 模长约束损失: {dir_norm_loss.item():.6f}\n")
            pass

        if return_features:
            return apf_params_out, pred_dir_vectors, (
                apf_feats, dir_feats,  map_spatial_entropy_loss, dir_norm_loss, attn_reg_loss,
                 x_map_feature, dir_feat
            )
        return apf_params_out, pred_dir_vectors