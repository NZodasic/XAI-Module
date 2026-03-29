import torch
import torch.nn as nn

class PrototypesLayer(nn.Module):
    def __init__(self, num_prototypes, feature_dim):
        super(PrototypesLayer, self).__init__()
        self.num_prototypes = num_prototypes
        self.feature_dim = feature_dim
        # Khởi tạo các prototypes có thể học được
        self.prototypes = nn.Parameter(torch.rand(num_prototypes, feature_dim))

    def forward(self, x):
        # x shape: (batch_size, feature_dim, H, W)
        bs, c, h, w = x.size()
        x_flat = x.view(bs, c, -1) # (batch_size, feature_dim, H*W)
        
        # Tính khoảng cách L2 (Euclidean distance) giữa features và prototypes
        x_flat_transposed = x_flat.transpose(1, 2) # (BS, H*W, feature_dim)
        distances = torch.cdist(x_flat_transposed, self.prototypes) # (BS, H*W, num_prototypes)
        
        # Chuyển khoảng cách thành độ tương đồng (similarity)
        # Cộng thêm e-4 để tránh chia cho 0
        similarities = torch.log((distances + 1.0) / (distances + 1e-4))
        
        # Lấy giá trị lớn nhất theo không gian (Global Max Pooling) cho từng prototype
        prototype_activations, _ = torch.max(similarities, dim=1) # (BS, num_prototypes)
        return prototype_activations

class EDN(nn.Module):
    """
    Mạng EDN (This Looks Like That): 
    Kết hợp CNN với Prototypes Layer và lớp Fully Connected (áp dụng tối ưu lồi thưa thớt).
    """
    def __init__(self, num_classes, num_prototypes, feature_dim=64):
        super(EDN, self).__init__()
        # CNN rút trích đặc trưng
        self.features = nn.Sequential(
            nn.Conv2d(3, feature_dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        
        # Prototypes Layer
        self.prototype_layer = PrototypesLayer(num_prototypes, feature_dim)
        
        # Lớp kết nối đầy đủ (Fully Connected) -> Nên tối ưu Sparse Convex Optimization
        # Trọng số có thể được ép thưa thông qua hàm mất mát L1 kết hợp constraints.
        self.fc = nn.Linear(num_prototypes, num_classes, bias=False)

    def forward(self, x):
        features = self.features(x)
        prototype_activations = self.prototype_layer(features)
        
        # Lớp FC sau khi qua PL
        logits = self.fc(prototype_activations)
        return logits, prototype_activations
